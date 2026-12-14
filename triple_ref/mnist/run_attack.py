"""Triple-reference IG for attack forensics on MNIST (run on the GPU node).

Explained input: x_adv, a test '1' attacked so the model reads '7'.  Score f = z_7 - z_1.
Attacks: 'pgd'   dense L-inf PGD, eps = 0.2
         'patch' 8x8 adversarial sticker at the top-left corner (rows/cols 3..10)
References (128 each), roles for classification (agreed 2026-12-14):
  N  routine inputs of the PREDICTED class: genuine training 7s -> 'is this a normal 7?'
     random ('N') and nearest to the explained image ('Nk', context kernel)
  O  the foil / desired outcome, the TRUE class: clean training 1s -> 'what must change to be read as 1?'
     random ('O') and nearest ('Ok')
  C  x + r U, U ~ Uniform[-1,1]^784 (the L-inf threat-model ball), several r
Baseline methods: gradient, SmoothGrad, Gradient x Input, IG (black), IG (mean clean 1),
Expected Gradients (training images, all classes), IG^2 (GradPath, simplified).
Everything except C is also computed on x_clean (stability).  Ground truth for 'what changed':
IG from x_clean to x_adv.  Detection data: box statistics for x_adv and for genuine test 7s.
"""
import argparse
import os
import time

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--m", type=int, default=128)
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--attacks", default="pgd,patch")
args = ap.parse_args()

dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)
trx, try_, tex, tey = C.load_mnist()
model = C.load_model(dev)
T = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
EPS, SIG, M = 0.2, 0.15, args.m
R_C = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
PATCH = (3, 3, 8)


@torch.no_grad()
def logits(z, bs=8192):
    return torch.cat([model(z[i:i + bs]) for i in range(0, len(z), bs)])


def f_of(z):
    with torch.no_grad():
        return torch.cat([C.score(model, z[i:i + 8192]) for i in range(0, len(z), 8192)])


def pgd(x, eps=EPS, steps=100, a=0.01):
    d = torch.zeros_like(x)
    for _ in range(steps):
        d = (d + a * C.grad(model, (x + d).clamp(0, 1)).sign()).clamp(-eps, eps)
    return (x + d).clamp(0, 1)


def patch_attack(x, steps=300):
    r0, c0, k = PATCH
    mask = torch.zeros_like(x); mask[..., r0:r0 + k, c0:c0 + k] = 1
    p = torch.full_like(x, 0.5).requires_grad_(True)
    opt = torch.optim.Adam([p], 0.05)
    for _ in range(steps):
        with torch.enable_grad():
            z = x * (1 - mask) + mask * p.clamp(0, 1)
            loss = -C.score(model, z).clamp(max=5).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return (x * (1 - mask) + mask * p.clamp(0, 1)).detach()


def ig2(X, eta=0.02, max_steps=1500, stop=-2.0):
    """Simplified GradPath: normalized descent on f until the image is read as 1 with margin 2."""
    z, acc = X.clone(), torch.zeros_like(X)
    for _ in range(max_steps):
        g = C.grad(model, z)
        with torch.no_grad():
            act = (C.score(model, z) > stop).float()[:, None, None, None]
            if act.sum() == 0:
                break
            z_new = z - act * eta * g / g.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None, None]
        acc += (z - z_new) * C.grad(model, 0.5 * (z + z_new))
        z = z_new
    return acc, f_of(z)


# ------------------------------------------------------------------ pools
tr1 = trx[try_ == C.TRUE]
tr7 = trx[try_ == C.WRONG]
tr7 = tr7[logits(T(tr7)).argmax(1).cpu().numpy() == C.WRONG]          # genuine 7s, read as 7
P1, P7 = T(tr1), T(tr7)
mu1 = T(tr1.mean(0, keepdims=True))
print(f"pools: clean 1s {len(tr1)}, genuine 7s {len(tr7)}")


def knn(pool, x, k=M):
    d = ((pool.flatten(1) - x.flatten(1)) ** 2).sum(1)
    return pool[d.argsort()[:k]]


def rand(pool, k=M):
    return pool[torch.as_tensor(rng.choice(len(pool), k, replace=False), device=dev)]


def family(x, B):
    A = C.ig(model, x, B, steps=args.steps)
    err = (A.flatten(1).sum(1) - (C.score(model, x) - C.score(model, B))).abs().max().item()
    return A, err


def baselines(x, xm):
    """Baseline-method maps for image x (1,1,28,28)."""
    g = C.grad(model, x)
    out = {"grad": g, "sg": C.grad(model, x + SIG * torch.randn(M, 1, 28, 28, device=dev)).mean(0, keepdim=True),
           "gxi": g * x, "ig0": C.ig(model, x, torch.zeros_like(x), steps=64),
           "igmu": C.ig(model, x, mu1, steps=64),
           "eg": C.ig(model, x, T(trx[rng.choice(len(trx), 2 * M, replace=False)]), steps=args.steps).mean(0, keepdim=True)}
    return {k: v[0, 0].cpu().numpy() for k, v in out.items()}


def box_stats(X, n=256):
    """For each image: f(x), mean f over the box at each radius, gradient and SmoothGrad norms."""
    rows = []
    for x in X:
        x = x[None]
        r_mean = [f_of(x + r * (2 * torch.rand(n, 1, 28, 28, device=dev) - 1)).mean().item() for r in R_C]
        g = C.grad(model, x)
        sg = C.grad(model, x + SIG * torch.randn(M, 1, 28, 28, device=dev)).mean(0)
        rows.append([f_of(x).item()] + r_mean + [g.norm().item(), sg.norm().item()])
    return np.array(rows)


# ------------------------------------------------------------------ main
os.makedirs(os.path.join(C.HERE, "results"), exist_ok=True)
te1 = tex[tey == C.TRUE]
te1 = te1[logits(T(te1)).argmax(1).cpu().numpy() == C.TRUE]
te7 = tex[tey == C.WRONG]
te7 = te7[logits(T(te7)).argmax(1).cpu().numpy() == C.WRONG][: args.n]
for atk in args.attacks.split(","):
    T0 = time.time()
    Xc = T(te1[: int(args.n * 1.4)])
    Xa = pgd(Xc) if atk == "pgd" else patch_attack(Xc)
    ok = (logits(Xa).argmax(1) == C.WRONG).cpu().numpy()
    Xc, Xa = Xc[ok][: args.n], Xa[ok][: args.n]
    print(f"[{atk}] success {ok.mean():.2f}; population {len(Xa)}; f(x_adv) median {f_of(Xa).median():.2f}", flush=True)
    S = {}
    def put(k, v):
        S.setdefault(k, []).append(v)
    for n in range(len(Xa)):
        xa, xc = Xa[n:n + 1], Xc[n:n + 1]
        errs = []
        put("oracle", C.ig(model, xa, xc, steps=64)[0, 0].cpu().numpy())
        for tag, x in (("adv", xa), ("cln", xc)):
            for fam, B in (("N", rand(P7)), ("Nk", knn(P7, x)), ("O", rand(P1)), ("Ok", knn(P1, x))):
                A, e = family(x, B); errs.append(e)
                put(f"{tag}_{fam}_mean", A.mean(0)[0].cpu().numpy())
                put(f"{tag}_{fam}_std", A.std(0)[0].cpu().numpy())
                put(f"{tag}_{fam}_tot", A.flatten(1).sum(1).cpu().numpy())
            for k, v in baselines(x, xc).items():
                put(f"{tag}_{k}", v)
        for r in R_C:
            A, e = family(xa, xa + r * (2 * torch.rand(M, 1, 28, 28, device=dev) - 1)); errs.append(e)
            put(f"adv_C{r}_mean", A.mean(0)[0].cpu().numpy())
            put(f"adv_C{r}_std", A.std(0)[0].cpu().numpy())
            put(f"adv_C{r}_tot", A.flatten(1).sum(1).cpu().numpy())
        put("compl_err", max(errs))
        if n % 50 == 0:
            print(f"  [{n + 1}/{len(Xa)}] {time.time() - T0:.0f}s  completeness err {max(errs):.2e}", flush=True)
    A2a, fa = ig2(Xa)
    A2c, fc = ig2(Xc)
    out = {k: np.stack(v) for k, v in S.items()}
    out.update(adv_ig2=A2a[:, 0].cpu().numpy(), cln_ig2=A2c[:, 0].cpu().numpy(),
               ig2_end_adv=fa.cpu().numpy(), ig2_end_cln=fc.cpu().numpy(),
               x_adv=Xa[:, 0].cpu().numpy(), x_cln=Xc[:, 0].cpu().numpy(),
               f_adv=f_of(Xa).cpu().numpy(), f_cln=f_of(Xc).cpu().numpy(),
               box_adv=box_stats(Xa), box_gen7=box_stats(T(te7)), f_gen7=f_of(T(te7)).cpu().numpy(),
               R_C=np.array(R_C), EPS=EPS, SIG=SIG, PATCH=np.array(PATCH), success=ok.mean())
    path = os.path.join(C.HERE, "results", f"attack_{atk}.npz")
    np.savez_compressed(path, **out)
    print(f"[{atk}] saved {path}  {time.time() - T0:.0f}s", flush=True)
