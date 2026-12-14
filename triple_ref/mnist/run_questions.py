"""Three questions, three references, on ordinary MNIST classification (GPU node).

For a test image x with predicted class c and foil k, explain f(x) = z_c(x) - z_k(x).
  foil k : runner-up class if the prediction is correct, true class if it is wrong.
References (training images, read as their own class; 128 each, IG with 64 steps):
  N  routine images of the predicted class c   (random 'N', nearest 'Nk')   -> what is atypical?
  O  images of the foil class k                (random 'O', nearest 'Ok')   -> what must change?
  C  x + r U, U ~ Uniform[-1,1]^784, r in {0.05, 0.2, 0.5}                       -> what is it sensitive to?
Baseline methods: gradient, SmoothGrad, Gradient x Input, IG (black), IG (mean training image),
Expected Gradients, IG^2 (simplified GradPath toward the foil).
Tests (each method's top-k pixels by |map|; replacement values from HELD-OUT test images):
  normalize : top-k <- mean of the 16 nearest held-out class-c images; gap to the class-c level closed
  repair    : top-k <- mean of the 16 nearest held-out foil images; flip rate and gap to the foil level closed
  fidelity  : noise of radius r on the top-k pixels only; share of the full-noise variance of f
"""
import argparse
import os
import time

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--n_correct", type=int, default=300)
ap.add_argument("--m", type=int, default=128)
ap.add_argument("--out", default=os.path.join(C.HERE, "results", "questions.npz"))
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)
trx, try_, tex, tey = C.load_mnist()
model = C.load_model(dev)
T = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
M, STEPS, SIG = args.m, 64, 0.15
R_FID = [0.05, 0.2, 0.5]
KS = [10, 25, 50, 100]


@torch.no_grad()
def logits(z, bs=8192):
    return torch.cat([model(z[i:i + bs]) for i in range(0, len(z), bs)])


def fval(z, c, k, bs=8192):
    with torch.no_grad():
        return torch.cat([(lambda o: o[:, c] - o[:, k])(model(z[i:i + bs])) for i in range(0, len(z), bs)])


def grad(z, c, k, bs=8192):
    out = []
    for i in range(0, len(z), bs):
        zz = z[i:i + bs].clone().requires_grad_(True)
        o = model(zz)
        g, = torch.autograd.grad((o[:, c] - o[:, k]).sum(), zz)
        out.append(g)
    return torch.cat(out)


def ig(x, B, c, k, steps=STEPS, bs=8192):
    al = (torch.arange(steps, device=dev, dtype=torch.float32) + 0.5) / steps
    acc = torch.zeros_like(B)
    per = max(1, bs // steps)
    for i in range(0, len(B), per):
        b = B[i:i + per]
        pts = b[:, None] + al[None, :, None, None, None] * (x[None] - b[:, None])
        acc[i:i + per] = grad(pts.reshape(-1, 1, 28, 28), c, k).reshape(pts.shape).mean(1) * (x - b)
    return acc


def ig2(x, c, k, eta=0.02, max_steps=1500, stop=-1.0):
    z, acc = x.clone(), torch.zeros_like(x)
    for _ in range(max_steps):
        if fval(z, c, k).item() <= stop:
            break
        g = grad(z, c, k)
        z_new = z - eta * g / g.norm().clamp_min(1e-12)
        acc += (z - z_new) * grad(0.5 * (z + z_new), c, k)
        z = z_new
    return acc


# ---------------------------------------------------------------- pools (routine = read as own class)
ptr = logits(T(trx)).argmax(1).cpu().numpy()
pte = logits(T(tex)).argmax(1).cpu().numpy()
routine = {c: T(trx[(try_ == c) & (ptr == c)]) for c in range(10)}
held = {c: np.where((tey == c) & (pte == c))[0] for c in range(10)}       # held-out test images
mu_all = T(trx.mean(0, keepdims=True))

ok_idx = np.where(pte == tey)[0]
wrong_idx = np.where(pte != tey)[0]
pop = np.concatenate([rng.choice(ok_idx, args.n_correct, replace=False), wrong_idx])
is_wrong = np.r_[np.zeros(args.n_correct, bool), np.ones(len(wrong_idx), bool)]
print(f"population: {args.n_correct} correct + {len(wrong_idx)} misclassified", flush=True)


def nearest(pool, x, n):
    return pool[((pool.flatten(1) - x.flatten(1)) ** 2).sum(1).argsort()[:n]]


def rand(pool, n=M):
    return pool[torch.as_tensor(rng.choice(len(pool), n, replace=False), device=dev)]


KEYS = ["N", "Nk", "O", "Ok", "C0.05", "C0.2", "C0.5", "grad", "sg", "gxi", "ig0", "igmu", "eg", "ig2"]
S = {k: [] for k in ["x", "cls", "foil", "true", "f", "compl"] + [f"map_{k}" for k in KEYS]
     + ["C0.2_mean", "N_tot", "O_tot"]}
TEST = {t: [] for t in ["norm", "repair_gap", "repair_flip", "fid0.05", "fid0.2", "fid0.5"]}
T0 = time.time()
for n, i in enumerate(pop):
    x = T(tex[i:i + 1])
    o = logits(x)[0]
    c = int(o.argmax())
    k = int(tey[i]) if is_wrong[n] else int(o.topk(2).indices[1])
    fx = fval(x, c, k).item()
    maps, errs = {}, []

    def fam(B):
        A = ig(x, B, c, k)
        errs.append((A.flatten(1).sum(1) - (fx - fval(B, c, k))).abs().max().item())
        return A

    A = fam(rand(routine[c])); maps["N"] = A.mean(0)[0]; S["N_tot"].append(A.flatten(1).sum(1).mean().item())
    maps["Nk"] = fam(nearest(routine[c], x, M)).mean(0)[0]
    A = fam(rand(routine[k])); maps["O"] = A.mean(0)[0]; S["O_tot"].append(A.flatten(1).sum(1).mean().item())
    maps["Ok"] = fam(nearest(routine[k], x, M)).mean(0)[0]
    for r in R_FID:
        A = fam(x + r * (2 * torch.rand(M, 1, 28, 28, device=dev) - 1))
        maps[f"C{r}"] = A.std(0)[0]                          # leverage map
        if r == 0.2:
            S["C0.2_mean"].append(A.mean(0)[0].cpu().numpy())
    g = grad(x, c, k)
    maps["grad"] = g[0, 0]
    maps["sg"] = grad(x + SIG * torch.randn(M, 1, 28, 28, device=dev), c, k).mean(0)[0]
    maps["gxi"] = (g * x)[0, 0]
    maps["ig0"] = ig(x, torch.zeros_like(x), c, k)[0, 0]
    maps["igmu"] = ig(x, mu_all, c, k)[0, 0]
    maps["eg"] = ig(x, T(trx[rng.choice(len(trx), 2 * M, replace=False)]), c, k).mean(0)[0]
    maps["ig2"] = ig2(x, c, k)[0, 0]

    # ---- held-out targets (exclude x itself)
    hc = T(tex[held[c][held[c] != i]]); hk = T(tex[held[k][held[k] != i]])
    tN = nearest(hc, x, 16).mean(0, keepdim=True); tO = nearest(hk, x, 16).mean(0, keepdim=True)
    mN = fval(hc, c, k).mean().item(); mO = fval(hk, c, k).mean().item()
    flat = x.flatten()
    rows = {t: [] for t in TEST}
    noise = {r: r * (2 * torch.rand(256, 784, device=dev) - 1) for r in R_FID}
    vfull = {r: fval((flat[None] + noise[r]).view(-1, 1, 28, 28), c, k).var().item() for r in R_FID}
    for key in KEYS:
        order = maps[key].abs().flatten().argsort(descending=True)
        rn, rg, rf, f5, f2, f50 = [], [], [], [], [], []
        for kk in KS:
            top = order[:kk]
            z = flat.clone(); z[top] = tN.flatten()[top]
            rn.append((fval(z.view(1, 1, 28, 28), c, k).item() - fx) / (mN - fx) if abs(mN - fx) > 1 else np.nan)
            z = flat.clone(); z[top] = tO.flatten()[top]
            fz = fval(z.view(1, 1, 28, 28), c, k).item()
            rg.append((fx - fz) / (fx - mO)); rf.append(float(fz < 0))
            for r, lst in ((0.05, f5), (0.2, f2), (0.5, f50)):
                mask = torch.zeros(784, device=dev); mask[top] = 1
                v = fval((flat[None] + noise[r] * mask).view(-1, 1, 28, 28), c, k).var().item()
                lst.append(v / vfull[r])
        TEST["norm"].append(rn); TEST["repair_gap"].append(rg); TEST["repair_flip"].append(rf)
        TEST["fid0.05"].append(f5); TEST["fid0.2"].append(f2); TEST["fid0.5"].append(f50)
    for key in KEYS:
        S[f"map_{key}"].append(maps[key].cpu().numpy())
    S["x"].append(tex[i, 0]); S["cls"].append(c); S["foil"].append(k); S["true"].append(int(tey[i]))
    S["f"].append(fx); S["compl"].append(max(errs))
    if n % 50 == 0:
        print(f"[{n + 1}/{len(pop)}] {time.time() - T0:.0f}s  compl err {max(errs):.2f}", flush=True)

out = {k: np.array(v) for k, v in S.items()}
for t, v in TEST.items():
    out[f"test_{t}"] = np.array(v, dtype=float).reshape(len(pop), len(KEYS), len(KS))
out.update(KEYS=np.array(KEYS), KS=np.array(KS), is_wrong=is_wrong, pop=pop)
np.savez_compressed(args.out, **out)
print("saved", args.out, f"{time.time() - T0:.0f}s")
