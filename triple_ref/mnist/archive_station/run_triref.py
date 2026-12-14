"""Triple-reference IG on the MNIST station scenario (run on the GPU node).

For a population of faulty test images x (a '1' + routine separator mark + today's smear, read as 7):
  N  history      : station-S training 1s (with the mark, routine jitter), 128 per image
  O  good outcome : clean training 1s with f = p7 <= 0.2, split by writing style
                    (A upright, B strongly slanted), 128 each
  C  local box    : x + r U, U ~ Uniform[-1,1], 128 per radius, two choices of where U acts:
                    'pix' all 784 pixels (standardized q), 'ink' the ink support of x dilated by 1 px
                    (measurement q), and 'pen' a spatially smooth multiplicative field on the ink
                    (pen pressure / scanner gain: whole strokes get lighter or darker together)
Baseline methods: gradient, SmoothGrad, Gradient x Input, IG (black), IG (mean history image),
Expected Gradients (training images, all classes), IG^2 (GradPath, simplified).
Ground truth by intervention: Shapley values of the two planted components (smear F, mark M),
and response curves when F or M is faded out.
"""
import argparse
import os
import time

import numpy as np
import torch

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--m", type=int, default=128)
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--q", default="pix,ink,pen")
ap.add_argument("--out", default=os.path.join(C.HERE, "results", "triref_results.npz"))
args = ap.parse_args()

dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)
trx, try_, tex, tey = C.load_mnist()
model = C.load_model(dev)
T = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)


@torch.no_grad()
def P(a, bs=8192):
    a = np.asarray(a)
    return np.concatenate([torch.softmax(model(T(a[i:i + bs])), 1).cpu().numpy() for i in range(0, len(a), bs)])


f = lambda a: P(a)[:, C.WRONG]

# ------------------------------------------------------------------ population of faulty parts
idx1 = np.where(tey == C.TRUE)[0]
clean = tex[idx1]
marked = np.stack([C.add_mark(x) for x in clean])
fault_only = np.stack([C.add_fault(x) for x in clean])
full = np.stack([C.add_fault(x) for x in marked])
pc, pm, pf, pmf = P(clean), P(marked), P(fault_only), P(full)
sel = (pc[:, 1] >= 0.9) & (pm.argmax(1) == 1) & (pm[:, 7] < 0.1) & (pmf.argmax(1) == C.WRONG)
print(f"test 1s {len(idx1)}; eligible faulty parts {sel.sum()} "
      f"(clean read 1, marked read 1 with p7<0.1, marked+smear read 7)")
pop = np.where(sel)[0][: args.n]
print(f"population: {len(pop)}  (fault alone already p7>=0.5 in {np.mean(pf[pop, 7] >= 0.5):.2f})")

# ------------------------------------------------------------------ reference pools
tr1 = trx[try_ == C.TRUE]
hist_pool = np.stack([C.add_mark(x, rng) for x in tr1])                    # N: station history
f_tr1 = f(tr1)
sl = np.array([C.slant(x) for x in tr1])
good = f_tr1 <= 0.2
O_A_pool = tr1[good & (sl > -0.15)]                                          # upright
O_B_pool = tr1[good & (sl < -0.45)]                                          # strongly slanted
print(f"history {len(hist_pool)}; good upright (O_A) {len(O_A_pool)}; good slanted (O_B) {len(O_B_pool)}")
mu_N = hist_pool.mean(0, keepdims=True)
eg_pool = trx                                                                # EG: training data, all classes

R_C = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
SIG = 0.15
R_SG = round(SIG * np.sqrt(3), 4)
R_ALL = R_C + [R_SG]
M = args.m

# ------------------------------------------------------------------ IG^2 (GradPath, simplified), batched
def ig2(X, eta=0.05, max_steps=800, stop=0.05):
    z = X.clone()
    acc = torch.zeros_like(X)
    for _ in range(max_steps):
        g = C.grad(model, z)
        with torch.no_grad():
            act = (C.score(model, z) > stop).float()[:, None, None, None]
            if act.sum() == 0:
                break
            n = g.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None, None]
            z_new = z - act * eta * g / n
        gm = C.grad(model, 0.5 * (z + z_new))
        acc += (z - z_new) * gm
        z = z_new
    return acc, z


# ------------------------------------------------------------------ main loop
store = {k: [] for k in ["Z_N", "Z_OA", "Z_OB", "map_N_mean", "map_N_std", "map_OA_mean", "map_OB_mean",
                         "masks", "x_clean", "x_mark", "x_full", "f_vals", "dim_F", "dim_M", "compl_err"]}
Q_LIST = args.q.split(",")
for q in Q_LIST:
    for r in R_ALL:
        store[f"Z_C{q}_{r}"] = []; store[f"map_C{q}_mean_{r}"] = []; store[f"map_C{q}_std_{r}"] = []
for k in ["grad", "sg", "gxi", "ig0", "igmu", "eg"]:
    store[f"map_{k}"] = []
T0 = time.time()
DIM = np.linspace(0, 1, 21)
for n, i in enumerate(pop):
    xc, xm, xf = clean[i], marked[i], full[i]
    masks = C.regions(xc, xm, xf)
    x = T(xf[None])
    fx = f(xf[None])[0]
    # ground truth: two-component Shapley and fade-out curves
    fv = np.array([f(xc[None])[0], f(xm[None])[0], f(fault_only[i][None])[0], fx])     # 0, M, F, MF
    fadeF = np.stack([xm + (1 - t) * (xf - xm) for t in DIM])
    fadeM = np.stack([xf - t * (xm - xc) for t in DIM])
    store["dim_F"].append(f(fadeF)); store["dim_M"].append(f(fadeM))
    store["f_vals"].append(fv)

    def family(Bnp):
        B = T(Bnp)
        A = C.ig(model, x, B, steps=args.steps)
        Z = C.region_sums(A, masks)
        err = (A.flatten(1).sum(1) - (C.score(model, x) - C.score(model, B))).abs().max().item()
        return Z.cpu().numpy(), A.mean(0)[0].cpu().numpy(), A.std(0)[0].cpu().numpy(), err

    errs = []
    Z, mu, sd, e = family(hist_pool[rng.choice(len(hist_pool), M, replace=False)])
    store["Z_N"].append(Z); store["map_N_mean"].append(mu); store["map_N_std"].append(sd); errs.append(e)
    Z, mu, _, e = family(O_A_pool[rng.choice(len(O_A_pool), M, replace=False)])
    store["Z_OA"].append(Z); store["map_OA_mean"].append(mu); errs.append(e)
    Z, mu, _, e = family(O_B_pool[rng.choice(len(O_B_pool), M, replace=False)])
    store["Z_OB"].append(Z); store["map_OB_mean"].append(mu); errs.append(e)
    ink = xf[0] > 0.1
    sup = ink.copy()
    sup[1:] |= ink[:-1]; sup[:-1] |= ink[1:]; sup[:, 1:] |= ink[:, :-1]; sup[:, :-1] |= ink[:, 1:]
    for q in Q_LIST:
        for r in R_ALL:
            if q == "pen":                                 # smooth, ink-multiplicative ("pen pressure")
                U = (C.smooth_uniform(M, device=dev) * T(xf[None])).cpu().numpy()
            else:
                qmask = np.ones((28, 28), bool) if q == "pix" else sup
                U = rng.uniform(-1, 1, (M, 1, 28, 28)).astype(np.float32) * qmask
            Z, mu, sd, e = family(xf[None] + r * U)
            store[f"Z_C{q}_{r}"].append(Z); store[f"map_C{q}_mean_{r}"].append(mu)
            store[f"map_C{q}_std_{r}"].append(sd); errs.append(e)
    store["compl_err"].append(max(errs))

    # baseline methods
    g = C.grad(model, x)[0, 0]
    store["map_grad"].append(g.cpu().numpy())
    noise = torch.randn(256, 1, 28, 28, device=dev) * SIG
    store["map_sg"].append(C.grad(model, x + noise).mean(0)[0].cpu().numpy())
    store["map_gxi"].append((g * x[0, 0]).cpu().numpy())
    store["map_ig0"].append(C.ig(model, x, torch.zeros_like(x), steps=args.steps)[0, 0].cpu().numpy())
    store["map_igmu"].append(C.ig(model, x, T(mu_N), steps=args.steps)[0, 0].cpu().numpy())
    store["map_eg"].append(C.ig(model, x, T(eg_pool[rng.choice(len(eg_pool), 2 * M, replace=False)]),
                                steps=args.steps).mean(0)[0].cpu().numpy())
    store["masks"].append(masks); store["x_clean"].append(xc[0]); store["x_mark"].append(xm[0]); store["x_full"].append(xf[0])
    if n % 20 == 0 or n == len(pop) - 1:
        print(f"[{n + 1}/{len(pop)}] f(x)={fx:.3f}  max completeness err {store['compl_err'][-1]:.2e}  "
              f"{time.time() - T0:.0f}s", flush=True)

# IG^2 for the whole population at once
A2, zend = ig2(T(full[pop]))
out = {k: np.stack(v) for k, v in store.items()}
out["map_ig2"] = A2[:, 0].cpu().numpy()
out["f_ig2_end"] = C.score(model, zend).detach().cpu().numpy()
out.update(pop=idx1[pop], R_C=np.array(R_C), R_SG=R_SG, SIG=SIG, DIM=DIM,
           mu_N=mu_N[0, 0], n_hist=len(hist_pool), n_OA=len(O_A_pool), n_OB=len(O_B_pool),
           eligible=sel.sum(), fault_alone=pf[pop, 7])
os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez_compressed(args.out, **out)
print("saved", args.out, f"total {time.time() - T0:.0f}s")
