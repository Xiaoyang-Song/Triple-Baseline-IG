"""Build the repair episodes from the MNIST test set (deployed images); the training set is the database.
Split: test images 0-5999 -> RL training, 6000-7999 -> validation, 8000-9999 -> test."""
import time
import numpy as np
import torch
from common import *

torch.manual_seed(0)
g = torch.Generator(device=DEV); g.manual_seed(0)
xtr, ytr, xte, yte = load_mnist()
model, judge = load_model(DEV), load_judge(DEV)
X = torch.tensor(xte, device=DEV); Y = torch.tensor(yte, device=DEV)
DB = torch.tensor(xtr, device=DEV); DBY = torch.tensor(ytr, device=DEV)
rng = np.random.default_rng(0)
sit = torch.tensor(rng.choice(len(SITUATIONS), len(X), p=SIT_P), device=DEV)
newsc = sit == 1; persist = sit == 2; attack = sit == 3
Xc = torch.where(newsc[:, None, None, None], restyle(X, g), X)              # clean deployed image


def pgd_target(x, y, eps, k=30):
    """L-inf PGD on the target classifier: push the best wrong class over y by a margin."""
    d = torch.zeros_like(x)
    for _ in range(k):
        d.requires_grad_(True)
        z = model((x + d).clamp(0, 1))
        zy = z.gather(1, y[:, None])[:, 0]; z2 = z.scatter(1, y[:, None], -1e9).max(1).values
        gd, = torch.autograd.grad((z2 - zy).clamp(max=ATTACK_MARGIN + 1).sum(), d)
        d = (d.detach() + eps / 8 * gd.sign()).clamp(-eps, eps)
        d = (x + d).clamp(0, 1) - x
    return d.detach()

t0 = time.time()
NC = 96
keep, x0s, adds, erases = [], [], [], []
with torch.no_grad():
    for i in range(0, len(X), 100):
        xc, y = Xc[i:i + 100], Y[i:i + 100]
        n = len(xc)
        ok_clean = (model(xc).argmax(1) == y) & (judge(xc).argmax(1) == y)
        add, er = random_faults(xc, g, NC)
        xf = apply_fault(xc.repeat_interleave(NC, 0), add, er)
        yy = y.repeat_interleave(NC)
        z = model(xf); zj = judge(xf)
        zy = z.gather(1, yy[:, None])[:, 0]; z2 = z.scatter(1, yy[:, None], -1e9).max(1).values
        valid = (z2 - zy >= 1.0) & (zj.argmax(1) != yy)
        l1 = (xf - xc.repeat_interleave(NC, 0)).abs().flatten(1).sum(1)
        l1 = torch.where(valid, l1, torch.full_like(l1, 1e9)).view(n, NC)
        best = l1.argmin(1)
        found = (l1.min(1).values < 1e8) & ok_clean
        sel = torch.arange(n, device=DEV) * NC + best
        keep.append(found); x0s.append(xf[sel]); adds.append(add[sel]); erases.append(er[sel])
keep = torch.cat(keep); X0 = torch.cat(x0s); ADD = torch.cat(adds); ER = torch.cat(erases)
# attacked inputs: smallest eps in the grid that fools the target (margin >= 1) while the judge still reads y
PERT = torch.zeros_like(X)
ai = torch.nonzero(attack)[:, 0]
done_a = torch.zeros(len(ai), dtype=torch.bool, device=DEV)
for eps in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
    for i in range(0, len(ai), 500):
        j = ai[i:i + 500]
        dlt = pgd_target(Xc[j], Y[j], eps)
        with torch.no_grad():
            xa = (Xc[j] + dlt).clamp(0, 1)
            z = model(xa); zy = z.gather(1, Y[j][:, None])[:, 0]; z2 = z.scatter(1, Y[j][:, None], -1e9).max(1).values
            ok = (z2 - zy >= ATTACK_MARGIN) & (judge(xa).argmax(1) == Y[j]) & (model(Xc[j]).argmax(1) == Y[j]) & (judge(Xc[j]).argmax(1) == Y[j])
        new = ok & ~done_a[i:i + 500]
        PERT[j[new]] = dlt[new]; X0[j[new]] = xa[new]; done_a[i:i + 500] |= ok
keep[ai] = done_a
ADD[ai] = 0; ER[ai] = 0
print(f"faults found {keep.float().mean():.3f}  ({time.time() - t0:.0f}s)")
for s in range(len(SITUATIONS)):
    m = sit == s
    print(SITUATIONS[s], f"found {keep[m].float().mean():.3f}")

idx = torch.nonzero(keep)[:, 0]
X0, ADD, ER, Xc, Y, sit, persist, PERT = X0[idx], ADD[idx], ER[idx], Xc[idx], Y[idx], sit[idx], persist[idx], PERT[idx]
V = torch.cat([views(Xc[i:i + 200], ADD[i:i + 200], ER[i:i + 200], persist[i:i + 200], g, pert=PERT[i:i + 200])
               for i in range(0, len(idx), 200)])
# exemplars: 16 nearest database images of class y (pixel L2), from the database as it is (old style)
EX = torch.zeros(len(idx), M_REF, dtype=torch.long, device=DEV)
flat = DB.flatten(1)
for c in range(10):
    mc = torch.nonzero(Y == c)[:, 0]
    pool = torch.nonzero(DBY == c)[:, 0]
    d = torch.cdist(X0[mc].flatten(1), flat[pool])
    EX[mc] = pool[d.topk(M_REF, largest=False).indices]
dfault = (X0 - Xc).abs().flatten(1).sum(1)
split = torch.where(idx < 6000, 0, torch.where(idx < 8000, 1, 2))
torch.save(dict(x0=X0.cpu(), xc=Xc.cpu(), y=Y.cpu(), sit=sit.cpu(), views=V.cpu(), ex=EX.cpu(), dfault=dfault.cpu(),
                split=split.cpu(), src=idx.cpu()), EPS_FILE)
print("episodes", len(idx), "train/val/test", [(split == k).sum().item() for k in range(3)],
      "fault L1 median", dfault.median().item())
