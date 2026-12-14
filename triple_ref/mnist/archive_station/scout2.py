"""Scan fixed form-mark artefacts: harmless alone, but raise p7 once the smear is present."""
import numpy as np
import torch

import common as C

dev = "cuda"
trx, try_, tex, tey = C.load_mnist()
m = C.load_model(dev)
ones = tex[tey == C.TRUE]
p = lambda arr: torch.softmax(m(torch.tensor(np.stack(arr), device=dev)), 1).detach().cpu().numpy()


def mark(kind, a):
    z = np.zeros((1, 28, 28), np.float32)
    if kind == "top-left corner":     z[0, 3, 3:14] = a; z[0, 3:12, 3] = a
    if kind == "top-right corner":    z[0, 3, 14:25] = a; z[0, 3:12, 24] = a
    if kind == "left border":         z[0, 3:25, 3] = a
    if kind == "right border":        z[0, 3:25, 24] = a
    if kind == "bottom border":       z[0, 24, 4:24] = a
    if kind == "mid tick right":      z[0, 13:15, 18:23] = a
    if kind == "mid tick left":       z[0, 13:15, 5:10] = a
    if kind == "top-left dash":       z[0, 3, 4:12] = a
    if kind == "diag guide":          [z.__setitem__((0, 4 + k, 20 - k // 2), a) for k in range(18)]
    return z


pc = p(list(ones)); ok0 = pc.argmax(1) == 1
for L in (7,):
    xf = [C.add_fault(x, length=L) for x in ones]
    pf = p(xf)
    print(f"fault len {L}: fault-only read7 {(pf.argmax(1)==7)[ok0].mean():.3f}, median p7 {np.median(pf[ok0,7]):.3f}")
    print("mark                 a   | alone: read1  p7mean | +fault: read7  p7med | flip only with mark")
    for kind in ["top-left corner", "top-right corner", "left border", "right border", "bottom border",
                 "mid tick right", "mid tick left", "top-left dash", "diag guide"]:
        for a in (0.3, 0.5):
            mk = mark(kind, a)
            xa = [np.maximum(x, mk) for x in ones]
            xaf = [C.add_fault(x, length=L) for x in xa]
            pa, paf = p(xa), p(xaf)
            ok = ok0 & (pa.argmax(1) == 1)
            only = ok & (paf[:, 7] >= 0.9) & (pf[:, 7] < 0.5)
            print(f"{kind:18s} {a:4.1f} | {(pa.argmax(1)==1).mean():.3f} {pa[:,7].mean():.4f} | "
                  f"{(paf.argmax(1)==7)[ok].mean():.3f} {np.median(paf[ok,7]):.3f} | {only.mean():.3f}")

# writing-style candidates for O: slant of the stroke
def slant(x):
    yy, xx = np.nonzero(x[0] > 0.3)
    if len(yy) < 5: return 0.0
    c = np.cov(xx, yy)
    return c[0, 1] / c[1, 1]          # dx/dy: >0 means top leans right
s = np.array([slant(x) for x in trx[try_ == 1]])
print("slant quantiles:", np.round(np.quantile(s, [.05, .1, .25, .5, .75, .9, .95]), 2))
print("hist:", np.histogram(s, bins=np.linspace(-0.6, 0.8, 15))[0])
