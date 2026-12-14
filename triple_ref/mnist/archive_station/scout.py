"""Pick border/smear parameters: border alone must be harmless, smear (+border) must flip 1 -> 7."""
import numpy as np
import torch

import common as C

dev = "cuda"
trx, try_, tex, tey = C.load_mnist()
m = C.load_model(dev)
ones = tex[tey == C.TRUE]
p = lambda arr: torch.softmax(m(torch.tensor(np.stack(arr), device=dev)), 1).detach().cpu().numpy()

pc = p(list(ones))
print(f"test 1s: {len(ones)}, read as 1: {(pc.argmax(1) == 1).mean():.3f}")
print("row  int  len | line: read1  p7 | fault only: read7 | line+fault: read7 (p7>=.9)  p7med | both-needed")
for row in (2, 3):
    for inten in (0.3, 0.45, 0.6):
        xl = [C.add_line(x, row=row, inten=inten) for x in ones]
        pl = p(xl)
        for L in (5, 7, 9):
            xf = [C.add_fault(x, length=L) for x in ones]
            xlf = [C.add_fault(x, length=L) for x in xl]
            pf, plf = p(xf), p(xlf)
            ok = (pc.argmax(1) == 1) & (pl.argmax(1) == 1)
            flip = ok & (plf[:, 7] >= 0.9)
            both = flip & (pf[:, 7] < 0.5)
            print(f"{row:3d} {inten:4.2f} {L:4d} | {(pl.argmax(1)==1).mean():.3f} {pl[:,7].mean():.4f} | "
                  f"{(pf.argmax(1)==7).mean():.3f} | {flip.mean():.3f}  {np.median(plf[ok,7]):.3f} | {both.mean():.3f}")

fs = np.array([C.flag_score(x) for x in trx[try_ == C.TRUE]])
print("flag score quantiles (train 1s):", np.round(np.quantile(fs, [.1, .25, .5, .75, .9, .95]), 2))
