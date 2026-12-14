"""Repair test for O's question: restore a method's top-k pixels of x_adv to x_clean; is it read as 1 again?"""
import json, os, numpy as np, torch
import common as C
dev = "cuda"; model = C.load_model(dev)
KS = [5, 10, 20, 40, 80, 160]
KEYS = ["oracle", "N", "Nk", "O", "Ok", "C", "grad", "sg", "gxi", "ig0", "igmu", "eg", "ig2", "random"]
res = {}
rng = np.random.default_rng(0)
for atk in ("pgd", "patch"):
    D = np.load(os.path.join(C.HERE, "results", f"attack_{atk}.npz"))
    xa, xc = D["x_adv"], D["x_cln"]; n = len(xa)
    res[atk] = {}
    for key in KEYS:
        if key == "oracle": a = D["oracle"]
        elif key == "random": a = rng.random(xa.shape)
        elif key == "C": a = D[f"adv_C{float(D['EPS'])}_mean"]
        elif key in ("N", "Nk", "O", "Ok"): a = D[f"adv_{key}_mean"]
        else: a = D[f"adv_{key}"]
        order = np.argsort(-np.abs(a).reshape(n, -1), 1)
        row = {}
        for k in KS:
            z = xa.reshape(n, -1).copy()
            idx = order[:, :k]
            np.put_along_axis(z, idx, np.take_along_axis(xc.reshape(n, -1), idx, 1), 1)
            with torch.no_grad():
                o = model(torch.tensor(z.reshape(n, 1, 28, 28), device=dev))
            row[k] = dict(read1=float((o.argmax(1) == 1).float().mean()),
                          f=float((o[:, 7] - o[:, 1]).mean()))
        res[atk][key] = row
        print(atk, f"{key:7s}", "  ".join(f"k={k}:{row[k]['read1']:.2f}" for k in KS))
json.dump(res, open(os.path.join(C.HERE, "results", "repair.json"), "w"), indent=1)
