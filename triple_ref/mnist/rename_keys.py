"""One-off: the first run used N* for the clean-1 pool and O* for the genuine-7 pool; swap to the agreed roles."""
import os, sys, numpy as np
for atk in ("pgd", "patch"):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"attack_{atk}.npz")
    D = dict(np.load(p))
    if D.get("roles_v2") is not None:
        continue
    sw = {"N": "O", "Nk": "Ok", "O": "N", "Ok": "Nk"}
    out = {}
    for k, v in D.items():
        parts = k.split("_")
        if len(parts) == 3 and parts[0] in ("adv", "cln") and parts[1] in sw:
            k = f"{parts[0]}_{sw[parts[1]]}_{parts[2]}"
        out[k] = v
    out["roles_v2"] = np.array(1)
    np.savez_compressed(p, **out); print("swapped", p)
