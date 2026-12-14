"""N as an anomaly detector: N attributions (routine 7s) for genuine test 7s, to compare with x_adv."""
import os, numpy as np, torch
import common as C
dev = "cuda"; torch.manual_seed(1); rng = np.random.default_rng(1)
trx, try_, tex, tey = C.load_mnist(); model = C.load_model(dev)
T = lambda a: torch.as_tensor(np.asarray(a), device=dev, dtype=torch.float32)
with torch.no_grad():
    tr7 = trx[try_ == 7]; tr7 = tr7[model(T(tr7)).argmax(1).cpu().numpy() == 7]
    te7 = tex[tey == 7]; te7 = te7[model(T(te7)).argmax(1).cpu().numpy() == 7][:300]
P7 = T(tr7)
knn = lambda x: P7[((P7.flatten(1) - x.flatten(1)) ** 2).sum(1).argsort()[:128]]
rand = lambda: P7[torch.as_tensor(rng.choice(len(P7), 128, replace=False), device=dev)]
out = {"N_mean": [], "Nk_mean": [], "N_tot": [], "Nk_tot": [], "N_std": [], "Nk_std": []}
for x in T(te7):
    x = x[None]
    for fam, B in (("N", rand()), ("Nk", knn(x))):
        A = C.ig(model, x, B, steps=64)
        out[f"{fam}_mean"].append(A.mean(0)[0].cpu().numpy()); out[f"{fam}_std"].append(A.std(0)[0].cpu().numpy())
        out[f"{fam}_tot"].append(A.flatten(1).sum(1).cpu().numpy())
out = {k: np.stack(v) for k, v in out.items()}; out["x"] = te7[:, 0]
np.savez_compressed(os.path.join(C.HERE, "results", "genuine7_N.npz"), **out); print("saved genuine7_N", len(te7))
