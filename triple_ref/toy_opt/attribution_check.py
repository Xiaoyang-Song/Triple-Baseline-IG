"""Check that the attribution conclusions of the original toy carry over to the optimization toy.

Canonical part x = (0.35, 10.5, 0, 26.5, 5.0). Attributions of the prediction f (as in the original
toy) for N (routine), O (good parts, split by setup A / B), C (box, std per unit radius) and the
single-reference baselines. Also: how N and O attributions differ across the four situations, which is
what the optimizer's state features summarize.
"""
import json
import numpy as np
from common import (D, NAMES, MU_N, SD_N, f, grad_f, good_pool, stale_pool, make_episodes, history_pool)

rng = np.random.default_rng(0)
x = np.array([0.35, 10.5, 0.0, 26.5, 5.0])


def ig_f(x, B, L=128):
    t = (np.arange(L) + 0.5) / L
    diff = x[None] - B
    P = B[:, None, :] + t[None, :, None] * diff[:, None, :]
    G = grad_f(P.reshape(-1, D)).reshape(P.shape).mean(1)
    return diff * G


out = {"x": x.tolist(), "f(x)": float(f(x)[0])}
BN = history_pool(4000, rng)
out["N mean"] = ig_f(x, BN).mean(0).tolist()
good, setup = good_pool(np.random.default_rng(1))
ZO = ig_f(x, good)
out["O mean (setup A)"] = ZO[setup == 0].mean(0).tolist()
out["O mean (setup B)"] = ZO[setup == 1].mean(0).tolist()
for r in (0.1, 0.3):
    BC = x + r * rng.uniform(-1, 1, (4000, D))
    out[f"C std/(r/sqrt3), r={r}"] = (ig_f(x, BC).std(0) / (r / np.sqrt(3))).tolist()
out["gradient"] = grad_f(x)[0].tolist()
out["SmoothGrad (0.1)"] = grad_f(x + 0.1 * rng.standard_normal((4000, D))).mean(0).tolist()
out["IG zero baseline"] = ig_f(x, np.zeros((1, D)))[0].tolist()
out["IG mean baseline"] = ig_f(x, MU_N[None])[0].tolist()
pool = np.vstack([BN, good[rng.choice(len(good), 4000)]])
out["Expected Gradients"] = ig_f(x, pool).mean(0).tolist()

# attribution by situation: mean N / O attribution totals relative to f(x) (completeness gaps)
eps = make_episodes(400, np.random.default_rng(0))
stale = stale_pool(np.random.default_rng(2))
gaps = {}
for ep in eps:
    xx = ep["x0"]
    BN = history_pool(256, rng, ep["mu"])
    P = stale if ep["Ostale"] else good
    BO = P[rng.choice(len(P), 256)]
    zn = ig_f(xx, BN, 32).mean(0); zo = ig_f(xx, BO, 32).mean(0)
    fx = f(xx)[0]
    gaps.setdefault(ep["fam"], []).append([zn.sum() / fx, zo.sum() / fx, zn[0] / fx, zo[0] / fx])
from common import FAMILIES
out["by situation (share of f(x) explained): N total, O total, N on x1, O on x1"] = {
    FAMILIES[k]: np.mean(v, 0).round(3).tolist() for k, v in sorted(gaps.items())}
json.dump(out, open("results/attribution_check.json", "w"), indent=1)
fmt = lambda v: " ".join(f"{a:7.3f}" for a in v)
print("feature              " + " ".join(f"{n.split()[0]:>7s}" for n in NAMES))
for k, v in out.items():
    if isinstance(v, list) and len(v) == D:
        print(f"{k:22s}{fmt(v)}")
print(json.dumps(out["by situation (share of f(x) explained): N total, O total, N on x1, O on x1"], indent=1))
