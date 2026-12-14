"""Stage 1: fixed update rules over many faulty parts (no learning yet).

Every rule gets the same model, budget projection, step limit T and acceptance test.
Output: results/stage1.npz (per episode x strategy metrics) and results/stage1_log.txt.
"""
import sys, time, json
import numpy as np
from common import make_episodes, good_pool, stale_pool, oracle, cost, MU_N, SD_N, TOL, feasible, MUT, f, ep_pool
from strategies import run_policy, run_adam

N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 400
T = 20
rng = np.random.default_rng(0)
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2))
ctx = dict(good=good, setup=setup, stale=stale)
eps = make_episodes(N_EP, rng)

const = lambda k: (lambda t, s: k)
# preview of adaptive selection: plain GD while it makes >10% progress per step, else knowledge k
switch = lambda k: (lambda t, s: None if (t == 0 or s["rel"] > 0.1) else k)
# state-aware rule: N while an actuator is anomalous vs history (|z| > 3, no model calls), else GD
anomalous = lambda ep, x: ep["hasN"] and bool((np.abs((x - ep["mu"]) / SD_N)[MUT] > 3).any())
rule_N = lambda ep: (lambda t, s: "N" if anomalous(ep, s["x"]) else None)
STRATS = {
    "GD":          lambda ep, r: run_policy(ep, const(None), r, ctx, T),
    "GD/cost":     lambda ep, r: run_policy(ep, const(None), r, ctx, T, gd_scale=1 / np.where(ep["c"] > 0, ep["c"], 1)),
    "Adam":        lambda ep, r: run_adam(ep, r, ctx, T),
    "copy good":   lambda ep, r: run_policy(ep, const(None), r, ctx, T,
                                            start=(lambda P: P[np.argmin(cost(P, ep["x0"], ep["c"]))])(ep_pool(ep, good, setup, stale)) if ep["hasO"] else None),
    "copy routine": lambda ep, r: run_policy(ep, const(None), r, ctx, T,
                                             start=np.where(MUT, ep["mu"], ep["x0"]) if ep["hasN"] else None),
    "N":           lambda ep, r: run_policy(ep, const("N"), r, ctx, T),
    "O":           lambda ep, r: run_policy(ep, const("O"), r, ctx, T),
    "C 0.05":      lambda ep, r: run_policy(ep, const("C:0.05"), r, ctx, T),
    "C 0.2":       lambda ep, r: run_policy(ep, const("C:0.2"), r, ctx, T),
    "C 0.5":       lambda ep, r: run_policy(ep, const("C:0.5"), r, ctx, T),
    "GD, then N on stall":  lambda ep, r: run_policy(ep, switch("N"), r, ctx, T),
    "GD, then O on stall":  lambda ep, r: run_policy(ep, switch("O"), r, ctx, T),
    "GD, then C 0.5 on stall": lambda ep, r: run_policy(ep, switch("C:0.5"), r, ctx, T),
    "rule: N if anomalous, else GD": lambda ep, r: run_policy(ep, rule_N(ep), r, ctx, T),
    "N (no IG mask)": lambda ep, r: run_policy(ep, const("Ncopy"), r, ctx, T),
    "O (no IG mask)": lambda ep, r: run_policy(ep, const("Ocopy"), r, ctx, T),
}
KEYS = list(STRATS)
MET = ["success", "steps", "absf", "cost", "evals"]
R = np.zeros((N_EP, len(KEYS), len(MET)))
orc = np.zeros((N_EP, 2))
t0 = time.time()
for i, ep in enumerate(eps):
    orc[i] = oracle(ep, np.random.default_rng(1000 + i))
    for j, k in enumerate(KEYS):
        out = STRATS[k](ep, np.random.default_rng(10_000 * i + j))
        R[i, j] = [out[m] for m in MET]
    if i % 50 == 0:
        print(f"{i}/{N_EP}  {time.time() - t0:.0f}s", flush=True)

X0 = np.array([e["x0"] for e in eps]); C = np.array([e["c"] for e in eps]); Bud = np.array([e["B"] for e in eps])
fam = np.array([e["fam"] for e in eps])
np.savez("results/stage1.npz", R=R, fam=fam, keys=np.array(KEYS), met=np.array(MET), orc=orc, x0=X0, c=C, B=Bud)

reach = orc[:, 0] <= TOL
print(f"\nepisodes {N_EP}; reachable under budget (oracle) {reach.sum()}")
print(f"{'strategy':32s} {'succ(all)':>9s} {'succ(reach)':>11s} {'steps':>6s} {'cost/oracle':>11s} {'evals':>8s}")
for j, k in enumerate(KEYS):
    s = R[:, j, 0].astype(bool)
    both = s & reach & np.isfinite(orc[:, 1])
    print(f"{k:32s} {s.mean():9.3f} {s[reach].mean():11.3f} {R[s, j, 1].mean():6.2f} "
          f"{np.median(R[both, j, 3] / orc[both, 1]):11.2f} {R[:, j, 4].mean():8.0f}")

from common import FAMILIES
for fi, fn in enumerate(FAMILIES):
    m = (fam == fi) & reach
    print(f"\n[{fn}] reachable n = {m.sum()}")
    for j, k in enumerate(KEYS):
        s = R[m, j, 0].astype(bool)
        ok = s & np.isfinite(orc[m, 1])
        cr = np.median(R[m, j, 3][ok] / orc[m, 1][ok]) if ok.any() else np.nan
        print(f"   {k:32s} succ {s.mean():.2f}  cost/oracle {cr:.2f}  evals {R[m, j, 4].mean():6.0f}")
