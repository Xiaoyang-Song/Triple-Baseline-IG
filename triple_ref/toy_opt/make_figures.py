"""Figures and summary for stage 1 (reads results/stage1.npz; re-runs one traced example)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (FAMILIES, TOL, f, grad_f, good_pool, stale_pool, MU_N, MUT, cost, F, ig_F, D)
from strategies import run_policy, run_adam

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"N": "#1f77d4", "O": "#00a37a", "C": "#f07a1a", "base": "#555555"}
d = np.load("results/stage1.npz", allow_pickle=True)
R, K, orc, fam0 = d["R"], list(d["keys"]), d["orc"], d["fam"]
# four situations: sudden drift with / without good parts on record, slow drift, new variant
fam = fam0
NS = len(FAMILIES)
reach = orc[:, 0] <= TOL
idx = {k: i for i, k in enumerate(K)}

# ------------------------------------------------------------------ summary + bootstrap
BASE = ["GD", "GD/cost", "Adam", "copy good", "copy routine"]
OWN = {0: "N", 1: "N", 2: "O", 3: "C 0.5"}
rng = np.random.default_rng(0)


def boot(a, b, n=4000):
    diff = a - b
    bs = rng.choice(diff, (n, len(diff))).mean(1)
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cost_ratio(m, j):
    s = R[m, j, 0].astype(bool) & np.isfinite(orc[m, 1])
    return float(np.median(R[m, j, 3][s] / orc[m, 1][s])) if s.any() else np.nan


summary = {"n_episodes": int(len(fam)), "reachable": int(reach.sum()), "families": {}}
for fi, fn in enumerate(FAMILIES):
    m = (fam == fi) & reach
    tab = {k: dict(success=float(R[m, idx[k], 0].mean()), cost_ratio=cost_ratio(m, idx[k]),
                   evals=float(R[m, idx[k], 4].mean())) for k in K}
    own = OWN[fi]
    best_b = max(BASE, key=lambda b: tab[b]["success"])
    summary["families"][fn] = dict(
        n=int(m.sum()), table=tab, own=own, best_baseline=best_b,
        succ_diff_ci=boot(R[m, idx[own], 0], R[m, idx[best_b], 0]))
# selector upper bound: the right reference for each situation
sel = np.zeros(len(fam), bool); sel_cost = np.zeros(len(fam))
for fi in range(NS):
    m = fam == fi
    sel[m] = R[m, idx[OWN[fi]], 0].astype(bool)
    sel_cost[m] = R[m, idx[OWN[fi]], 3]
summary["selector_upper_bound"] = dict(
    success=float(sel[reach].mean()),
    best_fixed={k: float(R[reach, idx[k], 0].mean()) for k in K})
ok = sel & reach & np.isfinite(orc[:, 1])
summary["selector_upper_bound"]["cost_ratio"] = float(np.median(sel_cost[ok] / orc[ok, 1]))
json.dump(summary, open("results/stage1_summary.json", "w"), indent=1)
print(json.dumps({fn: dict(own=v["own"], base=v["best_baseline"], ci=v["succ_diff_ci"])
                  for fn, v in summary["families"].items()}, indent=1))
print("selector upper bound", summary["selector_upper_bound"]["success"],
      "best fixed", max(summary["selector_upper_bound"]["best_fixed"].items(), key=lambda kv: kv[1]))

# ------------------------------------------------------------------ fig 1: the problem + one trajectory
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2))
ctx = dict(good=good, setup=setup, stale=stale)
ep = dict(x0=np.array([0.35, 10.5, 0.0, 26.5, 5.0]), c=np.array([1.0, 1.0, 1.0, 0.0, 1.0]), B=1.2,
          fam=0, mu=MU_N.copy(), hasN=True, hasO=True, Ostale=False)
runs = {"GD": run_policy(ep, lambda t, s: None, np.random.default_rng(0), ctx, 20, trace=True),
        "Adam": run_adam(ep, np.random.default_rng(0), ctx, 20, trace=True),
        "N": run_policy(ep, lambda t, s: "N", np.random.default_rng(0), ctx, 20, trace=True),
        "O": run_policy(ep, lambda t, s: "O", np.random.default_rng(0), ctx, 20, trace=True),
        "C 0.5": run_policy(ep, lambda t, s: "C:0.5", np.random.default_rng(0), ctx, 20, trace=True)}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1, 1.25, 1], wspace=0.35))
ax = axs[0]
x1 = np.linspace(-0.6, 0.7, 400)
Xs = np.tile(ep["x0"], (len(x1), 1)); Xs[:, 0] = x1
ax.plot(x1, f(Xs), color="k", lw=1.6, label="f along x1 (force 10.5)")
ax.plot(x1, grad_f(Xs)[:, 0], color="#888", lw=1, ls="--", label="gradient df/dx1")
for r, ls in [(0.2, ":"), (0.5, "-.")]:
    U = np.random.default_rng(2).uniform(-1, 1, 400)
    sl = [np.mean(grad_f(np.column_stack([v + r * U, np.full(400, 10.5), np.zeros(400), np.full(400, 26.5),
                                          np.full(400, 5.0)]))[:, 0]) for v in x1]
    ax.plot(x1, sl, color=COL["C"], lw=1.2, ls=ls, label=f"C slope, r = {r}")
ax.axvline(0.2, color="#bbb", lw=0.8); ax.axvline(0.35, color="#d62728", lw=0.8)
ax.text(0.21, 2.6, "stop", fontsize=8, color="#888"); ax.text(0.36, -1.3, "x0", fontsize=8, color="#d62728")
ax.axhspan(-TOL, TOL, color="#00a37a", alpha=0.12)
ax.set_xlabel("x1 locator offset [mm]"); ax.set_title("Saturation: past the stop the gradient is ~0", fontsize=9.5)
ax.legend(fontsize=7, frameon=False, loc="lower left")

ax = axs[1]
g1, g2 = np.meshgrid(np.linspace(-0.25, 0.45, 300), np.linspace(9.5, 10.7, 300))
G = np.column_stack([g1.ravel(), g2.ravel(), np.zeros(g1.size), np.full(g1.size, 26.5), np.full(g1.size, 5.0)])
ax.contourf(g1, g2, np.abs(f(G)).reshape(g1.shape), levels=[0, TOL], colors=["#00a37a"], alpha=0.18)
cs = ax.contour(g1, g2, f(G).reshape(g1.shape), levels=[-0.5, 0, 0.5, 1.0], colors="#999", linewidths=0.6)
ax.clabel(cs, fontsize=7, fmt="f=%.1f")
bx = np.array([[ep["B"], 0], [0, ep["B"]], [-ep["B"], 0], [0, -ep["B"]], [ep["B"], 0]]) + ep["x0"][:2]
ax.plot(bx[:, 0], bx[:, 1], color="#d62728", lw=0.8, ls="--")
ax.text(0.02, 9.68, "budget limit", fontsize=7, color="#d62728", rotation=-33)
ax.axhline(9.6, color="#bbb", lw=0.8); ax.text(-0.24, 9.62, "force spec limit", fontsize=7, color="#888")
pc = {"GD": "#333", "Adam": "#8e5bd6", "N": COL["N"], "O": COL["O"], "C 0.5": COL["C"]}
for k, o in runs.items():
    P = o["path"]
    ax.plot(P[:, 0], P[:, 1], "-o", ms=2.5, lw=1.3, color=pc[k],
            label=f"{k}: |f| {o['absf']:.2f}, cost {o['cost']:.2f}, {o['steps']} steps")
ax.plot(*ep["x0"][:2], "o", color="#d62728", ms=6)
ax.set_xlim(-0.25, 0.45); ax.set_ylim(9.5, 10.7)
ax.set_xlabel("x1 locator [mm]"); ax.set_ylabel("x2 force [kN]")
ax.set_title("One faulty part (budget 1.2, unit costs): paths", fontsize=9.5)
ax.legend(fontsize=6.8, frameon=False, loc="upper left")

ax = axs[2]
ks = ["GD", "Adam", "copy routine", "N (no IG mask)", "N"]
for fi_, (fi, fn) in enumerate([(0, "sudden drift")]):
    m = (fam <= 1) & reach
    vals = [cost_ratio(m, idx[k]) for k in ks]
    succ = [R[m, idx[k], 0].mean() for k in ks]
cols = ["#888", "#8e5bd6", "#bbb", "#9cc3ee", COL["N"]]
ax.barh(range(len(ks)), vals, color=cols)
for i, (v, s) in enumerate(zip(vals, succ)):
    ax.text(v + 0.03, i, f"{v:.2f}   (success {s:.2f})", va="center", fontsize=7.5)
ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks)
ax.set_xlim(0, 2.9); ax.set_xlabel("adjustment cost / cheapest possible (median)")
ax.set_title("Budget: the IG mask moves only what matters\n(sudden drift)", fontsize=9.5)
fig.savefig("figs/figO1_problem.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO1_problem.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig 2: situation x method matrix
rows = ["GD", "GD/cost", "Adam", "copy routine", "copy good", "N", "O", "C 0.05", "C 0.2", "C 0.5"]
lab = {"GD": "gradient descent", "GD/cost": "gradient / cost", "Adam": "Adam", "copy routine": "copy routine mean",
       "copy good": "copy cheapest good part", "N": "N: gradient + N step", "O": "O: gradient + O step",
       "C 0.05": "C: gradient + C step, r = 0.05", "C 0.2": "C: r = 0.2", "C 0.5": "C: r = 0.5"}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(wspace=0.7))
for ax, (met, title) in zip(axs, [("succ", "success rate (|f| <= 0.1 within 20 steps)"),
                                  ("cost", "adjustment cost / cheapest possible (median, successes)")]):
    M = np.zeros((len(rows), NS))
    for fi in range(NS):
        m = (fam == fi) & reach
        for r_, k in enumerate(rows):
            M[r_, fi] = R[m, idx[k], 0].mean() if met == "succ" else cost_ratio(m, idx[k])
    for fi in range(NS):
        col = M[:, fi]
        lo_, hi_ = np.nanmin(col), np.nanmax(col)
        for r_ in range(len(rows)):
            v = col[r_]
            z = (v - lo_) / max(hi_ - lo_, 1e-9)
            if met == "cost":
                z = 1 - z
            ax.add_patch(Rectangle((fi, r_), 1, 1, color=plt.cm.Greens(0.08 + 0.85 * z)))
            best = v == (hi_ if met == "succ" else lo_)
            ax.text(fi + 0.5, r_ + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if z > 0.6 else "black", fontweight="bold" if best else "normal")
    for fi, rk, c in [(0, "N", COL["N"]), (1, "N", COL["N"]), (2, "O", COL["O"]), (3, "C 0.5", COL["C"])]:
        ax.add_patch(Rectangle((fi, rows.index(rk)), 1, 1, fill=False, ec=c, lw=2.4))
    ax.set_xlim(0, NS); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(NS) + 0.5)
    ax.set_xticklabels(["sudden drift\n(N's or O's)", "sudden drift,\nstale good parts\n(N's)",
                        "slow drift\n(O's)", "tooling change\n(C's)"], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels([lab[k] for k in rows], fontsize=8)
    for t_, k in zip(ax.get_yticklabels(), rows):
        t_.set_color(COL[k[0]] if k[0] in "NOC" and k not in ("copy good", "copy routine") else "#444")
    ax.axhline(5, color="white", lw=3)
    ax.set_title(title, fontsize=9.5, pad=30)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
fig.text(0.5, -0.02, "Reachable episodes only (oracle |f| <= 0.1 under budget). Shading relative within each column; "
         "bold = best in column; outline = the reference built for that situation.", ha="center", fontsize=7.5, color="#555")
fig.savefig("figs/figO2_matrix.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO2_matrix.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig 3: compute vs success, and the selection gap
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(wspace=0.35))
ax = axs[0]
pairs = [("sudden drift", (0, 1), "copy routine", "N", "N (no IG mask)"), ("slow drift", (0, 2), "copy good", "O", "O (no IG mask)")]
w = 0.26
for gi, (fn, fi, data, own, nomask) in enumerate(pairs):
    m = np.isin(fam, fi) & reach
    for bi, (k, c_, nm) in enumerate([(data, "#bbb", "copy the reference"), (nomask, "#9cc3ee" if own == "N" else "#8fd6bf",
                                      "step toward it, all features"), (own, COL[own], "step toward it, IG mask")]):
        v = cost_ratio(m, idx[k]); sc = R[m, idx[k], 0].mean(); ev = R[m, idx[k], 4].mean()
        ax.bar(gi + (bi - 1) * w, v, w * 0.92, color=c_, label=nm if gi == 0 else None)
        ax.text(gi + (bi - 1) * w, v + 0.03, f"{v:.2f}\nsucc {sc:.2f}\n{ev:.0f} ev", ha="center", fontsize=6.6)
ax.set_xticks([0, 1]); ax.set_xticklabels(["N data, where valid\n(sudden drift)", "O data, where valid\n(sudden + slow drift)"])
ax.set_ylim(0, 2.6); ax.set_ylabel("adjustment cost / cheapest possible")
ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=1)
ax.set_title("What IG adds over the reference data alone\n(ev = model evaluations per part)", fontsize=9.5)
ax = axs[1]
fixed = ["GD", "Adam", "copy good", "copy routine", "N", "O", "C 0.2", "C 0.5"]
vals = [R[reach, idx[k], 0].mean() for k in fixed] + [summary["selector_upper_bound"]["success"]]
names = fixed + ["right reference\nper situation"]
cc = ["#888", "#8e5bd6", "#bbb", "#bbb", COL["N"], COL["O"], COL["C"], COL["C"], "#111"]
ax.bar(range(len(vals)), vals, color=cc)
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.5)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("success rate, all situations")
ax.set_title("No fixed rule wins everywhere: room for a selector", fontsize=9.5)
fig.savefig("figs/figO3_selection.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO3_selection.pdf", bbox_inches="tight")
plt.close(fig)
for k, o in runs.items():
    print(k, o["absf"], o["cost"], o["steps"], o["evals"])
