"""Stage 2 figures: training convergence, comparison, what the policy learned."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FAMILIES

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"N": "#1f77d4", "O": "#00a37a", "C": "#f07a1a"}
S = json.load(open("results/stage2_summary.json"))

# ------------------------------------------------------------------ fig 4: convergence
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(wspace=0.32))
for ks, col, lab in [("ks", "#111", "RL + knowledge state"), ("noks", "#c44", "RL without knowledge state")]:
    L = [json.load(open(f"results/rl_{ks}_s{s}_log.json")) for s in range(3)]
    u = np.array([e["update"] for e in L[0]])
    for ax, key, yl in zip(axs, ["train_ret", "success", "evals"],
                           ["training return (mean over 64 parts / update)", "validation success (150 parts)",
                            "validation model evaluations / part"]):
        Y = np.array([[e.get(key, np.nan) for e in l] for l in L])
        if key == "train_ret":
            Y = Y[:, :-1]; uu = u[:-1]
        else:
            uu = u
        for y in Y:
            ax.plot(uu, y, color=col, lw=0.6, alpha=0.35)
        ax.plot(uu, np.nanmean(Y, 0), color=col, lw=1.8, label=lab)
        ax.set_xlabel("PPO update"); ax.set_ylabel(yl)
axs[0].legend(fontsize=7.5, frameon=False)
axs[0].set_title("Return: rises, then flattens", fontsize=9.5)
axs[1].set_title("Success (greedy policy)", fontsize=9.5)
axs[2].set_title("Compute: learns to call IG less", fontsize=9.5)
fig.text(0.5, -0.04, "Thin lines: 3 seeds; thick: mean. Validation parts are disjoint from training and test parts.",
         ha="center", fontsize=7.5, color="#555")
fig.savefig("figs/figO4_training.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO4_training.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig 5: comparison (success vs compute, cost)
rows = [("stage1 GD", "gradient descent", "#555"), ("stage1 Adam", "Adam", "#8e5bd6"),
        ("stage1 copy good", "copy cheapest good part", "#aaa"),
        ("fixed N", "always N", COL["N"]), ("fixed O", "always O", COL["O"]), ("fixed C 0.5", "always C 0.5", COL["C"]),
        ("data-first rule", "rule: O, then N, then C on stall", "#999"),
        ("expert rule", "hand-written rule on IG gaps", "#777"), ("random selection", "random selection", "#bbb"),
        ("greedy over all knowledge", "greedy over all knowledge", "#444"),
        ("RL without knowledge state (mean of 3 seeds)", "RL, no knowledge state", "#c44"),
        ("RL + knowledge state (mean of 3 seeds)", "RL + knowledge state", "#111"),
        ("distilled tree (depth 3)", "RL distilled to depth-3 tree", "#2a6")]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(wspace=0.45, width_ratios=[1.25, 1]))
ax = axs[0]
for k, lab, c in rows:
    d = S[k]
    mk = "*" if k.startswith("RL +") else ("D" if "tree" in k else "o")
    ax.scatter(d["evals"], d["success"], s=110 if mk == "*" else 38, color=c, marker=mk, zorder=3)
    off = {"always N": (5, 2), "always C 0.5": (5, -9), "RL distilled to depth-3 tree": (-6, -9),
           "rule: O, then N, then C on stall": (5, 1), "hand-written rule on IG gaps": (-6, -3), "greedy over all knowledge": (-8, -3)}.get(lab, (5, -3))
    ax.annotate(lab, (d["evals"], d["success"]), xytext=off, textcoords="offset points", fontsize=7,
                ha="right" if off[0] < 0 else "left")
ax.set_xscale("log"); ax.set_xlabel("model evaluations per part (mean, log scale)"); ax.set_ylabel("success rate (reachable parts)")
ax.set_title("Success vs compute: the selector sits on the frontier", fontsize=9.5)
ax = axs[1]
names = [r[1] for r in rows]; vals = [S[r[0]]["cost_ratio"] for r in rows]
ax.barh(range(len(rows)), vals, color=[r[2] for r in rows])
for i, v in enumerate(vals):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=7.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(names, fontsize=7.8); ax.invert_yaxis()
ax.set_xlabel("adjustment cost / cheapest possible (median, successes)")
ax.set_title("Budget use", fontsize=9.5)
fig.savefig("figs/figO5_compare.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO5_compare.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig 6: what the policy does, per situation
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(wspace=0.08))
AN = ["GD", "N", "O", "C 0.05", "C 0.2", "C 0.5"]
cols = ["#555", COL["N"], COL["O"], "#fbc08e", "#f59a4c", COL["C"]]
for ax, key, title in [(axs[0], "_rl_first_action_share", "First action, by situation"),
                       (axs[1], "_rl_action_share", "All actions, by situation")]:
    left = np.zeros(len(FAMILIES))
    for a, c in zip(AN, cols):
        v = np.array([S[key][fn][a] for fn in FAMILIES])
        ax.barh(range(len(FAMILIES)), v, left=left, color=c, label=a)
        for i in range(len(FAMILIES)):
            if v[i] > 0.06:
                ax.text(left[i] + v[i] / 2, i, f"{v[i]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if a in ("GD", "N", "O", "C 0.5") else "black")
        left += v
    ax.set_yticks(range(len(FAMILIES))); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_yticklabels(FAMILIES if ax is axs[0] else [], fontsize=8)
    ax.set_title(title + " (RL + knowledge state, 3 seeds)", fontsize=9.5)
axs[1].legend(fontsize=7.5, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0, -0.15))
fig.savefig("figs/figO6_policy.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO6_policy.pdf", bbox_inches="tight")
plt.close(fig)
print("ok")
