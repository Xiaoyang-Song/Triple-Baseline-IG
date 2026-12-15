"""Stage 2 figures (images): training convergence, comparison, what the policy learned."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SITUATIONS = ["sudden fault", "sudden fault, new scanner", "persistent fault", "attacked input"]
ACTIONS = ["GD", "N", "O", "C 0.1", "C 0.3", "C 0.5"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"N": "#1f77d4", "O": "#00a37a", "C": "#f07a1a"}
S = json.load(open("results/stage2_summary.json"))

# ------------------------------------------------------------------ fig M3: convergence
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(wspace=0.32))
for ks, col, lab in [("ks", "#111", "RL + knowledge state"), ("noks", "#c44", "RL without knowledge state")]:
    L = [json.load(open(f"results/rl_{ks}_s{s}_log.json")) for s in range(3)]
    u = np.array([e["update"] for e in L[0]])
    for ax, key, yl in zip(axs, ["train_ret", "success", "evals"],
                           ["training return (mean over 128 parts / update)", "validation repair success (reachable)",
                            "validation model evaluations / part"]):
        Y = np.array([[e.get(key, np.nan) if e.get(key) is not None else np.nan for e in l] for l in L], dtype=float)
        uu = u
        if key == "train_ret":
            Y = Y[:, 1:]; uu = u[1:]
        for y in Y:
            ax.plot(uu, y, color=col, lw=0.6, alpha=0.35)
        ax.plot(uu, np.nanmean(Y, 0), color=col, lw=1.8, label=lab)
        ax.set_xlabel("PPO update"); ax.set_ylabel(yl)
axs[0].legend(fontsize=7.5, frameon=False)
axs[0].set_title("Return", fontsize=9.5); axs[1].set_title("Repair success (greedy policy)", fontsize=9.5)
axs[2].set_title("Compute", fontsize=9.5)
fig.text(0.5, -0.04, "Thin lines: 3 seeds; thick: mean. Validation: 400 parts disjoint from training and test.",
         ha="center", fontsize=7.5, color="#555")
fig.savefig("figs/figM3_training.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM3_training.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig M4: comparison
rows = [("always GD", "always GD", "#555"), ("GD sparse", "sparse GD (top-|grad|)", "#8e5bd6"),
        ("always N", "always N", COL["N"]), ("always O", "always O", COL["O"]), ("always C 0.1", "always C 0.1", COL["C"]),
        ("random selection", "random selection", "#bbb"), ("data-first rule", "rule: O, N, C on stall", "#999"),
        ("gap-switch rule", "rule: O, then N or C by N gap", "#666"), ("expert rule", "hand rule on the gaps", "#777"),
        ("greedy over all knowledge", "greedy over all knowledge", "#444"),
        ("RL without knowledge state (mean of 3 seeds)", "RL, no knowledge state", "#c44"),
        ("RL + knowledge state (mean of 3 seeds)", "RL + knowledge state", "#111"),
        ("distilled tree (depth 3)", "RL distilled to depth-3 tree", "#2a6")]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(wspace=0.5, width_ratios=[1.25, 1]))
ax = axs[0]
# only the competitive methods; labels on leader lines (the bar panel covers the rest)
LAB = {"always O": (1180, 0.772), "data-first rule": (1180, 0.826), "gap-switch rule": (1180, 0.812),
       "expert rule": (1180, 0.840), "greedy over all knowledge": (1335, 0.866),
       "RL without knowledge state (mean of 3 seeds)": (1060, 0.853),
       "RL + knowledge state (mean of 3 seeds)": (1060, 0.876), "distilled tree (depth 3)": (1060, 0.864)}
for k, lab, c in rows:
    if k not in LAB:
        continue
    dd = S[k]
    mk = "*" if k.startswith("RL +") else ("D" if "tree" in k else "o")
    ax.scatter(dd["evals"], dd["success"], s=140 if mk == "*" else 40, color=c, marker=mk, zorder=3, edgecolor="white", lw=0.5)
    ax.annotate(f"{lab} ({dd['success']:.3f})", (dd["evals"], dd["success"]), xytext=LAB[k], textcoords="data", fontsize=7,
                va="center", arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6))
ax.set_xlim(850, 1650); ax.set_ylim(0.76, 0.885)
ax.set_xlabel("model evaluations per part (mean)"); ax.set_ylabel("repair success (reachable parts)")
ax.set_title("Repair success vs compute", fontsize=9.5)
ax = axs[1]
x = np.arange(len(rows))
ax.barh(x, [S[r[0]]["target"] for r in rows], color="#ddd", label="model reads the true class")
ax.barh(x, [S[r[0]]["success"] for r in rows], color=[r[2] for r in rows], label="... and the judge agrees")
for i, r in enumerate(rows):
    sv, tv = S[r[0]]["success"], S[r[0]]["target"]
    if sv < 0.15:
        ax.text(tv + 0.01, i, f"{sv:.2f}", va="center", ha="left", fontsize=7, color="#333")
    else:
        ax.text(sv - 0.01, i, f"{sv:.2f}", va="center", ha="right", fontsize=7, color="white")
ax.set_yticks(x); ax.set_yticklabels([r[1] for r in rows], fontsize=7.8); ax.invert_yaxis(); ax.set_xlim(0, 1.02)
ax.set_title("Model fixed (grey) vs meaning fixed (colour)", fontsize=9.5)
fig.savefig("figs/figM4_compare.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM4_compare.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig M5: what the policy does
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw=dict(wspace=0.08))
cols = ["#555", COL["N"], COL["O"], "#fbc08e", "#f59a4c", COL["C"]]
FK = "_rl_finisher_share" if "_rl_finisher_share" in S else "_rl_first_action_share"
for ax, key, title in [(axs[0], FK, "Finisher: first action after the opening O" if FK == "_rl_finisher_share" else "First action"),
                       (axs[1], "_rl_action_share", "All actions")]:
    left = np.zeros(4)
    acts = ACTIONS + (["none"] if key == "_rl_finisher_share" else [])
    for a, c in zip(acts, cols + ["#e6e6e6"]):
        v = np.array([S[key][s][a] for s in SITUATIONS])
        ax.barh(range(4), v, left=left, color=c, label=a)
        for i in range(4):
            if v[i] > 0.06:
                ax.text(left[i] + v[i] / 2, i, f"{v[i]:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if a in ("GD", "N", "O", "C 0.5") else "black")
                if a == "none" and v[i] > 0.06:
                    ax.texts[-1].set_text(f"none {v[i]:.2f}")
        left += v
    ax.set_yticks(range(4)); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_yticklabels(SITUATIONS if ax is axs[0] else [], fontsize=8)
    ax.set_title(title, fontsize=9.5)
fig.suptitle("RL + knowledge state, test parts, mean of 3 seeds", fontsize=9, y=1.02)
axs[1].legend(fontsize=7.5, frameon=False, ncol=7, loc="upper center", bbox_to_anchor=(0, -0.15))
fig.savefig("figs/figM5_policy.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM5_policy.pdf", bbox_inches="tight")
plt.close(fig)
print("ok")
