"""Figures for the MNIST attack-forensics report (CPU)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: os.path.join(HERE, "results", f)
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
COL = {"N": "#257de0", "O": "#00a37a", "C": "#f47230", "base": "#5b6573", "oracle": "#1f2328"}
INK, INK2 = "#1f2328", "#6b7280"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
MET = json.load(open(R("metrics.json")))
REP = json.load(open(R("repair.json")))
D = {a: np.load(R(f"attack_{a}.npz")) for a in ("pgd", "patch")}
G = np.load(R("genuine7_N.npz"))


def cos(a, b):
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def auroc(p, n):
    s = np.concatenate([p, n]); r = s.argsort().argsort() + 1
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ============================================================ Fig 1: example maps
cols = [("x_cln", "clean 1", None), ("x_adv", "attacked x\n(read as 7)", None), ("delta", "perturbation δ", None),
        ("oracle", "ground truth\nIG clean → x", "oracle"),
        ("adv_Ok_mean", "O: nearest 1s", "O"), ("adv_O_mean", "O: random 1s", "O"),
        ("adv_Nk_mean", "N: nearest 7s", "N"), ("adv_C0.2_std", "C: std, r = ε", "C"),
        ("adv_ig2", "IG²", "base"), ("adv_igmu", "IG, mean-1\nbaseline", "base"), ("adv_eg", "Expected\nGradients", "base"),
        ("adv_ig0", "IG, black\nbaseline", "base"), ("adv_grad", "Gradient", "base")]
fig, axs = plt.subplots(2, len(cols), figsize=(len(cols) * 1.35, 3.6))
for row, atk in enumerate(("pgd", "patch")):
    d = D[atk]
    c_ok = cos(d["adv_Ok_mean"], d["oracle"])
    i = int(np.argsort(c_ok)[len(c_ok) // 2])                 # median example, not cherry-picked
    for j, (key, title, fam) in enumerate(cols):
        ax = axs[row, j]; ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if key in ("x_cln", "x_adv"):
            ax.imshow(d[key][i], cmap="gray_r", vmin=0, vmax=1)
        else:
            m = d["x_adv"][i] - d["x_cln"][i] if key == "delta" else d[key][i]
            v = np.quantile(np.abs(m), 0.995) + 1e-9
            ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
            if key not in ("delta", "oracle") and not key.endswith("_std"):
                ax.set_xlabel(f"cos {cos(m[None], d['oracle'][i][None])[0]:+.2f}", fontsize=7, color=INK2, labelpad=2)
        if row == 0:
            ax.set_title(title, fontsize=7.5, color=COL.get(fam, INK) if fam else INK,
                         fontweight="bold" if fam in ("N", "O", "C") else "normal")
    axs[row, 0].set_ylabel("PGD (ε = 0.2)" if atk == "pgd" else "8×8 patch", fontsize=9, fontweight="bold")
fig.text(0.5, -0.02, "Red: pushes toward 7, blue: pushes toward 1. Under each map: cosine with the ground truth. "
         "Examples are the median image by the O (nearest 1s) cosine.", ha="center", fontsize=7.5, color=INK2)
save(fig, "fig1_examples")

# ============================================================ Fig 2: method table (heatmap)
rows = [("Ok", "O: nearest 1s", "O"), ("O", "O: random 1s", "O"), ("Nk", "N: nearest 7s", "N"), ("N", "N: random 7s", "N"),
        ("C", "C: mean, r = ε", "C"),
        ("ig2", "IG²", "base"), ("igmu", "IG, mean-1 baseline", "base"), ("eg", "Expected Gradients", "base"),
        ("ig0", "IG, black baseline", "base"), ("gxi", "Gradient × Input", "base"), ("sg", "SmoothGrad", "base"),
        ("grad", "Gradient", "base")]
def repair_k(atk, key, k):
    return REP[atk][key][str(k)]["read1"]
cols2 = [("loc PGD", lambda k: MET["pgd"]["methods"][k]["loc"]),
         ("loc patch", lambda k: MET["patch"]["methods"][k]["loc"]),
         ("in-patch share", lambda k: MET["patch"]["methods"][k]["share"]),
         ("repair PGD, k=40", lambda k: repair_k("pgd", k, 40)),
         ("repair patch, k=10", lambda k: repair_k("patch", k, 10))]
V = np.array([[f(k) for _, f in cols2] for k, _, _ in rows])
ref = [MET["pgd"]["methods"]["Ok"]["loc"] * 0 + 1, 1, 1, repair_k("pgd", "oracle", 40), repair_k("patch", "oracle", 10)]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.imshow(np.clip(V, -0.2, 1), cmap="Greens", vmin=-0.2, vmax=1, aspect="auto")
for a in range(V.shape[0]):
    for b in range(V.shape[1]):
        best = V[a, b] >= V[:, b].max() - 0.02
        ax.text(b, a, f"{V[a, b]:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if V[a, b] > 0.6 else INK, fontweight="bold" if best else "normal")
ax.set_xticks(range(len(cols2))); ax.set_xticklabels([c for c, _ in cols2], fontsize=8.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(rows))); ax.set_yticklabels([n for _, n, _ in rows], fontsize=8.5)
for t, (_, _, fam) in zip(ax.get_yticklabels(), rows):
    t.set_color(COL[fam]); t.set_fontweight("bold" if fam != "base" else "normal")
ax.axhline(4.5, color="white", lw=3)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_title("Q_O: what must change for x to be read as 1?   (higher is better; bold = best in column)",
             fontsize=9, color=INK, pad=28)
fig.text(0.13, 0.02, f"Oracle repair (restore the true δ pixels): PGD k=40 {ref[3]:.2f}, patch k=10 {ref[4]:.2f}.  "
         "loc = cosine with IG from x_clean to x.", fontsize=7.5, color=INK2)
save(fig, "fig2_method_table")

# ============================================================ Fig 3: repair curves
KS = [5, 10, 20, 40, 80, 160]
show = [("oracle", "ground truth δ", COL["oracle"], "--"), ("Ok", "O: nearest 1s", COL["O"], "-"),
        ("O", "O: random 1s", "#7fd8bd", "-"), ("ig2", "IG²", COL["base"], "-"), ("igmu", "IG mean-1", "#9aa3af", "-"),
        ("eg", "Expected Gradients", "#9aa3af", "--"), ("grad", "Gradient", "#9aa3af", ":"), ("random", "random pixels", "#cbd5e1", ":")]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
for ax, atk in zip(axs, ("pgd", "patch")):
    for key, name, c, ls in show:
        ax.plot(KS, [REP[atk][key][str(k)]["read1"] for k in KS], ls=ls, color=c, lw=2.2 if key == "Ok" else 1.5,
                marker="o", ms=3.5, label=name)
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
    ax.set_xlabel("pixels restored to their clean value (top-k of the map)")
    ax.set_title("PGD (ε = 0.2)" if atk == "pgd" else "8×8 patch", fontsize=9.5, fontweight="bold")
    ax.grid(alpha=0.25)
axs[0].set_ylabel("fraction read as 1 again")
axs[1].legend(fontsize=7.5, frameon=False, loc="lower right")
save(fig, "fig3_repair")

# ============================================================ Fig 4: fragility + detection
RC = list(D["pgd"]["R_C"])
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
for lab, B, c in [("genuine 7s", D["pgd"]["box_gen7"], COL["N"]), ("PGD 7s", D["pgd"]["box_adv"], COL["C"]),
                  ("patch 7s", D["patch"]["box_adv"], "#8e5bd6")]:
    rel = (B[:, [0]] - B[:, 1:1 + len(RC)]) / np.abs(B[:, [0]])
    q = np.quantile(rel, [0.25, 0.5, 0.75], axis=0)
    ax.plot(RC, q[1], color=c, lw=2, marker="o", ms=3.5, label=lab)
    ax.fill_between(RC, q[0], q[2], color=c, alpha=0.15, lw=0)
ax.axvline(0.2, color=INK2, lw=0.8, ls=":"); ax.text(0.205, 0.02, "ε", color=INK2, fontsize=8)
ax.set_xlabel("box radius r"); ax.set_ylabel("relative drop of f over the C box\n(f(x) − E f(b)) / |f(x)|")
ax.set_title("C: how fragile is the 7 decision?", fontsize=9.5, fontweight="bold")
ax.legend(fontsize=7.5, frameon=False); ax.grid(alpha=0.25)
ax = axs[1]
cdf = lambda ref, v: (ref[None, :] < v[:, None]).mean(1)
def scores(atk):
    d = D[atk]; n = len(d["x_adv"]); ba, bg = d["box_adv"], d["box_gen7"]
    Ca, Cg = (ba[:, 0] - ba[:, 3]) / np.abs(ba[:, 0]), (bg[:, 0] - bg[:, 3]) / np.abs(bg[:, 0])
    Na = np.linalg.norm(d["adv_Nk_mean"].reshape(n, -1), axis=1)
    Ng = np.linalg.norm(G["Nk_mean"].reshape(len(G["x"]), -1), axis=1)
    ma, mg, ga, gg = -ba[:, 0], -bg[:, 0], ba[:, -2], bg[:, -2]
    comb = lambda a1, g1, a2, g2: auroc(np.maximum(cdf(g1, a1), cdf(g2, a2)), np.maximum(cdf(g1, g1), cdf(g2, g2)))
    return {"C (rel. drop, r=0.1)": auroc(Ca, Cg), "N (nearest 7s, |mean|)": auroc(Na, Ng),
            "N + C": comb(Ca, Cg, Na, Ng), "margin f(x)": auroc(ma, mg), "|gradient|": auroc(ga, gg),
            "margin + |gradient|": comb(ma, mg, ga, gg)}
S = {a: scores(a) for a in ("pgd", "patch")}
names = list(S["pgd"].keys())
y = np.arange(len(names))
cl = [COL["C"], COL["N"], "#7b4fc9", COL["base"], COL["base"], COL["base"]]
for k, (atk, off, alpha) in enumerate((("pgd", -0.19, 1.0), ("patch", 0.19, 0.45))):
    ax.barh(y + off, [S[atk][nm] for nm in names], height=0.36, color=cl, alpha=alpha,
            label="PGD" if atk == "pgd" else "patch")
    for yy, nm in zip(y, names):
        ax.text(S[atk][nm] + 0.01, yy + off, f"{S[atk][nm]:.2f}", va="center", fontsize=7)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
ax.set_xlim(0, 1.12); ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
ax.set_xlabel("AUROC, adversarial 7s vs genuine 7s  (solid: PGD, light: patch)")
ax.set_title("Detecting the attack", fontsize=9.5, fontweight="bold")
fig.subplots_adjust(wspace=0.62)
save(fig, "fig4_detection")
json.dump(S, open(R("detection_summary.json"), "w"), indent=1)
print("figures saved to", OUT)
