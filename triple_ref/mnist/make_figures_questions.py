"""Figures and statistics for the three-questions experiment (CPU)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
D = np.load(os.path.join(HERE, "results", "questions.npz"))
KEYS, KS = list(D["KEYS"]), list(D["KS"])
W = D["is_wrong"]
COL = {"N": "#257de0", "O": "#00a37a", "C": "#f47230", "base": "#5b6573"}
INK, INK2 = "#1f2328", "#6b7280"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"N": "N: routine of predicted class", "Nk": "N: nearest routine", "O": "O: contrast class",
        "Ok": "O: nearest contrast", "C0.05": "C: r = 0.05", "C0.2": "C: r = 0.2", "C0.5": "C: r = 0.5",
        "grad": "Gradient", "sg": "SmoothGrad", "gxi": "Gradient × Input", "ig0": "IG, black baseline",
        "igmu": "IG, mean-image baseline", "eg": "Expected Gradients", "ig2": "IG²"}
FAM = lambda k: "N" if k.startswith("N") else "O" if k.startswith("O") else "C" if k.startswith("C") else "base"
BASE = ["grad", "sg", "gxi", "ig0", "igmu", "eg", "ig2"]
# (column label, test array, own reference keys, C radius to use)
TESTS = [("N's test\nnormalize", "norm", ["N", "Nk"]),
         ("O's test\nrepair:\ngap closed", "repair_gap", ["O", "Ok"]),
         ("O's test\nrepair:\nflip rate", "repair_flip", ["O", "Ok"]),
         ("C's test\nfidelity\nr = 0.05", "fid0.05", ["C0.05"]),
         ("C's test\nfidelity\nr = 0.2", "fid0.2", ["C0.2"]),
         ("C's test\nfidelity\nr = 0.5", "fid0.5", ["C0.5"])]


def per_image(test, key, sel):
    """Score per image, averaged over k (NaN where undefined)."""
    return np.nanmean(D[f"test_{test}"][sel][:, KEYS.index(key)], axis=1)


def boot_diff(a, b, n=4000, seed=0):
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = a[ok] - b[ok]
    r = np.random.default_rng(seed)
    bs = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


ROWS = ["N", "Nk", "O", "Ok", "C0.05", "C0.2", "C0.5"] + BASE
summary = {}
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.6))
for ax, (pname, sel) in zip(axs, [("correct predictions (contrast = runner-up)", ~W),
                                  ("misclassified (contrast = true class)", W)]):
    V = np.array([[np.nanmean(per_image(t, k, sel)) for _, t, _ in TESTS] for k in ROWS])
    summary[pname] = {"n": int(sel.sum()), "table": {k: dict(zip([t for _, t, _ in TESTS], V[i].round(4).tolist()))
                                                       for i, k in enumerate(ROWS)}, "own_vs_best_baseline": {}}
    Vn = (V - V.min(0)) / (V.max(0) - V.min(0) + 1e-12)
    ax.imshow(Vn, cmap="Greens", vmin=-0.15, vmax=1.1, aspect="auto")
    for a in range(V.shape[0]):
        for b in range(V.shape[1]):
            best = V[a, b] >= np.nanmax(V[:, b]) - 1e-9
            ax.text(b, a, f"{V[a, b]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if Vn[a, b] > 0.62 else INK, fontweight="bold" if best else "normal")
    ax.set_xticks(range(len(TESTS))); ax.set_xticklabels([c for c, _, _ in TESTS], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([NAME[k] for k in ROWS], fontsize=8)
    for t, k in zip(ax.get_yticklabels(), ROWS):
        t.set_color(COL[FAM(k)]); t.set_fontweight("bold" if FAM(k) != "base" else "normal")
    # outline the cells where a reference is scored on its own question
    for j, (_, t, own) in enumerate(TESTS):
        for k in own:
            i = ROWS.index(k)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=COL[FAM(k)], lw=2))
        best_b = max(BASE, key=lambda kk: np.nanmean(per_image(t, kk, sel)))
        own_best = max(own, key=lambda kk: np.nanmean(per_image(t, kk, sel)))
        summary[pname]["own_vs_best_baseline"][t] = dict(
            own=own_best, baseline=best_b,
            diff_ci=boot_diff(per_image(t, own_best, sel), per_image(t, best_b, sel)))
    ax.axhline(6.5, color="white", lw=3)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"{pname}, n = {int(sel.sum())}", fontsize=9.5, fontweight="bold", pad=44)
fig.text(0.5, 0.0, "Each column is one question's test (score averaged over k = 10, 25, 50, 100 pixels and over images; "
         "higher is better). Coloured outline: the reference built for that question. Bold: best in column. "
         "Shading is relative within each column.", ha="center", fontsize=7.5, color=INK2)
fig.subplots_adjust(wspace=0.75)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"figQ2_matrix.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- curves over k
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
show = [("Nk", "-"), ("Ok", "-"), ("C0.2", "-"), ("grad", "--"), ("sg", ":"), ("ig0", "--"), ("eg", "-."), ("ig2", ":")]
for ax, (title, t) in zip(axs, [("normalize: gap to the typical level closed", "norm"),
                                ("repair: flip rate", "repair_flip"), ("fidelity, r = 0.2: variance share", "fid0.2")]):
    for k, ls in show:
        y = np.nanmean(D[f"test_{t}"][:, KEYS.index(k)], axis=0)
        fam = FAM(k)
        ax.plot(KS, y, ls=ls, marker="o", ms=3, lw=2.2 if fam != "base" else 1.3,
                color=COL[fam] if fam != "base" else "#9aa3af", label=NAME[k])
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS); ax.set_xlabel("top-k pixels")
    ax.set_title(title, fontsize=9, fontweight="bold"); ax.grid(alpha=0.25)
axs[2].legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"figQ3_curves.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- example heatmaps
cols = [("N", "N: routine\npredicted class", "N"), ("O", "O: contrast class", "O"), ("C0.2", "C: leverage\n(std, r = 0.2)", "C"),
        ("grad", "Gradient", "base"), ("sg", "SmoothGrad", "base"), ("ig0", "IG, black", "base"),
        ("igmu", "IG, mean image", "base"), ("eg", "Expected\nGradients", "base"), ("ig2", "IG²", "base")]
rng = np.random.default_rng(3)
ex = list(rng.choice(np.where(~W)[0], 2, replace=False)) + list(rng.choice(np.where(W)[0], 3, replace=False))
fig, axs = plt.subplots(len(ex), len(cols) + 1, figsize=((len(cols) + 1) * 1.3, len(ex) * 1.42))
for r, i in enumerate(ex):
    ax = axs[r, 0]; ax.imshow(D["x"][i], cmap="gray_r", vmin=0, vmax=1)
    lab = f"true {D['true'][i]}, read {D['cls'][i]}\ncontrast {D['foil'][i]}"
    ax.set_ylabel(lab, fontsize=7.5, rotation=0, ha="right", va="center", labelpad=4,
                  color="#b91c1c" if W[i] else INK)
    for j, (k, title, fam) in enumerate(cols):
        ax = axs[r, j + 1]
        m = D[f"map_{k}"][i]
        if k.startswith("C"):
            ax.imshow(m, cmap="Oranges", vmin=0, vmax=np.quantile(m, 0.995) + 1e-9)
        else:
            v = np.quantile(np.abs(m), 0.995) + 1e-9
            ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
        if r == 0:
            ax.set_title(title, fontsize=7.5, color=COL[fam] if fam != "base" else INK,
                         fontweight="bold" if fam != "base" else "normal")
    if r == 0:
        axs[r, 0].set_title("image", fontsize=7.5)
for ax in axs.flat:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
fig.text(0.5, 0.0, "Signed maps: red raises f = z(read) − z(contrast), blue lowers it. C shows the leverage (std of attribution "
         "over the box). Rows 1–2 correct predictions, rows 3–5 misclassified (red labels).",
         ha="center", fontsize=7.5, color=INK2)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"figQ1_heatmaps.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)

summary["n_total"] = int(len(W)); summary["compl_max"] = float(D["compl"].max())
json.dump(summary, open(os.path.join(HERE, "results", "questions_summary.json"), "w"), indent=1)
for p in summary:
    if isinstance(summary[p], dict) and "own_vs_best_baseline" in summary[p]:
        print(p, summary[p]["n"])
        for t, v in summary[p]["own_vs_best_baseline"].items():
            print(f"   {t:12s} {v['own']:6s} vs {v['baseline']:5s}: diff {v['diff_ci'][0]:+.3f} "
                  f"[{v['diff_ci'][1]:+.3f}, {v['diff_ci'][2]:+.3f}]")
print("completeness max", summary["compl_max"])
