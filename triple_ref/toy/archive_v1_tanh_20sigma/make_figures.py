"""Figures for the motivating toy example (run after / imports toy_example.py)."""
import contextlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

with contextlib.redirect_stdout(io.StringIO()):
    import toy_example as T

OUT = os.path.dirname(os.path.abspath(__file__))
COL = {"N": "#257de0", "C": "#f47230", "O": "#00b894", "B": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})
FEAT = ["$x_1$ fixture", "$x_2$ force", "$x_3$ comp.", "$x_4$ temp."]
x = T.x
rng = np.random.default_rng(1)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Fig 1: input-space schematic -- where each reference lives
# =====================================================================
def contour_panel(ax, xs, ys, fixed, ix, iy, title, xlabel, ylabel):
    XX, YY = np.meshgrid(xs, ys)
    P = np.tile(fixed, (XX.size, 1))
    P[:, ix], P[:, iy] = XX.ravel(), YY.ravel()
    F = T.f(P).reshape(XX.shape)
    cs = ax.contour(XX, YY, F, levels=np.arange(-4, 5, 0.5), colors=INK2, linewidths=0.5, alpha=0.6)
    ax.contour(XX, YY, F, levels=[0], colors=INK, linewidths=1.4)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
fig.subplots_adjust(wspace=0.28)

# (a) x1-x2 plane (x3 = 0): history vs recipe-A good parts differ only in force
ax = axs[0]
contour_panel(ax, np.linspace(-1.6, 3.2, 300), np.linspace(9.2, 11.3, 300), x.copy(), 0, 1,
              "(a) fixture–force plane  ($x_3=0$)", "$x_1$ fixture offset [mm]", "$x_2$ joining force [kN]")
idxA = np.where(T.rec_O == 0)[0][:300]
ax.scatter(T.B_N[:300, 0], T.B_N[:300, 1], s=6, c=COL["N"], alpha=0.5, lw=0, label="N: historical routine")
ax.scatter(T.B_O[idxA, 0], T.B_O[idxA, 1], s=6, c=COL["O"], alpha=0.5, lw=0, label="O: good parts (recipe A)")
for r, a in [(0.25, 0.95), (0.5, 0.7), (1.0, 0.45)]:
    ax.add_patch(Rectangle((x[0] - r, x[1] - r), 2 * r, 2 * r, fill=False,
                           ec=COL["C"], lw=1.3, ls="--", alpha=a))
ax.text(x[0] + 1.05, 9.62, "C: local supports\nr = 0.25, 0.5, 1", color=INK, fontsize=8, ha="right")
for b, c in [(T.mu_N, COL["N"]), (np.array([0, 10, 0, 25]), COL["O"])]:
    ax.annotate("", xy=(x[0], x[1]), xytext=(b[0], b[1]),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
ax.plot(*x[:2], "*", ms=14, c=INK, mec="white", zorder=5)
ax.text(x[0] + 0.08, x[1] + 0.07, "today's part $x$\n$f(x)=3.5$", fontsize=8, color=INK)
ax.annotate("chronic +0.5 kN bias:\nroutine ≠ good", xy=(0.05, 10.25), xytext=(-1.5, 10.9),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.axvspan(1.0, 3.2, color=GRID, alpha=0.5, lw=0, zorder=0)
ax.text(2.6, 11.12, "saturated\n(∂f/∂x$_1$≈0)", fontsize=8, color=INK2, ha="center")
ax.legend(loc="lower left", fontsize=7.5, markerscale=2.5, bbox_to_anchor=(0.0, 0.0))

# (b) x1-x3 plane (x2 = 10): two recipes for good parts
ax = axs[1]
fixed = x.copy(); fixed[1] = 10.0
contour_panel(ax, np.linspace(-1.6, 3.2, 300), np.linspace(-0.4, 1.4, 300), fixed, 0, 2,
              "(b) fixture–compensation plane  ($x_2=10$)", "$x_1$ fixture offset [mm]", "$x_3$ compensation")
idxB = np.where(T.rec_O == 1)[0][:300]
ax.scatter(T.B_O[idxA, 0], T.B_O[idxA, 2], s=8, c=COL["O"], alpha=0.5, lw=0, marker="o", label="O: recipe A")
ax.scatter(T.B_O[idxB, 0], T.B_O[idxB, 2], s=10, c=COL["B"], alpha=0.5, lw=0, marker="^", label="O: recipe B")
for b, c in [((0, 0), COL["O"]), ((-1, 0.97), COL["B"])]:
    ax.annotate("", xy=(x[0], x[2]), xytext=b, arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
ax.plot(x[0], x[2], "*", ms=14, c=INK, mec="white", zorder=5)
ax.text(x[0] + 0.08, x[2] + 0.06, "$x$", fontsize=9, color=INK)
ax.text(-1.55, 1.25, "compensation only acts\nwhen $x_1<0$ (gate σ(−4$x_1$))", fontsize=8, color=INK2)
ax.text(3.1, -0.33, "bold line: f = 0 (target)", fontsize=8, color=INK, ha="right")
ax.legend(loc="center right", fontsize=7.5, markerscale=2.5)
fig.suptitle("Fig. 1  Three reference distributions around the same observation, with IG paths (arrows)",
             fontsize=10, color=INK, y=1.02)
save(fig, "fig1_input_space")

# =====================================================================
# Fig 2: who-says-what table (method x feature heatmap)
# =====================================================================
U = rng.normal(0, 0.1, (4000, 4))
Zc_small = T.Z_C_store[0.01]; Zc_big = T.Z_C_store[3.0]
S = lambda Z, r: np.sqrt((Z ** 2).mean(0)) / (r * np.sqrt(1 / 3))
rows = [
    ("Gradient", T.grad(x)[0]),
    ("SmoothGrad (σ=0.1)", T.grad(x + U).mean(0)),
    ("Gradient × Input", T.grad(x)[0] * x),
    ("IG, zero baseline", T.ig(x, np.zeros((1, 4)))[0]),
    ("IG, hist.-mean baseline", T.ig(x, T.mu_N[None])[0]),
    ("Expected Gradients (pooled)", T.Z_pool.mean(0)),
    ("N  mean  $m_N$", T.Z_N.mean(0)),
    ("N  std  $\\sqrt{v_N}$", T.Z_N.std(0)),
    ("C  sensitivity $S_C$, r=0.01", S(Zc_small, 0.01)),
    ("C  sensitivity $S_C$, r=3", S(Zc_big, 3.0)),
    ("O  mean  $m_O$", T.Z_O.mean(0)),
    ("O  std  $\\sqrt{v_O}$", T.Z_O.std(0)),
]
verdict = ["misses cause $x_1$ (saturated)", "same as gradient",
           "unit artefact: force = 10.5", "unit artefact: force = 10.5",
           "= N mean; no spread, no bias", "blend of N and O: answers neither",
           "what changed vs routine: $x_1$", "spread of routine contrast",
           "locally only force responds", "$x_1$ revives at large radius",
           "vs good: $x_1$ + force bias + $x_3$", "$x_3$ bimodal (two recipes)"]
M = np.array([r[1] for r in rows])
norm = M / np.maximum(np.abs(M).max(1, keepdims=True), 1e-9)
fig, ax = plt.subplots(figsize=(8.6, 5.4))
ax.imshow(norm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(norm[i, j]) > 0.6 else INK)
    ax.text(4.0, i, verdict[i], va="center", fontsize=8, color=INK2)
ax.axhline(5.5, color=INK, lw=1.5)
ax.text(-0.5, -0.9, "Single-reference / gradient methods (one answer each)", fontsize=8.5,
        color=INK, fontweight="bold", ha="right", transform=ax.transData)
ax.set_xticks(range(4)); ax.set_xticklabels(FEAT)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(-0.5, 6.6)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.text(-0.5, 5.75, "", )
ax.annotate("Single-reference\nmethods", xy=(-2.9, 2.5), xycoords="data", fontsize=8.5,
            rotation=90, va="center", ha="center", color=INK2, annotation_clip=False)
ax.annotate("Three-reference\n(ours)", xy=(-2.9, 8.5), xycoords="data", fontsize=8.5,
            rotation=90, va="center", ha="center", color=INK2, annotation_clip=False)
ax.texts[len(rows) * 5].remove()  # drop the stray header text
ax.set_title("Fig. 2  What each method says for the same part  (colour: row-normalised; numbers: raw)",
             loc="left", fontsize=10)
save(fig, "fig2_method_table")

# =====================================================================
# Fig 3: N mean = mean-baseline IG, but N is a distribution
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]
ig_mu = T.ig(x, T.mu_N[None])[0]
parts = ax.violinplot([T.Z_N[:, j] for j in range(4)], positions=range(4), widths=0.75,
                      showextrema=False)
for b in parts["bodies"]:
    b.set_facecolor(COL["N"]); b.set_alpha(0.35); b.set_edgecolor(COL["N"])
ax.scatter(range(4), T.Z_N.mean(0), marker="o", s=40, c=COL["N"], zorder=3, label="N mean $m_N$")
ax.scatter(range(4), ig_mu, marker="x", s=55, c=INK, zorder=4, lw=1.5, label="IG with baseline $\\mu_N$")
lo, hi = np.percentile(T.Z_N, [5, 95], axis=0)
ax.vlines(range(4), lo, hi, color=COL["N"], lw=2, label="5–95% of $Z_N$")
ax.axhline(0, color=GRID, lw=1, zorder=0)
ax.set_xticks(range(4)); ax.set_xticklabels(FEAT)
ax.set_ylabel("attribution $Z_{N,i}$")
ax.set_title("(a) Same mean as mean-baseline IG …", loc="left")
ax.legend(loc="upper right", fontsize=7.5)
ax.text(0.15, 2.0, "mean 2.99 vs 3.00\nbut ±0.58 spread", fontsize=8, color=INK)
ax.text(3, 0.35, "6σ anomaly,\nzero attribution", fontsize=8, color=INK2, ha="center")

# (b) affine sanity: m_N = IG(mu) exactly; difference grows with curvature/spread
ax = axs[1]
scales = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 1.0])
gap, spread = [], []
for s in scales:
    BN = T.mu_N + np.array([s, 0.2, 0.05, 0.5]) * rng.standard_normal((3000, 4))
    Z = T.ig(x, BN)
    gap.append(abs(Z.mean(0)[0] - ig_mu[0])); spread.append(Z.std(0)[0])
ax.plot(scales, spread, "-o", c=COL["N"], lw=2, ms=6, label="std of $Z_{N,1}$ (only N reports)")
ax.plot(scales, gap, "-s", c=INK2, lw=2, ms=6, label="|$m_{N,1}$ − IG$_1$($\\mu_N$)|")
ax.axvline(0.1, color=GRID, lw=1); ax.text(0.115, 1.0, "toy setting", fontsize=8, color=INK2, rotation=90)
ax.set(xlabel="historical std of $x_1$ [mm]", ylabel="attribution units")
ax.set_title("(b) … the mean gap stays small; the spread does not", loc="left")
ax.legend(loc="center right", fontsize=7.5)
save(fig, "fig3_N_vs_meanbaseline")

# =====================================================================
# Fig 4: C (radius sweep) and O (bimodality / covariance)
# =====================================================================
fig, axs = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.1, 1, 0.7]})
fig.subplots_adjust(wspace=0.35)
ax = axs[0]
rs = np.geomspace(0.01, 4, 22)
Sx = []
for r in rs:
    Ub = rng.uniform(-1, 1, (1500, 4))
    Z = T.ig(x, x + r * Ub, L=128)
    Sx.append(np.sqrt((Z ** 2).mean(0)) / (r * np.sqrt((Ub ** 2).mean(0))))
Sx = np.array(Sx)
for j, (mk, ls) in enumerate([("o", "-"), ("s", "--"), ("^", ":")]):
    ax.plot(rs, Sx[:, j], ls, marker=mk, ms=4, c=[COL["C"], INK, INK2][j], lw=2)
    ax.text(rs[-1] * 1.12, Sx[-1, j] + (0.04 if j == 2 else 0), FEAT[j], va="center", fontsize=8, color=INK)
ax.set_xscale("log")
k = np.argmax(Sx[:, 0] > Sx[:, 1]); d0, d1 = Sx[k-1, 0] - Sx[k-1, 1], Sx[k, 0] - Sx[k, 1]
cross = np.exp(np.log(rs[k-1]) + (np.log(rs[k]) - np.log(rs[k-1])) * (-d0) / (d1 - d0))
ax.axvline(cross, color=INK2, lw=0.8, ls=":")
ax.text(cross / 1.15, 0.62, f"rank reversal\nr ≈ {cross:.1f}", fontsize=8, color=INK2, ha="right")
ax.set_xlim(0.007, 14)
ax.text(0.012, 0.85, "r→0: $S_C$→|∂f/∂x$_i$|\n(gradient / SmoothGrad view)", fontsize=8, color=INK2)
ax.set(xlabel="local radius r", ylabel="sensitivity $S_{C,i}(r)$")
ax.set_title("(a) C: responsiveness depends on scale", loc="left")

ax = axs[1]
A_, B_ = T.rec_O == 0, T.rec_O == 1
ax.scatter(T.Z_O[A_, 0], T.Z_O[A_, 2], s=6, c=COL["O"], alpha=0.4, lw=0, marker="o", label="good parts, recipe A")
ax.scatter(T.Z_O[B_, 0], T.Z_O[B_, 2], s=8, c=COL["B"], alpha=0.4, lw=0, marker="^", label="good parts, recipe B")
m = T.Z_O.mean(0)
ax.plot(m[0], m[2], "X", ms=8, c=INK, mec="white", ls="none", label="O mean (Expected-IG view)")
xx = np.linspace(2, 5, 10)
ax.plot(xx, 3.0 - xx, c=INK2, lw=1, ls="--")
ax.text(4.6, -1.3, "$Z_1+Z_3\\approx$ const", fontsize=8, color=INK2)
r_ = np.corrcoef(T.Z_O[:, 0], T.Z_O[:, 2])[0, 1]
ax.text(0.03, 0.05, f"corr = {r_:.2f}", transform=ax.transAxes, fontsize=8.5, color=INK)
ax.set(xlabel="$Z_{O,1}$ (fixture)", ylabel="$Z_{O,3}$ (compensation)")
ax.set_title("(b) O: two recipes, one trade-off", loc="left")
ax.legend(loc="upper right", fontsize=7.5)

ax = axs[2]
C = np.cov(T.Z_O[:, :3].T)
vals = [np.trace(C), C.sum()]
ax.bar([0, 1], vals, width=0.55, color=[COL["O"], INK2])
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Σ$_i$ Var($Z_{O,i}$)", "$\\mathbf{1}^\\top C_O \\mathbf{1}$\n= Var f($B_O$)"])
ax.set_ylabel("variance")
ax.set_title("(c) negative covariance\n     cancels the variance", loc="left")
save(fig, "fig4_local_and_opposing")
print("saved figures to", OUT)
