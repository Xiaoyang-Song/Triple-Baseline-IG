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
FEAT = ["$x_1$ locator", "$x_2$ force", "$x_3$ comp.", "$x_4$ temp."]
x = T.x
REC_A = np.array([0.0, 10.0, 0.0, 25.0])
REC_B = np.array([-0.5, 10.0, 0.5, 25.0])
R_BIG = 0.5                      # "large" local radius shown in Fig 2 / Fig 5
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
    ax.contour(XX, YY, F, levels=np.arange(-4, 4.01, 0.25), colors=INK2, linewidths=0.5, alpha=0.6)
    ax.contour(XX, YY, F, levels=[0], colors=INK, linewidths=1.4)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
fig.subplots_adjust(wspace=0.28)
X1 = np.linspace(-0.8, 0.8, 300)

# (a) x1-x2 plane (x3 = 0): history vs setup-A good parts differ only in force
ax = axs[0]
contour_panel(ax, X1, np.linspace(9.4, 11.2, 300), x.copy(), 0, 1,
              "(a) locator–force plane  ($x_3=0$)", "$x_1$ locator offset [mm]", "$x_2$ joining force [kN]")
idxA = np.where(T.rec_O == 0)[0][:300]
ax.axvspan(T.STOP, 0.8, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(0.6, 11.08, "past the stop\n(∂f/∂x$_1$≈0)", fontsize=8, color=INK2, ha="center", va="top")
ax.scatter(T.B_N[:300, 0], T.B_N[:300, 1], s=6, c=COL["N"], alpha=0.5, lw=0, label="N: historical routine")
ax.scatter(T.B_O[idxA, 0], T.B_O[idxA, 1], s=6, c=COL["O"], alpha=0.5, lw=0, label="O: good parts (setup A)")
for r, a in [(0.1, 0.95), (0.2, 0.7), (0.3, 0.45)]:
    ax.add_patch(Rectangle((x[0] - r, x[1] - r), 2 * r, 2 * r, fill=False,
                           ec=COL["C"], lw=1.3, ls="--", alpha=a))
ax.text(0.66, 10.08, "C: local supports\nr = 0.1, 0.2, 0.3", color=INK, fontsize=8, ha="right")
for b, c in [(T.mu_N, COL["N"]), (REC_A, COL["O"])]:
    ax.annotate("", xy=(x[0], x[1]), xytext=(b[0], b[1]),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
ax.plot(*x[:2], "*", ms=14, c=INK, mec="white", zorder=5)
ax.text(x[0] + 0.02, x[1] + 0.05, f"today's part $x$\n$f(x)={T.f(x)[0]:.1f}$", fontsize=8, color=INK)
ax.annotate("chronic +0.5 kN bias:\nroutine ≠ good", xy=(-0.12, 10.35), xytext=(-0.78, 11.0),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax.legend(loc="lower left", fontsize=7.5, markerscale=2.5)

# (b) x1-x3 plane (x2 = 10): two setups for good parts
ax = axs[1]
fixed = x.copy(); fixed[1] = 10.0
contour_panel(ax, X1, np.linspace(-0.2, 0.8, 300), fixed, 0, 2,
              "(b) locator–compensation plane  ($x_2=10$)", "$x_1$ locator offset [mm]", "$x_3$ compensation")
ax.axvspan(T.STOP, 0.8, color=GRID, alpha=0.6, lw=0, zorder=0)
idxB = np.where(T.rec_O == 1)[0][:300]
ax.scatter(T.B_O[idxA, 0], T.B_O[idxA, 2], s=8, c=COL["O"], alpha=0.5, lw=0, marker="o", label="O: setup A")
ax.scatter(T.B_O[idxB, 0], T.B_O[idxB, 2], s=10, c=COL["B"], alpha=0.5, lw=0, marker="^", label="O: setup B")
for b, c in [(REC_A, COL["O"]), (REC_B, COL["B"])]:
    ax.annotate("", xy=(x[0], x[2]), xytext=(b[0], b[2]), arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
ax.plot(x[0], x[2], "*", ms=14, c=INK, mec="white", zorder=5)
ax.text(x[0] + 0.02, x[2] + 0.03, "$x$", fontsize=9, color=INK)
ax.text(-0.78, 0.74, "compensation only acts\nwhen $x_1<0$ (gate σ(−10$x_1$))", fontsize=8, color=INK2, va="top")
ax.text(0.78, -0.17, "bold line: f = 0 (target)", fontsize=8, color=INK, ha="right")
ax.legend(loc="center right", fontsize=7.5, markerscale=2.5)
fig.suptitle("Fig. 1  Three reference distributions around the same observation, with IG paths (arrows)",
             fontsize=10, color=INK, y=1.02)
save(fig, "fig1_input_space")

# =====================================================================
# Fig 2: who-says-what table (method x feature heatmap)
# =====================================================================
U = rng.normal(0, 0.1, (4000, 4))
C_mean = lambda Z, r: Z.mean(0) / (r / np.sqrt(3))   # direction (one-sided response)
C_std = lambda Z, r: Z.std(0) / (r / np.sqrt(3))     # leverage per unit move
rows = [
    ("Gradient", T.grad(x)[0]),
    ("SmoothGrad (σ=0.1)", T.grad(x + U).mean(0)),
    ("Gradient × Input", T.grad(x)[0] * x),
    ("IG, zero baseline", T.ig(x, np.zeros((1, 4)))[0]),
    ("IG, hist.-mean baseline", T.ig(x, T.mu_N[None])[0]),
    ("Expected Gradients (pooled)", T.Z_pool.mean(0)),
    ("IG² (GradPath, simplified)", T.A_IG2),
    ("N  mean  $m_N$", T.Z_N.mean(0)),
    ("N  std  $\\sqrt{v_N}$", T.Z_N.std(0)),
    ("C  std  $s_C$, r=0.01", C_std(T.Z_C_store[0.01], 0.01)),
    (f"C  std  $s_C$, r={R_BIG}", C_std(T.Z_C_store[R_BIG], R_BIG)),
    (f"C  mean  $m_C$, r={R_BIG}", C_mean(T.Z_C_store[R_BIG], R_BIG)),
    ("O  mean  $m_O$", T.Z_O.mean(0)),
    ("O  std  $\\sqrt{v_O}$", T.Z_O.std(0)),
]
verdict = ["misses cause $x_1$ (past the stop)", "partly recovers $x_1$ (noise reaches stop)",
           "unit artefact: force = 10.5", "unit artefact: force = 10.5",
           "= N mean; no spread, no bias", "blend of N and O: answers neither",
           "steepest path to good: force first, half of $x_1$",
           "what changed vs routine: $x_1$", "spread of routine contrast",
           "locally only force responds", "$x_1$ revives once r reaches the stop",
           "one-sided: lowering $x_1$ helps",
           "vs good: $x_1$ + force bias + $x_3$", "$x_3$ bimodal (two setups)"]
M = np.array([r[1] for r in rows])
norm = M / np.maximum(np.abs(M).max(1, keepdims=True), 1e-9)
fig, ax = plt.subplots(figsize=(8.6, 6.2))
ax.imshow(norm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(norm[i, j]) > 0.6 else INK)
    ax.text(4.0, i, verdict[i], va="center", fontsize=8, color=INK2)
ax.axhline(6.5, color=INK, lw=1.5)
ax.set_xticks(range(4)); ax.set_xticklabels(FEAT)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(-0.5, 6.6)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.annotate("Single-reference\nmethods", xy=(-2.9, 3.0), xycoords="data", fontsize=8.5,
            rotation=90, va="center", ha="center", color=INK2, annotation_clip=False)
ax.annotate("Three-reference\n(ours)", xy=(-2.9, 10.0), xycoords="data", fontsize=8.5,
            rotation=90, va="center", ha="center", color=INK2, annotation_clip=False)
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
ax.text(0.2, T.Z_N.mean(0)[0] - 0.05,
        f"mean {T.Z_N.mean(0)[0]:.2f} vs {ig_mu[0]:.2f}\nbut ±{T.Z_N.std(0)[0]:.2f} spread",
        fontsize=8, color=INK, va="top")
ax.text(3, 0.12, f"{(x[3] - T.mu_N[3]) / T.sd_N[3]:.0f}σ anomaly,\nzero attribution",
        fontsize=8, color=INK2, ha="center")

# (b) the mean gap stays small; the spread grows with the routine spread of x1
ax = axs[1]
scales = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
gap, spread = [], []
for s in scales:
    BN = T.mu_N + np.array([s, 0.2, 0.05, 0.5]) * rng.standard_normal((3000, 4))
    Z = T.ig(x, BN)
    gap.append(abs(Z.mean(0)[0] - ig_mu[0])); spread.append(Z.std(0)[0])
ax.plot(scales, spread, "-o", c=COL["N"], lw=2, ms=6, label="std of $Z_{N,1}$ (only N reports)")
ax.plot(scales, gap, "-s", c=INK2, lw=2, ms=6, label="|$m_{N,1}$ − IG$_1$($\\mu_N$)|")
ax.axvline(T.sd_N[0], color=GRID, lw=1)
ax.text(T.sd_N[0] + 0.004, 0.98, "toy setting", fontsize=8, color=INK2, rotation=90, va="top",
        transform=ax.get_xaxis_transform())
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
rs = np.array(T.R_C)                       # same draws as the tables in toy_example.py
Sx = np.array([C_std(T.Z_C_store[r], r) for r in rs])
Mx = np.array([C_mean(T.Z_C_store[r], r) for r in rs])
dy = [0.0, 0.05, 0.02]                      # label nudges so end labels do not overlap
for j, (mk, ls) in enumerate([("o", "-"), ("s", "--"), ("^", ":")]):
    ax.plot(rs, Sx[:, j], ls, marker=mk, ms=4, c=[COL["C"], INK, INK2][j], lw=2)
    ax.text(rs[-1] * 1.12, Sx[-1, j] + dy[j], FEAT[j] + " (std)", va="center", fontsize=8, color=INK)
ax.plot(rs, Mx[:, 0], "-", c=COL["C"], lw=1.2, alpha=0.7)
ax.fill_between(rs, 0, Mx[:, 0], color=COL["C"], alpha=0.12, lw=0)
ax.text(rs[-1] * 1.12, Mx[-1, 0] - 0.26, FEAT[0] + " (mean)", va="center", fontsize=8, color=COL["C"])
ax.set_xscale("log")
k = np.argmax(Sx[:, 0] > Sx[:, 1]); d0, d1 = Sx[k-1, 0] - Sx[k-1, 1], Sx[k, 0] - Sx[k, 1]
cross = np.exp(np.log(rs[k-1]) + (np.log(rs[k]) - np.log(rs[k-1])) * (-d0) / (d1 - d0))
ax.axvline(cross, color=INK2, lw=0.8, ls=":")
ax.text(cross * 1.12, 0.0, f"rank reversal\nr ≈ {cross:.2f}", fontsize=8, color=INK2, ha="left", va="bottom")
ax.axvline(x[0] - T.STOP, color=COL["C"], lw=0.8, ls="--", alpha=0.6)
ax.text((x[0] - T.STOP) / 1.1, 1.3, "box reaches\nthe stop", fontsize=8, color=COL["C"], ha="right", va="top")
ax.set_xlim(0.003, 5)
ax.text(0.02, 0.96, "r→0: $s_C$→|∂f/∂x$_i$|, $m_C$→0\n(gradient view)", fontsize=8, color=INK2,
        transform=ax.transAxes, va="top")
ax.set(xlabel="local radius r", ylabel="per unit move:  std $s_{C,i}$,  mean $m_{C,i}$")
ax.set_xlim(0.007, 6)
ax.set_title("(a) C: responsiveness depends on scale", loc="left")

ax = axs[1]
A_, B_ = T.rec_O == 0, T.rec_O == 1
ax.scatter(T.Z_O[A_, 0], T.Z_O[A_, 2], s=6, c=COL["O"], alpha=0.4, lw=0, marker="o", label="good parts, setup A")
ax.scatter(T.Z_O[B_, 0], T.Z_O[B_, 2], s=8, c=COL["B"], alpha=0.4, lw=0, marker="^", label="good parts, setup B")
m = T.Z_O.mean(0)
ax.plot(m[0], m[2], "X", ms=8, c=INK, mec="white", ls="none", label="O mean (Expected-IG view)")
c13 = np.mean(T.Z_O[:, 0] + T.Z_O[:, 2])
xx = np.linspace(0.3, 1.9, 10)
ax.plot(xx, c13 - xx, c=INK2, lw=1, ls="--")
ax.text(0.33, -0.62, "$Z_1+Z_3\\approx$ const", fontsize=8, color=INK2)
r_ = np.corrcoef(T.Z_O[:, 0], T.Z_O[:, 2])[0, 1]
ax.text(0.03, 0.05, f"corr = {r_:.2f}", transform=ax.transAxes, fontsize=8.5, color=INK)
ax.set(xlabel="$Z_{O,1}$ (locator)", ylabel="$Z_{O,3}$ (compensation)")
ax.set_title("(b) O: two setups, one trade-off", loc="left")
ax.legend(loc="upper right", fontsize=7.5)

ax = axs[2]
C = np.cov(T.Z_O[:, :3].T)
vals = [np.trace(C), C.sum()]
ax.bar([0, 1], vals, width=0.55, color=[COL["O"], INK2])
for i, v in enumerate(vals):
    ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Σ$_i$ Var($Z_{O,i}$)", "$\\mathbf{1}^\\top C_O \\mathbf{1}$\n= Var f($B_O$)"])
ax.set_ylabel("variance")
ax.set_title("(c) negative covariance\n     cancels the variance", loc="left")
save(fig, "fig4_local_and_opposing")
# =====================================================================
# Fig 6: why C's locator attribution switches on at r = x1 - STOP
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
fig.subplots_adjust(wspace=0.25)
ax = axs[0]
XR = 0.98
X1 = np.linspace(-0.05, XR, 400)
ax.axvspan(T.STOP, XR, color=GRID, alpha=0.6, lw=0, zorder=0)
ax.text(-0.04, 1.08, "linear: part follows\nlocator, ∂g/∂x$_1$ ≈ 3", fontsize=8, color=INK2, ha="left", va="top")
ax.text(0.6, 1.08, "flat: part on the stop,  ∂g/∂x$_1$ ≈ 0", fontsize=8, color=INK2, ha="center", va="top")
ax.plot(X1, T.g_stop(X1), c=INK, lw=1.6)
ax.text(-0.03, -0.02, "$g(x_1)$", fontsize=9, color=INK)
for xv, lab, c in [(T.STOP, "stop\n0.2", INK2), (x[0], "today\n0.35", INK)]:
    ax.axvline(xv, color=c, lw=0.8, ls=":")
    ax.text(xv, -1.06, lab, fontsize=8, color=c, ha="center", va="bottom")
gx = T.g_stop(np.array([x[0]]))[0]
# example path 1: b1 = 0.10 (crosses the linear zone)
b1 = 0.10; gb = T.g_stop(np.array([b1]))[0]
seg = np.linspace(b1, x[0], 100)
ax.plot(seg, T.g_stop(seg), c=COL["C"], lw=4, alpha=0.3, solid_capstyle="butt")
act = seg[seg < T.STOP]
ax.plot(act, T.g_stop(act), c=COL["C"], lw=4, solid_capstyle="butt")
ax.plot(b1, gb, "o", c=COL["C"], ms=6, zorder=5)
ax.text(0.115, 0.18, "path from $b_1$=0.10:\nonly 0.10→0.20 contributes", fontsize=8, color=COL["C"], va="top")
ax.annotate("", xy=(0.45, gx), xytext=(0.45, gb), arrowprops=dict(arrowstyle="<->", color=COL["C"], lw=1.2))
ax.plot([b1, 0.45], [gb, gb], c=COL["C"], lw=0.6, ls="--")
ax.text(0.46, (gx + gb) / 2, f"$Z_1$ ≈ g(0.35) − g(0.10) = {gx - gb:.2f}", fontsize=8, color=COL["C"], va="center")
# example path 2: b1 = 0.27 (flat all the way)
b2 = 0.27
ax.plot(b2, T.g_stop(np.array([b2]))[0], "o", c=INK2, ms=6, zorder=5)
ax.annotate("path from $b_1$=0.27:\nflat all the way, $Z_1$ ≈ 0", xy=(0.3, 0.6), xytext=(0.62, 0.8),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
# C boxes
ax.text(-0.04, -0.2, "C boxes $[x_1-r,\\ x_1+r]$  (thick = below the stop)", fontsize=8, color=INK2)
for k, (r, txt) in enumerate([(0.10, "r = 0.10: all beyond the stop"),
                              (0.15, "r = 0.15: edge reaches the stop"),
                              (0.30, "r = 0.30: part in linear zone")]):
    yy = -0.35 - 0.2 * k
    lo, hi = x[0] - r, x[0] + r
    ax.plot([lo, hi], [yy, yy], c=COL["C"], lw=1.4, alpha=0.5)
    if lo < T.STOP:
        ax.plot([lo, T.STOP], [yy, yy], c=COL["C"], lw=4)
    ax.plot([lo, hi], [yy, yy], "|", c=COL["C"], ms=8)
    ax.text(hi + 0.015, yy, txt, fontsize=7.5, color=INK, va="center")
ax.set_xlim(-0.05, XR); ax.set_ylim(-1.08, 1.12)
ax.set(xlabel="$x_1$ locator offset [mm]", ylabel="locator term $g(x_1)$")
ax.set_title("(a) Only path stretches below the stop carry attribution", loc="left")

ax = axs[1]
bb = np.linspace(-0.2, 0.9, 300)
for r, c, mk in [(0.50, COL["B"], "^"), (0.30, COL["C"], "o"), (0.10, INK2, "o")]:
    B, Z = T.B_C_store[r], T.Z_C_store[r]
    idx = rng.choice(len(B), 700, replace=False)
    ax.scatter(B[idx, 0], Z[idx, 0], s=7, c=c, alpha=0.5, lw=0, marker=mk,
               label=f"r = {r:.2f}  (s$_C$={C_std(Z, r)[0]:.2f}, m$_C$={C_mean(Z, r)[0]:.2f})")
ax.plot(bb, gx - T.g_stop(bb), c=INK, lw=1.3, ls="--", label="g(0.35) − g($b_1$)")
for xv, lab, c in [(T.STOP, "stop", INK2), (x[0], "today", INK)]:
    ax.axvline(xv, color=c, lw=0.8, ls=":")
    ax.text(xv + 0.01, -0.2, lab, fontsize=8, color=c)
ax.axhline(0, color=GRID, lw=1, zorder=0)
ax.set_xlim(-0.2, 0.9); ax.set_ylim(-0.25, 1.55)
ax.set(xlabel="baseline locator value $b_1$ [mm]", ylabel="attribution $Z_{C,1}$")
ax.set_title("(b) Each C sample: non-zero only if $b_1$ < 0.2", loc="left")
ax.legend(loc="upper right", fontsize=7.5, markerscale=2)
save(fig, "fig6_C_paths")
print("saved figures to", OUT)
