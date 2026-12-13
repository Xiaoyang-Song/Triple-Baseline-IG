"""Radar 'fingerprints': which features each method points to (shape only, per-panel scaled)."""
import contextlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import toy_example as T

OUT = os.path.dirname(os.path.abspath(__file__))
COL = {"N": "#257de0", "C": "#f47230", "O": "#00b894", "gray": "#8a8a8a"}
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
AX = ["$x_1$\nlocator", "$x_2$\nforce", "$x_3$\ncomp.", "$x_4$\ntemp."]
x = T.x
rng = np.random.default_rng(2)

rms = lambda Z: np.sqrt((Z ** 2).mean(0))
S = lambda Z, r: np.sqrt((Z ** 2).mean(0)) / (r * np.sqrt(1 / 3))
U = rng.normal(0, 0.1, (4000, 4))

# (title, solid profile, dashed |mean| profile or None, colour, raw-value note)
ours = [
    ("N  historical\n'what changed vs routine?'", rms(T.Z_N), np.abs(T.Z_N.mean(0)), COL["N"]),
    ("C  local, r = 0.01\n'what responds right now?'", S(T.Z_C_store[0.01], 0.01), None, COL["C"]),
    ("C  local, r = 0.5\n'what responds if moved far?'", S(T.Z_C_store[0.5], 0.5), None, COL["C"]),
    ("O  opposing (good parts)\n'what separates x from good?'", rms(T.Z_O), np.abs(T.Z_O.mean(0)), COL["O"]),
]
single = [
    ("Gradient", np.abs(T.grad(x)[0])),
    ("SmoothGrad (σ = 0.1)", np.abs(T.grad(x + U).mean(0))),
    ("Gradient × Input", np.abs(T.grad(x)[0] * x)),
    ("IG, zero baseline", np.abs(T.ig(x, np.zeros((1, 4)))[0])),
    ("IG, hist.-mean baseline", np.abs(T.ig(x, T.mu_N[None])[0])),
    ("Expected Gradients\n(pooled; RMS)", rms(T.Z_pool)),
    ("IG² (GradPath,\nsimplified)", np.abs(T.A_IG2)),
]

ang = np.linspace(0, 2 * np.pi, 4, endpoint=False)
close = lambda v: np.r_[v, v[:1]]
ANG = close(ang)


def radar(ax, v, color, title, dashed=None, raw=None):
    scale = v.max()
    tr = lambda u: np.sqrt(np.clip(u / scale, 0, None))   # sqrt radial scale
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.sqrt([0.05, 0.25, 1.0]))
    ax.set_yticklabels(["5%", "25%", "100%"], fontsize=6.5, color="#9a9a9a")
    ax.set_rlabel_position(45)
    ax.set_xticks(ang); ax.set_xticklabels(AX, fontsize=8, color=INK)
    ax.tick_params(axis="x", pad=1)
    ax.grid(color="#dddddd", lw=0.7); ax.spines["polar"].set_color("#cccccc")
    ax.fill(ANG, close(tr(v)), color=color, alpha=0.28, lw=0)
    ax.plot(ANG, close(tr(v)), color=color, lw=2)
    if dashed is not None:
        ax.plot(ANG, close(tr(dashed)), color=INK, lw=1.2, ls="--")
    ax.set_title(title, pad=16, color=INK)
    ax.text(0.5, -0.2, "raw: " + "  ".join(f"{a:.2f}" for a in v), transform=ax.transAxes,
            ha="center", fontsize=7.5, color=INK2)


fig = plt.figure(figsize=(19, 7.4))
for k, (t, v, d, c) in enumerate(ours):
    ax = fig.add_subplot(2, 7, k + 1, projection="polar")
    radar(ax, v, c, t, dashed=d)
for k, (t, v) in enumerate(single):
    ax = fig.add_subplot(2, 7, 8 + k, projection="polar")
    radar(ax, v, COL["gray"], t)
fig.text(0.015, 0.73, "Three references\n(one question each)", fontsize=10, fontweight="bold",
         color=INK, rotation=90, va="center", ha="center")
fig.text(0.015, 0.28, "Single-answer\nmethods", fontsize=10, fontweight="bold",
         color=INK, rotation=90, va="center", ha="center")
# legend / reading key in the empty top-right slot
ax = fig.add_subplot(2, 7, (5, 7)); ax.axis("off")
ax.plot([0.05, 0.25], [0.78, 0.78], color=COL["O"], lw=2)
ax.fill_between([0.05, 0.25], 0.74, 0.82, color=COL["O"], alpha=0.28, lw=0)
ax.text(0.3, 0.78, "RMS magnitude  $\\sqrt{E[Z_i^2]}$\n(C panels: sensitivity $S_{C,i}(r)$)", va="center", fontsize=8.5)
ax.plot([0.05, 0.25], [0.56, 0.56], color=INK, lw=1.2, ls="--")
ax.text(0.3, 0.56, "|mean attribution|\ngap to solid = variability\nthat the mean hides", va="center", fontsize=8.5)
ax.text(0.05, 0.3, "Each radar scaled to its own max\n(square-root radius; rings = 5, 25, 100%):\ncompare shapes, not sizes.\nRaw values (x1, x2, x3, x4) below each.",
        fontsize=8, color=INK2, va="center")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.suptitle("Fig. 5  Attribution fingerprints for the same part: each reference points to a different feature set",
             fontsize=11, color=INK, y=0.995)
fig.subplots_adjust(left=0.05, right=0.98, top=0.86, bottom=0.07, wspace=0.45, hspace=0.75)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig5_radar_fingerprints.{ext}"), dpi=200, bbox_inches="tight")
print("saved fig5")
