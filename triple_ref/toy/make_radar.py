"""Radar contrast on x1..x3 (x4 = 0 for every method and is omitted).

Top row (references, each answering its own question), in the order N, O, C, C-sweep:
    N, O and C (r = 0.5): mean attribution (filled) and its std (dashed).
    C across radii: std per unit move for several r; radii before the box reaches the stop
    (r <= x1 - 0.2 = 0.15) in grey, after it in orange, so the jump at r = 0.15 is visible.
Bottom row: each baseline method (grey) and the reference answer it reproduces (dashed):
    gradient      -> C at r -> 0           (exact correspondence)
    SmoothGrad(s) -> C at r = s * sqrt(3)  (uniform box with the same std as the Gaussian)
    other methods -> nearest of N / O / C(all radii), drawn only if within 20 %, else "no match".

One linear radial scale in attribution units for all panels; values beyond RMAX are clipped and
labelled. Radii are |value|; a hollow vertex marks a negative signed value.
"""
import contextlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

with contextlib.redirect_stdout(io.StringIO()):
    import toy_example as T

OUT = os.path.dirname(os.path.abspath(__file__))
COL = {"N": "#257de0", "C": "#f47230", "O": "#00a37a", "gray": "#5b6573"}
INK, INK2, GRID = "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
AX = ["locator $x_1$", "force $x_2$", "comp. $x_3$"]
K = 3
RMAX = 1.6
R_SHOW = 0.5
R_JUMP = 0.15                                             # x1 - STOP: box first reaches the stop
R_SWEEP = [(0.1, "#9a9a9a", "before"), (0.2, "#f9a25e", "after"), (0.3, "#b8460b", "after")]
SIG = 0.1                                                 # SmoothGrad noise level
x = T.x
rng = np.random.default_rng(2)

sc = lambda r: r / np.sqrt(3)
C_std = lambda r: T.Z_C_store[r].std(0)[:K] / sc(r)
C_mean = lambda r: T.Z_C_store[r].mean(0)[:K] / sc(r)
m_N, s_N = T.Z_N.mean(0)[:K], T.Z_N.std(0)[:K]
m_O, s_O = T.Z_O.mean(0)[:K], T.Z_O.std(0)[:K]

# C at exactly r = sigma * sqrt(3), the box matching SmoothGrad's noise std
r_sg = SIG * np.sqrt(3)
Ub = np.random.default_rng(3).uniform(-1, 1, (4000, 4))
C_sg = T.ig(x, x + r_sg * Ub).std(0)[:K] / sc(r_sg)

U = rng.normal(0, SIG, (4000, 4))
rel = lambda v, ref: np.linalg.norm(np.abs(v) - np.abs(ref)) / np.linalg.norm(ref)

# (title, signed attribution, fixed counterpart or None, one-line reason)
single = [
    ("Gradient", T.grad(x)[0], ("= C at r → 0", C_std(0.01)), "misses the locator (flat region)"),
    (f"SmoothGrad (σ = {SIG:g})", T.grad(x + U).mean(0),
     (f"= C at r = σ√3 ≈ {r_sg:.2f}", C_sg), "C at a radius it does not report"),
    ("Gradient × Input", T.grad(x)[0] * x, None, "force 10.5: unit artefact"),
    ("IG, zero baseline", T.ig(x, np.zeros((1, 4)))[0], None, "force 10.5: baseline artefact"),
    ("IG, hist.-mean baseline", T.ig(x, T.mu_N[None])[0], None, "no spread; blind to force bias"),
    ("Expected Gradients (mean)", T.Z_pool.mean(0), None, "halfway between N and O"),
    ("IG² (GradPath, simpl.)", T.A_IG2, None, "steepest path: force first"),
]
single = [(t, v[:K], fx, why) for t, v, fx, why in single]

REFS = [("N mean", m_N, COL["N"]), ("O mean", m_O, COL["O"]),
        ("O vs setup A", T.Z_O[T.rec_O == 0].mean(0)[:K], COL["O"]),
        ("O vs setup B", T.Z_O[T.rec_O == 1].mean(0)[:K], COL["O"])]
REFS += [(f"C, r = {r:g}", C_std(r), COL["C"]) for r in T.R_C]
MATCH_TOL = 0.2


def closest(v):
    return min(((rel(v, rv), n, rv, c) for n, rv, c in REFS), key=lambda t: t[0])



ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
close = lambda v: np.r_[v, v[:1]]
ANG = close(ang)
O_SET = [("vs A", "#00a37a", T.rec_O == 0), ("vs B", "#8e5bd6", T.rec_O == 1)]


def base(ax, name, question, rmax=RMAX, ticks=(0.5, 1.0, 1.5), name_color=INK):
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_ylim(0, rmax)
    ax.set_yticks(ticks); ax.set_yticklabels([str(t) for t in ticks], fontsize=6, color="#9ca3af")
    ax.set_rlabel_position(180)                           # empty gap between force and comp.
    ax.set_xticks(ang); ax.set_xticklabels(AX, fontsize=8, color="#374151")
    ax.tick_params(axis="x", pad=2)
    ax.grid(color=GRID, lw=0.8)
    ax.spines["polar"].set_color("#d1d5db"); ax.spines["polar"].set_linewidth(0.9)
    ax.set_facecolor("white")
    ax.text(0.5, 1.33, name, transform=ax.transAxes, ha="center", fontsize=10, fontweight="bold", color=name_color)
    if question:
        ax.text(0.5, 1.21, question, transform=ax.transAxes, ha="center", fontsize=8.3, style="italic", color=INK2)


def shape(ax, v, color, lw=2, ls="-", fill=0.0, z=3, markers=True, rmax=RMAX):
    a = np.abs(v)
    r = np.minimum(a, rmax)
    if fill:
        ax.fill(ANG, close(r), color=color, alpha=fill, lw=0, zorder=z - 1)
    ax.plot(ANG, close(r), color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="round",
            dash_capstyle="round", solid_capstyle="round")
    if markers:
        for th, ri, vi in zip(ang, r, v):
            if abs(vi) >= 0.01:
                ax.plot(th, ri, "o", ms=4.8, zorder=z + 1, mec=color, mew=1.4,
                        mfc="white" if vi < 0 else color)
    for th, ai in zip(ang, a):
        if ai > rmax:
            ax.plot(th, rmax, marker=(3, 0, -np.degrees(th)), ms=7, color=color, zorder=z + 2, clip_on=False)
            ax.annotate(f"{ai:.1f} ▸ off scale", (th, rmax * 0.62), fontsize=7, color=color, ha="center",
                        va="center", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.7))


def tip_label(ax, text, r, color):
    ax.annotate(text, (0, r), xytext=(-7, 0), textcoords="offset points", fontsize=7.5, color=color,
                fontweight="bold", va="center", ha="right", zorder=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def lines_below(ax, rows, y0=-0.17, dy=0.078):
    for n, (t, c, w) in enumerate(rows):
        ax.text(0.5, y0 - dy * n, t, transform=ax.transAxes, ha="center", fontsize=7.9,
                color=c, fontweight=w)


fmt = lambda v: "  ".join(f"{a:+.2f}" if abs(a) >= 0.005 else "0" for a in v)

fig = plt.figure(figsize=(19.5, 10.4), facecolor="white")
gs = fig.add_gridspec(2, 7, left=0.025, right=0.985, top=0.84, bottom=0.13, wspace=0.55, hspace=1.3)
top_axes, bot_axes = [], []

# ============================== top row: N, O, C, C across radii
# N
ax = fig.add_subplot(gs[0, 0], projection="polar"); top_axes.append(ax)
base(ax, "N · historical", "what changed vs routine?", name_color=COL["N"])
shape(ax, m_N, COL["N"], lw=3, fill=0.25); shape(ax, s_N, COL["N"], lw=1.4, ls="--", markers=False)
tip_label(ax, f"mean {m_N[0]:.2f}", m_N[0], COL["N"])
lines_below(ax, [("mean  " + fmt(m_N), COL["N"], "normal"), ("std     " + fmt(s_N), INK2, "normal"),
                 ("→ locator only: today's fault", COL["N"], "bold")])

# O, split by setup
ax = fig.add_subplot(gs[0, 1], projection="polar"); top_axes.append(ax)
base(ax, "O · good parts, by setup", "what separates x from good?", name_color=COL["O"])
rows = []
for j, (lab, cc, sel) in enumerate(O_SET):
    mm, ss = T.Z_O[sel].mean(0)[:K], T.Z_O[sel].std(0)[:K]
    z = 5 if j == 0 else 3                                # A drawn on top of the larger B shape
    shape(ax, mm, cc, lw=2.4, fill=0.2, z=z); shape(ax, ss, cc, lw=1.3, ls="--", markers=False, z=z)
    tip_label(ax, lab, abs(mm[0]), cc)
    rows += [(f"{lab}   mean  " + fmt(mm), cc, "normal"), (f"{lab}   std     " + fmt(ss), INK2, "normal")]
rows.append(("→ force +0.50 vs both; B trades locator for comp.", INK, "bold"))
lines_below(ax, rows)

# C at r = 0.5
ax = fig.add_subplot(gs[0, 2], projection="polar"); top_axes.append(ax)
mC, sC = C_mean(R_SHOW), C_std(R_SHOW)
base(ax, f"C · local box, r = {R_SHOW}", "what responds if adjusted?", name_color=COL["C"])
shape(ax, mC, COL["C"], lw=3, fill=0.25); shape(ax, sC, COL["C"], lw=1.4, ls="--", markers=False)
tip_label(ax, f"mean {mC[0]:.2f}", mC[0], COL["C"])
lines_below(ax, [("mean (direction)  " + fmt(mC), COL["C"], "normal"),
                 ("std (leverage)     " + fmt(sC), INK2, "normal"),
                 ("→ locator and force both respond", COL["C"], "bold")])

# C before / after the stop
ax = fig.add_subplot(gs[0, 3], projection="polar"); top_axes.append(ax)
RZ = 1.1
base(ax, f"C · before vs after the stop", "how far must I move it?  (zoomed 0–1.1)", rmax=RZ, ticks=(0.5, 1.0),
     name_color=COL["C"])
for j, (r, c, _) in enumerate(sorted(R_SWEEP, key=lambda t: -t[0])):   # longest first, short on top
    shape(ax, C_mean(r), c, lw=4.2 - 0.9 * (2 - j), z=5 + j, rmax=RZ)
    shape(ax, C_std(r), c, lw=1.5, ls="--", markers=False, z=3, rmax=RZ)
cax = ax.inset_axes([0.08, -0.46, 0.84, 0.2]); cax.axis("off")
cax.set_xlim(-1.3, len(R_SWEEP)); cax.set_ylim(-3, 0)
cax.add_patch(plt.Rectangle((1, -3), 2, 3.05, color="#fff1e6", lw=0, zorder=0))
for row, lab in enumerate(["r", "$x_1$ mean", "$x_1$ std"]):
    cax.text(-0.15, -row - 0.5, lab, ha="right", va="center", fontsize=7, color=INK2)
for k, (r, c, _) in enumerate(R_SWEEP):
    for row, t in enumerate([f"{r:g}", f"{C_mean(r)[0]:.2f}", f"{C_std(r)[0]:.2f}"]):
        cax.text(k + 0.5, -row - 0.5, t, ha="center", va="center", fontsize=8,
                 color=c if row else INK, fontweight="bold")
cax.plot([1, 1], [-3, 0.1], color=INK, lw=1.3)
cax.text(1, 0.22, f"stop reached at r = {R_JUMP:g}", ha="center", va="bottom", fontsize=7, color=INK)
lines_below(ax, [("grey: box short of the stop, locator ≈ silent", INK2, "normal"),
                 ("orange: box crosses it, locator jumps", COL["C"], "bold")], y0=-0.56)

# ---- key
ax = fig.add_subplot(gs[0, 4:]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
from matplotlib.patches import FancyBboxPatch
ax.add_patch(FancyBboxPatch((0.04, -0.04), 0.92, 1.04, boxstyle="round,pad=0.0,rounding_size=0.03",
                            transform=ax.transAxes, fc="white", ec="#e5e7eb", lw=1, zorder=0, clip_on=False))
def key_row(y, text, line=None, patch=None, marker=None):
    if patch is not None:
        ax.add_patch(plt.Rectangle((0.08, y - 0.025), 0.06, 0.05, transform=ax.transAxes, lw=0, **patch))
    if line is not None:
        ax.add_line(Line2D([0.08, 0.14], [y, y], transform=ax.transAxes, solid_capstyle="round", **line))
    if marker is not None:
        ax.add_line(Line2D([0.11], [y], transform=ax.transAxes, ls="none", **marker))
    ax.text(0.17, y, text, va="center", fontsize=8.3, color=INK, transform=ax.transAxes)

ax.text(0.08, 0.93, "HOW TO READ", fontsize=8, fontweight="bold", color=INK2, transform=ax.transAxes)
key_row(0.83, "mean attribution (C: the direction to move)", patch=dict(color=INK2, alpha=0.3))
key_row(0.83, "", line=dict(color=INK2, lw=2.4))
key_row(0.74, "std of attribution (N, O: spread over the reference; C: leverage)", line=dict(color=INK2, lw=1.4, ls="--"))
key_row(0.65, "baseline method (bottom row)", patch=dict(color=COL["gray"], alpha=0.25))
key_row(0.65, "", line=dict(color=COL["gray"], lw=2.4))
key_row(0.56, "hollow vertex: the signed value is negative (radius = |value|)",
        marker=dict(marker="o", ms=6, mfc="white", mec=INK, mew=1.4))
sw = [("N historical", COL["N"]), ("O vs setup A", "#00a37a"), ("O vs setup B", "#8e5bd6"), ("C local", COL["C"])]
for k, (lab, c) in enumerate(sw):
    xx = 0.08 + 0.22 * k
    ax.add_patch(FancyBboxPatch((xx, 0.43), 0.03, 0.04, boxstyle="round,pad=0,rounding_size=0.008",
                                transform=ax.transAxes, color=c, lw=0))
    ax.text(xx + 0.04, 0.45, lab, va="center", fontsize=8.3, color=INK, transform=ax.transAxes)
ax.plot([0.08, 0.92], [0.34, 0.34], color="#e5e7eb", lw=1, transform=ax.transAxes)
ax.text(0.08, 0.17,
        "Axes: $x_1$ locator, $x_2$ force, $x_3$ compensation ($x_4$ temperature is 0 for all).\n"
        f"Same linear scale in attribution units for every radar (rings 0.5 / 1.0 / 1.5),\n"
        f"except the zoomed C panel. Values above {RMAX} are marked off scale.\n"
        "Numbers under each radar are signed ($x_1$, $x_2$, $x_3$). C is per unit move: attribution / (r/√3).",
        fontsize=7.8, color=INK2, va="center", linespacing=1.5, transform=ax.transAxes)

# ============================== bottom row: baselines
for k, (title, v, fixed, why) in enumerate(single):
    ax = fig.add_subplot(gs[1, k], projection="polar"); bot_axes.append(ax)
    base(ax, title, None)
    shape(ax, v, COL["gray"], lw=2.4, fill=0.18, z=3)
    rows = [(fmt(v), INK2, "normal")]
    if fixed is not None:
        label, ref = fixed
        rows.append((f"{label}  ({rel(v, ref):.0%} off)", COL["C"], "bold"))
    else:
        err, name, ref, col = closest(v)
        if err < MATCH_TOL:
            shape(ax, ref, col, lw=1.6, ls="--", markers=False, z=6)
            rows.append((f"≈ {name}  ({err:.0%} off)", col, "bold"))
        else:
            rows.append(("no match", INK2, "bold"))
            if err < 1:
                rows.append((f"nearest: {name}, {err:.0%} off", INK2, "normal"))
    rows.append((why, INK2, "normal"))
    lines_below(ax, rows)

# ---- row bands with headers
fig.canvas.draw()
def band(axes, y_top_pad, y_bot_pad, header, sub, color):
    p0, p1 = axes[0].get_position(), axes[-1].get_position()
    y1, y0 = p0.y1 + y_top_pad, p0.y0 - y_bot_pad
    fig.patches.append(FancyBboxPatch((0.008, y0), 0.984, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=color, ec="none", zorder=-10))
    fig.text(0.018, y1 - 0.022, header, fontsize=11, fontweight="bold", color=INK, va="top")
    fig.text(0.018, y1 - 0.047, sub, fontsize=8.5, color=INK2, va="top")
band(top_axes, 0.135, 0.145, "Three references, one question each",
     "same part x; each reference answers a different question", "#f7f8fa")
band(bot_axes, 0.135, 0.115, "Baselines",
     "existing attribution methods: each gives one vector; the label says which reference answer, if any, it reproduces", "#f7f8fa")

fig.text(0.008, 0.985, "Attribution for the same part: three references answer three questions",
         fontsize=13, fontweight="bold", color=INK, va="top")
fig.text(0.008, 0.958, "each baseline reproduces at most one of them", fontsize=10,
         color=INK2, va="top")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig5_radar_fingerprints.{ext}"), dpi=200, bbox_inches="tight",
                facecolor="white")
print("saved fig5;  SmoothGrad vs C(r=sigma*sqrt3):", np.round(C_sg, 3))
