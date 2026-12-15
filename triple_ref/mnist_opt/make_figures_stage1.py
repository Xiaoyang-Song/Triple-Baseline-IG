"""Stage-1 figures: (M1) what each knowledge does to a faulted digit; (M2) situation x rule matrix."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from ops import *

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ctx = Ctx(); d = ctx.d
te = torch.nonzero(d["split"] == 2)[:, 0]
bd = torch.load("results/budgets.pt", weights_only=True)
g = torch.Generator(device=DEV); g.manual_seed(1)
Bte = (BETA[0] + (BETA[1] - BETA[0]) * torch.rand(len(te), generator=g, device=DEV)) * bd["cref"].to(DEV)[te]
reach = bd["reach"].to(DEV)[te]
env = BatchEnv(ctx, True)
RULES = [("GD", 0), ("N", 1), ("O", 2), ("C 0.1", 3)]
outs = {}
for nm, ai in RULES:
    env.reset(te, B=Bte)
    while not env.done.all():
        env.step(torch.full((len(te),), ai, device=DEV, dtype=torch.long))
    s = env.summary()
    with torch.no_grad():
        pj = ctx.judge(env.x).argmax(1); pm = ctx.model(env.x).argmax(1)
    outs[nm] = dict(x=env.x.clone(), sem=s["semantic"], tgt=s["target"], cost=env.cost(env.x), pj=pj, pm=pm)
# pick per situation a reachable part where the situation's own reference succeeds and GD fixes only the classifier
OWN = {0: "N", 1: "N", 2: "O", 3: "C 0.1"}
sit = d["sit"][te]
pick = []
for k in range(4):
    if k < 3:
        c = reach & (sit == k) & outs[OWN[k]]["sem"] & outs["GD"]["tgt"] & ~outs["GD"]["sem"]
    else:
        c = reach & (sit == k) & outs[OWN[k]]["sem"] & ~outs["N"]["sem"]
    if k == 1:
        c = c & ~outs["O"]["sem"]
    if k == 2:
        c = c & ~outs["N"]["sem"]
    pick.append(int(torch.nonzero(c)[0, 0]))
with torch.no_grad():
    pm0 = ctx.model(env.x0).argmax(1); pj0 = ctx.judge(env.x0).argmax(1)
cols = ["clean", "faulted input", "a history capture", "nearest exemplar", "GD", "N", "O", "C 0.1"]
fig, axs = plt.subplots(4, 8, figsize=(13, 7.4), gridspec_kw=dict(wspace=0.08, hspace=0.42))
for r, i in enumerate(pick):
    j = te[i]
    near = (ctx.db[d["ex"][j]] - d["x0"][j]).abs().flatten(1).sum(1).argmin()
    ims = [d["xc"][j], d["x0"][j], d["views"][j, 1], ctx.db[d["ex"][j][near]]] + [outs[n]["x"][i] for n, _ in RULES]
    for c, im in enumerate(ims):
        ax = axs[r, c]
        ax.imshow(im[0].cpu().numpy(), cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#ccc")
        if r == 0:
            ax.set_title(cols[c], fontsize=8.5)
        if c == 1:
            ax.set_xlabel(f"model {int(pm0[i])}, judge {int(pj0[i])}", fontsize=7.5, color="#b22")
        if c >= 4:
            o = outs[RULES[c - 4][0]]
            ok = bool(o["sem"][i]); col = "#0a7" if ok else ("#d80" if bool(o["tgt"][i]) else "#b22")
            ax.set_xlabel(f"model {int(o['pm'][i])}, judge {int(o['pj'][i])}\ncost {o['cost'][i]:.1f} / {Bte[i]:.1f}", fontsize=7.5, color=col)
            for sp in ax.spines.values():
                sp.set_color(col); sp.set_linewidth(2)
    axs[r, 0].set_ylabel(f"{SITUATIONS[int(sit[i])]}\n(true {int(d['y'][j])})", fontsize=8.5)
fig.text(0.5, 0.035, "Frame colour: green = repaired (model and judge read the true class); orange = model fixed but judge not "
         "(non-semantic edit); red = not repaired. Cost = L1 change / budget.", ha="center", fontsize=8, color="#444")
fig.savefig("figs/figM1_examples.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM1_examples.pdf", bbox_inches="tight")
json.dump(dict(pick=[int(te[i]) for i in pick]), open("results/figM1_pick.json", "w"))
print("ok")

# ------------------------------------------------------------------ fig M2: situation x rule (semantic success), target vs semantic
R = np.load("results/stage1_split2.npz")
rm = reach.cpu().numpy(); st = R["_sit"]
rows = [("always_GD", "GD"), ("GD_sparse", "GD sparse (top-|grad|)"), ("always_N", "N"), ("always_O", "O"),
        ("always_C_0.1", "C 0.1"), ("always_C_0.3", "C 0.3"), ("always_C_0.5", "C 0.5"),
        ("O_then_N_then_C_on_stall", "O, then N, then C on stall"), ("greedy_over_all_knowledge", "greedy over all knowledge")]
M = np.array([[R[k][1][rm & (st == s)].mean() for s in range(4)] for k, _ in rows])
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(wspace=0.12, width_ratios=[1.45, 1]))
ax = axs[0]
ax.imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
for i in range(len(rows)):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.6 else "black")
own = {0: [2, 3], 1: [2], 2: [3], 3: [4]}
for j, ii in own.items():
    for i in ii:
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#d62728", lw=2))
ax.set_xticks(range(4)); ax.set_xticklabels(["sudden\nfault", "sudden fault,\nnew scanner", "persistent\nfault", "attacked\ninput"], fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], fontsize=8)
ax.set_title("Repair success (model AND judge read the true class)", fontsize=9.5)
ax = axs[1]
sel = [("always_GD", "GD"), ("GD_sparse", "GD sparse"), ("always_C_0.1", "C 0.1"), ("always_N", "N"), ("always_O", "O")]
tg = [R[k][0][rm].mean() for k, _ in sel]; sm = [R[k][1][rm].mean() for k, _ in sel]
x = np.arange(len(sel))
ax.bar(x - 0.2, tg, 0.4, color="#bbb", label="model reads the true class")
ax.bar(x + 0.2, sm, 0.4, color="#0a7", label="... and the judge agrees")
for i in range(len(sel)):
    ax.text(x[i] - 0.2, tg[i] + 0.01, f"{tg[i]:.2f}", ha="center", fontsize=7); ax.text(x[i] + 0.2, sm[i] + 0.01, f"{sm[i]:.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels([s[1] for s in sel], fontsize=8); ax.set_ylim(0, 1.1)
ax.set_title("Fixing the model vs fixing the meaning", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.savefig("figs/figM2_matrix.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM2_matrix.pdf", bbox_inches="tight")
json.dump(dict(matrix={r[1]: M[i].tolist() for i, r in enumerate(rows)},
               target_vs_semantic={s[1]: [float(tg[i]), float(sm[i])] for i, s in enumerate(sel)},
               cost_ratio={r[1]: float(np.median(R[r[0]][2][rm & (R[r[0]][1] > 0)])) for r in rows},
               n_reach=int(rm.sum()), n=int(len(rm)),
               per_sit_n=[int((rm & (st == s)).sum()) for s in range(4)]), open("results/stage1_summary.json", "w"), indent=1)
print("ok2")
