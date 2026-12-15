"""How the learned selector uses N, O and C on images: repair sequences, why each choice, how much it helps."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
from ops import *
from train_rl import AC

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ACOL = {"GD": "#555555", "N": "#1f77d4", "O": "#00a37a", "C 0.1": "#fbc08e", "C 0.3": "#f59a4c", "C 0.5": "#f07a1a"}
F = {n: i for i, n in enumerate(FEAT_NAMES)}
ctx = Ctx(); d = ctx.d
te = torch.nonzero(d["split"] == 2)[:, 0]
bd = torch.load("results/budgets.pt", weights_only=True)
g = torch.Generator(device=DEV); g.manual_seed(1)
Bte = (BETA[0] + (BETA[1] - BETA[0]) * torch.rand(len(te), generator=g, device=DEV)) * bd["cref"].to(DEV)[te]
reach = bd["reach"].to(DEV)[te]
sit = d["sit"][te].cpu().numpy()
net = AC().to(DEV); net.load_state_dict(torch.load("results/rl_ks_s0.pt", weights_only=True)); net.eval()
env = BatchEnv(ctx, True)
torch.manual_seed(7)
env.reset(te, B=Bte)
X, A, OB, L, ACT = [env.x.clone()], [], [], [env.L.clone()], []
while not env.done.all():
    act = ~env.done
    ob = env.obs()
    with torch.no_grad():
        a = net.pi(ob).argmax(1)
    env.step(a)
    X.append(env.x.clone()); A.append(a.clone()); OB.append(ob.clone()); L.append(env.L.clone()); ACT.append(act.clone())
s = env.summary()
sem = s["semantic"].cpu().numpy(); cost = env.cost(env.x).cpu().numpy(); Bn = Bte.cpu().numpy()
nsteps = torch.stack(ACT).sum(0).cpu().numpy()

# ------------------------------------------------------------------ counterfactual: one step of each knowledge from x0
CF = np.zeros((len(te), len(ACTIONS)))
for ai in range(len(ACTIONS)):
    torch.manual_seed(11)
    env.reset(te, B=Bte)
    env.step(torch.full((len(te),), ai, device=DEV, dtype=torch.long))
    CF[:, ai] = (1 - env.L / env.L0.clamp_min(1e-6)).cpu().numpy()
first = A[0].cpu().numpy()
rm = reach.cpu().numpy()

FIN = ["O", "N", "C 0.1", "GD"]
FS = np.zeros((len(te), len(FIN)))
for fi, nm in enumerate(FIN):
    torch.manual_seed(11)
    env.reset(te, B=Bte)
    t = 0
    while not env.done.all():
        ai = ACTIONS.index("O") if t == 0 else ACTIONS.index(nm)
        env.step(torch.full((len(te),), ai, device=DEV, dtype=torch.long)); t += 1
    FS[:, fi] = env.summary()["semantic"].cpu().numpy()

# ------------------------------------------------------------------ fig M6: repair sequences, one part per situation
MODAL = [np.bincount(first[rm & (sit == k)], minlength=len(ACTIONS)).argmax() for k in range(4)]
pick = []
for k in range(4):
    c = np.nonzero(rm & (sit == k) & (sem > 0) & (first == MODAL[k]) & (nsteps >= 2) & (nsteps <= 4))[0]
    if len(c) == 0:
        c = np.nonzero(rm & (sit == k) & (sem > 0) & (first == MODAL[k]))[0]
    # prefer a part that switches knowledge
    c = sorted(c, key=lambda i: -len(set(int(A[t][i]) for t in range(int(nsteps[i])))))
    pick.append(int(c[0]))
ncol = 7
fig, axs = plt.subplots(4, ncol, figsize=(12.5, 8.2), gridspec_kw=dict(wspace=0.1, hspace=0.55))
for r, i in enumerate(pick):
    j = te[i]; n = int(nsteps[i])
    for c in range(ncol):
        axs[r, c].axis("off")
    ax = axs[r, 0]; ax.axis("on"); ax.imshow(d["xc"][j][0].cpu(), cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("clean (unknown)", fontsize=7.5, color="#777")
    ax.set_ylabel(f"{SITUATIONS[sit[i]]}\ntrue {int(d['y'][j])}", fontsize=8.5)
    for t in range(min(n + 1, ncol - 2)):
        ax = axs[r, 1 + t]; ax.axis("on")
        ax.imshow(X[t][i][0].cpu(), cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        with torch.no_grad():
            pm = int(ctx.model(X[t][i:i + 1]).argmax()); pj = int(ctx.judge(X[t][i:i + 1]).argmax())
        lab = "input" if t == 0 else f"after {ACTIONS[int(A[t - 1][i])]}"
        col = "#333" if t == 0 else ACOL[ACTIONS[int(A[t - 1][i])]]
        ax.set_title(lab, fontsize=8, color=col, fontweight="bold" if t else None)
        info = f"model {pm} / judge {pj}"
        if t < n:
            o = OB[t][i]
            info += f"\nNg {o[F['N gap']]:+.2f} Og {o[F['O gap']]:+.2f} Cg {o[F['C gap']]:+.2f}"
        ax.set_xlabel(info, fontsize=6.6)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(col); sp.set_linewidth(1.5 if t else 0.6)
    ax = axs[r, ncol - 1]; ax.axis("on")
    dlt = (X[-1][i] - X[0][i])[0].cpu().numpy()
    ax.imshow(dlt, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("total edit", fontsize=8)
    ax.set_xlabel(f"cost {cost[i]:.1f} of {Bn[i]:.1f}", fontsize=7)
fig.text(0.5, 0.04, "Under each image: model and judge predictions, and the state the policy saw before choosing the next step: "
         "Ng / Og / Cg = completeness gap of N / O / C (share of the loss that the reference explains). Total edit: red = ink added, blue = removed.",
         ha="center", fontsize=7.5, color="#444", wrap=True)
fig.savefig("figs/figM6_trajectories.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM6_trajectories.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig M7: why
SHORT = ["sudden\nfault", "sudden fault,\nnew scanner", "persistent\nfault", "attacked\ninput"]
MK = ["o", "s", "^", "D"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.15, 1.05]))
ax = axs[0]
O0 = OB[0].cpu().numpy(); O1 = OB[1].cpu().numpy(); a1 = A[1].cpu().numpy(); act1 = ACT[1].cpu().numpy(); jr = np.random.default_rng(0)
for k in range(4):
    for a in np.unique(a1[act1 & (sit == k)]):
        mm = act1 & (sit == k) & (a1 == a)
        ax.scatter(O1[mm, F["N gap"]] + jr.normal(0, 0.03, mm.sum()), O1[mm, F["C gap"]] + jr.normal(0, 0.03, mm.sum()), s=13,
                   marker=MK[k], alpha=0.55, color=ACOL[ACTIONS[a]], edgecolor="none")
ax.set_xlabel("N gap after the opening O step"); ax.set_ylabel("C gap after the opening O step")
ax.set_title("Second choice vs the completeness gaps", fontsize=9.5)
hs = [plt.Line2D([], [], ls="", marker=MK[k], color="#777", label=SHORT[k].replace("\n", " ")) for k in range(4)]
hs += [plt.Line2D([], [], ls="", marker="o", color=ACOL[a], label=f"chose {a}") for a in ACTIONS if (a1[act1] == ACTIONS.index(a)).any()]
ax.legend(handles=hs, fontsize=6.8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.15))
ax = axs[1]
show = ["GD", "N", "O", "C 0.1", "C 0.5"]
w = 0.2
for jx, nm in enumerate(FIN):
    ax.bar(np.arange(4) + (jx - 1.5) * w, [FS[rm & (sit == k), jx].mean() for k in range(4)], w * 0.95, color=ACOL[nm],
           label=f"O, then {nm}" if nm != "O" else "O only")
for k in range(4):
    v = sem[rm & (sit == k)].mean()
    ax.plot([k - 2 * w, k + 2 * w], [v, v], color="#111", lw=1.6, label="selector" if k == 0 else None)
ax.set_xticks(range(4)); ax.set_xticklabels(SHORT, fontsize=8); ax.set_ylim(0, 1.05)
ax.set_ylabel("repair success (reachable test parts)")
ax.set_title("Which finisher after the opening O?", fontsize=9.5)
ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
agree = {}
for k in range(4):
    m = rm & (sit == k)
    agree[SITUATIONS[k]] = float(np.mean(CF[m, first[m]] >= CF[m].max(1) - 0.05))
ax = axs[2]
gain = np.zeros((4, len(ACTIONS)))
for t in range(len(A)):
    a = A[t].cpu().numpy(); act = ACT[t].cpu().numpy()
    dl = ((L[t] - L[t + 1]) / env.L0.clamp_min(1e-6)).cpu().numpy() if False else None
for t in range(len(A)):
    a = A[t].cpu().numpy(); act = ACT[t].cpu().numpy()
    dl = (L[t] - L[t + 1]).cpu().numpy() / np.maximum(L[0].cpu().numpy(), 1e-6)
    for k in range(4):
        m = act & (sit == k) & rm
        for ai in range(len(ACTIONS)):
            gain[k, ai] += dl[m & (a == ai)].sum()
gain /= np.array([max(1, (rm & (sit == k)).sum()) for k in range(4)])[:, None]
for jx, nm in enumerate(show):
    ax.bar(np.arange(4) + (jx - 2) * 0.16, gain[:, ACTIONS.index(nm)], 0.16 * 0.95, color=ACOL[nm], label=nm)
ax.set_xticks(range(4)); ax.set_xticklabels(SHORT, fontsize=8)
ax.set_ylabel("share of the initial loss removed, per part")
ax.set_title("Loss removed by each knowledge (selector's runs)", fontsize=9.5)
fig.savefig("figs/figM7_why.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figM7_why.pdf", bbox_inches="tight")
plt.close(fig)
json.dump(dict(pick=[int(te[i]) for i in pick], examples=[dict(sit=SITUATIONS[sit[i]], actions=[ACTIONS[int(A[t][i])] for t in range(int(nsteps[i]))],
                                                                   L=[float(L[t][i]) for t in range(int(nsteps[i]) + 1)], cost=float(cost[i]), B=float(Bn[i]),
                                                                   gaps=[dict(N=float(OB[t][i][F['N gap']]), O=float(OB[t][i][F['O gap']]), C=float(OB[t][i][F['C gap']]))
                                                                         for t in range(int(nsteps[i]))]) for i in pick],
               finisher_success={SITUATIONS[k]: {nm: float(FS[rm & (sit == k), fi].mean()) for fi, nm in enumerate(FIN)} for k in range(4)},
               counterfactual_first_step={SITUATIONS[k]: {a: float(CF[rm & (sit == k), ai].mean()) for ai, a in enumerate(ACTIONS)} for k in range(4)},
               first_pick_near_best=agree, first_pick_near_best_all=float(np.mean(CF[rm, first[rm]] >= CF[rm].max(1) - 0.05)),
               gain_share={SITUATIONS[k]: {a: float(gain[k, ai]) for ai, a in enumerate(ACTIONS)} for k in range(4)},
               gaps_first={SITUATIONS[k]: {n: float(np.median(O0[rm & (sit == k), F[n]])) for n in ["N gap", "O gap", "C gap", "N afford", "O afford"]} for k in range(4)}),
          open("results/stage2_traj.json", "w"), indent=1)
print("ok")
