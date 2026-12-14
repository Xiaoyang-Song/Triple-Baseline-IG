"""How the learned selector uses N, O and C: example trajectories, why each choice, how much it helps.
Runs the RL policy (+ knowledge state, seed 0) on the 600 test parts. Needs torch (run on the node).
"""
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import make_episodes, good_pool, stale_pool, TOL, cost, f
from env import Env, ACTIONS, ANAME, FEAT_NAMES

torch.set_num_threads(1)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ACOL = {"GD": "#555555", "N": "#1f77d4", "O": "#00a37a", "C 0.05": "#fbc08e", "C 0.2": "#f59a4c", "C 0.5": "#f07a1a"}
OBS, NA = len(FEAT_NAMES), len(ACTIONS)
from common import FAMILIES as SIT


class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, NA))
        self.v = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))


net = AC(); net.load_state_dict(torch.load("results/rl_ks_s0.pt", weights_only=True)); net.eval()
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2))
env = Env(dict(good=good, setup=setup, stale=stale), True)
eps = make_episodes(600, np.random.default_rng(0))
sit = np.array([e["fam"] for e in eps])
r = np.random.default_rng(123)
TR = []
for i, ep in enumerate(eps):
    ob = env.reset(ep, r)
    tr = dict(i=i, sit=int(sit[i]), x=[env.x.copy()], absf=[float(np.sqrt(env.F))], cost=[0.0], a=[], obs=[], evals=[0])
    while not env.done:
        with torch.no_grad():
            lg = net.pi(torch.as_tensor(ob)[None])[0].numpy()
        m = env.mask(); lg[~m] = -1e9
        a = int(lg.argmax())
        p = np.exp(lg - lg.max()); p /= p.sum()
        tr["obs"].append(ob.copy()); tr["a"].append(a); tr.setdefault("p", []).append(p)
        ob, _, _, _ = env.step(a)
        tr["x"].append(env.x.copy()); tr["absf"].append(float(np.sqrt(env.F)))
        tr["cost"].append(float(cost(env.x, ep["x0"], ep["c"])[0])); tr["evals"].append(env.ctr.n)
    tr["success"] = tr["absf"][-1] <= TOL
    TR.append(tr)


# ------------------------------------------------------------------ counterfactual: one step of every knowledge from x0
CF = np.full((len(eps), NA), np.nan)
for i, ep in enumerate(eps):
    for a in range(NA):
        env.reset(ep, np.random.default_rng(1000 + i))
        if env.done:
            break
        env.step(a)
        CF[i, a] = 1 - np.sqrt(env.F) / env.f0          # share of |f0| removed by that single step
first = np.array([t["a"][0] if t["a"] else -1 for t in TR])
valid = (first >= 0) & np.isfinite(CF).all(1)
best1 = np.nanargmax(CF, 1)

# ------------------------------------------------------------------ fig 7: one trajectory per situation
MODAL = {s: np.bincount(first[(sit == s) & valid], minlength=NA).argmax() for s in range(4)}
pick = []
for s in range(4):
    cand = [t for t in TR if t["sit"] == s and t["success"] and t["a"] and t["a"][0] == MODAL[s]
            and eps[t["i"]]["x0"][0] > 0.3 and 3 <= len(t["a"]) <= 5]
    cand.sort(key=lambda t: (-len(set(t["a"])), len(t["a"])))     # a part that switches knowledge, kept short
    pick.append(cand[0])
fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.5, wspace=0.3))
for col, t in enumerate(pick):
    ep = eps[t["i"]]
    ax = axs[0, col]
    X = np.array(t["x"])
    g1, g2 = np.meshgrid(np.linspace(-0.6, 0.65, 220), np.linspace(9.5, 10.8, 220))
    G = np.column_stack([g1.ravel(), g2.ravel(), np.full(g1.size, X[-1, 2]), np.full(g1.size, ep["x0"][3]),
                         np.full(g1.size, ep["x0"][4])])
    ax.contourf(g1, g2, np.abs(f(G)).reshape(g1.shape), levels=[0, TOL], colors=["#00a37a"], alpha=0.15)
    ax.axvline(0.2, color="#bbb", lw=0.8, ls=":")
    ax.text(0.21, 9.53, "hard stop", fontsize=6.5, color="#888")
    for k in range(len(t["a"])):
        nm = ANAME[t["a"][k]]
        ax.annotate("", xy=X[k + 1, :2], xytext=X[k, :2],
                    arrowprops=dict(arrowstyle="-|>", color=ACOL[nm], lw=1.8, shrinkA=0, shrinkB=0))
    ax.plot(*X[0, :2], "o", color="#d62728", ms=6); ax.plot(*X[-1, :2], "*", color="k", ms=10)
    ax.set_xlim(-0.6, 0.65); ax.set_ylim(9.5, 10.8)
    ax.set_xlabel("x1 locator [mm]"); ax.set_ylabel("x2 force [kN]" if col == 0 else "")
    ax.set_title(f"{SIT[t['sit']]}\nstart x1 = {ep['x0'][0]:.2f}, x2 = {ep['x0'][1]:.2f}; budget {ep['B']:.1f}", fontsize=8.5)
    if abs(X[-1, 2]) > 0.05:
        ax.text(-0.58, 10.72, f"compensation x3 -> {X[-1, 2]:.2f}", fontsize=7, color="#444")
    ax = axs[1, col]
    steps = np.arange(len(t["absf"]))
    top = max(t["absf"])
    ax.plot(steps, t["absf"], color="k", lw=1)
    for k in range(len(t["a"])):
        nm = ANAME[t["a"][k]]
        ax.bar(k + 0.5, t["absf"][k] - t["absf"][k + 1], bottom=t["absf"][k + 1], width=0.7, color=ACOL[nm], alpha=0.9)
        o = t["obs"][k]
        why = f"Ng {o[9]:+.2f}\nOg {o[13]:+.2f}\nsat {o[12]:+.1f}"
        ax.text(k + 0.5, top * 1.03, nm, ha="center", fontsize=7.5, color=ACOL[nm], fontweight="bold")
        ax.text(k + 0.5, -0.04 * top, why, ha="center", va="top", fontsize=6.3, color="#444", linespacing=1.15)
    ax.axhspan(0, TOL, color="#00a37a", alpha=0.12)
    ax.set_xlim(-0.2, len(t["a"]) + 0.2); ax.set_ylim(-0.36 * top, 1.12 * top)
    ax.set_xticks([])
    ax.set_yticks([0, 0.5, 1.0] if top > 1 else [0, 0.5])
    ax.set_ylabel("|f| (bar = drop in that step)" if col == 0 else "")
    ax.text(len(t["a"]) + 0.1, top * 0.6, f"cost {t['cost'][-1]:.2f} of budget {ep['B']:.1f}\n{t['evals'][-1]} evaluations",
            ha="right", fontsize=7)
    ax.spines["bottom"].set_position(("data", 0))
handles = [plt.Line2D([], [], color=c, lw=3, label=n) for n, c in ACOL.items() if n != "C 0.05"]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=8)
fig.text(0.5, -0.055, "Under each step, the state the policy saw: Ng / Og = N / O completeness gap (share of the loss the "
         "reference explains; -1 = clipped, reference scores worse); sat = log10(C box slope / point gradient), > 0 means saturated.",
         ha="center", fontsize=7.5, color="#555")
fig.savefig("figs/figO7_trajectories.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO7_trajectories.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ fig 8: why (first-decision state map), counterfactual, gain
SHORT = ["sudden\ndrift", "sudden drift,\nstale good parts", "slow\ndrift", "tooling\nchange"]
MK = ["o", "s", "^", "D"]
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.15, 1.05]))
ax = axs[0]
O0 = np.array([t["obs"][0] for t in TR if t["a"]]); A0 = np.array([t["a"][0] for t in TR if t["a"]])
S0 = np.array([t["sit"] for t in TR if t["a"]])
jr = np.random.default_rng(0)
for s in range(4):
    for a in np.unique(A0[S0 == s]):
        mm = (S0 == s) & (A0 == a)
        ax.scatter(O0[mm, 9] + jr.normal(0, 0.02, mm.sum()), O0[mm, 13] + jr.normal(0, 0.02, mm.sum()), s=13,
                   marker=MK[s], alpha=0.55, color=ACOL[ANAME[a]], edgecolor="none")
ax.axvline(0.5, color="#bbb", lw=0.8, ls=":"); ax.axhline(0.5, color="#bbb", lw=0.8, ls=":")
ax.set_xlabel("N gap at the start (share of loss explained by abnormality)")
ax.set_ylabel("O gap at the start (share explained by the good parts)")
ax.set_title("First choice is read off the two completeness gaps", fontsize=9.5)
hs = [plt.Line2D([], [], ls="", marker=MK[s], color="#777", label=SHORT[s].replace("\n", " ")) for s in range(4)]
hs += [plt.Line2D([], [], ls="", marker="o", color=ACOL[n], label=f"chose {n}") for n in ["N", "O", "C 0.2", "C 0.5"]]
ax.legend(handles=hs, fontsize=6.8, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.15))
ax = axs[1]
show = ["GD", "N", "O", "C 0.2", "C 0.5"]
w = 0.16
for j, nm in enumerate(show):
    a = ANAME.index(nm)
    mu = [np.mean(CF[valid & (sit == s), a]) for s in range(4)]
    ax.bar(np.arange(4) + (j - 2) * w, mu, w * 0.95, color=ACOL[nm], label=nm)
for s in range(4):
    m = valid & (sit == s)
    agree = np.mean(CF[m, first[m]] >= CF[m].max(1) - 0.02)
    ax.text(s, 1.03, f"{agree:.0%}", ha="center", fontsize=8, color="#333")
ax.text(1.5, 1.11, "share of parts where the policy's first pick is within 0.02 of the best one:", ha="center", fontsize=7, color="#333")
ax.set_xticks(range(4)); ax.set_xticklabels(SHORT, fontsize=8); ax.set_ylim(0, 1.17)
ax.set_ylabel("share of |f0| removed by ONE step from the start")
ax.set_title("Counterfactual: what each knowledge would do as the first step", fontsize=9.5)
ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
ax = axs[2]
gain = {s: {} for s in range(4)}
for t in TR:
    f0 = t["absf"][0]
    for k, a in enumerate(t["a"]):
        gain[t["sit"]].setdefault(ANAME[a], []).append((t["absf"][k] - t["absf"][k + 1]) / f0)
for j, nm in enumerate(show):
    tot = [np.sum(gain[s].get(nm, [0])) / max(1, sum(t["sit"] == s for t in TR)) for s in range(4)]
    ax.bar(np.arange(4) + (j - 2) * w, tot, w * 0.95, color=ACOL[nm], label=nm)
ax.set_xticks(range(4)); ax.set_xticklabels(SHORT, fontsize=8)
ax.set_ylabel("share of |f0| removed, per part (whole episode)")
ax.set_title("Where the loss reduction came from in the selector's runs", fontsize=9.5)
fig.savefig("figs/figO8_why.png", dpi=170, bbox_inches="tight"); fig.savefig("figs/figO8_why.pdf", bbox_inches="tight")
plt.close(fig)

cf = {SIT[s]: {ANAME[a]: float(np.mean(CF[valid & (sit == s), a])) for a in range(NA)} for s in range(4)}
agree = {SIT[s]: float(np.mean(CF[valid & (sit == s), first[valid & (sit == s)]] >= CF[valid & (sit == s)].max(1) - 0.02))
         for s in range(4)}
A_ = np.array([a for t in TR for a in t["a"]]); S_ = np.array([t["sit"] for t in TR for _ in t["a"]])
json.dump(dict(examples=[dict(i=t["i"], sit=SIT[t["sit"]], actions=[ANAME[a] for a in t["a"]], absf=t["absf"],
                              cost=t["cost"][-1], B=float(eps[t["i"]]["B"]), evals=t["evals"][-1],
                              Ngap=[float(o[9]) for o in t["obs"]], Ogap=[float(o[13]) for o in t["obs"]],
                              sat=[float(o[12]) for o in t["obs"]]) for t in pick],
               counterfactual_first_step=cf, first_pick_near_best=agree,
               first_pick_near_best_all=float(np.mean(CF[valid, first[valid]] >= CF[valid].max(1) - 0.02)),
               gain_share={SIT[s]: {k: float(np.sum(v) / max(1, sum(t["sit"] == s for t in TR))) for k, v in gain[s].items()}
                           for s in range(4)},
               action_share={SIT[s]: {ANAME[a]: float(np.mean(A_[S_ == s] == a)) for a in range(NA)} for s in range(4)}),
          open("results/stage2_traj.json", "w"), indent=1)
print("ok")
