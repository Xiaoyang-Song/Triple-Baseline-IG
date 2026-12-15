"""Stage 2 evaluation on the test split (same budgets as stage 1): fixed rules, random, greedy, hand rules,
the PPO selector (3 seeds, with and without the knowledge state), and a distilled tree."""
import json
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier, export_text
from common import *
from ops import *
from train_rl import AC, rollout, budgets, OBS, NA

ctx = Ctx(); d = ctx.d
te = torch.nonzero(d["split"] == 2)[:, 0]
g = torch.Generator(device=DEV); g.manual_seed(1)
Bte = (BETA[0] + (BETA[1] - BETA[0]) * torch.rand(len(te), generator=g, device=DEV)) * torch.load("results/budgets.pt", weights_only=True)["cref"].to(DEV)[te]
reach = torch.load("results/budgets.pt", weights_only=True)["reach"].to(DEV)[te]
sit = d["sit"][te]
envK, envN = BatchEnv(ctx, True), BatchEnv(ctx, False)
RES, SHARE = {}, {}
IDX = {a: i for i, a in enumerate(ACTIONS)}


def record(name, env, acts=None):
    s = env.summary()
    r = {k: v.float().cpu().numpy() for k, v in s.items()}
    RES[name] = r
    m = reach.cpu().numpy()
    out = dict(success=float(r["semantic"][m].mean()), target=float(r["target"][m].mean()),
               cost_ratio=float(np.median(r["cost"][m & (r["semantic"] > 0)])) if (m & (r["semantic"] > 0)).any() else None,
               evals=float(r["evals"][m].mean()), d_clean=float(np.median(r["d_clean"][m])))
    for k in range(len(SITUATIONS)):
        mk = m & (sit.cpu().numpy() == k)
        out[SITUATIONS[k]] = dict(success=float(r["semantic"][mk].mean()), target=float(r["target"][mk].mean()),
                                  evals=float(r["evals"][mk].mean()))
    print(f"{name:40s} sem {out['success']:.3f} tgt {out['target']:.3f} cost/B {out['cost_ratio']} evals {out['evals']:.0f} | "
          + " ".join(f"{out[SITUATIONS[k]]['success']:.2f}" for k in range(len(SITUATIONS))), flush=True)
    return out


def run_policy(name, env, pol, T=T_MAX):
    torch.manual_seed(7)
    env.reset(te, B=Bte, T=T)
    A = []
    while not env.done.all():
        act = ~env.done
        if pol == "greedy":
            a = env.step_greedy(); A.append((a, act)); continue
        ob = env.obs()
        a = pol(env, ob)
        A.append((a, act))
        env.step(a)
    S = record(name, env)
    return S, A


def shares(A):
    out = {}
    # finisher: the first action that differs from the opening action (NA = none, the opening action alone)
    a0 = A[0][0]
    fin = torch.full_like(a0, NA)
    for a, m in A[1:]:
        new = m & (fin == NA) & (a != a0) & (a < NA)
        fin[new] = a[new]
    for k in range(len(SITUATIONS)):
        fk = fin[sit == k].cpu().numpy()
        out.setdefault("_finisher", {})[SITUATIONS[k]] = dict(zip(ACTIONS + ["none"], (np.bincount(fk, minlength=NA + 1)[:NA + 1] / max(1, len(fk))).round(3).tolist()))
    for k in range(len(SITUATIONS)):
        f0 = A[0][0][(sit == k) & A[0][1]].cpu().numpy()
        aa = torch.cat([a[(sit == k) & m] for a, m in A]).cpu().numpy()
        aa = aa[aa < NA]
        out[SITUATIONS[k]] = dict(first=dict(zip(ACTIONS, (np.bincount(f0, minlength=NA)[:NA] / max(1, len(f0))).round(3).tolist())),
                                  all=dict(zip(ACTIONS, (np.bincount(aa, minlength=NA)[:NA] / max(1, len(aa))).round(3).tolist())))
    return out


S = {}
const = lambda ai: (lambda e, ob: torch.full((len(e.x),), ai, device=DEV, dtype=torch.long))
for ai, a in enumerate(ACTIONS):
    S["always " + a], _ = run_policy("always " + a, envK, const(ai))
S["GD sparse"], _ = run_policy("GD sparse", envK, const(NA))
S["GD sparse, 30 steps"], _ = run_policy("GD sparse, 30 steps", envK, const(NA), T=30)
S["random selection"], _ = run_policy("random selection", envK,
                                      lambda e, ob: torch.randint(NA, (len(e.x),), device=DEV))
S["greedy over all knowledge"], _ = run_policy("greedy over all knowledge", envK, "greedy")
F = {n: i for i, n in enumerate(FEAT_NAMES)}


def expert(e, ob):
    a = torch.full((len(e.x),), IDX["O"], device=DEV, dtype=torch.long)
    a[ob[:, F["N gap"]] > 0.5] = IDX["N"]
    a[ob[:, F["C gap"]] > 0.5] = IDX["C 0.1"]
    return a


def data_first(e, ob):
    """O; after a stall N; after a second stall C 0.1 (no attribution features)."""
    st = ob[:, F["stall"]] * 3
    a = torch.full((len(e.x),), IDX["O"], device=DEV, dtype=torch.long)
    a[st >= 1] = IDX["N"]; a[st >= 2] = IDX["C 0.1"]
    return a


S["expert rule"], _ = run_policy("hand-written rule on the gaps", envK, expert)
S["data-first rule"], _ = run_policy("data-first rule", envK, data_first)


def o_then_c(e, ob):
    st = ob[:, F["stall"]] * 3
    a = torch.full((len(e.x),), IDX["O"], device=DEV, dtype=torch.long)
    a[st >= 1] = IDX["C 0.1"]
    return a


def gap_switch(e, ob):
    """O first; on a stall, N if the history explains the loss (N gap > 0.5), else C."""
    st = ob[:, F["stall"]] * 3
    a = torch.full((len(e.x),), IDX["O"], device=DEV, dtype=torch.long)
    sw = st >= 1
    a[sw] = torch.where(ob[sw, F["N gap"]] > 0.5, IDX["N"], IDX["C 0.1"])
    return a


S["O then C rule"], _ = run_policy("O, then C on stall", envK, o_then_c)
S["gap-switch rule"], _ = run_policy("O, then N or C by the N gap", envK, gap_switch)

nets = {}
for ks in (1, 0):
    for sd in range(3):
        net = AC().to(DEV); net.load_state_dict(torch.load(f"results/rl_{'ks' if ks else 'noks'}_s{sd}.pt", weights_only=True)); net.eval()
        nets[(ks, sd)] = net
        nm = f"RL {'+ knowledge state' if ks else 'without knowledge state'} s{sd}"

        def pol(e, ob, net=net):
            with torch.no_grad():
                return net.pi(ob).argmax(1)
        S[nm], A = run_policy(nm, envK if ks else envN, pol)
        if ks:
            SHARE[sd] = shares(A)

for ks, lab in [(1, "RL + knowledge state"), (0, "RL without knowledge state")]:
    names = [f"{lab} s{sd}" for sd in range(3)]
    S[lab + " (mean of 3 seeds)"] = dict(
        success=float(np.mean([S[n]["success"] for n in names])), success_range=[min(S[n]["success"] for n in names), max(S[n]["success"] for n in names)],
        target=float(np.mean([S[n]["target"] for n in names])),
        cost_ratio=float(np.mean([S[n]["cost_ratio"] for n in names])), evals=float(np.mean([S[n]["evals"] for n in names])),
        d_clean=float(np.mean([S[n]["d_clean"] for n in names])),
        **{SITUATIONS[k]: dict(success=float(np.mean([S[n][SITUATIONS[k]]["success"] for n in names])),
                               target=float(np.mean([S[n][SITUATIONS[k]]["target"] for n in names])),
                               evals=float(np.mean([S[n][SITUATIONS[k]]["evals"] for n in names]))) for k in range(len(SITUATIONS))})
    RES[lab + " (mean of 3 seeds)"] = {q: np.mean([RES[f"{lab} s{sd}"][q] for sd in range(3)], 0) for q in RES[f"{lab} s0"]}

# shares averaged over seeds
S["_rl_first_action_share"] = {s: {a: float(np.mean([SHARE[sd][s]["first"][a] for sd in range(3)])) for a in ACTIONS} for s in SITUATIONS}
S["_rl_action_share"] = {s: {a: float(np.mean([SHARE[sd][s]["all"][a] for sd in range(3)])) for a in ACTIONS} for s in SITUATIONS}
S["_rl_finisher_share"] = {s: {a: float(np.mean([SHARE[sd]["_finisher"][s][a] for sd in range(3)])) for a in ACTIONS + ["none"]} for s in SITUATIONS}

# distilled depth-3 tree: fit on validation-split states visited by RL+ks seed 0, test as a policy
va = torch.nonzero(d["split"] == 1)[:, 0]
gv = torch.Generator(device=DEV); gv.manual_seed(5)
torch.manual_seed(3)
traj, _ = rollout(envK, nets[(1, 0)], va, budgets(va, gv), greedy=True)
Xs = torch.cat([st["ob"][st["act"]] for st in traj]).cpu().numpy(); Ys = torch.cat([st["a"][st["act"]] for st in traj]).cpu().numpy()
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xs, Ys)
txt = export_text(tree, feature_names=FEAT_NAMES)
print(txt)


def tree_pol(e, ob):
    return torch.tensor(tree.predict(ob.cpu().numpy()), device=DEV, dtype=torch.long)


S["distilled tree (depth 3)"], A = run_policy("distilled tree (depth 3)", envK, tree_pol)
# fidelity on test states of the RL policy
torch.manual_seed(7)
traj, _ = rollout(envK, nets[(1, 0)], te, Bte, greedy=True)
Xt = torch.cat([st["ob"][st["act"]] for st in traj]).cpu().numpy(); Yt = torch.cat([st["a"][st["act"]] for st in traj]).cpu().numpy()
S["_tree"] = dict(fidelity=float((tree.predict(Xt) == Yt).mean()), text=txt)
print("tree fidelity", S["_tree"]["fidelity"])

# paired bootstrap: RL (mean of seeds) minus each baseline, semantic success on reachable parts
m = reach.cpu().numpy()
rl = RES["RL + knowledge state (mean of 3 seeds)"]["semantic"][m]
rng = np.random.default_rng(0)
B_ = rng.integers(0, m.sum(), (2000, m.sum()))
boot = {}
for k in ["always O", "always N", "always C 0.1", "always GD", "GD sparse", "random selection", "greedy over all knowledge",
          "hand-written rule on the gaps", "data-first rule", "O, then C on stall", "O, then N or C by the N gap", "RL without knowledge state (mean of 3 seeds)", "distilled tree (depth 3)"]:
    dlt = rl - RES[k]["semantic"][m]
    bs = dlt[B_].mean(1)
    boot[k] = [float(dlt.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    print(f"RL minus {k:40s} {boot[k][0]:+.3f} [{boot[k][1]:+.3f}, {boot[k][2]:+.3f}]")
S["_bootstrap_success_RL_minus"] = boot
S["_n_reach"] = int(m.sum()); S["_n_test"] = int(len(m))
json.dump(dict(total=int(len(d["y"])), per_split=[int((d["split"] == k).sum()) for k in range(3)]), open("results/episode_counts.json", "w"))
json.dump(S, open("results/stage2_summary.json", "w"), indent=1)
np.savez("results/stage2_eval.npz", sit=sit.cpu().numpy(), reach=m,
         **{k.replace(" ", "_"): np.stack([v["semantic"], v["target"], v["cost"], v["evals"], v["d_clean"]]) for k, v in RES.items()})
print(json.dumps(S["_rl_first_action_share"], indent=1)); print(json.dumps(S["_rl_action_share"], indent=1))
