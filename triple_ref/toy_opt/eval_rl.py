"""Stage 2 evaluation on the 600 held-out stage-1 parts.

Compares: fixed knowledge rules, random selection, greedy-over-all-knowledge, a hand-written expert
rule, RL with and without the knowledge state (3 seeds each), and the stage-1 plain optimizers.
Also records the RL policy's action use per situation and distills it into a depth-3 tree.
"""
import json
import numpy as np
import torch
import torch.nn as nn
from common import make_episodes, good_pool, stale_pool, TOL, cost, FAMILIES, Counter
from env import Env, ACTIONS, ANAME, FEAT_NAMES, T
from strategies import step

torch.set_num_threads(1)
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2))
ctx = dict(good=good, setup=setup, stale=stale)
eps = make_episodes(600, np.random.default_rng(0))          # identical to stage 1
s1 = np.load("results/stage1.npz", allow_pickle=True)
orc, fam = s1["orc"], s1["fam"]
reach = orc[:, 0] <= TOL
OBS, NA = len(FEAT_NAMES), len(ACTIONS)


class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, NA))
        self.v = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))


def rl_rule(path):
    net = AC(); net.load_state_dict(torch.load(path)); net.eval()

    def rule(ob, m, env):
        with torch.no_grad():
            lg = net.pi(torch.as_tensor(ob)[None])[0].numpy()
        lg[~m] = -1e9
        return int(np.argmax(lg))
    return rule


def const(a):
    return lambda ob, m, env: a if m[a] else 0


def rand_rule(r):
    return lambda ob, m, env: int(r.choice(np.flatnonzero(m)))


def expert(ob, m, env):
    """Hand-written using the knowledge features and knowing the three situations."""
    ngap, ogap, sat = ob[9], ob[13], ob[12]
    if m[1] and ngap > 0.5:
        return 1                                  # the anomaly vs routine carries the loss: undo it
    if m[2] and ogap > 0.5:
        return 2                                  # good parts score clearly better: move toward them
    return 5 if sat > 0.3 else 0                  # neither reference helps: box if saturated, else gradient


def data_first(ob, m, env):
    """Non-learned: try the references in a fixed order (O, N, C 0.5), moving on when a step stalls."""
    order = [a for a in (2, 1, 5) if m[a]]
    if env.t == 0:
        env._k = 0
    elif env.stall > 0:
        env._k = min(env._k + 1, len(order) - 1)
    return order[env._k] if (env.t == 0 or env.stall > 0) else 0


def greedy_all(ep, rng):
    """Every step: try every available knowledge, keep the best (loss, then cost). Costs all their evaluations."""
    ctr = Counter()
    x = ep["x0"].copy(); Fx = ctr.F(x)[0]; t = 0
    avail = [a for a in ACTIONS if not (a in ("N", "O") and not ep["has" + a])]
    while t < T and np.sqrt(Fx) > TOL:
        best = None
        for a in avail:
            z, Fz, _ = step(x, Fx, ep, a, ctr, rng, ctx)
            key = (Fz, cost(z, ep["x0"], ep["c"])[0])
            if best is None or key < best[0]:
                best = (key, z, Fz)
        x, Fx = best[1], best[2]; t += 1
    return dict(success=bool(np.sqrt(Fx) <= TOL), steps=t, absf=float(np.sqrt(Fx)),
                cost=float(cost(x, ep["x0"], ep["c"])[0]), evals=ctr.n)


def run_all(rule, ks, seed=123, record=False):
    env = Env(ctx, ks)
    r = np.random.default_rng(seed)
    out, acts, states = [], [], []
    for i, ep in enumerate(eps):
        ob = env.reset(ep, r)
        a_ep = []
        while not env.done:
            a = rule(ob, env.mask(), env)
            if record:
                states.append((i, env.t, ob.copy(), a))
            a_ep.append(a)
            ob, _, _, _ = env.step(a)
        out.append(env.summary()); acts.append(a_ep)
    return out, acts, states


M = ["success", "cost", "evals", "steps"]
res = {}


def add(name, out):
    res[name] = np.array([[o[k] for k in M] for o in out], float)


for a, nm in enumerate(ANAME):
    add(f"fixed {nm}", run_all(const(a), False)[0])
add("random selection", run_all(rand_rule(np.random.default_rng(5)), False)[0])
add("greedy over all knowledge", [greedy_all(ep, np.random.default_rng(900 + i)) for i, ep in enumerate(eps)])
add("expert rule", run_all(expert, True)[0])
add("data-first rule", run_all(data_first, False)[0])
acts_rl, states_rl = {}, None
for ks in (1, 0):
    for s in range(3):
        nm = f"RL {'+ knowledge state' if ks else 'without knowledge state'} s{s}"
        out, acts, st = run_all(rl_rule(f"results/rl_{'ks' if ks else 'noks'}_s{s}.pt"), bool(ks), record=(ks == 1 and s == 0))
        add(nm, out)
        if ks:
            acts_rl[s] = acts
        if st:
            states_rl = st
# stage-1 plain optimizers / copying (same parts)
K1 = list(s1["keys"])
for k in ["GD", "Adam", "copy good", "copy routine"]:
    j = K1.index(k)
    res[f"stage1 {k}"] = np.c_[s1["R"][:, j, 0], s1["R"][:, j, 3], s1["R"][:, j, 4], s1["R"][:, j, 1]]


def cost_ratio(X, m):
    ok = (X[:, 0] > 0) & m & np.isfinite(orc[:, 1])
    return float(np.median(X[ok, 1] / orc[ok, 1]))


summ = {}
for nm, X in res.items():
    d = dict(success=float(X[reach, 0].mean()), cost_ratio=cost_ratio(X, reach), evals=float(X[reach, 2].mean()),
             steps=float(X[reach & (X[:, 0] > 0), 3].mean()))
    for fi, fn in enumerate(FAMILIES):
        m = reach & (fam == fi)
        d[fn] = dict(success=float(X[m, 0].mean()), cost_ratio=cost_ratio(X, m), evals=float(X[m, 2].mean()))
    summ[nm] = d
# mean over seeds
for tag in ["RL + knowledge state", "RL without knowledge state"]:
    Xs = [res[f"{tag} s{s}"] for s in range(3)]
    summ[tag + " (mean of 3 seeds)"] = dict(
        success=float(np.mean([X[reach, 0].mean() for X in Xs])),
        success_range=[float(min(X[reach, 0].mean() for X in Xs)), float(max(X[reach, 0].mean() for X in Xs))],
        cost_ratio=float(np.mean([cost_ratio(X, reach) for X in Xs])),
        evals=float(np.mean([X[reach, 2].mean() for X in Xs])),
        **{fn: dict(success=float(np.mean([X[reach & (fam == fi), 0].mean() for X in Xs])),
                    cost_ratio=float(np.mean([cost_ratio(X, reach & (fam == fi)) for X in Xs])),
                    evals=float(np.mean([X[reach & (fam == fi), 2].mean() for X in Xs])))
           for fi, fn in enumerate(FAMILIES)})

# paired bootstrap: RL(+ks, seed-averaged success per part) vs key comparators
rng = np.random.default_rng(0)
rl_succ = np.mean([res[f"RL + knowledge state s{s}"][:, 0] for s in range(3)], 0)


def boot(a, b, m, n=4000):
    d = (a - b)[m]
    bs = rng.choice(d, (n, len(d))).mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


cmp = {}
for nm in ["fixed N", "fixed O", "fixed C 0.5", "random selection", "greedy over all knowledge", "expert rule", "data-first rule", "stage1 copy good",
           "stage1 GD", "stage1 Adam"]:
    cmp[nm] = boot(rl_succ, res[nm][:, 0], reach)
noks = np.mean([res[f"RL without knowledge state s{s}"][:, 0] for s in range(3)], 0)
cmp["RL without knowledge state"] = boot(rl_succ, noks, reach)
summ["_bootstrap_success_RL_minus"] = cmp

# action use of RL (+ks) per situation and step
NF = len(FAMILIES); use = np.zeros((NF, NA)); first = np.zeros((NF, NA))
for s in range(3):
    for i, a_ep in enumerate(acts_rl[s]):
        for t, a in enumerate(a_ep):
            use[fam[i], a] += 1
            if t == 0:
                first[fam[i], a] += 1
summ["_rl_action_share"] = {fn: dict(zip(ANAME, (use[fi] / use[fi].sum()).round(3).tolist())) for fi, fn in enumerate(FAMILIES)}
summ["_rl_first_action_share"] = {fn: dict(zip(ANAME, (first[fi] / first[fi].sum()).round(3).tolist())) for fi, fn in enumerate(FAMILIES)}

# distill RL (+ks, seed 0) into a depth-3 tree
from sklearn.tree import DecisionTreeClassifier, export_text
Xs = np.array([s[2] for s in states_rl]); ys = np.array([s[3] for s in states_rl])
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xs, ys)
summ["_tree"] = dict(fidelity=float(tree.score(Xs, ys)),
                     text=export_text(tree, feature_names=FEAT_NAMES, class_names=[ANAME[c] for c in tree.classes_]))
# the distilled tree as a policy
cls = tree.classes_
def tree_rule(ob, m, env):
    p = tree.predict_proba(ob[None])[0]
    full = np.zeros(NA); full[cls] = p; full[~m] = -1
    return int(np.argmax(full))
out = run_all(tree_rule, True)[0]
add("distilled tree (depth 3)", out)
X = res["distilled tree (depth 3)"]
summ["distilled tree (depth 3)"] = dict(success=float(X[reach, 0].mean()), cost_ratio=cost_ratio(X, reach),
                                        evals=float(X[reach, 2].mean()))

np.savez("results/stage2_eval.npz", **{k.replace(" ", "_"): v for k, v in res.items()})
json.dump(summ, open("results/stage2_summary.json", "w"), indent=1)
for nm, d in summ.items():
    if nm.startswith("_"):
        continue
    print(f"{nm:45s} succ {d['success']:.3f}  cost/orc {d['cost_ratio']:.2f}  evals {d['evals']:7.0f}")
print(json.dumps(cmp, indent=0))
print(json.dumps(summ["_rl_first_action_share"], indent=0))
print(json.dumps(summ["_rl_action_share"], indent=0))
print("tree fidelity", summ["_tree"]["fidelity"]); print(summ["_tree"]["text"])
