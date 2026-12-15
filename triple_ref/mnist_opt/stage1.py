"""Stage 1: fixed rules on the test split. Each situation should have its own best knowledge;
plain gradient steps should fix the classifier but not the judge (non-semantic edits)."""
import json, sys, time
import numpy as np
import torch
from common import *
from ops import *

torch.manual_seed(0)
ctx = Ctx()
d = ctx.d
split = int(sys.argv[1]) if len(sys.argv) > 1 else 2
idx = torch.nonzero(d["split"] == split)[:, 0]
g = torch.Generator(device=DEV); g.manual_seed(1)
beta = 0.6 + 1.0 * torch.rand(len(idx), generator=g, device=DEV)
BUD = None
if len(sys.argv) > 2:                                     # generous budget, to measure what each rule would spend
    beta = torch.full((len(idx),), float(sys.argv[2]), device=DEV)
else:                                                     # working budget: beta * cheapest semantic repair
    bd = torch.load("results/budgets.pt", weights_only=True)
    BUD = (BETA[0] + (BETA[1] - BETA[0]) * torch.rand(len(idx), generator=g, device=DEV)) * bd["cref"].to(DEV)[idx]
    REACH = bd["reach"].to(DEV)[idx]
env = BatchEnv(ctx, True)
res = {}


def run(name, policy, T=T_MAX):
    t0 = time.time()
    env.reset(idx, beta, T, B=BUD)
    while not env.done.all():
        if policy == "greedy":
            env.step_greedy()
            continue
        env.obs()
        a = policy(env)
        env.step(a)
    s = env.summary()
    res[name] = {k: v.float().cpu().numpy() for k, v in s.items()}
    out = f"{name:24s} target {s['target'].float().mean():.3f} semantic {s['semantic'].float().mean():.3f} " \
          f"cost/B {s['cost'].median():.2f} dclean {s['d_clean'].median():.2f} evals {s['evals'].mean():.0f} |"
    R_ = REACH if BUD is not None else torch.ones_like(env.sit, dtype=torch.bool)
    out = out.replace(f"semantic {s['semantic'].float().mean():.3f}", f"semantic {s['semantic'][R_].float().mean():.3f}")
    for k in range(len(SITUATIONS)):
        m = (env.sit == k) & R_
        out += f" {s['semantic'][m].float().mean():.2f}"
    print(out, f"({time.time() - t0:.0f}s)", flush=True)


fixed = lambda ai: (lambda e: torch.full((len(e.x),), ai, device=DEV, dtype=torch.long))
for ai, a in enumerate(ACTIONS):
    run("always " + a, fixed(ai))
run("GD, 30 steps", fixed(0), T=30)
run("GD sparse", fixed(len(ACTIONS)))
run("GD sparse, 30 steps", fixed(len(ACTIONS)), T=30)
run("greedy over all knowledge", "greedy")
def stall_rule(seq):
    def pol(e):
        st = e.stall.long().clamp(max=len(seq) - 1)
        return torch.tensor(seq, device=DEV)[st]
    return pol
run("O, then N, then C on stall", stall_rule([2, 1, 3]))
run("O, then C on stall", stall_rule([2, 3]))


# direct copies (no IG): move the whole image toward a reference, projected on the budget
def copy_run(name, tgt_fn):
    env.reset(idx, beta, B=BUD)
    tg = tgt_fn(env)
    best = None
    for al in (0.25, 0.5, 0.75, 1.0):
        z = env.project(env.x + al * (tg - env.x), torch.arange(len(idx), device=DEV))
        L = L_of(env.model, z, env.y)
        if best is None:
            best, bl = z.clone(), L.clone()
        else:
            take = ((L <= 0) & (bl > 0)) | ((bl > 0) & (L < bl))
            best[take] = z[take]; bl[take] = L[take]
    env.x = best; env.L = bl
    s = env.summary()
    res[name] = {k: v.float().cpu().numpy() for k, v in s.items()}
    out = f"{name:24s} target {s['target'].float().mean():.3f} semantic {s['semantic'].float().mean():.3f} " \
          f"cost/B {s['cost'].median():.2f} dclean {s['d_clean'].median():.2f} |"
    for k in range(len(SITUATIONS)):
        out += f" {s['semantic'][env.sit == k].float().mean():.2f}"
    print(out, flush=True)


copy_run("copy history median", lambda e: e.V.median(1).values)
copy_run("copy nearest exemplar", lambda e: e.EX[torch.arange(len(e.x), device=DEV), (e.EX - e.x[:, None]).abs().flatten(2).sum(2).argmin(1)])
copy_run("restore clean (oracle)", lambda e: e.xc)
res["_sit"] = env.sit.cpu().numpy()
np.savez(f"results/stage1_split{split}" + (f"_b{sys.argv[2]}" if len(sys.argv) > 2 else "") + ".npz", **{k.replace(" ", "_").replace(",", ""): np.stack([v[q] for q in ["target", "semantic", "cost", "d_clean"]]) if isinstance(v, dict) else v for k, v in res.items()})
