"""Per-episode reference cost: the cheapest semantic repair any single fixed rule finds with a generous
budget (3x the fault size). The working budget is then B = beta * c_ref, beta ~ U[1.0, 1.6], as in the toy
(budget relative to the cheapest fix). Episodes no rule repairs semantically keep c_ref = cheapest target-only fix
and are marked unreachable."""
import torch
from common import *
from ops import *

ctx = Ctx(); d = ctx.d
env = BatchEnv(ctx, True)
N = len(d["y"])
cref = torch.full((N,), float("inf"), device=DEV); ctgt = torch.full((N,), float("inf"), device=DEV)
for sp in range(3):
    idx = torch.nonzero(d["split"] == sp)[:, 0]
    for ai in list(range(len(ACTIONS))) + [len(ACTIONS)]:
        env.reset(idx, torch.full((len(idx),), 3.0, device=DEV))
        while not env.done.all():
            env.step(torch.full((len(idx),), ai, device=DEV, dtype=torch.long))
        s = env.summary()
        c = env.cost(env.x)
        cref[idx] = torch.minimum(cref[idx], torch.where(s["semantic"], c, torch.full_like(c, float("inf"))))
        ctgt[idx] = torch.minimum(ctgt[idx], torch.where(s["target"], c, torch.full_like(c, float("inf"))))
    print("split", sp, "semantic-reachable", torch.isfinite(cref[idx]).float().mean().item(), flush=True)
reach = torch.isfinite(cref)
cref = torch.where(reach, cref, ctgt)
cref = torch.where(torch.isfinite(cref), cref, d["dfault"])
torch.save(dict(cref=cref.cpu(), reach=reach.cpu()), "results/budgets.pt")
for k in range(len(SITUATIONS)):
    m = d["sit"] == k
    print(SITUATIONS[k], "reach", reach[m].float().mean().item(), "cref med", cref[m].median().item())
