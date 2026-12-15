"""PPO selector for IG-guided image repair. Usage: python train_rl.py SEED USE_KNOWLEDGE_STATE UPDATES"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
from common import *
from ops import *

SEED, KS, UPD = (int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])) if __name__ == "__main__" else (0, True, 0)
EP, GAMMA, LAM, CLIP, LR, ENT, EPOCHS, MB = 128, 0.99, 0.95, 0.2, 3e-4, float(os.environ.get("ENTW", 0.03)), 4, 256
LAM_C, LAM_E, KAPPA_T, R_SEM = 0.3, 0.02, 0.02, float(os.environ.get("RSEM", 1.5))
OBS, NA = len(FEAT_NAMES), len(ACTIONS)
torch.manual_seed(SEED); np.random.seed(SEED)
tag = f"rl_{'ks' if KS else 'noks'}_s{SEED}" + os.environ.get("TAG", "")


class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, NA))
        self.v = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))


def budgets(idx, g):
    bd = torch.load("results/budgets.pt", weights_only=True)
    return (BETA[0] + (BETA[1] - BETA[0]) * torch.rand(len(idx), generator=g, device=DEV)) * bd["cref"].to(DEV)[idx]


def rollout(env, net, idx, B, greedy=False):
    """Run a batch of episodes. Returns per-step lists (only active entries) and the final summary."""
    env.reset(idx, B=B)
    traj = []
    while not env.done.all():
        act = ~env.done
        ob = env.obs()
        with torch.no_grad():
            lg = net.pi(ob); v = net.v(ob)[:, 0]
        dist = torch.distributions.Categorical(logits=lg)
        a = lg.argmax(1) if greedy else dist.sample()
        lp = dist.log_prob(a)
        ev0 = env.evals.clone()
        Lprev, dc, hit, nd = env.step(a)
        r = (Lprev - env.L) / env.L0.clamp_min(1e-6) - LAM_C * dc / env.B - LAM_E * (env.evals - ev0) / 1000 - KAPPA_T
        if nd.any():
            sem = env.judge_ok() & (env.L <= 0)
            r = r + R_SEM * (nd & sem).float()
        traj.append(dict(act=act, ob=ob, a=a, lp=lp, v=v, r=r * act.float(), done=nd))
    return traj, env.summary()


def main():
    ctx = Ctx(); d = ctx.d
    env = BatchEnv(ctx, KS)
    tr = torch.nonzero(d["split"] == 0)[:, 0]
    va = torch.nonzero(d["split"] == 1)[:, 0][:400]
    gv = torch.Generator(device=DEV); gv.manual_seed(50)
    Bva = budgets(va, gv)
    reach_va = torch.load("results/budgets.pt", weights_only=True)["reach"].to(DEV)[va]
    g = torch.Generator(device=DEV); g.manual_seed(SEED)
    net = AC().to(DEV); opt = torch.optim.Adam(net.parameters(), LR)
    log, t0 = [], time.time()

    def validate(u, train_ret):
        torch.manual_seed(1000)
        traj, s = rollout(env, net, va, Bva, greedy=True)
        sit = d["sit"][va]
        share = {}
        for k in range(len(SITUATIONS)):
            aa = torch.cat([st["a"][st["act"] & (sit == k)] for st in traj])
            f0 = traj[0]["a"][sit == k]
            share[k] = (np.bincount(f0.cpu().numpy(), minlength=NA) / max(1, len(f0))).round(2).tolist(), \
                       (np.bincount(aa.cpu().numpy(), minlength=NA) / max(1, len(aa))).round(2).tolist()
        e = dict(update=u, success=s["semantic"][reach_va].float().mean().item(),
                 target=s["target"][reach_va].float().mean().item(), cost=s["cost"].median().item(),
                 evals=s["evals"].mean().item(), train_ret=train_ret, time=time.time() - t0, share=share,
                 sit_success=[s["semantic"][reach_va & (sit == k)].float().mean().item() for k in range(len(SITUATIONS))])
        log.append(e)
        print(f"[{tag}] upd {u:4d}  val sem {e['success']:.3f} tgt {e['target']:.3f} cost {e['cost']:.2f} "
              f"evals {e['evals']:.0f} ret {train_ret:.3f}  {e['time']:.0f}s", flush=True)
        if u % 50 == 0:
            for k in range(len(SITUATIONS)):
                print(f"      {SITUATIONS[k]:28s} sem {e['sit_success'][k]:.2f} first {share[k][0]} all {share[k][1]}", flush=True)

    validate(0, float("nan"))
    for u in range(1, UPD + 1):
        idx = tr[torch.randint(len(tr), (EP,), generator=g, device=DEV)]
        traj, _ = rollout(env, net, idx, budgets(idx, g))
        # GAE per episode
        Tn = len(traj)
        adv = torch.zeros(Tn, EP, device=DEV); nextv = torch.zeros(EP, device=DEV); gae = torch.zeros(EP, device=DEV)
        for t in reversed(range(Tn)):
            st = traj[t]
            nonterm = (~st["done"]).float()
            delta = st["r"] + GAMMA * nextv * nonterm - st["v"]
            gae = delta + GAMMA * LAM * nonterm * gae
            gae = gae * st["act"].float()
            adv[t] = gae
            nextv = torch.where(st["act"], st["v"], nextv)
        A = torch.cat([adv[t][traj[t]["act"]] for t in range(Tn)])
        O = torch.cat([traj[t]["ob"][traj[t]["act"]] for t in range(Tn)])
        Ac = torch.cat([traj[t]["a"][traj[t]["act"]] for t in range(Tn)])
        LP = torch.cat([traj[t]["lp"][traj[t]["act"]] for t in range(Tn)])
        V = torch.cat([traj[t]["v"][traj[t]["act"]] for t in range(Tn)])
        RET = A + V
        An = (A - A.mean()) / (A.std() + 1e-8)
        n = len(A)
        for _ in range(EPOCHS):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, MB):
                j = perm[i:i + MB]
                dist = torch.distributions.Categorical(logits=net.pi(O[j]))
                ratio = torch.exp(dist.log_prob(Ac[j]) - LP[j])
                pl = -torch.min(ratio * An[j], ratio.clamp(1 - CLIP, 1 + CLIP) * An[j]).mean()
                vl = ((net.v(O[j])[:, 0] - RET[j]) ** 2).mean()
                loss_ = pl + 0.5 * vl - ENT * dist.entropy().mean()
                opt.zero_grad(); loss_.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
        ret = sum(st["r"].sum() for st in traj).item() / EP
        if u % 10 == 0:
            validate(u, ret)
    torch.save(net.state_dict(), f"results/{tag}.pt")
    json.dump(log, open(f"results/{tag}_log.json", "w"), indent=0)
    print(f"[{tag}] done", flush=True)


if __name__ == "__main__":
    main()
