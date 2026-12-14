"""PPO training of the knowledge selector.

usage: python train_rl.py SEED USE_KNOWLEDGE_STATE(1|0) [UPDATES]
Training parts are drawn fresh from the situation generator (seeds disjoint from the validation
and test sets). Validation: 200 fixed parts, greedy policy, every 10 updates.
"""
import sys, time, json
import numpy as np
import torch
import torch.nn as nn
from common import make_episodes, good_pool, stale_pool
from env import Env, ACTIONS, FEAT_NAMES

torch.set_num_threads(1)
SEED = int(sys.argv[1]); KS = bool(int(sys.argv[2])); UPD = int(sys.argv[3]) if len(sys.argv) > 3 else 300
EP_PER_UPD, GAMMA, LAM, CLIP, LR, ENT, EPOCHS, MB = 64, 0.99, 0.95, 0.2, 3e-4, 0.01, 4, 256
tag = f"rl_{'ks' if KS else 'noks'}_s{SEED}"
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2))
ctx = dict(good=good, setup=setup, stale=stale)
env = Env(ctx, KS)
val_eps = make_episodes(150, np.random.default_rng(50))
OBS = len(FEAT_NAMES); NA = len(ACTIONS)


class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, NA))
        self.v = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def dist(self, o, m):
        logits = self.pi(o).masked_fill(~m, -1e9)
        return torch.distributions.Categorical(logits=logits)


net = AC()
opt = torch.optim.Adam(net.parameters(), lr=LR)


def act(ob, m, greedy=False):
    with torch.no_grad():
        d = net.dist(torch.as_tensor(ob)[None], torch.as_tensor(m)[None])
        a = d.probs.argmax(-1) if greedy else d.sample()
        return int(a), float(d.log_prob(a)), float(net.v(torch.as_tensor(ob)[None]))


def evaluate(eps, seed=7):
    r = np.random.default_rng(seed)
    out = []
    for ep in eps:
        ob = env.reset(ep, r)
        ret = 0.0
        while not env.done:
            a, _, _ = act(ob, env.mask(), greedy=True)
            ob, rew, _, _ = env.step(a)
            ret += rew
        s = env.summary(); s["ret"] = ret
        out.append(s)
    return {k: float(np.mean([o[k] for o in out])) for k in ["success", "cost", "evals", "ret", "steps"]}


log = []
t0 = time.time()
for u in range(UPD + 1):
    if u % 20 == 0:
        ev = evaluate(val_eps)
        ev.update(update=u, time=time.time() - t0)
        log.append(ev)
        print(f"[{tag}] upd {u:4d}  val succ {ev['success']:.3f} cost {ev['cost']:.2f} evals {ev['evals']:.0f} "
              f"ret {ev['ret']:.3f}  {ev['time']:.0f}s", flush=True)
    if u == UPD:
        break
    O, A, LP, V, R, Dn, M = [], [], [], [], [], [], []
    rets = []
    for ep in make_episodes(EP_PER_UPD, rng):
        ob = env.reset(ep, rng)
        ret = 0.0
        while not env.done:
            m = env.mask()
            a, lp, v = act(ob, m)
            nob, rew, done, _ = env.step(a)
            O.append(ob); A.append(a); LP.append(lp); V.append(v); R.append(rew); Dn.append(done); M.append(m)
            ret += rew
            ob = nob
        rets.append(ret)
    # GAE (episodes end in terminal states; T-limit treated as terminal, horizon is part of the task)
    V_ = np.array(V + [0.0]); R_ = np.array(R); Dn_ = np.array(Dn)
    adv = np.zeros(len(R)); g = 0.0
    for i in reversed(range(len(R))):
        nv = 0.0 if Dn_[i] else V_[i + 1]
        delta = R_[i] + GAMMA * nv - V_[i]
        g = delta + GAMMA * LAM * (0.0 if Dn_[i] else g)
        adv[i] = g
    tgt = adv + V_[:-1]
    O_t = torch.as_tensor(np.array(O)); A_t = torch.as_tensor(A); LP_t = torch.as_tensor(LP, dtype=torch.float32)
    ADV = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
    TGT = torch.as_tensor(tgt, dtype=torch.float32); M_t = torch.as_tensor(np.array(M))
    n = len(A)
    for _ in range(EPOCHS):
        perm = torch.randperm(n)
        for s in range(0, n, MB):
            i = perm[s:s + MB]
            d = net.dist(O_t[i], M_t[i])
            ratio = torch.exp(d.log_prob(A_t[i]) - LP_t[i])
            pl = -torch.min(ratio * ADV[i], torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADV[i]).mean()
            vl = ((net.v(O_t[i]).squeeze(-1) - TGT[i]) ** 2).mean()
            loss = pl + 0.5 * vl - ENT * d.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
    log[-1]["train_ret"] = float(np.mean(rets))

torch.save(net.state_dict(), f"results/{tag}.pt")
json.dump(log, open(f"results/{tag}_log.json", "w"), indent=1)
print(f"[{tag}] done {time.time() - t0:.0f}s")
