"""Quick check of a trained policy: success and action shares per situation on 300 validation parts."""
import sys, numpy as np, torch, torch.nn as nn
from common import make_episodes, good_pool, stale_pool, FAMILIES
from env import Env, ACTIONS, ANAME, FEAT_NAMES
torch.set_num_threads(1)
OBS, NA = len(FEAT_NAMES), len(ACTIONS)
class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, NA))
        self.v = nn.Sequential(nn.Linear(OBS, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
net = AC(); net.load_state_dict(torch.load(sys.argv[1])); ks = "noks" not in sys.argv[1]
good, setup = good_pool(np.random.default_rng(1)); stale = stale_pool(np.random.default_rng(2)); env = Env(dict(good=good, setup=setup, stale=stale), ks)
eps = make_episodes(300, np.random.default_rng(50)); r = np.random.default_rng(3)
NF = len(FAMILIES); use = np.zeros((NF, NA)); first = np.zeros((NF, NA)); succ = [[] for _ in range(NF)]
for ep in eps:
    ob = env.reset(ep, r); t = 0
    while not env.done:
        with torch.no_grad():
            lg = net.pi(torch.as_tensor(ob)[None])[0].numpy()
        lg[~env.mask()] = -1e9; a = int(lg.argmax())
        use[ep["fam"], a] += 1
        if t == 0: first[ep["fam"], a] += 1
        ob, _, _, _ = env.step(a); t += 1
    succ[ep["fam"]].append(env.summary()["success"])
for fi, fn in enumerate(FAMILIES):
    print(f"{fn:32s} succ {np.mean(succ[fi]):.2f}  first {dict(zip(ANAME, (first[fi]/first[fi].sum()).round(2)))}")
    print(f"{'':32s}            all   {dict(zip(ANAME, (use[fi]/use[fi].sum()).round(2)))}")
