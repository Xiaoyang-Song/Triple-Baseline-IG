"""Stage 2 environment: a knowledge selector on top of the stage-1 update rule.

At step t the policy observes s_t and picks a_t in ACTIONS; the environment runs one update
x_{t+1} = Step_{a_t}(x_t) (strategies.step) and returns the reward

    r_t = (|f_t| - |f_{t+1}|) / |f_0|  -  LAM_C (C_{t+1} - C_t) / B  -  LAM_E q_t / 1000  -  KAPPA  +  R_GOAL 1{target hit}

where C is the adjustment cost from x0 and q_t the model evaluations used in the step (including
those spent on the state features). Episodes end at the target or after T steps.
"""
import numpy as np
from common import (D, MUT, SD_N, TOL, Counter, cost, f, F, grad_F, feasible, history_pool, ig_F, ep_pool)
from strategies import step

ACTIONS = [None, "N", "O", "C:0.05", "C:0.2", "C:0.5"]
ANAME = ["GD", "N", "O", "C 0.05", "C 0.2", "C 0.5"]
T = 20
LAM_C, LAM_E, R_GOAL, KAPPA = 1.0, 0.03, 1.0, 0.02
M_FEAT = 32
FEAT_NAMES = ["|f|/|f0|", "log10 |f|", "budget used", "t/T", "last rel. drop", "stall",
              "N avail", "O avail", "N anomaly (max z/5)", "N gap share", "O afford (cost/B)",
              "grad leverage", "C saturation (log ratio)", "O gap share"] + [f"last={a}" for a in ANAME]
N_ATTR = [8, 9, 10, 12, 13]      # knowledge features (set to 0 in the ablation)


class Env:
    def __init__(self, ctx, use_knowledge_state=True):
        self.ctx = ctx
        self.ks = use_knowledge_state

    def reset(self, ep, rng):
        self.ep, self.rng = ep, rng
        self.ctr = Counter()
        self.x = ep["x0"].copy()
        self.F = self.ctr.F(self.x)[0]
        self.f0 = np.sqrt(self.F)
        self.t, self.rel, self.stall, self.last = 0, 0.0, 0, None
        self.pool = ep_pool(ep, self.ctx["good"], self.ctx["setup"], self.ctx.get("stale"))
        self.afford = (cost(self.pool, ep["x0"], ep["c"]).min() / ep["B"]) if ep["hasO"] else 3.0
        self.done = np.sqrt(self.F) <= TOL
        return self.obs()

    def mask(self):
        m = np.ones(len(ACTIONS), bool)
        m[1] = self.ep["hasN"]
        m[2] = self.ep["hasO"]
        return m

    def obs(self):
        ep, x = self.ep, self.x
        absf = np.sqrt(self.F)
        o = [absf / self.f0, np.log10(absf + 1e-6), cost(x, ep["x0"], ep["c"])[0] / ep["B"], self.t / T,
             np.clip(self.rel, -1, 1), min(self.stall, 5) / 5, float(ep["hasN"]), float(ep["hasO"])]
        # knowledge features (cheap: forward passes only, charged to the evaluation count)
        if self.ks:
            if ep["hasN"]:
                z = np.abs((x - ep["mu"]) / SD_N)[MUT].max()
                Bn = history_pool(M_FEAT, self.rng, ep["mu"])
                gap = (self.F - self.ctr.F(Bn).mean()) / max(self.F, 1e-12)   # share of loss due to abnormality
                o += [min(z / 5, 2.0), np.clip(gap, -1, 1)]
            else:
                o += [0.0, 0.0]
            o += [min(self.afford, 3.0)]
            g = self.ctr.grad(x)[0]
            cinv = np.where(ep["c"] > 0, 1 / np.where(ep["c"] > 0, ep["c"], 1), 0) * MUT
            lev = np.linalg.norm(g * cinv) / (2 * absf + 1e-9)               # local |df| per unit cost
            U = self.rng.uniform(-1, 1, (M_FEAT, D)) * MUT
            Fb = np.sqrt(self.ctr.F(x + 0.5 * U))                          # |f| over the r = 0.5 box
            A = np.c_[U * 0.5, np.ones(M_FEAT)]
            sl = np.linalg.lstsq(A, Fb, rcond=None)[0][:D]                   # box slope of |f|
            box = np.linalg.norm(sl * cinv)
            o += [min(lev, 5.0), np.clip(np.log10((box + 1e-6) / (lev + 1e-6)), -2, 2)]
            if ep["hasO"]:                                                 # O completeness gap
                Bo = self.pool[np.argsort(cost(self.pool, x, ep["c"]))[:M_FEAT]]
                o += [np.clip((self.F - self.ctr.F(Bo).mean()) / max(self.F, 1e-12), -1, 1)]
            else:
                o += [0.0]
        else:
            o += [0.0, 0.0, 0.0]
            g = self.ctr.grad(x)[0]
            cinv = np.where(ep["c"] > 0, 1 / np.where(ep["c"] > 0, ep["c"], 1), 0) * MUT
            o += [min(np.linalg.norm(g * cinv) / (2 * absf + 1e-9), 5.0), 0.0, 0.0]
        oh = np.zeros(len(ACTIONS))
        if self.last is not None:
            oh[self.last] = 1
        return np.array(o + list(oh), np.float32)

    def step(self, a):
        ep = self.ep
        n0 = self.ctr.n
        c0 = cost(self.x, ep["x0"], ep["c"])[0]
        f_prev = np.sqrt(self.F)
        self.x, self.F, ok = step(self.x, self.F, ep, ACTIONS[a], self.ctr, self.rng, self.ctx)
        self.rel = (f_prev ** 2 - self.F) / max(f_prev ** 2, 1e-12)
        self.stall = 0 if self.rel > 0.1 else self.stall + 1
        self.last, self.t = a, self.t + 1
        absf = np.sqrt(self.F)
        hit = absf <= TOL
        self.done = hit or self.t >= T
        ob = self.obs() if not self.done else None
        q = self.ctr.n - n0
        c1 = cost(self.x, ep["x0"], ep["c"])[0]
        r = (f_prev - absf) / self.f0 - LAM_C * (c1 - c0) / ep["B"] - LAM_E * q / 1000 - KAPPA + R_GOAL * hit
        return ob, r, self.done, dict(hit=hit)

    def summary(self):
        return dict(success=bool(np.sqrt(self.F) <= TOL), steps=self.t, absf=float(np.sqrt(self.F)),
                    cost=float(cost(self.x, self.ep["x0"], self.ep["c"])[0]), evals=self.ctr.n)


def run_rule(env, ep, rng, rule):
    """Run a hand-written rule rule(obs, mask, env) -> action index."""
    ob = env.reset(ep, rng)
    acts = []
    while not env.done:
        a = rule(ob, env.mask(), env)
        acts.append(a)
        ob, _, _, _ = env.step(a)
    return env.summary(), acts
