"""Batched repair environment: IG of the repair loss, knowledge steps, state features.

All tensors live on the GPU. One BatchEnv holds N episodes and steps them together; each episode can
choose a different action.
"""
import numpy as np
import torch
from common import *

ACTIONS = ["GD", "N", "O", "C 0.1", "C 0.3", "C 0.5"]
FEAT_NAMES = ["|L|/|L0|", "log L", "budget used", "t/T", "last drop", "stall", "grad leverage",
              "N gap", "O gap", "N afford", "O afford", "C saturation", "C gap", "history spread"] + ["last " + a for a in ACTIONS]
KNOW = list(range(7, 14))
EXTRA = ["GD sparse"]          # baseline only: L1-steepest (top-|grad| pixels) gradient step
T_MAX = 8
IG_STEPS = 16
RHO = (0.3, 0.6, 0.9)          # IG mask: smallest pixel set carrying this share of the positive attribution
ALPHA = (0.5, 1.0)
LINE = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)      # L1 size of a local step, capped by the budget left


class Ctx:
    def __init__(self):
        d = torch.load(EPS_FILE, weights_only=True)
        self.d = {k: v.to(DEV) for k, v in d.items()}
        xtr, ytr, _, _ = load_mnist()
        self.db = torch.tensor(xtr, device=DEV)
        self.model = load_model(DEV)
        self.judge = load_judge(DEV)


def L_of(model, x, y, bs=16384):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(loss(model, x[i:i + bs], y[i:i + bs]))
    return torch.cat(out)


def grad_L(model, x, y, bs=16384):
    out = []
    for i in range(0, len(x), bs):
        xx = x[i:i + bs].clone().requires_grad_(True)
        g, = torch.autograd.grad(loss(model, xx, y[i:i + bs]).sum(), xx)
        out.append(g)
    return torch.cat(out)


def ig(model, x, R, y, steps=IG_STEPS):
    """IG of L from each reference R [N,M,1,28,28] to x [N,1,28,28]. Returns Z [N,M,1,28,28]."""
    N, M = R.shape[:2]
    al = (torch.arange(steps, device=DEV, dtype=x.dtype) + 0.5) / steps
    pts = R[:, :, None] + al[None, None, :, None, None, None] * (x[:, None, None] - R[:, :, None])
    yy = y[:, None, None].expand(N, M, steps).reshape(-1)
    gr = grad_L(model, pts.reshape(-1, 1, 28, 28), yy).reshape(pts.shape)
    return gr.mean(2) * (x[:, None] - R)


def cum_mask(Z, rho):
    """Z [K,1,28,28] -> mask of the smallest pixel set carrying share rho of the positive attribution."""
    z = Z.flatten(1).clamp_min(0)
    s, i = z.sort(1, descending=True)
    c = s.cumsum(1) / s.sum(1, keepdim=True).clamp_min(1e-12)
    keep_sorted = (c - s / s.sum(1, keepdim=True).clamp_min(1e-12)) < rho      # include the pixel that crosses rho
    keep_sorted &= s > 0
    m = torch.zeros_like(z, dtype=torch.bool).scatter(1, i, keep_sorted)
    return m.view_as(Z).float()


class BatchEnv:
    def __init__(self, ctx, use_ks=True):
        self.c, self.ks = ctx, use_ks
        self.model = ctx.model

    # ---------------------------------------------------------------- episode set-up
    def reset(self, idx, beta=None, T=T_MAX, B=None):
        d = self.c.d
        self.idx = idx
        self.x0 = d["x0"][idx].clone(); self.x = self.x0.clone(); self.xc = d["xc"][idx]
        self.y = d["y"][idx]; self.sit = d["sit"][idx]
        self.V = d["views"][idx]                                  # [N,16,1,28,28]
        self.EX = self.c.db[d["ex"][idx]]                         # [N,16,1,28,28]
        self.B = B.clone() if B is not None else beta * d["dfault"][idx]
        self.T = T
        N = len(idx)
        self.L = L_of(self.model, self.x, self.y); self.L0 = self.L.clone()
        self.t = 0; self.rel = torch.zeros(N, device=DEV); self.stall = torch.zeros(N, device=DEV)
        self.last = torch.full((N,), -1, device=DEV, dtype=torch.long)
        self.evals = torch.ones(N, device=DEV)
        self.done = self.L <= 0
        self.LV = L_of(self.model, self.V.flatten(0, 1), self.y.repeat_interleave(16)).view(N, 16)
        self.LE = L_of(self.model, self.EX.flatten(0, 1), self.y.repeat_interleave(16)).view(N, 16)
        self.evals += 32
        return self.obs()

    def cost(self, x, rows=None):
        x0 = self.x0 if rows is None else self.x0[rows]
        return (x - x0).abs().flatten(1).sum(1)

    def project(self, z, rows):
        """Box [0,1], then radial retraction onto the L1 budget around x0."""
        z = z.clamp(0, 1)
        x0 = self.x0[rows]; B = self.B[rows]
        c = (z - x0).abs().flatten(1).sum(1)
        s = torch.clamp(B / c.clamp_min(1e-9), max=1.0)
        return x0 + s[:, None, None, None] * (z - x0)

    # ---------------------------------------------------------------- state
    def box_slope(self, rows, r, n=M_REF):
        x = self.x[rows]
        g = torch.rand((len(rows), n) + x.shape[1:], device=DEV)
        R = (x[:, None] + (2 * g - 1) * r).clamp(0, 1)
        Z = ig(self.model, x, R, self.y[rows])
        dx = x[:, None] - R
        s = (Z * dx).sum(1) / (dx ** 2).sum(1).clamp_min(1e-9)
        self.evals[rows] += n * IG_STEPS * (~self.done[rows]).float()
        self._boxR, self._boxZ = R, Z
        return s, Z

    def obs(self):
        N = len(self.x)
        f = torch.zeros(N, 14 + len(ACTIONS), device=DEV)
        L = self.L.clamp_min(1e-6)
        f[:, 0] = self.L / self.L0.clamp_min(1e-6)
        f[:, 1] = torch.log10(L + 1e-3) / 2
        f[:, 2] = self.cost(self.x) / self.B
        f[:, 3] = self.t / self.T
        f[:, 4] = self.rel
        f[:, 5] = self.stall / 3
        rows = torch.arange(N, device=DEV)
        gr = grad_L(self.model, self.x, self.y); self.evals += (~self.done).float()
        gl1 = gr.abs().flatten(1).sum(1)
        f[:, 6] = torch.log10(gl1 * self.B / L + 1e-6) / 3                      # gradient leverage
        # knowledge summaries (forward passes on references were done at reset; one box IG)
        f[:, 7] = ((self.L - self.LV.mean(1)) / L).clamp(-1, 1)                 # N gap
        f[:, 8] = ((self.L - self.LE.mean(1)) / L).clamp(-1, 1)                 # O gap
        med = self.V.median(1).values
        f[:, 9] = ((med - self.x).abs().flatten(1).sum(1) / self.B).clamp(max=5) / 2     # N affordability
        f[:, 10] = ((self.EX - self.x[:, None]).abs().flatten(2).sum(2).min(1).values / self.B).clamp(max=10) / 4  # O afford
        s, _ = self.box_slope(rows, 0.2)
        f[:, 11] = torch.log10(s.abs().flatten(1).sum(1) / gl1.clamp_min(1e-9) + 1e-6)  # C saturation / fragility
        R = self._boxR
        LR = L_of(self.model, R.flatten(0, 1), self.y.repeat_interleave(R.shape[1])).view(N, -1)
        self.evals += R.shape[1] * (~self.done).float()
        f[:, 12] = ((self.L - LR.mean(1)) / L).clamp(-1, 1)                    # C gap: does a local perturbation explain the loss?
        f[:, 13] = (self.V.flatten(2) - self.x.flatten(1)[:, None]).abs().sum(2).std(1) / self.B   # history spread
        oh = torch.zeros(N, len(ACTIONS), device=DEV)
        m = (self.last >= 0) & (self.last < len(ACTIONS))
        oh[m, self.last[m]] = 1
        f[:, 14:] = oh
        if not self.ks:
            f[:, 7:14] = 0
        return f

    # ---------------------------------------------------------------- one update
    def _choose(self, rows, cands):
        """cands [K, n, 1,28,28] projected candidates for episodes `rows`; pick per episode:
        the cheapest that reaches L=0, else the lowest L. Returns new x and L."""
        K, n = cands.shape[:2]
        yy = self.y[rows].repeat(K)
        Lc = L_of(self.model, cands.flatten(0, 1), yy).view(K, n)
        self.evals[rows] += K
        cc = (cands - self.x0[rows][None]).abs().flatten(2).sum(2)
        score = torch.where(Lc <= 0, -1e6 + cc, Lc + 1e-4 * cc)
        k = score.argmin(0)
        ar = torch.arange(n, device=DEV)
        return cands[k, ar], Lc[k, ar]

    def proposals(self, a, rows):
        x = self.x[rows]; y = self.y[rows]
        out = []
        if a.startswith("GD") or a.startswith("C"):
            if a.startswith("GD"):
                gr = grad_L(self.model, x, y); self.evals[rows] += 1
                dirs = [-gr] if a == "GD" else [-gr * cum_mask(gr.abs(), rho) for rho in RHO]
            else:
                # C: box slope over the box of radius r; IG over the box masks the pixels that carry the loss
                s, Z = self.box_slope(rows, float(a.split()[1]))
                Zm = Z.mean(1)
                dirs = [-s * cum_mask(Zm, rho) for rho in RHO]
                # and masked moves toward the box reference that scores best (IG from that reference)
                R = self._boxR
                Lr = L_of(self.model, R.flatten(0, 1), y.repeat_interleave(R.shape[1])).view(len(rows), -1)
                self.evals[rows] += R.shape[1]
                kb = Lr.argmin(1); ar = torch.arange(len(rows), device=DEV)
                b, Zb = R[ar, kb], Z[ar, kb]
                for rho in RHO:
                    M = cum_mask(Zb, rho)
                    for al in ALPHA:
                        out.append(self.project(x + al * M * (b - x), rows))
            rem = (self.B[rows] - self.cost(x, rows)).clamp_min(0) + 0.05 * self.B[rows]
            for d in dirs:
                d = d / d.abs().flatten(1).sum(1).clamp_min(1e-12)[:, None, None, None]
                for t in LINE:
                    tt = torch.minimum(torch.full_like(rem, t), rem)
                    out.append(self.project(x + tt[:, None, None, None] * d, rows))
        else:
            R = self.V[rows] if a == "N" else self.EX[rows]          # N: earlier captures; O: class-y exemplars
            if True:
                near = (R - x[:, None]).abs().flatten(2).sum(2).argsort(1)[:, :4]
                ar = torch.arange(len(rows), device=DEV)[:, None]
                Rn = R[ar, near]                                                # the 4 nearest references
                Z = ig(self.model, x, Rn, y).transpose(0, 1)                     # IG per reference
                self.evals[rows] += 4 * IG_STEPS
                tgt = [Rn[:, k] for k in range(4)]
            for k, b in enumerate(tgt):
                Zk = Z[min(k, len(Z) - 1)]
                for rho in RHO:
                    M = cum_mask(Zk, rho)
                    for al in ALPHA:
                        out.append(self.project(x + al * M * (b - x), rows))
        return torch.stack(out)

    def step_greedy(self, acts=None):
        """Try every knowledge on every episode, keep the best by the loss (reach L=0 cheapest, else lowest L).
        Pays for all of them. Returns the chosen action per episode."""
        acts = list(range(len(ACTIONS))) if acts is None else acts
        rows = torch.nonzero(~self.done)[:, 0]
        if len(rows) == 0:
            return None
        Lprev = self.L.clone(); cprev = self.cost(self.x)
        X, Ls = [], []
        for ai in acts:
            cands = self.proposals(ACTIONS[ai], rows)
            xn, Ln = self._choose(rows, cands)
            X.append(xn); Ls.append(Ln)
        X = torch.stack(X); Ls = torch.stack(Ls)
        cc = (X - self.x0[rows][None]).abs().flatten(2).sum(2)
        score = torch.where(Ls <= 0, -1e6 + cc, Ls + 1e-4 * cc)
        k = score.argmin(0); ar = torch.arange(len(rows), device=DEV)
        xn, Ln = X[k, ar], Ls[k, ar]
        better = Ln < self.L[rows] - 1e-6
        self.x[rows[better]] = xn[better]; self.L[rows[better]] = Ln[better]
        act = ~self.done
        a_full = torch.zeros(len(self.x), dtype=torch.long, device=DEV); a_full[rows] = torch.tensor(acts, device=DEV)[k]
        self.rel = torch.where(act, (Lprev - self.L) / Lprev.clamp_min(1e-6), self.rel)
        self.stall = torch.where(act, torch.where(self.rel > 0.05, 0.0, self.stall + 1), self.stall)
        self.last = torch.where(act, a_full, self.last)
        self.t += 1
        hit = act & (self.L <= 0)
        self.done = self.done | (act & (hit | torch.tensor(self.t >= self.T, device=DEV)))
        return a_full

    def step(self, actions):
        """actions: LongTensor [N] of indices into ACTIONS (ignored for finished episodes)."""
        N = len(self.x)
        Lprev = self.L.clone(); cprev = self.cost(self.x)
        act = ~self.done
        for ai, a in enumerate(ACTIONS + EXTRA):
            rows = torch.nonzero(act & (actions == ai))[:, 0]
            if len(rows) == 0:
                continue
            cands = self.proposals(a, rows)
            xn, Ln = self._choose(rows, cands)
            better = Ln < self.L[rows] - 1e-6                                   # acceptance: L must decrease
            self.x[rows[better]] = xn[better]; self.L[rows[better]] = Ln[better]
        self.rel = torch.where(act, (Lprev - self.L) / Lprev.clamp_min(1e-6), self.rel)
        self.stall = torch.where(act, torch.where(self.rel > 0.05, 0.0, self.stall + 1), self.stall)
        self.last = torch.where(act, actions, self.last)
        self.t += 1
        hit = act & (self.L <= 0)
        newly_done = act & (hit | torch.tensor(self.t >= self.T, device=DEV))
        self.done = self.done | newly_done
        dc = self.cost(self.x) - cprev
        return Lprev, dc, hit, newly_done

    # ---------------------------------------------------------------- evaluation
    def judge_ok(self):
        with torch.no_grad():
            return self.c.judge(self.x).argmax(1) == self.y

    def summary(self):
        with torch.no_grad():
            tgt = self.L <= 0
            jud = self.judge_ok()
        return dict(target=tgt, semantic=tgt & jud, cost=self.cost(self.x) / self.B,
                    d_clean=(self.x - self.xc).abs().flatten(1).sum(1) / (self.x0 - self.xc).abs().flatten(1).sum(1),
                    evals=self.evals.clone(), steps=torch.full_like(self.L, float(self.t)))
