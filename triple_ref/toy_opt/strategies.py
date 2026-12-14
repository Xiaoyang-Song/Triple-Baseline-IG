"""Update rules: a gradient step plus an optional knowledge-guided adjustment.

One step with knowledge k:
    1. adjustment candidates   z = x + a * M_k (b - x)        (k = N or O, b from the reference)
                               z = x + a * r * dir_C(r)       (k = C(r), finite-radius slope)
    2. keep the best feasible candidate (or x itself)
    3. gradient step from it, step size by line search
    4. accept only if the loss F decreases
k = None gives plain projected gradient descent with line search.

M_k is the attribution mask: move feature i toward b only if IG of the loss says it carries a
positive share of F(x) - F(b). Variants with suffix "copy" use M = all actuators (no attribution).
"""
import numpy as np
from common import (D, MUT, MU_N, LO, HI, Counter, cost, feasible, history_pool, TOL, ep_pool)

ETAS = np.r_[0.0, 2.0 ** -np.arange(0, 9)]   # line-search grid, largest step 1
ALPHAS = np.array([0.25, 0.5, 1.0])
M_REF = 32
L_IG = 16


def project_dir(x, d):
    """Drop direction components that push an actuator further into an active bound."""
    d = d * MUT
    d = np.where((x <= LO + 1e-9) & (d < 0), 0.0, d)
    return np.where((x >= HI - 1e-9) & (d > 0), 0.0, d)


def gd_refine(z, ep, ctr, scale=None):
    g = ctr.grad(z)[0]
    if scale is not None:
        g = g * scale
    g = -project_dir(z, -g)
    Z = feasible(z[None] - ETAS[:, None] * g[None], ep["x0"], ep["c"], ep["B"])
    Fz = ctr.F(Z)
    j = int(np.argmin(Fz))
    return Z[j], Fz[j]


def ig_mask(Z):
    """Actuators whose IG carries at least 5% of the positive loss share."""
    pos = np.clip(Z, 0, None)
    tot = pos.sum(1, keepdims=True)
    return (pos > 0.05 * np.maximum(tot, 1e-12)) & MUT[None]


def proposals(x, ep, k, ctr, rng, ctx):
    """Adjustment candidates for knowledge k (rows), before feasibility."""
    if k is None:
        return np.empty((0, D))
    kind = k.split(":")[0]
    if kind in ("N", "Ncopy", "O", "Ocopy") and not ep["has" + kind[0]]:
        return np.empty((0, D))                    # reference unavailable: GD part only
    if kind in ("N", "Ncopy"):
        B = history_pool(M_REF, rng, ep["mu"])
    elif kind in ("O", "Ocopy"):
        pool = ep_pool(ep, ctx["good"], ctx["setup"], ctx.get("stale"))
        d = cost(pool, x, ep["c"])
        B = pool[np.argsort(d)[:M_REF]]          # compatible = nearest in adjustment cost
    elif kind == "C":
        r = float(k.split(":")[1])
        U = rng.uniform(-1, 1, (M_REF, D)) * MUT
        B = x + r * U
        Z = ctr.ig(x, B, L_IG)
        dlt = x - B                                # Z_i = dlt_i * average path slope
        slope = (Z * dlt).sum(0) / np.maximum((dlt ** 2).sum(0), 1e-12)
        dirn = project_dir(x, -slope / np.where(ep["c"] > 0, ep["c"], np.inf))
        if np.abs(dirn).max() < 1e-12:
            return np.empty((0, D))
        dirn = dirn / np.abs(dirn).max()
        return x + ALPHAS[:, None] * r * dirn[None]
    else:
        raise ValueError(k)
    if kind.endswith("copy"):
        Mk = np.repeat(MUT[None], len(B), 0)
    else:
        Mk = ig_mask(ctr.ig(x, B, L_IG))
    Zc = x[None, None] + ALPHAS[None, :, None] * (Mk[:, None] * (B - x)[:, None])
    return Zc.reshape(-1, D)


def step(x, Fx, ep, k, ctr, rng, ctx, gd_scale=None):
    P = proposals(x, ep, k, ctr, rng, ctx)
    z, Fz = x, Fx
    if len(P):
        P = feasible(P, ep["x0"], ep["c"], ep["B"])
        FP = ctr.F(P)
        j = int(np.argmin(FP))
        if FP[j] < Fz:
            z, Fz = P[j], FP[j]
    z2, Fz2 = gd_refine(z, ep, ctr, gd_scale)
    if Fz2 < Fz:
        z, Fz = z2, Fz2
    if Fz < Fx - 1e-12:
        return z, Fz, True
    return x, Fx, False


def run_policy(ep, policy, rng, ctx, T=20, gd_scale=None, start=None, trace=False):
    """policy(t, state) -> knowledge k (None, 'N', 'O', 'C:r', ...)."""
    ctr = Counter()
    x = ep["x0"].copy() if start is None else feasible(start, ep["x0"], ep["c"], ep["B"])[0]
    Fx = ctr.F(x)[0]
    hist = [(x.copy(), None)]
    t_succ = 0 if np.sqrt(Fx) <= TOL else None
    state = dict(stall=0, rel=1.0, F=Fx)
    for t in range(T):
        if t_succ is not None:
            break
        state["x"] = x
        k = policy(t, state)
        Fprev = Fx
        x, Fx, ok = step(x, Fx, ep, k, ctr, rng, ctx, gd_scale)
        state["rel"] = (Fprev - Fx) / max(Fprev, 1e-12)
        state["stall"] = 0 if state["rel"] > 0.1 else state["stall"] + 1
        state["F"] = Fx
        hist.append((x.copy(), k))
        if np.sqrt(Fx) <= TOL:
            t_succ = t + 1
    out = dict(success=t_succ is not None, steps=t_succ if t_succ is not None else T,
               absf=float(np.sqrt(Fx)), cost=float(cost(x, ep["x0"], ep["c"])[0]), evals=ctr.n)
    if trace:
        out["path"] = np.array([h[0] for h in hist])
        out["ks"] = [h[1] for h in hist]
    return out


def run_adam(ep, rng, ctx, T=20, lr=0.05, trace=False):
    ctr = Counter()
    x0, c, B = ep["x0"], ep["c"], ep["B"]
    x = x0.copy()
    m = np.zeros(D); v = np.zeros(D)
    best_x, best_F = x.copy(), ctr.F(x)[0]
    path = [x.copy()]
    t_succ = 0 if np.sqrt(best_F) <= TOL else None
    for t in range(T):
        if t_succ is not None:
            break
        g = ctr.grad(x)[0] * MUT
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        mh, vh = m / (1 - 0.9 ** (t + 1)), v / (1 - 0.999 ** (t + 1))
        x = feasible(x - lr * mh / (np.sqrt(vh) + 1e-8), x0, c, B)[0]
        Fx = ctr.F(x)[0]
        if Fx < best_F:
            best_x, best_F = x.copy(), Fx
        path.append(best_x.copy())
        if np.sqrt(best_F) <= TOL:
            t_succ = t + 1
    out = dict(success=t_succ is not None, steps=t_succ if t_succ is not None else T,
               absf=float(np.sqrt(best_F)), cost=float(cost(best_x, x0, c)[0]), evals=ctr.n)
    if trace:
        out["path"] = np.array(path)
    return out
