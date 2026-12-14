"""Toy assembly process for knowledge-guided optimization (stage 1).

Same response as the attribution toy (triple_ref/toy/toy_example.py), plus one actuator the
model does not use, so that a budget can be wasted:

    x1  locator offset [mm]     actuator   hard stop at 0.2 mm (flat response beyond it)
    x2  joining force  [kN]     actuator   linear, bounded by the joining spec [9.6, 10.6]
    x3  compensation   [-]      actuator   gated: acts only when x1 < 0
    x4  ambient temp   [C]      immutable  sensor, not used by the model
    x5  clamp pressure [bar]    actuator   not used by the model (good parts were made at
                                           varied clamp settings, so copying them wastes budget)

    f(x) = g(x1) + (x2 - 10) + 3 x3 sigma(-10 x1),     loss F = f^2,   target |f| <= TOL

Adjustment cost C(x) = sum_i c_i |x_i - x0_i| over actuators, budget C(x) <= B.
"""
import numpy as np

NAMES = ["x1 locator", "x2 force", "x3 comp", "x4 temp", "x5 clamp"]
D = 5
MUT = np.array([1, 1, 1, 0, 1], bool)
LO = np.array([-1.0, 9.6, -1.0, -np.inf, 3.0])
HI = np.array([1.0, 10.6, 1.0, np.inf, 7.0])
STOP, SLOPE, SHARP, GATE = 0.2, 3.0, 30.0, 10.0
TOL = 0.1


def sig(u):
    return 1.0 / (1.0 + np.exp(-u))


def f(X):
    X = np.atleast_2d(X)
    g = SLOPE * (STOP - np.logaddexp(0, SHARP * (STOP - X[:, 0])) / SHARP)
    return g + (X[:, 1] - 10) + 3 * X[:, 2] * sig(-GATE * X[:, 0])


def grad_f(X):
    X = np.atleast_2d(X)
    s = sig(-GATE * X[:, 0])
    G = np.zeros_like(X)
    G[:, 0] = SLOPE * sig(SHARP * (STOP - X[:, 0])) - 3 * GATE * X[:, 2] * s * (1 - s)
    G[:, 1] = 1.0
    G[:, 2] = 3 * s
    return G


def F(X):
    return f(X) ** 2


def grad_F(X):
    return 2 * f(X)[:, None] * grad_f(X)


def ig_F(x, B, L=32):
    """IG of the loss F at x for each reference row of B (midpoint rule). Rows sum to F(x)-F(b)."""
    t = (np.arange(L) + 0.5) / L
    diff = x[None, :] - B
    P = B[:, None, :] + t[None, :, None] * diff[:, None, :]
    G = grad_F(P.reshape(-1, D)).reshape(P.shape).mean(axis=1)
    return diff * G


class Counter:
    """Counts model evaluations (one f or one grad f per input row)."""
    def __init__(self):
        self.n = 0

    def F(self, X):
        X = np.atleast_2d(X)
        self.n += len(X)
        return F(X)

    def grad(self, X):
        X = np.atleast_2d(X)
        self.n += len(X)
        return grad_F(X)

    def ig(self, x, B, L=32):
        self.n += len(B) * L
        return ig_F(x, B, L)


# ------------------------------------------------------------------ knowledge sources
MU_N = np.array([0.0, 10.5, 0.0, 25.0, 5.0])        # routine production (chronic +0.5 kN bias)
SD_N = np.array([0.1, 0.2, 0.05, 0.5, 0.1])


def history_pool(n, rng, mu=MU_N):
    return mu + SD_N * rng.standard_normal((n, D))


def good_pool(rng, n=6000):
    """Desired-outcome parts (|f| <= 0.2) from two setups; clamp pressure varied (irrelevant)."""
    A = np.column_stack([rng.normal(0, 0.05, n), rng.normal(10, 0.15, n), rng.normal(0, 0.05, n),
                         rng.normal(25, 0.5, n), rng.uniform(4, 6, n)])
    Bk = np.column_stack([rng.normal(-0.5, 0.05, n), rng.normal(10, 0.15, n), rng.normal(0.5, 0.05, n),
                          rng.normal(25, 0.5, n), rng.uniform(4, 6, n)])
    P = np.vstack([A, Bk])
    setup = np.r_[np.zeros(n, int), np.ones(n, int)]
    keep = np.abs(f(P)) <= 0.2
    return P[keep], setup[keep]


# ------------------------------------------------------------------ episodes
FAMILIES = ["sudden drift", "sudden drift, stale good parts", "slow drift", "tooling change"]
MU_OLD = np.array([0.5, 10.5, 0.0, 25.0, 5.0])     # routine of the old fixture (nominal locator offset 0.5 mm)


def make_episodes(n, rng, probs=(0.25, 0.2, 0.25, 0.3)):
    """Faulty parts. History and good parts always exist; what differs is whether they are still valid.

    sudden drift                    history clean, good parts valid       (N or O)
    sudden drift, stale good parts  history clean, good parts recorded under the old tooling (N)
    slow drift                      history drifted with the process, good parts valid        (O)
    tooling change                  history and good parts both from the old tooling          (C)
    """
    eps = []
    for _ in range(n):
        fam = int(rng.choice(4, p=probs))
        lo1 = 0.0 if fam <= 1 else 0.25
        x0 = np.array([rng.uniform(lo1, 0.6),                 # locator drift (saturated past 0.2)
                       rng.normal(10.5, 0.15),                # routine force bias
                       rng.normal(0.0, 0.02),
                       rng.normal(25.0, 1.0),
                       rng.normal(5.0, 0.1)])
        x0 = np.clip(x0, LO, HI)
        c = np.array([np.exp(rng.uniform(np.log(0.5), np.log(4))),   # locator rework
                      np.exp(rng.uniform(np.log(0.5), np.log(4))),   # force change
                      np.exp(rng.uniform(np.log(0.5), np.log(4))),   # compensation
                      0.0, 1.0])                                     # temp immutable, clamp
        B = rng.uniform(0.5, 3.0)
        mu = MU_N.copy()
        if fam == 2:
            mu[0] = x0[0] - rng.uniform(0.0, 0.05)             # history has drifted along
        if fam == 3:
            mu = MU_OLD.copy()                                 # history from the old tooling
        eps.append(dict(x0=x0, c=c, B=B, fam=fam, mu=mu, hasN=True, hasO=True, Ostale=fam in (1, 3)))
    return eps


def stale_pool(rng, n=6000):
    """'Good parts' recorded under the old tooling: good then, not under the current process."""
    return MU_OLD + np.array([0.05, 0.15, 0.03, 0.5, 0.0]) * rng.standard_normal((n, D)) \
        + np.c_[np.zeros((n, 4)), rng.uniform(-1, 1, n)]


def ep_pool(ep, good, setup, stale=None):
    """Good parts on record for this part: the valid pool, or the stale (old-tooling) pool."""
    return stale if ep.get("Ostale", False) else good


def cost(X, x0, c):
    X = np.atleast_2d(X)
    return (np.abs(X - x0) * c * MUT).sum(1)


def feasible(X, x0, c, B):
    """Clip to bounds, freeze immutables, then retract radially toward x0 into the budget."""
    X = np.atleast_2d(X).copy()
    X = np.clip(X, LO, HI)
    X[:, ~MUT] = x0[~MUT]
    C = cost(X, x0, c)
    s = np.minimum(1.0, B / np.maximum(C, 1e-12))
    return x0 + s[:, None] * (X - x0)


def oracle(ep, rng, n=60000):
    """Approximate best achievable |f| under the budget and the cheapest cost to reach TOL."""
    x0, c, B = ep["x0"], ep["c"], ep["B"]
    # sample displacements inside the weighted-L1 ball: random signs, Dirichlet budget shares
    # (random subsets of actuators too, because cheap solutions are sparse)
    k = MUT.sum()
    w = rng.dirichlet(np.ones(k), n) * rng.uniform(0, 1, (n, 1)) ** 0.5
    sub = rng.uniform(size=(n, k)) < rng.uniform(0.2, 1, (n, 1))
    sub[np.arange(n), rng.integers(0, k, n)] = True
    w = w * sub
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12) * rng.uniform(0, 1, (n, 1)) ** 0.5
    sg = rng.choice([-1, 1], (n, k))
    d = np.zeros((n, D))
    d[:, MUT] = sg * w * B / c[MUT]
    X = feasible(x0 + d, x0, c, B)
    fx = np.abs(f(X))
    ok = fx <= TOL
    min_cost = cost(X[ok], x0, c).min() if ok.any() else np.inf
    return float(fx.min()), float(min_cost)
