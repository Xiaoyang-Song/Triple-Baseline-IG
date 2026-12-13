"""Motivating toy example: three reference types answer three different questions.

Process (score f = predicted dimensional deviation, target 0, higher = worse):
    x1  fixture offset [mm]       -- saturating effect 3*tanh(2*x1)
    x2  joining force  [kN]       -- linear effect (x2 - 10); nominal 10 kN
    x3  compensation   [-]        -- gated: only works when fixture is on the negative side
    x4  ambient temp   [C]        -- recorded sensor, NOT used by the model

    f(x) = 3 tanh(2 x1) + (x2 - 10) + 3 x3 sigma(-4 x1)

Story:
    * Routine (historical) production runs with a chronic +0.5 kN force bias (f ~ 0.5).
    * Today's part: fixture drifted to x1 = 2 (saturated), temp unusually high (28 C).
    * Good parts (|f| <= 0.2) come from two recipes:
        A: fixture restored (x1 ~ 0), force at nominal 10 kN, no compensation
        B: fixture switched to x1 ~ -1, compensation x3 ~ +1, force 10 kN
"""
import numpy as np

rng = np.random.default_rng(0)
NAMES = ["x1 fixture", "x2 force", "x3 comp", "x4 temp"]
D = 4


def sig(u):
    return 1.0 / (1.0 + np.exp(-u))


def f(X):
    X = np.atleast_2d(X)
    return 3 * np.tanh(2 * X[:, 0]) + (X[:, 1] - 10) + 3 * X[:, 2] * sig(-4 * X[:, 0])


def grad(X):
    X = np.atleast_2d(X)
    s = sig(-4 * X[:, 0])
    g = np.zeros_like(X)
    g[:, 0] = 6 / np.cosh(2 * X[:, 0]) ** 2 - 12 * X[:, 2] * s * (1 - s)
    g[:, 1] = 1.0
    g[:, 2] = 3 * s
    return g


def ig(x, B, L=256):
    """IG of f at x for each baseline row of B (midpoint rule, L nodes per path)."""
    t = (np.arange(L) + 0.5) / L
    diff = x[None, :] - B                                   # (M, d)
    P = B[:, None, :] + t[None, :, None] * diff[:, None, :]  # (M, L, d)
    G = grad(P.reshape(-1, D)).reshape(P.shape).mean(axis=1)
    return diff * G


def summarize(Z):
    m = Z.mean(0)
    sd = Z.std(0, ddof=1)
    rms = np.sqrt((Z ** 2).mean(0))
    ppos = (Z > 1e-3).mean(0)
    return m, sd, rms, ppos


def show(title, Z, B=None, extra=None):
    m, sd, rms, ppos = summarize(Z)
    print(f"\n--- {title} ---")
    print(f"{'feature':12s} {'mean':>8s} {'std':>8s} {'RMS':>8s} {'P(Z>0)':>8s}")
    for i in range(D):
        print(f"{NAMES[i]:12s} {m[i]:8.3f} {sd[i]:8.3f} {rms[i]:8.3f} {ppos[i]:8.2f}")
    if B is not None:
        res = Z.sum(1) - (f(x) - f(B))
        print(f"sum of mean = {m.sum():.3f};  f(x) - E f(B) = {f(x)[0] - f(B).mean():.3f};"
              f"  max |completeness residual| = {np.abs(res).max():.1e}")
    if extra:
        print(extra)
    return m


# ---------------------------------------------------------------- observation
x = np.array([2.0, 10.5, 0.0, 28.0])
print(f"f(x) = {f(x)[0]:.3f}   (target 0)")

# ---------------------------------------------------------------- N: historical
mu_N = np.array([0.0, 10.5, 0.0, 25.0])
sd_N = np.array([0.1, 0.2, 0.05, 0.5])
M = 4000
B_N = mu_N + sd_N * rng.standard_normal((M, D))
z_score = (x - mu_N) / sd_N
print("\nAnomaly z-scores vs history:", dict(zip(NAMES, np.round(z_score, 1))))
print(f"E f(B_N) = {f(B_N).mean():.3f}  (routine is biased by +0.5)")
Z_N = ig(x, B_N)
show("N  historical  (what changed vs routine?)", Z_N, B_N)

# ---------------------------------------------------------------- C: local
print("\n--- C  local  B_C = x + r U, U ~ Unif[-1,1]^4 ; scale-adjusted sensitivity S_C(r) ---")
print("grad f(x) =", np.round(grad(x)[0], 4))
print(f"{'r':>5s} " + " ".join(f"{n:>11s}" for n in NAMES) + "   mean Z_C (x1, x2)")
Z_C_store = {}
for r in [0.01, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
    U = rng.uniform(-1, 1, (M, D))
    B_C = x + r * U
    Z_C = ig(x, B_C)
    Z_C_store[r] = Z_C
    S = np.sqrt((Z_C ** 2).mean(0)) / (r * np.sqrt((U ** 2).mean(0)))
    print(f"{r:5.2f} " + " ".join(f"{s:11.3f}" for s in S) +
          f"   ({Z_C.mean(0)[0]:+.3f}, {Z_C.mean(0)[1]:+.3f})")

# ---------------------------------------------------------------- O: opposing (good outcome)
nA = nB = 6000
A = np.column_stack([rng.normal(0, 0.05, nA), rng.normal(10, 0.15, nA),
                     rng.normal(0, 0.05, nA), rng.normal(25, 0.5, nA)])
Bk = np.column_stack([rng.normal(-1, 0.1, nB), rng.normal(10, 0.15, nB),
                      rng.normal(0.97, 0.1, nB), rng.normal(25, 0.5, nB)])
trials = np.vstack([A, Bk])
recipe = np.r_[np.zeros(nA, int), np.ones(nB, int)]
good = np.abs(f(trials)) <= 0.2                      # condition on Y in Y*
B_O, rec_O = trials[good], recipe[good]
print(f"\nGood pool: {good.sum()} parts  (recipe A {np.sum(rec_O == 0)}, recipe B {np.sum(rec_O == 1)})")
Z_O = ig(x, B_O)
show("O  opposing (desired |f|<=0.2)  (what separates x from good parts?)", Z_O, B_O)
for k, nm in [(0, "recipe A"), (1, "recipe B")]:
    print(f"   {nm}: mean Z_O = {np.round(Z_O[rec_O == k].mean(0), 3)}")
Corr = np.corrcoef(Z_O[:, :3].T)
print("   corr(Z_O) among x1,x2,x3:\n", np.round(Corr, 2))
C_O = np.cov(Z_O.T)
print(f"   1'C_O 1 = {C_O.sum():.4f}  vs Var f(B_O) = {f(B_O).var(ddof=1):.4f};"
      f"  sum of diag variances = {np.trace(C_O):.3f}")

# ---------------------------------------------------------------- single-reference comparators
print("\n=================== comparators (single answer) ===================")
row = lambda v: " ".join(f"{a:8.3f}" for a in v)
print(f"{'method':34s}" + " ".join(f"{n.split()[0]:>8s}" for n in NAMES))
print(f"{'gradient at x':34s}{row(grad(x)[0])}")
U = rng.normal(0, 0.1, (M, D))
print(f"{'SmoothGrad (sigma=0.1)':34s}{row(grad(x + U).mean(0))}")
print(f"{'gradient x input':34s}{row(grad(x)[0] * x)}")
print(f"{'IG, zero baseline':34s}{row(ig(x, np.zeros((1, D)))[0])}")
print(f"{'IG, historical-mean baseline':34s}{row(ig(x, mu_N[None])[0])}")
pool = np.vstack([B_N, B_O[rng.choice(len(B_O), M)]])
Z_pool = ig(x, pool)
print(f"{'Expected Gradients (pooled data)':34s}{row(Z_pool.mean(0))}")
print(f"{'  [N mean]':34s}{row(Z_N.mean(0))}")
print(f"{'  [O mean]':34s}{row(Z_O.mean(0))}")

np.savez("/nfs/turbo/coe-sunwbgt/xysong/Triple-Baseline-IG/triple_ref/toy/toy_results.npz",
         Z_N=Z_N, Z_O=Z_O, rec_O=rec_O, Z_pool=Z_pool, x=x,
         **{f"Z_C_r{r}": v for r, v in Z_C_store.items()})
