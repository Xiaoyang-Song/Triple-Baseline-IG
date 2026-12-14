"""Motivating toy example: three reference types answer three different questions.

Process (score f = predicted dimensional deviation, target 0, higher = worse):
    x1  locator offset [mm]       -- hard stop: the part follows the locator (slope 3) until it
                                     contacts a stop (slot end / mating flange) at x1 = 0.2 mm,
                                     then stays put: g(x1) = 3 * softmin(x1, 0.2)
    x2  joining force  [kN]       -- linear effect (x2 - 10); nominal 10 kN
    x3  compensation   [-]        -- gated: only acts when the locator is on the negative side
    x4  ambient temp   [C]        -- recorded sensor, NOT used by the model

    f(x) = g(x1) + (x2 - 10) + 3 x3 sigma(-10 x1)

Story:
    * Routine (historical) production runs with a chronic +0.5 kN force bias (f ~ 0.5).
    * Today's part: locator drifted to x1 = 0.35 mm (3.5 sigma), past the stop;
      temperature mildly high (26.5 C, 3 sigma).
    * Good parts (|f| <= 0.2) come from two setups:
        A: locator restored (x1 ~ 0), force at nominal 10 kN, no compensation
        B: second tooling setup, locator at x1 ~ -0.5 with compensation x3 ~ +0.5, force 10 kN
"""
import numpy as np

rng = np.random.default_rng(0)
NAMES = ["x1 locator", "x2 force", "x3 comp", "x4 temp"]
D = 4
STOP, SLOPE, SHARP = 0.2, 3.0, 30.0   # hard-stop position [mm], slope, corner sharpness
GATE = 10.0                           # compensation gate sigma(-GATE * x1)


def sig(u):
    return 1.0 / (1.0 + np.exp(-u))


def g_stop(x1):
    """Smooth hard stop: SLOPE * min(x1, STOP), corner smoothed by a softplus."""
    return SLOPE * (STOP - np.logaddexp(0, SHARP * (STOP - x1)) / SHARP)


def f(X):
    X = np.atleast_2d(X)
    return g_stop(X[:, 0]) + (X[:, 1] - 10) + 3 * X[:, 2] * sig(-GATE * X[:, 0])


def grad(X):
    X = np.atleast_2d(X)
    s = sig(-GATE * X[:, 0])
    g = np.zeros_like(X)
    g[:, 0] = SLOPE * sig(SHARP * (STOP - X[:, 0])) - 3 * GATE * X[:, 2] * s * (1 - s)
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


def ig2_gradpath(x, f_ref=0.0, eta=1e-3, K=20000, tol=1e-3):
    """Simplified IG^2 (Zhuo & Ge, TPAMI 2024, arXiv:2406.10852).

    GradPath: normalised gradient descent from x on (f(z) - f_ref)^2 until f(z) ~ f_ref; the end
    point is the generated baseline (GradCF). Attribution = path integral of grad f along GradPath
    (midpoint rule per step), so it sums to f(x) - f(GradCF).
    Simplification: the toy has no hidden layers, so the scalar score f stands in for the model
    representation, and the counterfactual target is the good level f_ref = 0 rather than a set
    of reference samples.
    """
    z = x.astype(float).copy()
    A = np.zeros_like(z)
    for _ in range(K):
        r = f(z)[0] - f_ref
        if abs(r) < tol:
            break
        g = grad(z)[0]
        z_new = z - np.sign(r) * eta * g / np.linalg.norm(g)
        A += (z - z_new) * grad(0.5 * (z + z_new))[0]
        z = z_new
    return A, z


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
x = np.array([0.35, 10.5, 0.0, 26.5])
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
print("\n--- C  local  B_C = x + r U, U ~ Unif[-1,1]^4 ---")
print("reported per feature, both divided by the perturbation size r/sqrt(3):")
print("  mean_C = mean Z_C / (r/sqrt3)   (direction: one-sided response)")
print("  std_C  = std  Z_C / (r/sqrt3)   (leverage per unit move; -> |grad f| as r -> 0)")
print("  S_C    = RMS  Z_C / (r/sqrt3) = sqrt(mean_C^2 + std_C^2)   (paper's combined summary)")
print("grad f(x) =", np.round(grad(x)[0], 4))
print("landmarks: r = x1 - 0.2 = 0.15 box reaches the stop; r = x1 = 0.35 box reaches x1 < 0 (gate opens)")
print(f"{'r':>6s}  {'mean_C (x1, x2, x3)':>24s}  {'std_C (x1, x2, x3)':>24s}  {'P(Z1>0)':>7s}  {'S_C (x1, x2, x3)':>24s}")
R_C = [0.01, 0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0]
rng_C = np.random.default_rng(1)          # C has its own stream ...
rng.uniform(-1, 1, (7 * M, D))            # ... and the main stream is advanced exactly as in the 7-radius
                                          # version, so the N / O / comparator draws are unchanged
Z_C_store, B_C_store = {}, {}
v3 = lambda v: " ".join(f"{a:7.3f}" for a in v[:3])
for r in R_C:
    U = rng_C.uniform(-1, 1, (M, D))
    B_C = x + r * U
    Z_C = ig(x, B_C)
    Z_C_store[r], B_C_store[r] = Z_C, B_C
    sc = r / np.sqrt(3)
    print(f"{r:6.3f}  {v3(Z_C.mean(0) / sc):>24s}  {v3(Z_C.std(0, ddof=1) / sc):>24s}"
          f"  {(Z_C[:, 0] > 1e-6).mean():7.2f}  {v3(np.sqrt((Z_C ** 2).mean(0)) / sc):>24s}")

# ---------------------------------------------------------------- O: opposing (good outcome)
nA = nB = 6000
A = np.column_stack([rng.normal(0, 0.05, nA), rng.normal(10, 0.15, nA),
                     rng.normal(0, 0.05, nA), rng.normal(25, 0.5, nA)])
Bk = np.column_stack([rng.normal(-0.5, 0.05, nB), rng.normal(10, 0.15, nB),
                      rng.normal(0.5, 0.05, nB), rng.normal(25, 0.5, nB)])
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
A_IG2, cf_IG2 = ig2_gradpath(x)
print(f"{'IG^2 (GradPath, simplified)':34s}{row(A_IG2)}")
print(f"{'  GradCF baseline':34s}{row(cf_IG2)}   f = {f(cf_IG2)[0]:.3f}")
print(f"{'  [O mean]':34s}{row(Z_O.mean(0))}")

np.savez("/nfs/turbo/coe-sunwbgt/xysong/Triple-Baseline-IG/triple_ref/toy/toy_results.npz",
         Z_N=Z_N, Z_O=Z_O, rec_O=rec_O, Z_pool=Z_pool, x=x, A_IG2=A_IG2, cf_IG2=cf_IG2,
         **{f"Z_C_r{r}": v for r, v in Z_C_store.items()})
