"""Check attack success rates and the 7-style split before the main run."""
import numpy as np, torch
import common as C
dev = "cuda"
trx, try_, tex, tey = C.load_mnist(); m = C.load_model(dev)
T = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)
x = T(tex[tey == 1][:300])
def pgd(x, eps, steps=100, a=0.01):
    d = torch.zeros_like(x)
    for _ in range(steps):
        g = C.grad(m, (x + d).clamp(0, 1))
        d = (d + a * g.sign()).clamp(-eps, eps)
    return (x + d).clamp(0, 1)
def patch(x, k, r0=3, c0=3, steps=300):
    mask = torch.zeros_like(x); mask[..., r0:r0 + k, c0:c0 + k] = 1
    p = torch.full_like(x, 0.5).requires_grad_(True)
    opt = torch.optim.Adam([p], 0.05)
    for _ in range(steps):
        z = x * (1 - mask) + mask * p.clamp(0, 1)
        loss = -C.score(m, z).clamp(max=5).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return (x * (1 - mask) + mask * p.clamp(0, 1)).detach()
with torch.no_grad(): print("clean read 1:", (m(x).argmax(1) == 1).float().mean().item())
for eps in (0.1, 0.15, 0.2):
    xa = pgd(x, eps)
    with torch.no_grad(): o = m(xa)
    print(f"PGD eps={eps}: read 7 {(o.argmax(1)==7).float().mean():.2f}, margin median {C.score(m, xa).median():.2f}")
for k in (5, 6, 8):
    for (r0, c0) in ((3, 3), (3, 17), (20, 3)):
        xa = patch(x, k, r0, c0)
        with torch.no_grad(): o = m(xa)
        print(f"patch {k}x{k} at ({r0},{c0}): read 7 {(o.argmax(1)==7).float().mean():.2f}")
tr7 = trx[try_ == 7]
cb = np.array([C.crossbar(z) for z in tr7])
print("7s crossbar run quantiles", np.quantile(cb, [.5, .8, .9, .95, .98]), " count>=7:", (cb >= 7).sum(), "of", len(cb))
