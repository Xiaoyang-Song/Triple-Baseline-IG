"""IG-guided repair of misread digits: shared pieces.

Task. A deployed digit x_clean (true class y) gets a fault (an added stroke or an erased spot) and the
classifier misreads it. Edit the faulted image x0 so that the classifier reads y again, within an L1
budget B on the edit, and so that the edit is *semantic*: an independent, adversarially trained judge
must also read y. The judge is never queried by the optimizer; it stands in for a human reader.

Knowledge (as in the toy):
  N  history   - 16 earlier captures of the same item (small shifts, gain and noise).
  O  exemplars - the 16 nearest training images of the desired class y (the database).
  C  local box - random points in an L-inf box of radius r around x.

Situations (validity of the knowledge):
  0 sudden fault                history clean,          database aligned           -> N or O
  1 sudden fault, new scanner   history clean,          database misaligned (shift) -> N
  2 persistent fault            history has the fault,  database aligned           -> O
  3 attacked input              an adversarial perturbation printed on the item: every capture carries it,
                                the meaning is intact (the judge still reads y)  -> a local step (C)
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
from mnist_base import load_mnist, load_model      # noqa: E402  (target CNN, 98.98% test accuracy)
from judge import load_judge                        # noqa: E402

SITUATIONS = ["sudden fault", "sudden fault, new scanner", "persistent fault", "attacked input"]
SIT_P = (0.29, 0.36, 0.20, 0.15)   # drawn so that the kept episodes are roughly balanced (fault search succeeds at different rates)
SHIFT = 3
ATTACK_MARGIN = 3.0
BETA = (1.0, 1.3)    # budget = U[BETA] x cheapest semantic repair found by any single rule
KAPPA = 3.0          # required logit margin of y over every other class
M_REF = 16           # references per family
DEV = "cuda"
EPS_FILE = os.path.join(HERE, "results", "episodes.pt")


def loss(model, x, y):
    """L(x) = relu(max_{k != y} z_k - z_y + KAPPA); x [N,1,28,28], y [N]."""
    z = model(x)
    zy = z.gather(1, y[:, None])[:, 0]
    z2 = z.scatter(1, y[:, None], -1e9).max(1).values
    return Fn.relu(z2 - zy + KAPPA)


def restyle(x, g):
    """New scanner: the digit sits off-centre (shift of SHIFT px along a random diagonal)."""
    sh = torch.randint(0, 4, (len(x),), generator=g, device=DEV)
    dr = torch.tensor([1, 1, -1, -1], device=DEV)[sh] * SHIFT; dc = torch.tensor([1, -1, 1, -1], device=DEV)[sh] * SHIFT
    return torch.stack([torch.roll(x[i], (int(dr[i]), int(dc[i])), (1, 2)) for i in range(len(x))])


def _grid():
    g = torch.arange(28, dtype=torch.float32, device=DEV)
    return g[None, :, None], g[None, None, :]          # rows, cols


def stroke(p0, p1, width=1.0):
    """Anti-aliased line segments; p0, p1 [N,2] (row, col). Returns [N,28,28] in [0,1]."""
    R, C = _grid()
    d = p1 - p0
    L2 = (d ** 2).sum(1).clamp_min(1e-6)
    t = (((R - p0[:, 0, None, None]) * d[:, 0, None, None] + (C - p0[:, 1, None, None]) * d[:, 1, None, None])
         / L2[:, None, None]).clamp(0, 1)
    pr = p0[:, 0, None, None] + t * d[:, 0, None, None]; pc = p0[:, 1, None, None] + t * d[:, 1, None, None]
    dist = ((R - pr) ** 2 + (C - pc) ** 2).sqrt()
    return (width + 0.5 - dist).clamp(0, 1)


def disk(c, r):
    R, C = _grid()
    dist = ((R - c[:, 0, None, None]) ** 2 + (C - c[:, 1, None, None]) ** 2).sqrt()
    return (r[:, None, None] - dist + 0.5).clamp(0, 1)


def apply_fault(x, add, erase):
    """x [N,1,28,28]; add/erase [N,28,28]."""
    return torch.maximum(x * (1 - erase[:, None]), add[:, None])


def random_faults(x, g, n):
    """n candidate faults per image: half added strokes, half erased disks on ink. Returns add, erase [N*n,28,28]."""
    N = x.shape[0]
    xx = x.repeat_interleave(n, 0)
    kind = (torch.rand(N * n, generator=g, device=DEV) < 0.5)
    ang = torch.rand(N * n, generator=g, device=DEV) * np.pi
    ln = 5 + 9 * torch.rand(N * n, generator=g, device=DEV)
    ctr = 5 + 18 * torch.rand(N * n, 2, generator=g, device=DEV)
    dv = torch.stack([torch.sin(ang), torch.cos(ang)], 1) * ln[:, None] / 2
    add = stroke(ctr - dv, ctr + dv) * kind[:, None, None]
    # erase: a disk centred on a random inked pixel
    ink = (xx[:, 0] > 0.5).flatten(1).float() + 1e-6
    idx = torch.multinomial(ink, 1, generator=g)[:, 0]
    c = torch.stack([idx // 28, idx % 28], 1).float()
    r = 2 + 1.5 * torch.rand(N * n, generator=g, device=DEV)
    erase = disk(c, r) * (~kind)[:, None, None]
    return add, erase


def views(x, add, erase, persistent, g, m=M_REF, pert=None):
    """m earlier captures of the same item: shift by up to 1 px, gain 0.85-1, noise 0.03.
    A persistent fault sits on the scanner, so it is applied to every capture at the same place."""
    N = x.shape[0]
    out = []
    for k in range(m):
        s = torch.randint(-1, 2, (N, 2), generator=g, device=DEV) if k else torch.zeros(N, 2, dtype=torch.long, device=DEV)
        v = torch.stack([torch.roll(x[i], (int(s[i, 0]), int(s[i, 1])), (1, 2)) for i in range(N)])
        v = v * (0.85 + 0.15 * torch.rand(N, 1, 1, 1, generator=g, device=DEV))
        v = (v + 0.03 * torch.randn(v.shape, generator=g, device=DEV)).clamp(0, 1)
        v = torch.where(persistent[:, None, None, None], apply_fault(v, add, erase), v)
        if pert is not None:                     # printed perturbation: moves with the item
            pv = torch.stack([torch.roll(pert[i], (int(s[i, 0]), int(s[i, 1])), (1, 2)) for i in range(N)])
            v = (v + pv).clamp(0, 1)
        out.append(v)
    return torch.stack(out, 1)                          # [N,m,1,28,28]
