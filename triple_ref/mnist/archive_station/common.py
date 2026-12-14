"""Shared pieces for the MNIST triple-reference experiment.

Scenario (semi-synthetic, planted ground truth):
  * a digit-reading station S whose crops always contain part of a printed field separator (a dash
    at mid-height on the right, as in "12-07") -- routine bias, the analogue of the toy's force bias;
  * today a smear stroke appears at the top-left of a '1' (the fault, analogue of the locator drift);
  * the model then reads 7.  Score explained: f(x) = p_7(x)  (softmax probability of the wrong class).
Regions used to summarise pixel attributions: F (smear), M (separator mark), X (digit ink), B (rest).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/nfs/turbo/coe-sunwbgt/xysong/Triple-Baseline-IG/tri_ref_mnist/data"   # raw MNIST files (read only)
CKPT = os.path.join(HERE, "..", "checkpoints", "cnn_mnist.pt")   # shared CNN
TRUE, WRONG = 1, 7
REGIONS = ["F smear", "M mark", "X digit ink", "B background"]

# ---- scenario parameters (fixed after scout.py)
MARK_ROWS, MARK_COLS, MARK_INT = (13, 15), (18, 24), 0.5   # printed separator dash (chosen by scout2.py)
TOP_SKIP = 3                                           # rows ignored when locating the top of the digit
FAULT_LEN, FAULT_INT = 7, 1.0                          # smear: 2-px-high stroke going left from the top


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.f1 = nn.Linear(64 * 7 * 7, 128)
        self.f2 = nn.Linear(128, 10)

    def forward(self, x):
        x = Fn.max_pool2d(Fn.relu(self.c1(x)), 2)
        x = Fn.max_pool2d(Fn.relu(self.c2(x)), 2)
        return self.f2(Fn.relu(self.f1(x.flatten(1))))


def load_mnist():
    from torchvision import datasets
    tr = datasets.MNIST(DATA_DIR, train=True, download=False)
    te = datasets.MNIST(DATA_DIR, train=False, download=False)
    f = lambda d: d.data.float().div(255.0).unsqueeze(1).numpy()
    return f(tr), tr.targets.numpy(), f(te), te.targets.numpy()


def load_model(device):
    m = CNN().to(device)
    m.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ---------------------------------------------------------------- scenario construction
def add_mark(x, rng=None, inten=MARK_INT):
    """Printed separator dash. Routine jitter: intensity +-0.05 (when rng is given)."""
    x = x.copy()
    a = inten + (rng.uniform(-0.05, 0.05) if rng is not None else 0.0)
    (r0, r1), (c0, c1) = MARK_ROWS, MARK_COLS
    x[0, r0:r1, c0:c1] = np.maximum(x[0, r0:r1, c0:c1], a)
    return x


def add_fault(x, length=FAULT_LEN, inten=FAULT_INT):
    """Smear stroke attached to the top of the digit, going left (turns a 1 into a 7)."""
    x = x.copy()
    ink = x[0] > 0.5
    ink[:TOP_SKIP] = False
    rows = np.where(ink.any(1))[0]
    if len(rows) == 0:
        return None
    t = rows[0]
    c0 = np.where(ink[t])[0][0]
    a = max(1, c0 - length)
    x[0, t, a:c0 + 1] = np.maximum(x[0, t, a:c0 + 1], inten)
    if t + 1 < 28:
        x[0, t + 1, a:c0 + 1] = np.maximum(x[0, t + 1, a:c0 + 1], 0.6 * inten)
    return x


def regions(x_clean, x_mark, x_full):
    """Boolean masks (4, 28, 28): F smear, M mark, X digit ink, B background."""
    F = (x_full - x_mark)[0] > 1e-6
    M = ((x_mark - x_clean)[0] > 1e-6) & ~F
    X = (x_clean[0] > 0.1) & ~F & ~M
    B = ~(F | M | X)
    return np.stack([F, M, X, B])


def slant(x):
    """Writing slant dx/dy of the ink (y downward): negative = top leans right ('/')."""
    yy, xx = np.nonzero(x[0] > 0.3)
    if len(yy) < 5:
        return 0.0
    c = np.cov(xx, yy)
    return c[0, 1] / c[1, 1]


# ---------------------------------------------------------------- attribution utilities
def score(model, z):
    return torch.softmax(model(z), 1)[:, WRONG]


def grad(model, z, bs=8192):
    out = []
    for i in range(0, len(z), bs):
        zz = z[i:i + bs].clone().requires_grad_(True)
        g, = torch.autograd.grad(score(model, zz).sum(), zz)
        out.append(g)
    return torch.cat(out)


def ig(model, x, B, steps=64, bs=8192):
    """IG of f = p_7 from each baseline in B [M,1,28,28] to x [1,1,28,28] (midpoint Riemann)."""
    al = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    M = len(B)
    acc = torch.zeros_like(B)
    per = max(1, bs // steps)
    for i in range(0, M, per):
        b = B[i:i + per]
        pts = b[:, None] + al[None, :, None, None, None] * (x[None] - b[:, None])   # [m,S,1,28,28]
        g = grad(model, pts.reshape(-1, 1, 28, 28), bs).reshape(pts.shape)
        acc[i:i + per] = g.mean(1) * (x - b)
    return acc


def region_sums(A, masks):
    """A [M,1,28,28] torch, masks (4,28,28) bool -> [M,4] signed region sums."""
    m = torch.as_tensor(masks, device=A.device, dtype=A.dtype)
    return torch.einsum("mhw,khw->mk", A[:, 0], m)


def region_l2(G, masks):
    m = torch.as_tensor(masks, device=G.device, dtype=G.dtype)
    return torch.sqrt(torch.einsum("mhw,khw->mk", G[:, 0] ** 2, m))


def smooth_uniform(M, sigma=2.0, device="cuda", gen=None):
    """Spatially smooth noise field, marginally Uniform[-1,1] (Gaussian copula), correlation length ~sigma px."""
    k = torch.arange(-6, 7, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (k / sigma) ** 2)
    k2 = (k[:, None] * k[None, :]); k2 = k2 / k2.sum()
    z = torch.randn(M, 1, 28 + 12, 28 + 12, device=device, generator=gen)
    z = Fn.conv2d(z, k2[None, None])                       # valid conv -> 28x28
    z = z / torch.sqrt((k2 ** 2).sum())                    # unit marginal variance
    return torch.erf(z / np.sqrt(2.0))                     # marginally Uniform[-1,1]
