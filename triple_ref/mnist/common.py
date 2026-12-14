"""Shared pieces for the MNIST triple-reference attack-forensics experiment.

The explained input is the ATTACKED image x_adv = x_clean + delta (a '1' that the model reads as '7').
Score explained: f(x) = z_7(x) - z_1(x)  (logit margin: evidence for the wrong label 7 over the true 1).
x_clean is used only as ground truth (IG from x_clean to x_adv = what the attack changed) and for a
stability check (the same method applied before the attack).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = "/nfs/turbo/coe-sunwbgt/xysong/Triple-Baseline-IG/tri_ref_mnist/data"   # raw MNIST files (read only)
CKPT = os.path.join(HERE, "checkpoints", "cnn_mnist.pt")
TRUE, WRONG = 1, 7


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


def score(model, z):
    out = model(z)
    return out[:, WRONG] - out[:, TRUE]


def grad(model, z, bs=8192):
    out = []
    for i in range(0, len(z), bs):
        zz = z[i:i + bs].clone().requires_grad_(True)
        g, = torch.autograd.grad(score(model, zz).sum(), zz)
        out.append(g)
    return torch.cat(out)


def ig(model, x, B, steps=32, bs=8192):
    """IG of f from each baseline in B [M,1,28,28] to x [1,1,28,28] (midpoint Riemann)."""
    al = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    acc = torch.zeros_like(B)
    per = max(1, bs // steps)
    for i in range(0, len(B), per):
        b = B[i:i + per]
        pts = b[:, None] + al[None, :, None, None, None] * (x[None] - b[:, None])
        g = grad(model, pts.reshape(-1, 1, 28, 28), bs).reshape(pts.shape)
        acc[i:i + per] = g.mean(1) * (x - b)
    return acc


def crossbar(x):
    """Longest horizontal ink run in the middle rows (a European 7 has a crossbar there)."""
    ink = x[0, 11:18] > 0.4
    best = 0
    for row in ink:
        run = 0
        for v in row:
            run = run + 1 if v else 0
            best = max(best, run)
    return best
