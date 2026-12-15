"""Independent 'semantic judge': a differently built CNN, adversarially trained (PGD, L-inf 0.3).
It stands in for a human reader. It is never queried inside an update; it only scores the result.
"""
import os, sys, time
import torch, torch.nn as nn, torch.nn.functional as Fn
from mnist_base import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))
JCKPT = os.path.join(HERE, "checkpoints", "judge_pgd.pt")


class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 32, 5, padding=2); self.c2 = nn.Conv2d(32, 64, 5, padding=2)
        self.f1 = nn.Linear(64 * 7 * 7, 1024); self.f2 = nn.Linear(1024, 10)

    def forward(self, x):
        x = Fn.max_pool2d(Fn.relu(self.c1(x)), 2); x = Fn.max_pool2d(Fn.relu(self.c2(x)), 2)
        return self.f2(Fn.relu(self.f1(x.flatten(1))))


def load_judge(dev):
    j = Judge().to(dev); j.load_state_dict(torch.load(JCKPT, map_location=dev, weights_only=True)); j.eval()
    for p in j.parameters():
        p.requires_grad_(False)
    return j


if __name__ == "__main__":
    torch.manual_seed(0); dev = "cuda"
    xtr, ytr, xte, yte = load_mnist()
    X = torch.tensor(xtr, device=dev); Y = torch.tensor(ytr, device=dev)
    Xt = torch.tensor(xte, device=dev); Yt = torch.tensor(yte, device=dev)
    j = Judge().to(dev); opt = torch.optim.Adam(j.parameters(), 1e-3)
    EPS, STEP, K = 0.3, 0.05, 10

    def pgd(x, y, k=K):
        d = (torch.rand_like(x) * 2 - 1) * EPS
        for _ in range(k):
            d.requires_grad_(True)
            l = Fn.cross_entropy(j((x + d).clamp(0, 1)), y)
            g, = torch.autograd.grad(l, d)
            d = (d.detach() + STEP * g.sign()).clamp(-EPS, EPS)
        return (x + d).clamp(0, 1).detach()

    t0 = time.time()
    for ep in range(12):
        if ep == 9:
            for g in opt.param_groups: g["lr"] = 1e-4
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 128):
            idx = perm[i:i + 128]; x, y = X[idx], Y[idx]
            j.eval(); xa = pgd(x, y); j.train()
            loss = Fn.cross_entropy(j(xa), y)
            opt.zero_grad(); loss.backward(); opt.step()
        j.eval()
        with torch.no_grad():
            acc = (j(Xt).argmax(1) == Yt).float().mean().item()
        xa = pgd(Xt[:2000], Yt[:2000], 20)
        with torch.no_grad():
            rob = (j(xa).argmax(1) == Yt[:2000]).float().mean().item()
        print(f"epoch {ep} clean {acc:.4f} pgd20 {rob:.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(j.state_dict(), JCKPT)
