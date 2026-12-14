"""Train the CNN on clean MNIST (the model being explained). Run on the GPU node."""
import os

import numpy as np
import torch
import torch.nn.functional as Fn

from common import CKPT, CNN, load_mnist

torch.manual_seed(0)
dev = "cuda"
trx, try_, tex, tey = load_mnist()
X, Y = torch.tensor(trx, device=dev), torch.tensor(try_, device=dev)
m = CNN().to(dev)
opt = torch.optim.Adam(m.parameters(), 1e-3)
for ep in range(6):
    perm = torch.randperm(len(X), device=dev)
    for i in range(0, len(X), 128):
        idx = perm[i:i + 128]
        loss = Fn.cross_entropy(m(X[idx]), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (m(torch.tensor(tex, device=dev)).argmax(1).cpu().numpy() == tey).mean()
    print(f"epoch {ep}: test acc {acc:.4f}", flush=True)
os.makedirs(os.path.dirname(CKPT), exist_ok=True)
torch.save(m.state_dict(), CKPT)
print("saved", CKPT)
