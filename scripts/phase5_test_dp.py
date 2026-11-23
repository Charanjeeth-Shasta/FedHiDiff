import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from fedhidiff.privacy.dp_sgd import DPAccumulator

torch.manual_seed(0)

# 1) sigma=0: equals mean of manually clipped per-sample grads; clipping actually triggered
w = torch.nn.Parameter(torch.randn(5))
X, y, C = torch.randn(6, 5) * 3, torch.randn(6), 0.5
acc, manual = DPAccumulator([w], C, 0.0, 6), torch.zeros(5)
for x, t in zip(X, y):
    g, = torch.autograd.grad(((w * x).sum() - t) ** 2, [w])
    manual += g * min(1.0, C / (g.norm().item() + 1e-12))
    acc.add(((w * x).sum() - t) ** 2)
st = acc.finalize()
assert torch.allclose(w.grad, manual / 6, atol=1e-6), "clipped mean mismatch"
assert sum(n > C for n in st["norms"]) >= 1, "clipping never triggered"
print("test1 clipped mean OK")

# 2) sensitivity: adding one sample moves the clipped sum by at most C
def clipped_sum(idx):
    a = DPAccumulator([w], C, 0.0, 1)
    for i in idx:
        a.add(((w * X[i]).sum() - y[i]) ** 2)
    return a.acc[0].clone()

diff = (clipped_sum(range(6)) - clipped_sum(range(5))).norm().item()
assert diff <= C + 1e-6, diff
print(f"test2 sensitivity OK ({diff:.4f} <= {C})")

# 3) noise std: zero-gradient samples, std of (grad * B / C) must be sigma
w2 = torch.nn.Parameter(torch.zeros(4000))
gen = torch.Generator().manual_seed(1)
vals = []
for _ in range(20):
    a = DPAccumulator([w2], 2.0, 1.5, 4, gen)
    a.add((w2 * 0).sum())
    a.finalize()
    vals.append(w2.grad * 4 / 2.0)
v = torch.cat(vals)
assert abs(v.std().item() - 1.5) < 0.05 and abs(v.mean().item()) < 0.02, (v.std().item(), v.mean().item())
print(f"test3 noise std OK ({v.std().item():.3f} vs 1.5)")

# 4) empty batch (no samples drawn) still finalizes with noise only
a = DPAccumulator([w2], 2.0, 1.5, 4, gen)
a.finalize()
assert w2.grad.abs().sum() > 0
print("test4 empty batch OK")
print("ALL DP TESTS PASSED")