"""fedhidiff/privacy/dp_sgd.py - Phase 5.2: per-sample-clipped Gaussian DP-SGD gradient (no Opacus here)."""
import torch


class DPAccumulator:
    """add(loss) once per sampled example; finalize() writes p.grad = (sum clipped grads + N(0, (sigma*C)^2)) / B_expected."""

    def __init__(self, params, clip, sigma, expected_batch, generator=None):
        self.params = list(params)
        self.C, self.sigma, self.B, self.gen = clip, sigma, float(expected_batch), generator
        self.acc = [torch.zeros_like(p) for p in self.params]
        self.norms, self.n = [], 0

    def add(self, loss):
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite per-sample loss")
        grads = torch.autograd.grad(loss, self.params, allow_unused=True)
        grads = [torch.zeros_like(p) if g is None else g for g, p in zip(grads, self.params)]
        norm = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads)))
        scale = min(1.0, self.C / (norm + 1e-12))
        torch._foreach_add_(self.acc, grads, alpha=scale)
        self.norms.append(norm)
        self.n += 1
        return norm

    def finalize(self):
        d = sum(p.numel() for p in self.params)
        sig = float(torch.sqrt(sum((a.float() ** 2).sum() for a in self.acc)))
        for p, a in zip(self.params, self.acc):
            g = a.clone()
            if self.sigma > 0:
                g += torch.randn(a.shape, generator=self.gen, device=a.device, dtype=a.dtype) * (self.sigma * self.C)
            p.grad = g / self.B
            a.zero_()
        stats = {"n": self.n, "norms": self.norms, "signal_norm": sig / self.B,
                 "noise_norm": self.sigma * self.C * d ** 0.5 / self.B}
        self.norms, self.n = [], 0
        return stats