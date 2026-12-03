"""fedhidiff/privacy/accountant.py - Phase 5.1: privacy accounting only (no training code)."""
from opacus.accountants.analysis import rdp as _rdp

ALPHAS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))   # Opacus defaults


def epsilon(noise_multiplier, sample_rate, steps, delta, alphas=ALPHAS):
    """(eps, best_alpha) after `steps` Poisson-subsampled Gaussian steps (RDP -> (eps, delta))."""
    if noise_multiplier <= 0:
        return float("inf"), None
    r = _rdp.compute_rdp(q=sample_rate, noise_multiplier=noise_multiplier, steps=steps, orders=alphas)
    eps, best = _rdp.get_privacy_spent(orders=alphas, rdp=r, delta=delta)
    return float(eps), float(best)


def calibrate_sigma(target_eps, delta, sample_rate, steps, tol=1e-3):
    """Smallest sigma (within tol) whose eps <= target_eps. Returns sigma on the safe (private) side."""
    lo, hi = 0.2, 1.0
    while epsilon(lo, sample_rate, steps, delta)[0] <= target_eps and lo > 1e-3:   # loose target: sigma < 0.2 suffices
        hi, lo = lo, lo / 2
    while epsilon(hi, sample_rate, steps, delta)[0] > target_eps:
        lo, hi = hi, hi * 2
        if hi > 1e3:
            raise ValueError("cannot reach target epsilon")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if epsilon(mid, sample_rate, steps, delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def client_plan(n_samples, expected_batch, steps, target_eps, delta):
    """Per-client DP parameters. n_samples: {cid: N}. Returns {cid: dict}."""
    plan = {}
    for cid, n in n_samples.items():
        q = expected_batch / n
        sigma = calibrate_sigma(target_eps, delta, q, steps)
        eps, alpha = epsilon(sigma, q, steps, delta)
        plan[cid] = {"n": n, "q": q, "steps": steps, "sigma": sigma,
                     "eps": eps, "alpha": alpha, "noise_per_batch": sigma / expected_batch}
    return plan