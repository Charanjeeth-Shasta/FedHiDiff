"""fedhidiff/crs/kid.py - KID (unbiased polynomial-kernel MMD^2) + per-sample kernel-distance score.

Per-sample score s(z) = MMD^2(delta_z, P_ref) = k(z,z) - 2 E_x k(z,x) + E_{x!=x'} k(x,x').
Batch identity: mean_z s(z) - [mean k(z,z) - mean_{z!=z'} k(z,z')] == set-level unbiased KID."""
import numpy as np


def poly_kernel(X, Y, degree=3, coef0=1.0):
    return (X @ Y.T / X.shape[1] + coef0) ** degree


def mmd2_unbiased(X, Y, degree=3):
    n, m = len(X), len(Y)
    kxx, kyy, kxy = poly_kernel(X, X, degree), poly_kernel(Y, Y, degree), poly_kernel(X, Y, degree)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2.0 * kxy.mean())


def kid(X, Y, n_subsets=50, subset_size=100, degree=3, seed=0):
    """Set-level KID (mean, std over random subsets), as in Binkowski et al. 2018."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    rng = np.random.default_rng(seed)
    k = min(subset_size, len(X), len(Y))
    v = [mmd2_unbiased(X[rng.choice(len(X), k, replace=False)],
                       Y[rng.choice(len(Y), k, replace=False)], degree) for _ in range(n_subsets)]
    return float(np.mean(v)), float(np.std(v))


class KIDScorer:
    """Fit on REFERENCE features only (client's own real shard). Features are z-scored with
    reference statistics before the kernel (feature scale is arbitrary for a non-Inception space)."""

    def __init__(self, degree=3):
        self.degree = degree

    def fit(self, ref):
        ref = np.asarray(ref, np.float64)
        self.mu, self.sd = ref.mean(0), ref.std(0) + 1e-6
        self.R = (ref - self.mu) / self.sd
        k = poly_kernel(self.R, self.R, self.degree)
        n = len(self.R)
        self.c = float((k.sum() - np.trace(k)) / (n * (n - 1)))
        return self

    def _z(self, F):
        return (np.asarray(F, np.float64) - self.mu) / self.sd

    def sample_scores(self, F):
        Z = self._z(F)
        kzz = (np.sum(Z * Z, 1) / Z.shape[1] + 1.0) ** self.degree
        return kzz - 2.0 * poly_kernel(Z, self.R, self.degree).mean(1) + self.c

    def set_kid(self, F):
        return mmd2_unbiased(self.R, self._z(F), self.degree)