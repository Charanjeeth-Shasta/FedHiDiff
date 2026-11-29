"""fedhidiff/crs/gate.py - calibrated CRS gate.
Signals (higher = less realistic): kid, rad, morph. Each is robust-z-scored against a held-out
REAL calibration set (median/MAD, with a per-signal scale floor). Joint gate = max-z (AND logic
with one threshold) with tau set so that (1-alpha) of real calibration samples pass. z is capped at zcap.
Ablation: weighted sum (proposal weights 0.4/0.3/0.3), single signals, pairs."""
import numpy as np

SIGNALS = ("kid", "rad", "morph")


class CRSGate:
    def __init__(self, alpha=0.05, weights=(0.4, 0.3, 0.3), min_scale=None, zcap=10.0):
        self.alpha, self.weights, self.zcap = alpha, dict(zip(SIGNALS, weights)), zcap
        self.min_scale = {"morph": 0.25, **(min_scale or {})}
        self._tau = {}

    def fit(self, null):
        """null: dict signal -> scores of REAL calibration samples (not used to fit the scorers)."""
        self.null = {k: np.asarray(null[k], np.float64) for k in SIGNALS}
        self.center = {k: float(np.median(v)) for k, v in self.null.items()}
        self.scale = {k: max(1.4826 * float(np.median(np.abs(v - self.center[k]))),
                             self.min_scale.get(k, 1e-8)) for k, v in self.null.items()}
        self._tau = {}
        return self

    def z(self, scores):
        return {k: np.minimum((np.asarray(scores[k], np.float64) - self.center[k]) / self.scale[k], self.zcap)
                for k in SIGNALS}   # upper cap: severe failures tie instead of one signal dominating the max

    def combined(self, scores, signals=SIGNALS, mode="max"):
        z = self.z(scores)
        Z = np.stack([z[k] for k in signals])
        if mode == "max":
            return Z.max(0)
        w = np.array([self.weights[k] for k in signals])
        return (w / w.sum()) @ Z

    def tau(self, signals=SIGNALS, mode="max"):
        key = (tuple(signals), mode)
        if key not in self._tau:
            self._tau[key] = float(np.quantile(self.combined(self.null, signals, mode), 1 - self.alpha, method="higher"))
        return self._tau[key]

    def accept(self, scores, signals=SIGNALS, mode="max"):
        return self.combined(scores, signals, mode) <= self.tau(signals, mode)