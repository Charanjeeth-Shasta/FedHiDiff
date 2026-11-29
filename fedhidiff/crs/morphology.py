"""fedhidiff/crs/morphology.py - data-driven morphological plausibility (scikit-image).
Rules are learned per dataset from the client's REFERENCE masks (no hand-set glioma priors):
per class, 1st-99th percentile interval of area fraction, #components, largest-component share,
hole ratio, solidity. Score = sum of interval excesses (0 = plausible) + absence/novelty penalties."""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

DESC = ("area_frac", "n_comp", "largest_frac", "hole_ratio", "solidity")


def mask_descriptors(mask, classes, min_area=8):
    """-> [len(classes), 1+len(DESC)]: [present, *DESC]; absent classes have NaN descriptors."""
    out = np.full((len(classes), 1 + len(DESC)), np.nan)
    for i, c in enumerate(classes):
        m = mask == c
        a = int(m.sum())
        props = [p for p in regionprops(label(m, connectivity=2)) if p.area >= min_area] if a else []
        if not props:
            out[i, 0] = 0
            continue
        big = max(props, key=lambda p: p.area)
        tot = sum(p.area for p in props)
        filled = int(ndi.binary_fill_holes(m).sum())
        out[i] = [1, tot / m.size, len(props), big.area / tot, (filled - a) / max(filled, 1), big.solidity]
    return out


class MorphScorer:
    def __init__(self, classes, q=(0.01, 0.99), min_presence=0.98, cap=10.0):
        self.classes, self.q, self.min_presence, self.cap = list(classes), q, min_presence, cap

    def fit(self, masks):
        D = np.stack([mask_descriptors(m, self.classes) for m in masks])
        C = len(self.classes)
        self.p = D[:, :, 0].mean(0)
        self.ok = np.zeros(C, bool)
        self.lo, self.hi, self.w = (np.full((C, len(DESC)), np.nan) for _ in range(3))
        for i in range(C):
            v = D[D[:, i, 0] == 1, i, 1:]
            if len(v) < 5:
                continue
            self.ok[i] = True
            self.lo[i], self.hi[i] = np.quantile(v, self.q[0], 0), np.quantile(v, self.q[1], 0)
            self.w[i] = np.maximum(self.hi[i] - self.lo[i], 1e-3 + 0.05 * np.abs(np.median(v, 0)))
        return self

    def score_one(self, mask):
        d, s = mask_descriptors(mask, self.classes), 0.0
        for i in range(len(self.classes)):
            if d[i, 0] == 0:
                s += 1.0 if self.p[i] >= self.min_presence else 0.0   # expected class missing
            elif not self.ok[i]:
                s += 1.0                                              # class never seen in reference
            else:
                v = d[i, 1:]
                ex = np.maximum(0, np.maximum(self.lo[i] - v, v - self.hi[i])) / self.w[i]
                s += float(np.nansum(np.minimum(ex, self.cap)))   # per-descriptor cap keeps outliers bounded
        return s

    def score(self, masks):
        return np.array([self.score_one(m) for m in masks])