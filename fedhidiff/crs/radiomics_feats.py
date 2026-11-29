"""fedhidiff/crs/radiomics_feats.py - radiomic features (PyRadiomics 2D, skimage fallback) + distance.
Module is NOT named radiomics.py to avoid shadowing the pyradiomics package."""
import logging

import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from sklearn.covariance import LedoitWolf


def to_gray_u8(img, vmin=0.0, vmax=1.0):
    """img: [H,W] or [C,H,W] float. FIXED intensity window (no per-image min-max, which would hide
    global intensity shifts). Assumes loaders return [0,1]; change vmin/vmax otherwise."""
    a = np.asarray(img, np.float32)
    if a.ndim == 3:
        a = a[0] if a.shape[0] == 1 else np.tensordot(np.array([0.299, 0.587, 0.114], np.float32), a[:3], axes=1)
    return (np.clip((a - vmin) / (vmax - vmin), 0, 1) * 255).astype(np.uint8)


def _first_order(x):
    x = x.astype(np.float64)
    h, _ = np.histogram(x, bins=16, range=(0, 256))
    p = h / max(h.sum(), 1)
    p = p[p > 0]
    flat = x.std() < 1e-6
    return {"mean": x.mean(), "std": x.std(), "skew": 0.0 if flat else float(skew(x)),
            "kurt": 0.0 if flat else float(kurtosis(x)), "p10": np.percentile(x, 10),
            "p50": np.percentile(x, 50), "p90": np.percentile(x, 90), "min": x.min(), "max": x.max(),
            "entropy": float(-(p * np.log2(p)).sum()), "energy": float((x ** 2).mean())}


_GLCM = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def _glcm(gray, roi):
    ys, xs = np.where(roi)
    crop = (gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1] // 16).astype(np.uint8)  # 16 levels, bbox
    if min(crop.shape) < 3:
        return {p: np.nan for p in _GLCM}
    g = graycomatrix(crop, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=16, symmetric=True, normed=True)
    return {p: float(np.nanmean(graycoprops(g, p))) for p in _GLCM}


def _shape(roi):
    props = regionprops(label(roi, connectivity=2))
    if not props:
        return {k: np.nan for k in ("area_frac", "n_comp", "ecc", "solidity", "extent", "axis_ratio", "perim_ratio")}
    b = max(props, key=lambda p: p.area)
    return {"area_frac": float(roi.mean()), "n_comp": len(props), "ecc": b.eccentricity, "solidity": b.solidity,
            "extent": b.extent, "axis_ratio": b.axis_minor_length / max(b.axis_major_length, 1e-6),
            "perim_ratio": b.perimeter ** 2 / (4 * np.pi * max(b.area, 1))}


class RadiomicsExtractor:
    """backend: 'pyradiomics' (firstorder+glcm+shape2D, force2D, binWidth) | 'skimage' (own subset) | 'auto'.
    The backend actually used is in .backend and MUST be reported in the paper."""

    def __init__(self, backend="auto", bin_width=16):
        self.backend, self._ex, self.names = backend, None, None
        if backend in ("auto", "pyradiomics"):
            try:
                from radiomics import featureextractor
                logging.getLogger("radiomics").setLevel(logging.ERROR)  # after import (it resets its level)
                ex = featureextractor.RadiomicsFeatureExtractor(force2D=True, binWidth=bin_width)
                ex.disableAllFeatures()
                for c in ("firstorder", "glcm", "shape2D"):
                    ex.enableFeatureClassByName(c)
                self._ex, self.backend = ex, "pyradiomics"
            except Exception:
                if backend == "pyradiomics":
                    raise
                self.backend = "skimage"
        else:
            self.backend = "skimage"
        rng = np.random.default_rng(0)
        g = rng.integers(0, 255, (64, 64)).astype(np.uint8)
        r = np.zeros((64, 64), bool)
        r[16:48, 16:48] = True
        self.names = sorted(self._raw(g, r))

    def _raw(self, gray, roi):
        if self._ex is not None:
            import SimpleITK as sitk
            res = self._ex.execute(sitk.GetImageFromArray(gray[None].astype(np.float32)),
                                   sitk.GetImageFromArray(roi[None].astype(np.uint8)), label=1)
            return {k: float(np.real(v)) for k, v in res.items() if not k.startswith("diagnostics")}
        f = {f"fo_{k}": v for k, v in _first_order(gray[roi]).items()}
        f.update({f"glcm_{k}": v for k, v in _glcm(gray, roi).items()})
        f.update({f"shape_{k}": v for k, v in _shape(roi).items()})
        return f

    def __call__(self, img, mask):
        """img [C,H,W] or [H,W]; mask [H,W] (>0 = foreground ROI; empty ROI -> whole image)."""
        gray = to_gray_u8(img)
        roi = np.asarray(mask) > 0
        if roi.sum() < 10:
            roi = np.ones_like(roi)
        try:
            f = self._raw(gray, roi)
        except Exception:
            f = {}
        return np.array([f.get(n, np.nan) for n in self.names], np.float64)


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class RadiomicsScorer:
    """Squared Mahalanobis distance (Ledoit-Wolf shrinkage, / n_dims) of a feature vector to the
    reference feature distribution. Fit on REFERENCE features only."""

    def fit(self, ref):
        ref = np.asarray(ref, np.float64)
        self.med = np.nanmedian(ref, 0)
        X = _slog(np.where(np.isnan(ref), self.med, ref))
        self.mu, sd = X.mean(0), X.std(0)
        self.cols = sd > 1e-8
        self.sd = np.where(self.cols, sd, 1.0)
        self.lw = LedoitWolf().fit(((X - self.mu) / self.sd)[:, self.cols])
        return self

    def score(self, F):
        F = np.asarray(F, np.float64)
        X = _slog(np.where(np.isnan(F), self.med, F))
        Z = ((X - self.mu) / self.sd)[:, self.cols]
        return self.lw.mahalanobis(Z) / Z.shape[1]