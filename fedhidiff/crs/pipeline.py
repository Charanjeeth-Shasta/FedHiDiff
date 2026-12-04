"""fedhidiff/crs/pipeline.py - numpy-only helpers for the CRS validation (testable without torch/GPU):
controlled failure generators, agreement Dice (utility proxy), case-level split."""
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import disk

NOISE = {1: 0.05, 2: 0.15}          # gaussian sigma, [0,1] intensity units
BLUR = {1: 1.5, 2: 4.0}             # gaussian sigma in px (256 px images)
GAMMA = {1: 0.6, 2: 0.35}           # brightening gamma
SHIFT = {1: 0.10, 2: 0.25}          # mask translation, fraction of image size
DAMAGE = {1: (3, 0), 2: (8, 3)}     # (spurious blobs, holes punched into the foreground)
IMAGE_KINDS = ("noise", "blur", "gamma")
MASK_KINDS = ("mask_shift", "mask_damage", "pair_shuffle")
CONDITIONS = [f"{k}_s{s}" for k in ("noise", "blur", "gamma", "mask_shift", "mask_damage") for s in (1, 2)] \
    + ["pair_shuffle_s1"]


def parse(cond):
    kind, s = cond.rsplit("_s", 1)
    return kind, int(s)


def corrupt_image(kind, sev, img, rng):
    """img float32 [C,H,W] in [0,1]."""
    if kind == "noise":
        return np.clip(img + NOISE[sev] * rng.normal(size=img.shape), 0, 1).astype(np.float32)
    if kind == "blur":
        return ndi.gaussian_filter(img, sigma=(0, BLUR[sev], BLUR[sev])).astype(np.float32)
    if kind == "gamma":
        return (np.clip(img, 0, 1) ** GAMMA[sev]).astype(np.float32)
    raise ValueError(kind)


def corrupt_mask(kind, sev, mask, rng, classes, other_mask=None):
    """mask int [H,W] (native labels); classes = foreground labels used for spurious blobs."""
    H, W = mask.shape
    if kind == "pair_shuffle":
        return other_mask.copy()
    if kind == "mask_shift":
        th = rng.uniform(0, 2 * np.pi)
        dy, dx = int(round(SHIFT[sev] * H * np.sin(th))), int(round(SHIFT[sev] * W * np.cos(th)))
        return ndi.shift(mask, (dy, dx), order=0, mode="constant", cval=0).astype(mask.dtype)
    if kind == "mask_damage":
        out, (nb, nh), r = mask.copy(), DAMAGE[sev], max(3, H // 40)
        for _ in range(nb):
            rr, cc = disk((int(rng.integers(r, H - r)), int(rng.integers(r, W - r))), r, shape=out.shape)
            out[rr, cc] = classes[int(rng.integers(len(classes)))]
        fg = np.argwhere(mask > 0)
        for _ in range(nh if len(fg) else 0):
            y, x = fg[int(rng.integers(len(fg)))]
            rr, cc = disk((int(y), int(x)), max(3, H // 50), shape=out.shape)
            out[rr, cc] = 0
        return out
    raise ValueError(kind)


def agreement_dice(pred, gt, classes):
    """Mean Dice over classes present in pred or gt (both empty -> class skipped; nothing at all -> 1.0)."""
    ds = []
    for c in classes:
        p, g = pred == c, gt == c
        s = int(p.sum()) + int(g.sum())
        if s:
            ds.append(2.0 * int((p & g).sum()) / s)
    return float(np.mean(ds)) if ds else 1.0


def case_split(keys, ref_fraction=0.7, seed=0):
    """Boolean array (True = reference) splitting by CASE key, never by sample."""
    u = sorted(set(keys))
    if len(u) < 2:
        raise ValueError("need >= 2 cases to split reference/calibration")
    np.random.default_rng(seed).shuffle(u)
    ref = set(u[:min(max(1, int(round(ref_fraction * len(u)))), len(u) - 1)])
    return np.array([k in ref for k in keys])

def case_folds(keys, k=5, seed=0):
    """Fold id (0..k-1) per sample, assigned by CASE key (a case is never split across folds)."""
    u = sorted(set(keys))
    if len(u) < k:
        raise ValueError(f"need >= {k} cases for {k}-fold cross-fitting, got {len(u)}")
    np.random.default_rng(seed).shuffle(u)
    fold_of = {c: i % k for i, c in enumerate(u)}
    return np.array([fold_of[c] for c in keys])