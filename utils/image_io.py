"""
Robust image-reading utilities. PIL's bundled libtiff build can fail on TIFFs
with non-standard tag combinations (see CVC-ClinicDB: PIL raises
UnidentifiedImageError on tag combos that tifffile/cv2 handle fine — cv2 can
also silently mis-read channel count in the same cases, so it is not treated
as a trustworthy fallback here). This module centralizes a verified fallback
chain so every dataset loader benefits from it, instead of each loader
reimplementing its own PIL-only path.
"""
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def check_readers(path: str) -> dict:
    """Try PIL, tifffile, and cv2 on a single file; report shape/dtype or the
    error from each. Purely diagnostic — use this to investigate a new
    dataset's files before deciding on a reader, not inside the training loop.
    """
    results = {}

    try:
        from PIL import Image
        arr = np.array(Image.open(path))
        results["PIL"] = {"ok": True, "shape": arr.shape, "dtype": str(arr.dtype)}
    except Exception as e:
        results["PIL"] = {"ok": False, "error": str(e)}

    try:
        import tifffile
        arr = tifffile.imread(path)
        results["tifffile"] = {"ok": True, "shape": arr.shape, "dtype": str(arr.dtype)}
    except Exception as e:
        results["tifffile"] = {"ok": False, "error": str(e)}

    try:
        import cv2
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            results["cv2"] = {"ok": False, "error": "cv2.imread returned None"}
        else:
            results["cv2"] = {"ok": True, "shape": arr.shape, "dtype": str(arr.dtype)}
    except Exception as e:
        results["cv2"] = {"ok": False, "error": str(e)}

    return results


def read_image_any(path: str, mode: str = "RGB") -> np.ndarray:
    """Read an image, trying PIL first (fast path for the common case), then
    falling back to tifffile for files PIL can't decode (e.g. certain TIFF
    tag combinations). NOT falling back to cv2 — cv2 silently mis-read
    channel count on the exact CVC-ClinicDB TIFFs where PIL failed, which is
    worse than a loud failure.

    `mode`: "RGB" or "L" (grayscale) — applied consistently regardless of
    which backend actually read the file, so callers get a uniform array
    shape either way.
    """
    try:
        from PIL import Image
        img = Image.open(path).convert(mode)
        return np.array(img)
    except Exception:
        pass  # fall through to tifffile

    import tifffile
    arr = tifffile.imread(path)

    if mode == "L":
        if arr.ndim == 3:
            arr = arr[..., 0]  # take first channel rather than guessing a
                                # luminance formula — matches how the CVC-ClinicDB
                                # mask verification treated multi-channel TIFFs
        return arr
    else:  # "RGB"
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        return arr


def verify_pixel_identity(
    path_a: str,
    path_b: str,
    mode: str = "RGB",
) -> Tuple[bool, Optional[str]]:
    """Compare two image files pixel-for-pixel using read_image_any() for both
    sides, so the comparison is fair even when one file needs the tifffile
    fallback and the other doesn't (this is exactly the check that validated
    CVC-ClinicDB's PNG export against its source TIF).
    Returns (identical, reason_if_not).
    """
    arr_a = read_image_any(path_a, mode=mode)
    arr_b = read_image_any(path_b, mode=mode)

    if arr_a.shape != arr_b.shape:
        return False, f"shape mismatch: {arr_a.shape} vs {arr_b.shape}"
    if not np.array_equal(arr_a, arr_b):
        return False, "pixel values differ"
    return True, None