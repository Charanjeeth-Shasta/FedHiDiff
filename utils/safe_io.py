import os
import shutil
import torch


def require_free_gb(path, need_gb):
    d = path if os.path.isdir(path) else (os.path.dirname(path) or ".")
    free = shutil.disk_usage(d).free / 1e9
    if free < need_gb:
        raise RuntimeError(
            f"Only {free:.2f} GB free in {d}, need ~{need_gb:.1f} GB. "
            f"Clear old checkpoints/zips and rerun."
        )


def safe_save(obj, path, need_gb):
    """Atomic torch.save: checks space first, removes .tmp on failure."""
    require_free_gb(path, need_gb)
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise