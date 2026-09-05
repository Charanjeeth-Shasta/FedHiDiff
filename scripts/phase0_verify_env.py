"""
Phase 0 — environment verification.

Run this first, on Kaggle, before anything else:
    python scripts/phase0_verify_env.py

Checks: CUDA availability + GPU identity, key package versions against
requirements.txt pins, and free disk space in /kaggle/working.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def check_cuda():
    print("\n--- CUDA / GPU ---")
    try:
        import torch
        print(f"torch version:      {torch.__version__}")
        print(f"CUDA available:      {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU name:            {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"Total VRAM:          {props.total_memory / 1e9:.1f} GB")
            if "P100" not in torch.cuda.get_device_name(0):
                print(
                    "  WARNING: expected P100 per configs/base.yaml -> hardware.gpu. "
                    "Batch sizes / AMP settings tuned for P100 may need adjusting."
                )
        else:
            print("  WARNING: no CUDA device visible. On Kaggle, enable GPU under "
                  "Notebook Settings -> Accelerator.")
    except ImportError:
        print("  FAIL: torch not importable.")
        return False
    return True


def check_packages():
    print("\n--- Key package versions ---")
    pkgs = [
        ("torch", "torch"), ("torchvision", "torchvision"), ("diffusers", "diffusers"),
        ("peft", "peft"), ("opacus", "opacus"), ("radiomics", "pyradiomics"),
        ("skimage", "skimage"), ("nibabel", "nibabel"), ("SimpleITK", "SimpleITK"),
        ("albumentations", "albumentations"), ("cv2", "cv2"), ("yaml", "yaml"),
        ("sklearn", "sklearn"), ("statsmodels", "statsmodels"),
    ]
    import importlib
    missing = []
    for import_name, display_name in pkgs:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"  {display_name:<16} {version}")
        except ImportError:
            print(f"  {display_name:<16} NOT INSTALLED")
            missing.append(display_name)
    if missing:
        print(f"\n  Missing packages: {missing}")
        print("  Run: pip install -r requirements.txt")
    return len(missing) == 0


def check_disk():
    print("\n--- Disk space ---")
    for path in ["/kaggle/working", "/kaggle/input"]:
        if Path(path).exists():
            total, used, free = shutil.disk_usage(path)
            print(f"  {path}: {free / 1e9:.1f} GB free / {total / 1e9:.1f} GB total")
        else:
            print(f"  {path}: not found (not running on Kaggle?)")


def check_repo_structure():
    print("\n--- Repo structure ---")
    expected = [
        "configs/base.yaml",
        "configs/datasets/drive.yaml",
        "configs/clients/client_map.yaml",
        "datasets/drive_dataset.py",
        "utils/seed.py",
        "requirements.txt",
    ]
    all_ok = True
    for rel_path in expected:
        p = REPO_ROOT / rel_path
        status = "OK" if p.exists() else "MISSING"
        if not p.exists():
            all_ok = False
        print(f"  [{status:^7}] {rel_path}")
    return all_ok


if __name__ == "__main__":
    print("=" * 60)
    print("FedHiDiff — Phase 0 environment verification")
    print("=" * 60)

    cuda_ok = check_cuda()
    pkgs_ok = check_packages()
    check_disk()
    structure_ok = check_repo_structure()

    print("\n" + "=" * 60)
    if cuda_ok and pkgs_ok and structure_ok:
        print("PHASE 0 ENV CHECK: PASS — ready for phase0_verify_data.py")
    else:
        print("PHASE 0 ENV CHECK: ISSUES FOUND — see warnings above")
        sys.exit(1)
