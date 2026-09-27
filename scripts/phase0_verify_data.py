"""
Phase 0 — DRIVE data verification.

Run after attaching the DRIVE dataset on Kaggle and setting
configs/datasets/drive.yaml -> dataset.source.root to match:

    python scripts/phase0_verify_data.py --dataset drive --root /kaggle/input/<slug>

Checks folder structure, sample counts against the config's expected counts,
and that a sample image/label pair actually loads with the right shape —
without touching any model code.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedhidiff_data.drive_dataset import DriveDataset  
from utils.config import load_config  


def verify_drive(root: str):
    cfg = load_config("datasets/drive.yaml")
    expected = cfg["dataset"]["counts"]

    print(f"Checking DRIVE at: {root}\n")

    issues = []
    for split, subdir in [("train", "training"), ("test", "test")]:
        images_dir = Path(root) / subdir / "images"
        labels_dir = Path(root) / subdir / "1st_manual"
        fov_dir = Path(root) / subdir / "mask"

        # test/1st_manual is commonly withheld in Kaggle DRIVE mirrors — official
        # DRIVE only ships train-set ground truth publicly. Its absence is expected,
        # not a structural problem, so it's reported as INFO, not counted as an issue.
        for d, label, required in [
            (images_dir, "images", True),
            (labels_dir, "1st_manual", split == "train"),
            (fov_dir, "mask", True),
        ]:
            exists = d.exists()
            if exists:
                status = "OK"
            elif required:
                status = "MISSING"
            else:
                status = "ABSENT (expected)"
            print(f"  [{status:^17}] {subdir}/{label}/")
            if not exists and required:
                issues.append(f"{subdir}/{label} missing")

    print()
    try:
        train_ds = DriveDataset(root=root, split="train", apply_fov_mask=True)
        print(f"  Loaded train split: {len(train_ds)} samples "
              f"(expected official count: {expected['n_train_official']})")

        if len(train_ds) != expected["n_train_official"]:
            issues.append(
                f"train count mismatch: got {len(train_ds)}, "
                f"expected {expected['n_train_official']}"
            )

        sample = train_ds[0]
        print(f"  Sample 0 — case_id={sample['case_id']}, "
              f"image shape={tuple(sample['image'].shape)}, "
              f"mask shape={tuple(sample['mask'].shape)}, "
              f"has_ground_truth={sample['has_ground_truth']}")

        expected_hw = tuple(cfg["dataset"]["preprocessing"]["resize_to"])
        got_hw = tuple(sample["image"].shape[1:])
        if got_hw != expected_hw:
            issues.append(f"resized shape mismatch: got {got_hw}, expected {expected_hw}")

    except Exception as e:
        issues.append(f"failed to load train split: {e}")

    try:
        test_ds = DriveDataset(root=root, split="test", apply_fov_mask=True)
        print(f"  Loaded test split:  {len(test_ds)} samples "
              f"(expected official count: {expected['n_test_official']})")
        n_with_gt = sum(1 for i in range(len(test_ds)) if test_ds.samples[i]["label_path"] is not None)
        print(f"  Test samples with ground-truth masks present: {n_with_gt}/{len(test_ds)}")
        if n_with_gt < len(test_ds):
            print("  NOTE: DRIVE test-set masks were never publicly released by the "
                  "challenge organizers (drive.grand-challenge.org), even in official "
                  "downloads — this is expected, not an error. Treat test as "
                  "held-out inference-only data, not a second labeled eval set.")
    except Exception as e:
        issues.append(f"failed to load test split: {e}")

    print("\n" + "=" * 60)
    if not issues:
        print("PHASE 0 DATA CHECK (DRIVE): PASS")
    else:
        print("PHASE 0 DATA CHECK (DRIVE): ISSUES FOUND")
        for i in issues:
            print(f"  - {i}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="drive", choices=["drive"],
                         help="Only 'drive' is wired up in Phase 0.")
    parser.add_argument("--root", required=True,
                         help="Path to attached DRIVE dataset root, e.g. /kaggle/input/<slug>")
    args = parser.parse_args()

    if args.dataset == "drive":
        verify_drive(args.root)
