"""
DRIVE (Digital Retinal Images for Vessel Extraction) dataset loader.

Structure expected on disk (standard DRIVE release layout — see
configs/datasets/drive.yaml -> dataset.structure for the authoritative spec):

    <root>/
      training/
        images/        21_training.tif ... 40_training.tif
        1st_manual/    21_manual1.gif  ... 40_manual1.gif
        mask/          21_training_mask.gif ...
      test/
        images/        01_test.tif ... 20_test.tif
        1st_manual/    01_manual1.gif ...
        mask/          01_test_mask.gif ...

NOTE: this is a Phase 0/1 skeleton implementation — enough to verify the data
is readable and shaped correctly (see scripts/phase0_verify_data.py). The
augmentation pipeline (albumentations) and CLAHE preprocessing referenced in
configs/datasets/drive.yaml are wired in properly during Phase 1 once the
training loop exists to consume them; this class already exposes the hooks
(`self.transform`) so Phase 1 doesn't need to touch this file's structure.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from datasets.base_dataset import FedHiDiffDataset


class DriveDataset(FedHiDiffDataset):
    def __init__(
        self,
        root: str,
        split: str = "train",              # "train" | "val" | "test"
        case_ids: Optional[List[str]] = None,  # restrict to specific cases (client subsetting)
        resize_to: tuple = (512, 512),
        apply_fov_mask: bool = True,
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.resize_to = resize_to
        self.apply_fov_mask = apply_fov_mask
        self.transform = transform

        subdir = "training" if split in ("train", "val") else "test"
        self.images_dir = self.root / subdir / "images"
        self.labels_dir = self.root / subdir / "1st_manual"
        self.fov_dir = self.root / subdir / "mask"

        self.samples = self._index_samples()

        if case_ids is not None:
            self.samples = [s for s in self.samples if s["case_id"] in case_ids]

        if not self.samples:
            raise RuntimeError(
                f"No DRIVE samples found under {self.images_dir}. "
                f"Check configs/datasets/drive.yaml -> dataset.source.root "
                f"points at the attached Kaggle dataset folder."
            )

    def _index_samples(self) -> List[Dict[str, Path]]:
        if not self.images_dir.exists():
            return []

        samples = []
        for img_path in sorted(self.images_dir.glob("*")):
            if img_path.suffix.lower() not in (".tif", ".tiff"):
                continue
            case_id = img_path.stem.split("_")[0]  # e.g. "21_training" -> "21"
            label_matches = list(self.labels_dir.glob(f"{case_id}_manual1*"))
            fov_matches = list(self.fov_dir.glob(f"{case_id}_*mask*"))
            samples.append(
                {
                    "case_id": case_id,
                    "image_path": img_path,
                    "label_path": label_matches[0] if label_matches else None,
                    "fov_path": fov_matches[0] if fov_matches else None,
                }
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]

        image = Image.open(s["image_path"]).convert("RGB")
        image = image.resize(self.resize_to, Image.BILINEAR)
        image_np = np.array(image, dtype=np.float32) / 255.0  # [H, W, 3]

        if s["label_path"] is not None:
            label = Image.open(s["label_path"]).convert("L")
            label = label.resize(self.resize_to, Image.NEAREST)
            label_np = (np.array(label) > 127).astype(np.int64)  # binarize -> {0, 1}
        else:
            # DRIVE test-set masks were never publicly released by the challenge
            # organizers, even from the official source — return an all-zero
            # placeholder rather than crashing, so phase0_verify_data.py can
            # still report the gap explicitly and downstream code can gate on
            # `has_ground_truth` instead of assuming a mask always exists.
            label_np = np.zeros(self.resize_to[::-1], dtype=np.int64)

        if self.apply_fov_mask and s["fov_path"] is not None:
            fov = Image.open(s["fov_path"]).convert("L")
            fov = fov.resize(self.resize_to, Image.NEAREST)
            fov_np = (np.array(fov) > 127).astype(np.float32)
            image_np = image_np * fov_np[..., None]

        if self.transform is not None:
            augmented = self.transform(image=image_np, mask=label_np)
            image_np, label_np = augmented["image"], augmented["mask"]

        image_t = torch.from_numpy(image_np).permute(2, 0, 1).float()  # [3, H, W]
        label_t = torch.from_numpy(label_np).long()                    # [H, W]

        return {
            "image": image_t,
            "mask": label_t,
            "case_id": s["case_id"],
            "has_ground_truth": s["label_path"] is not None,
        }

    @property
    def modality(self) -> str:
        return "fundus_rgb"

    @property
    def num_classes(self) -> int:
        return 2  # background, vessel
