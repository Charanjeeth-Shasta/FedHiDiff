"""
DRIVE (Digital Retinal Images for Vessel Extraction) dataset loader.

Confirmed layout (Kaggle slug: charanjeethshasta/drive-db, root = .../DRIVE):

    <root_dir>/
        training/
            images/       XX_training.tif
            1st_manual/   XX_manual1.gif       (ground-truth vessel mask)
            mask/         XX_training_mask.gif (FOV mask)
        test/
            images/       XX_test.tif
            mask/         XX_test_mask.gif     (FOV mask; NO ground-truth masks)

Design notes (locked):
- The official `test` split ships no vessel ground truth (confirmed against
  official DRIVE source). It is therefore NEVER used for Dice/quantitative
  eval -- only for qualitative figures or FOV-only checks. `train`/`val` are
  carved out of the 20 official training images instead, so every
  quantitative number has ground truth.
- No resize/normalize baked in -- pass a `transform(image_arr, mask_arr,
  fov_arr) -> (image_t, mask_t, fov_t)` callable for augmentation; a plain
  resize-to-`image_size` + [0,1] normalize default is applied if you don't.
"""

import os
import re
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .base import (
    load_binary_mask_as_array,
    load_image_as_array,
    seeded_holdout_split,
    to_chw_tensor,
    to_mask_tensor,
)

_TRAIN_IMAGE_RE = re.compile(r"^(\d+)_training\.tif$")
_TRAIN_MANUAL_RE = re.compile(r"^(\d+)_manual1\.gif$")
_TRAIN_FOV_RE = re.compile(r"^(\d+)_training_mask\.gif$")
_TEST_IMAGE_RE = re.compile(r"^(\d+)_test\.tif$")
_TEST_FOV_RE = re.compile(r"^(\d+)_test_mask\.gif$")


def _index_dir(dir_path: str, pattern: re.Pattern) -> Dict[str, str]:
    """Map sample id -> full file path for every file in dir_path matching pattern."""
    out = {}
    for fname in os.listdir(dir_path):
        m = pattern.match(fname)
        if m:
            out[m.group(1)] = os.path.join(dir_path, fname)
    return out


class DRIVEDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str,
        transform: Optional[Callable] = None,
        val_size: int = 4,
        seed: int = 42,
        image_size: int = 256,
    ):
        assert split in ("train", "val", "test"), f"split must be train/val/test, got {split}"
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_size = image_size

        if split in ("train", "val"):
            base = os.path.join(root_dir, "training")
            images = _index_dir(os.path.join(base, "images"), _TRAIN_IMAGE_RE)
            manuals = _index_dir(os.path.join(base, "1st_manual"), _TRAIN_MANUAL_RE)
            fovs = _index_dir(os.path.join(base, "mask"), _TRAIN_FOV_RE)

            all_ids = sorted(images.keys())
            self._assert_ids_match(all_ids, manuals, fovs, has_gt=True)

            train_ids, val_ids = seeded_holdout_split(all_ids, val_size=val_size, seed=seed)
            self.ids = train_ids if split == "train" else val_ids
            self.images, self.manuals, self.fovs = images, manuals, fovs
            self.has_gt = True
        else:  # test
            base = os.path.join(root_dir, "test")
            images = _index_dir(os.path.join(base, "images"), _TEST_IMAGE_RE)
            fovs = _index_dir(os.path.join(base, "mask"), _TEST_FOV_RE)

            all_ids = sorted(images.keys())
            self._assert_ids_match(all_ids, {}, fovs, has_gt=False)

            self.ids = all_ids
            self.images, self.manuals, self.fovs = images, {}, fovs
            self.has_gt = False

        if len(self.ids) == 0:
            raise RuntimeError(
                f"DRIVEDataset found 0 samples for split='{split}' under {root_dir}. "
                "Check root_dir and the expected DRIVE folder layout."
            )

    @staticmethod
    def _assert_ids_match(all_ids, manuals, fovs, has_gt: bool):
        missing_fov = [i for i in all_ids if i not in fovs]
        if missing_fov:
            raise RuntimeError(f"DRIVE: {len(missing_fov)} image(s) missing a FOV mask, e.g. ids={missing_fov[:5]}")
        if has_gt:
            missing_gt = [i for i in all_ids if i not in manuals]
            if missing_gt:
                raise RuntimeError(f"DRIVE: {len(missing_gt)} training image(s) missing a manual mask, e.g. ids={missing_gt[:5]}")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_id = self.ids[idx]

        image_arr = load_image_as_array(self.images[sample_id])
        fov_arr = load_binary_mask_as_array(self.fovs[sample_id])
        mask_arr = load_binary_mask_as_array(self.manuals[sample_id]) if self.has_gt else None

        if self.transform is not None:
            image_t, mask_t, fov_t = self.transform(image_arr, mask_arr, fov_arr)
        else:
            image_t = self._resize(to_chw_tensor(image_arr))
            fov_t = self._resize(to_mask_tensor(fov_arr))
            mask_t = self._resize(to_mask_tensor(mask_arr)) if mask_arr is not None else None

        sample = {"image": image_t, "fov_mask": fov_t, "id": sample_id, "dataset": "DRIVE"}
        if mask_t is not None:
            sample["mask"] = mask_t
        return sample

    def _resize(self, t: torch.Tensor) -> torch.Tensor:
        mode = "bilinear" if t.shape[0] == 3 else "nearest"
        kwargs = {"align_corners": False} if mode == "bilinear" else {}
        return F.interpolate(t.unsqueeze(0), size=(self.image_size, self.image_size), mode=mode, **kwargs).squeeze(0)


def _drive_collate(batch: List[Dict]) -> Dict:
    """Default collate that tolerates the 'mask' key being absent (test split)."""
    out = {
        "image": torch.stack([b["image"] for b in batch]),
        "fov_mask": torch.stack([b["fov_mask"] for b in batch]),
        "id": [b["id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
    }
    if "mask" in batch[0]:
        out["mask"] = torch.stack([b["mask"] for b in batch])
    return out


def get_drive_dataloaders(
    root_dir: str,
    batch_size: int = 8,
    num_workers: int = 2,
    val_size: int = 4,
    seed: int = 42,
    image_size: int = 256,
    transform_train: Optional[Callable] = None,
    transform_eval: Optional[Callable] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = DRIVEDataset(root_dir, "train", transform=transform_train, val_size=val_size, seed=seed, image_size=image_size)
    val_ds = DRIVEDataset(root_dir, "val", transform=transform_eval, val_size=val_size, seed=seed, image_size=image_size)
    test_ds = DRIVEDataset(root_dir, "test", transform=transform_eval, image_size=image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=_drive_collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_drive_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_drive_collate)

    return train_loader, val_loader, test_loader