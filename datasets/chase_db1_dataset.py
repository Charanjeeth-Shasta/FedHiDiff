"""
CHASE_DB1 (Child Heart And Health Study in England) retinal vessel dataset.

Structure expected on disk (standard CHASE_DB1 release layout — see
configs/datasets/chase_db1.yaml -> dataset.structure for the authoritative spec):

    <root>/
      Image_01L.jpg   Image_01L_1stHO.png   Image_01L_2ndHO.png
      Image_01R.jpg   Image_01R_1stHO.png   Image_01R_2ndHO.png
      ...
      Image_14L.jpg   Image_14L_1stHO.png   Image_14L_2ndHO.png
      Image_14R.jpg   Image_14R_1stHO.png   Image_14R_2ndHO.png

Unlike DRIVE, CHASE_DB1 ships no separate train/test folders and no FOV mask —
all 28 images have full ground truth from two independent human annotators
(1stHO, 2ndHO). Per configs/datasets/chase_db1.yaml -> dataset.annotation.primary,
this loader defaults to 1stHO. The patient-wise train/val split (keeping both
eyes of a patient together to avoid leakage) is entirely config-driven via
`case_ids`, mirroring DriveDataset's client-subsetting mechanism — no split
is hardcoded in this file.

NOTE: this is a Phase 1 skeleton at the same level of completeness as
drive_dataset.py. Augmentation pipeline wiring is deferred to when the
training loop exists (see drive_dataset.py's docstring for the same note).
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from datasets.base_dataset import FedHiDiffDataset


class CHASEDB1Dataset(FedHiDiffDataset):
    def __init__(
        self,
        root: str,
        split: str = "train",                  # "train" | "val" — informational only;
                                                 # actual membership comes from `case_ids`
        case_ids: Optional[List[str]] = None,   # e.g. ["01L","01R",...], set from
                                                 # configs/datasets/chase_db1.yaml -> split
        resize_to: tuple = (512, 512),
        annotation: str = "1stHO",              # "1stHO" | "2ndHO"
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.resize_to = resize_to
        self.annotation = annotation
        self.transform = transform

        self.samples = self._index_samples()

        if case_ids is not None:
            self.samples = [s for s in self.samples if s["case_id"] in case_ids]

        if not self.samples:
            raise RuntimeError(
                f"No CHASE_DB1 samples found under {self.root} "
                f"(annotation={self.annotation!r}). Check "
                f"configs/datasets/chase_db1.yaml -> dataset.source.root "
                f"points at the attached Kaggle dataset folder."
            )

    def _index_samples(self) -> List[Dict[str, Path]]:
        if not self.root.exists():
            return []

        samples = []
        for img_path in sorted(self.root.glob("Image_*.jpg")):
            # "Image_01L.jpg" -> case_id "01L"
            case_id = img_path.stem.split("_", 1)[1]
            label_matches = list(self.root.glob(f"Image_{case_id}_{self.annotation}*"))
            samples.append(
                {
                    "case_id": case_id,
                    "image_path": img_path,
                    "label_path": label_matches[0] if label_matches else None,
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
            # Shouldn't occur in practice (CHASE_DB1 has full ground truth),
            # but keep the same has_ground_truth escape hatch as DriveDataset
            # instead of crashing on an unexpected missing file.
            label_np = np.zeros(self.resize_to[::-1], dtype=np.int64)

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