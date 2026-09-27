"""
Kvasir-SEG dataset loader — polyp segmentation from GI endoscopy images.

Structure expected on disk (standard Kvasir-SEG release layout — see
configs/datasets/kvasir_seg.yaml -> dataset.structure for the authoritative
spec):

    <root>/
      images/    cju0qkwl35piu0993l0dewei2.jpg  ...
      masks/     cju0qkwl35piu0993l0dewei2.jpg  ...  (same filename, binary
                                                        polyp mask: white=polyp,
                                                        black=background)

Verified against actual attached Kaggle input on 2026-09-05:
charanjeethshasta/kvasir-seg/kvasir-SEG (note: nested one level deeper than
the top-level slug, folder name is capitalized "kvasir-SEG") — 1000 total
images, 80/20 split used for verification (train=800, val=200);
image [3,512,512] float32; mask [512,512] int64 {0,1}; has_ground_truth=True
for all samples (unlike DRIVE, Kvasir-SEG has no held-out unlabeled split).

Unlike DRIVE/CHASE_DB1, Kvasir-SEG has no patient/eye grouping — each image
is an independent case, so there is no leakage risk from a naive split.
There is also no official train/val/test split released with the dataset,
so the split is entirely config-driven via `case_ids` from
configs/datasets/kvasir_seg.yaml; nothing is hardcoded in this file.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from fedhidiff_data.base_dataset import FedHiDiffDataset


class KvasirSEGDataset(FedHiDiffDataset):
    def __init__(
        self,
        root: str,
        split: str = "train",                  # "train" | "val" — informational only;
                                                 # actual membership comes from `case_ids`
        case_ids: Optional[List[str]] = None,   # image stems, set from
                                                 # configs/datasets/kvasir_seg.yaml -> split
        resize_to: tuple = (512, 512),
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.resize_to = resize_to
        self.transform = transform

        self.images_dir = self.root / "images"
        self.labels_dir = self.root / "masks"

        self.samples = self._index_samples()

        if case_ids is not None:
            self.samples = [s for s in self.samples if s["case_id"] in case_ids]

        if not self.samples:
            raise RuntimeError(
                f"No Kvasir-SEG samples found under {self.images_dir}. "
                f"Check configs/datasets/kvasir_seg.yaml -> dataset.source.root "
                f"points at the attached Kaggle dataset folder."
            )

    def _index_samples(self) -> List[Dict[str, Path]]:
        if not self.images_dir.exists():
            return []

        samples = []
        for img_path in sorted(self.images_dir.glob("*")):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            case_id = img_path.stem  # filename (no extension) is the case id
            label_path = self.labels_dir / img_path.name
            samples.append(
                {
                    "case_id": case_id,
                    "image_path": img_path,
                    "label_path": label_path if label_path.exists() else None,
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
            # Shouldn't occur in practice (Kvasir-SEG has full ground truth),
            # but keep the same has_ground_truth escape hatch as DriveDataset/
            # CHASEDB1Dataset instead of crashing on an unexpected missing file.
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
        return "endoscopy_rgb"

    @property
    def num_classes(self) -> int:
        return 2  # background, polyp