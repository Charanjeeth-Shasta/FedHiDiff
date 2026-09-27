"""
CVC-ClinicDB dataset loader — polyp segmentation from colonoscopy frames.

Structure expected on disk (see configs/datasets/cvc_clinicdb.yaml ->
dataset.structure for the authoritative spec):

    <root>/archive/<format>/
      Original/       1.png ... 612.png   (or .tif under archive/TIF/)
      Ground Truth/   1.png ... 612.png   (same filename as Original)

Verified against actual attached Kaggle input on 2026-09-05:
charanjeethshasta/cvc-clinicdb/CVC-ClinicDB/archive/PNG — 612 total images,
seeded random split (seed=42, ratio=0.8) -> train=489, val=123;
image [3,512,512] float32; mask [512,512] int64 {0,1}; has_ground_truth=True.

Both PNG and TIF releases present under archive/. PNG chosen as default
(lossless, smaller, faster I/O); confirmed byte-identical to the source TIF
release by spot-checking 5 frames with utils/image_io.py -> verify_pixel_identity().
Format kept configurable via configs/datasets/cvc_clinicdb.yaml -> dataset.format.

NOTE: PIL's bundled libtiff cannot open these TIFFs directly
(UnidentifiedImageError) due to a non-standard ExtraSamples/Photometric tag
combination — tifffile reads them correctly. This loader uses
utils/image_io.py -> read_image_any(), which tries PIL first and falls back
to tifffile, so the format: tif option is safe to use (cv2 was tested too but
silently mis-reads channel count on these files, so it is deliberately not
used as a fallback — see read_image_any's docstring).

archive/ also contains class_dict.csv and metadata.csv, unused by this loader.

Same situation as Kvasir-SEG: no patient/case grouping, no official
train/val split, independent frames — split is entirely config-driven via
`case_ids`, generated with utils/splits.py -> seeded_random_split(), not
hardcoded here.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from fedhidiff_data.base_dataset import FedHiDiffDataset
from utils.image_io import read_image_any


class CVCClinicDBDataset(FedHiDiffDataset):
    def __init__(
        self,
        root: str,
        split: str = "train",                  # "train" | "val" — informational only;
                                                 # actual membership comes from `case_ids`
        case_ids: Optional[List[str]] = None,   # frame numbers as strings, set from
                                                 # configs/datasets/cvc_clinicdb.yaml -> split
        resize_to: tuple = (512, 512),
        image_format: str = "png",              # "png" | "tif" — matches archive/<PNG|TIF>
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.resize_to = resize_to
        self.image_format = image_format.lower()
        self.transform = transform

        format_dir = "PNG" if self.image_format == "png" else "TIF"
        self.images_dir = self.root / "archive" / format_dir / "Original"
        self.labels_dir = self.root / "archive" / format_dir / "Ground Truth"

        self.samples = self._index_samples()

        if case_ids is not None:
            self.samples = [s for s in self.samples if s["case_id"] in case_ids]

        if not self.samples:
            raise RuntimeError(
                f"No CVC-ClinicDB samples found under {self.images_dir}. "
                f"Check configs/datasets/cvc_clinicdb.yaml -> dataset.source.root "
                f"and dataset.format point at the attached Kaggle dataset folder."
            )

    def _index_samples(self) -> List[Dict[str, Path]]:
        if not self.images_dir.exists():
            return []

        ext = f".{self.image_format}"
        samples = []
        for img_path in sorted(self.images_dir.glob(f"*{ext}")):
            case_id = img_path.stem  # numeric frame id, e.g. "274"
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

        image_np_raw = read_image_any(s["image_path"], mode="RGB")
        image = Image.fromarray(image_np_raw).resize(self.resize_to, Image.BILINEAR)
        image_np = np.array(image, dtype=np.float32) / 255.0  # [H, W, 3]

        if s["label_path"] is not None:
            label_np_raw = read_image_any(s["label_path"], mode="L")
            label = Image.fromarray(label_np_raw).resize(self.resize_to, Image.NEAREST)
            label_np = (np.array(label) > 127).astype(np.int64)  # binarize -> {0, 1}
        else:
            # Shouldn't occur in practice (CVC-ClinicDB has full ground truth),
            # but keep the same has_ground_truth escape hatch as the other
            # loaders instead of crashing on an unexpected missing file.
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