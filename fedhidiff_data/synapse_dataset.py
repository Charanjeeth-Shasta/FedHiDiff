"""
Synapse multi-organ abdominal CT dataset loader (BTCV challenge).

Structure expected on disk (see configs/datasets/synapse.yaml -> dataset.structure
for the authoritative spec):

    <root>/Training/img/imgXXXX.nii/<actual_file>.nii     (pseudo-folder quirk, see below)
    <root>/Training/label/labelXXXX.nii/<actual_file>.nii

Verified against actual attached Kaggle input on 2026-09-06:
charanjeethshasta/abdomen-synapse-2024/Abdomen_Data_Synapse/rawdata —
Training case IDs {1-10, 21-40} (30 labeled cases), Testing case IDs {61-80}
(20 cases, unlabeled — NOT used by this loader; both our train and eval
splits are drawn from the labeled Training set only, so has_ground_truth
is always True here).

KNOWN QUIRK: each imgXXXX.nii / labelXXXX.nii path is actually a DIRECTORY
(likely a Kaggle archive-extraction artifact) containing one real .nii file
with an auto-generated temp name, e.g.:
    Training/img/img0034.nii/tmp-5054-2558614100.nii
_resolve_nii() handles this: if the expected path is a directory, it grabs
the single file inside; if it's already a plain file, it's used as-is (so
this loader still works if the quirk is ever fixed upstream).

PREPROCESSING (verified against the actual public preprocessing script,
SLDGroup/CASCADE/utils/preprocess_synapse_data.py, matching the protocol
used by TransUNet/Swin-UNet/nnFormer for this exact dataset):
  - HU clip to [-125, 275], then normalize the whole 3D volume to [0, 1]
    BEFORE slicing (not per-slice) -- this matters, per-slice normalization
    would give different intensity statistics near volume edges.
  - Axial slicing: this loader returns one 2D slice per sample.

LABEL REMAP: raw NIfTI labels are 14 classes (confirmed against NVIDIA/MONAI
BTCV bundle docs):
    0 background, 1 spleen, 2 right_kidney, 3 left_kidney, 4 gallbladder,
    5 esophagus, 6 liver, 7 stomach, 8 aorta, 9 inferior_vena_cava,
    10 portal_splenic_veins, 11 pancreas, 12 right_adrenal_gland,
    13 left_adrenal_gland
This loader remaps to the standard 8-organ evaluation subset used across
the Synapse benchmark literature (drops esophagus/IVC/portal-splenic-veins/
both adrenal glands to background), using FedHiDiff's OWN new-index
ordering documented in configs/datasets/synapse.yaml -> evaluation_classes:
    0 background, 1 aorta, 2 gallbladder, 3 left_kidney, 4 right_kidney,
    5 liver, 6 pancreas, 7 spleen, 8 stomach
NOTE: this does not need to match TransUNet's internal integer scheme
exactly (which isn't even publicly documented in their released code) --
per-organ Dice comparison is valid as long as evaluation looks up Dice by
organ NAME via this documented mapping, not by raw integer equality.

SPLIT: derived from the actual TransUNet lists/lists_Synapse/{train,test_vol}.txt
files (user-provided), not reconstructed from memory:
    test (12, kept for volumetric eval):  1,2,3,4,8,22,25,29,32,35,36,38
    train (18, used as 2D slices):        5,6,7,9,10,21,23,24,26,27,28,30,31,33,34,37,39,40
Entirely config-driven via `case_ids` in configs/datasets/synapse.yaml, same
pattern as every other loader in this project -- nothing hardcoded here.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

from fedhidiff_data.base_dataset import FedHiDiffDataset

# Raw label -> new evaluation-class index. Anything not listed (5, 9, 10, 12, 13)
# implicitly maps to 0 (background) via the default_factory-style lookup below.
RAW_TO_EVAL_LABEL = {
    0: 0,   # background
    8: 1,   # aorta
    4: 2,   # gallbladder
    3: 3,   # left_kidney
    2: 4,   # right_kidney
    6: 5,   # liver
    11: 6,  # pancreas
    1: 7,   # spleen
    7: 8,   # stomach
}
EVAL_CLASS_NAMES = [
    "background", "aorta", "gallbladder", "left_kidney", "right_kidney",
    "liver", "pancreas", "spleen", "stomach",
]

HU_LOWER = -125
HU_UPPER = 275


def _resolve_nii(path: Path) -> Path:
    """Handle the pseudo-folder quirk: if `path` is a directory (as observed
    on the attached Kaggle input), return the single .nii file inside it.
    If `path` is already a plain file, return it unchanged.
    """
    if path.is_dir():
        candidates = list(path.glob("*.nii")) + list(path.glob("*.nii.gz"))
        if not candidates:
            raise RuntimeError(f"Expected a .nii file inside directory {path}, found none.")
        return candidates[0]
    return path


def _remap_labels(label_arr: np.ndarray) -> np.ndarray:
    """Vectorized raw-label -> eval-class remap. Unlisted raw values (the
    5 dropped organs) fall through to background (0).
    """
    lut = np.zeros(14, dtype=np.int64)  # default: everything -> background
    for raw_val, new_val in RAW_TO_EVAL_LABEL.items():
        lut[raw_val] = new_val
    label_arr = np.clip(label_arr, 0, 13).astype(np.int64)
    return lut[label_arr]


class SynapseDataset(FedHiDiffDataset):
    def __init__(
        self,
        root: str,
        split: str = "train",                  # "train" | "val" — informational only;
                                                 # actual membership comes from `case_ids`
        case_ids: Optional[List[str]] = None,   # 4-digit zero-padded strings, e.g. ["0005", "0021"],
                                                 # set from configs/datasets/synapse.yaml -> split
        resize_to: tuple = (512, 512),
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.resize_to = resize_to
        self.transform = transform

        self.img_dir = self.root / "Training" / "img"
        self.label_dir = self.root / "Training" / "label"

        self._volume_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        self.slice_index = self._index_slices(case_ids)

        if not self.slice_index:
            raise RuntimeError(
                f"No Synapse slices found under {self.img_dir}. "
                f"Check configs/datasets/synapse.yaml -> dataset.source.root "
                f"and that case_ids match the actual case numbers present."
            )

    def _index_slices(self, case_ids: Optional[List[str]]) -> List[Dict[str, Any]]:
        if case_ids is None or not self.img_dir.exists():
            return []

        index = []
        for case_id in case_ids:
            img_folder = self.img_dir / f"img{case_id}.nii"
            label_folder = self.label_dir / f"label{case_id}.nii"
            if not img_folder.exists() or not label_folder.exists():
                continue  # skip silently missing cases rather than crash the whole split

            img_path = _resolve_nii(img_folder)
            # nib.load() is lazy -- only reads the header, not voxel data --
            # so this is cheap even though we call it once per case here.
            num_slices = nib.load(str(img_path)).shape[2]

            for slice_idx in range(num_slices):
                index.append({
                    "case_id": case_id,
                    "slice_idx": slice_idx,
                    "img_path": img_path,
                    "label_path": _resolve_nii(label_folder),
                })
        return index

    def _get_volume(self, case_id: str, img_path: Path, label_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load, HU-clip/normalize, and remap-label an entire volume once,
        caching the result so repeated slice access within the same case
        doesn't re-read/re-process from disk.
        """
        if case_id in self._volume_cache:
            return self._volume_cache[case_id]

        img_vol = nib.load(str(img_path)).get_fdata()      # [H, W, D]
        label_vol = nib.load(str(label_path)).get_fdata()  # [H, W, D]

        img_vol = np.clip(img_vol, HU_LOWER, HU_UPPER)
        img_vol = (img_vol - HU_LOWER) / (HU_UPPER - HU_LOWER)  # -> [0, 1], per-volume

        label_vol = _remap_labels(label_vol)

        self._volume_cache[case_id] = (img_vol, label_vol)
        return img_vol, label_vol

    def __len__(self) -> int:
        return len(self.slice_index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.slice_index[idx]

        img_vol, label_vol = self._get_volume(s["case_id"], s["img_path"], s["label_path"])

        image_slice = img_vol[:, :, s["slice_idx"]]      # [H, W], float in [0,1]
        label_slice = label_vol[:, :, s["slice_idx"]]    # [H, W], int in [0,8]

        if image_slice.shape != self.resize_to:
            from scipy.ndimage import zoom
            zoom_factors = (self.resize_to[0] / image_slice.shape[0],
                             self.resize_to[1] / image_slice.shape[1])
            image_slice = zoom(image_slice, zoom_factors, order=3)   # bicubic for image
            label_slice = zoom(label_slice, zoom_factors, order=0)   # nearest for labels -- never interpolate class indices

        if self.transform is not None:
            augmented = self.transform(image=image_slice, mask=label_slice)
            image_slice, label_slice = augmented["image"], augmented["mask"]

        image_t = torch.from_numpy(image_slice).unsqueeze(0).float()  # [1, H, W] -- single-channel CT
        label_t = torch.from_numpy(label_slice).long()                 # [H, W]

        return {
            "image": image_t,
            "mask": label_t,
            "case_id": f"{s['case_id']}_{s['slice_idx']:03d}",
            "has_ground_truth": True,  # only labeled Training-set cases are ever indexed
        }

    @property
    def modality(self) -> str:
        return "ct"

    @property
    def num_classes(self) -> int:
        return 9  # background + 8 organs