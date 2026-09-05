"""
Abstract interface every per-dataset loader implements. Keeps DRIVE, CHASE_DB1,
Kvasir-SEG, CVC-ClinicDB, BraTS, and Synapse loaders swappable behind one
contract, so federated/client.py (Phase 4) never needs dataset-specific logic.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict

from torch.utils.data import Dataset


class FedHiDiffDataset(Dataset, ABC):
    """Every concrete dataset returns a dict per sample with at minimum:
        {
            "image": FloatTensor [C, H, W]           (or [C, D, H, W] pre-slicing),
            "mask":  LongTensor  [H, W]  (class indices, 0 = background),
            "case_id": str                             (for reproducible val/test splits),
        }
    Datasets with a nested label hierarchy (BraTS: WT/TC/ET) may return
    additional keys — document them in the concrete subclass docstring.
    """

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Any]: ...

    @property
    @abstractmethod
    def modality(self) -> str:
        """One of: fundus_rgb, endoscopy_rgb, mri, ct"""

    @property
    @abstractmethod
    def num_classes(self) -> int: ...
