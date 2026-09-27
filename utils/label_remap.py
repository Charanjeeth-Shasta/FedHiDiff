"""
utils/label_remap.py

Maps each dataset's native class-index mask into the shared 13-slot central
label space (see configs/model/hidiff_backbone.yaml), for use by both MERIT's
MUTATION loss and the BBDM diffusion process.

Shared space:
    0  = background (all datasets)
    1  = aorta            (Synapse)
    2  = gallbladder      (Synapse)
    3  = left_kidney      (Synapse)
    4  = right_kidney     (Synapse)
    5  = liver            (Synapse)
    6  = pancreas         (Synapse)
    7  = spleen           (Synapse)
    8  = stomach          (Synapse)
    9  = vessel           (DRIVE)
    10 = vessel           (CHASE_DB1)
    11 = polyp            (Kvasir-SEG)
    12 = polyp            (CVC-ClinicDB)
"""

import torch
import torch.nn.functional as F

NUM_CLASSES = 13

DATASET_LABEL_MAPS = {
    "synapse": {i: i for i in range(9)},   # already 0-8, identity
    "drive": {0: 0, 1: 9},
    "chase_db1": {0: 0, 1: 10},
    "kvasir_seg": {0: 0, 1: 11},
    "cvc_clinicdb": {0: 0, 1: 12},
}


def remap_mask(mask: torch.Tensor, dataset_name: str) -> torch.Tensor:
    """mask: LongTensor [B, H, W] (or [H, W]), native class indices.
    Returns: same shape, values in [0, NUM_CLASSES). Use this (index form) for
    MeritInterface's mask argument - its internal CE/Dice loss expects indices,
    not one-hot."""
    label_map = DATASET_LABEL_MAPS[dataset_name]
    remapped = torch.zeros_like(mask)
    for native_value, shared_slot in label_map.items():
        remapped[mask == native_value] = shared_slot
    return remapped


def remap_and_one_hot(mask: torch.Tensor, dataset_name: str) -> torch.Tensor:
    """Returns FloatTensor [B, NUM_CLASSES, H, W], one-hot in the shared space.
    Use this for the diffusion process's y_start (PriorBinomialDiffusion treats
    each channel as an independent Bernoulli variable)."""
    remapped = remap_mask(mask, dataset_name)
    one_hot = F.one_hot(remapped, num_classes=NUM_CLASSES)   # [B, H, W, K]
    return one_hot.permute(0, 3, 1, 2).float()                # [B, K, H, W]