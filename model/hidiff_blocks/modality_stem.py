"""
model/hidiff_blocks/modality_stem.py

Per-dataset image stem: projects each dataset's native channel count (1 for
Synapse's CT, 3 for the RGB datasets) to a fixed shared width, so the img
tensor concatenated into BBDM_binary.py's UNetModel.input_conv
(configs/model/hidiff_backbone.yaml: bbdm.img_channels) always matches,
regardless of which dataset a batch came from.

Only needed on the BBDM side - MeritInterface (via stock MERIT_Cascaded) has
its own built-in 1->3 conv for grayscale input, so raw images still go to
MeritInterface unchanged; only the "img" fed into BBDM's kwargs needs this.
"""

import torch.nn as nn

# native channel count per dataset - matches each Phase 1 loader's own output
DATASET_IMG_CHANNELS = {
    "synapse": 1,
    "drive": 3,
    "chase_db1": 3,
    "kvasir_seg": 3,
    "cvc_clinicdb": 3,
}


class ModalityStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 3):
        super().__init__()
        self.proj = nn.Identity() if in_channels == out_channels else nn.Conv2d(
            in_channels, out_channels, kernel_size=1
        )

    def forward(self, x):
        return self.proj(x)


def build_stems(out_channels: int = 3) -> nn.ModuleDict:
    """One stem per dataset, keyed by dataset_name - matches
    CentralDataLoader's batch["dataset_name"]."""
    return nn.ModuleDict({
        name: ModalityStem(in_channels, out_channels)
        for name, in_channels in DATASET_IMG_CHANNELS.items()
    })