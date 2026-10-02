"""
training/merit_pretrain.py

Stage 2 of Phase 2: standalone pretraining of MeritInterface (MUTATION loss
only, no BBDM/diffusion involved) on the pooled 13-class label space across
all 5 central datasets. Produces the checkpoint stage 3
(train_hidiff_central.py) loads as its prior_model starting point.

MeritInterface.forward(x, mask=mask) already computes the MUTATION loss
internally (see model/hidiff_blocks/merit_interface.py), so this loop needs
only a single optimizer and no manual loss-subset logic.

ASSUMPTION FLAG: assumes each batch comes from a single dataset (dataloader
yields "dataset_name" as one string per batch, not mixed per-sample) - mixing
datasets with different channel counts (1 vs 3) in one batch isn't otherwise
possible without its own padding step, which isn't built yet.
"""

import os

import torch
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F

from model.hidiff_blocks.merit_interface import MeritInterface
from utils.label_remap import remap_mask, NUM_CLASSES

def build_merit(config, device):
    m = config["merit"]
    model = MeritInterface(
        n_class=NUM_CLASSES,
        img_size_s1=tuple(m["img_size_s1"]),
        img_size_s2=tuple(m["img_size_s2"]),
        model_scale=m["model_scale"],
        decoder_aggregation=m["decoder_aggregation"],
    ).to(device)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs via DataParallel")
        model = nn.DataParallel(model)
    return model


def train_merit_standalone(model, dataloader, device, lr=1e-4, weight_decay=1e-4,
                            max_steps=20000, save_every=2000,
                            save_path="./outputs/checkpoints/merit_pretrain",
                            log_every=50):
    os.makedirs(save_path, exist_ok=True)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()

    # DataParallel wraps the real model in .module — attributes live there
    img_size_s1 = model.module.img_size_s1 if isinstance(model, nn.DataParallel) else model.img_size_s1

    for step, batch in enumerate(dataloader):
        if step >= max_steps:
            break

        image = batch["image"].to(device)
        mask = batch["mask"].to(device)
        dataset_name = batch["dataset_name"]
        if isinstance(dataset_name, (list, tuple)):
            dataset_name = dataset_name[0]

        image = F.interpolate(image, size=img_size_s1, mode="bilinear", align_corners=False).contiguous()
        mask = F.interpolate(mask.unsqueeze(1).float(), size=img_size_s1, mode="nearest").squeeze(1).long().contiguous()

        remapped_mask = remap_mask(mask, dataset_name)

        optimizer.zero_grad()
        _, _, loss = model(image, mask=remapped_mask)
        loss = loss.mean()  # DataParallel returns one loss per GPU; average them before backward
        loss.backward()
        optimizer.step()

        if step % log_every == 0:
            print(f"step {step}/{max_steps} dataset {dataset_name} loss {loss.item():.4f}")

        if step % save_every == 0 and step > 0:
            ckpt = os.path.join(save_path, f"merit_step{step:06d}.pth")
            state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state, ckpt)
            print(f"saved {ckpt}")

    final_path = os.path.join(save_path, "merit_final.pth")
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(state, final_path)
    return final_path