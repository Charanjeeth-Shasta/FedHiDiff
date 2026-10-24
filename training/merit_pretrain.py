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
import math
import torch
import random
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import torch.nn.functional as F

from model.hidiff_blocks.merit_interface import MeritInterface
from utils.label_remap import remap_mask, NUM_CLASSES, DATASET_LABEL_MAPS
from utils.safe_io import safe_save, require_free_gb

def valid_classes_for(name):
    """Classes that can occur in a dataset (background + its own foreground slots)."""
    return sorted({0, *DATASET_LABEL_MAPS[name].values()})

def build_merit(config, device):
    m = config["merit"]
    model = MeritInterface(
        n_class=NUM_CLASSES,
        img_size_s1=tuple(m["img_size_s1"]),
        img_size_s2=tuple(m["img_size_s2"]),
        model_scale=m["model_scale"],
        decoder_aggregation=m["decoder_aggregation"],
    ).to(device)
    return model

CROP_DATASETS = ("drive", "chase_db1")   # thin vessels: native-res crops, not downsampling

def _prepare(image, mask, dataset_name, size):
    if dataset_name in CROP_DATASETS:
        _, _, H, W = image.shape
        th, tw = size
        ii, mm = [], []
        for b in range(image.shape[0]):
            t, l = random.randint(0, H - th), random.randint(0, W - tw)
            ii.append(image[b:b+1, :, t:t+th, l:l+tw]); mm.append(mask[b:b+1, t:t+th, l:l+tw])
        return torch.cat(ii).contiguous(), torch.cat(mm).contiguous()
    image = F.interpolate(image, size=size, mode="bilinear", align_corners=False).contiguous()
    mask = F.interpolate(mask.unsqueeze(1).float(), size=size, mode="nearest").squeeze(1).long().contiguous()
    return image, mask

def train_merit_standalone(model, dataloader, device, lr=1e-4, weight_decay=1e-4,
                           max_steps=5000, save_every=500, warmup_steps=250,
                           accum_steps=4, grad_clip=1.0,
                           save_path="./outputs/checkpoints/merit_pretrain",
                           log_every=25, latest_every=1000, resume=None):
    os.makedirs(save_path, exist_ok=True)
    stale = os.path.join(save_path, "latest.pth.tmp")
    if os.path.exists(stale):
        os.remove(stale)
    require_free_gb(save_path, 8.0)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(s):
        if s < warmup_steps:
            return (s + 1) / warmup_steps
        p = (s - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    scheduler = LambdaLR(optimizer, lr_lambda)
    loss_ema, start_step = {}, 0
    if resume:
        ck = torch.load(resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        loss_ema, start_step = ck["loss_ema"], ck["step"]
        print(f"resumed from {resume} at step {start_step}")
    model.train()
    img_size_s1 = model.img_size_s1
    optimizer.zero_grad()

    for micro, batch in enumerate(dataloader):
        if start_step + micro // accum_steps >= max_steps:
            break

        image = batch["image"].to(device)
        mask = batch["mask"].to(device)
        dataset_name = batch["dataset_name"]
        if isinstance(dataset_name, (list, tuple)):
            dataset_name = dataset_name[0]

        image, mask = _prepare(image, mask, dataset_name, img_size_s1)
        remapped_mask = remap_mask(mask, dataset_name)

        _, _, loss = model(image, mask=remapped_mask, valid_classes=valid_classes_for(dataset_name))
        (loss / accum_steps).backward()

        prev = loss_ema.get(dataset_name, loss.item())
        loss_ema[dataset_name] = 0.95 * prev + 0.05 * loss.item()

        if (micro + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step = start_step + (micro + 1) // accum_steps

            if step % log_every == 0:
                ema_str = " ".join(f"{k}={v:.3f}" for k, v in sorted(loss_ema.items()))
                print(f"step {step}/{max_steps} lr {scheduler.get_last_lr()[0]:.2e} ema: {ema_str}")
            if step % save_every == 0:
                ckpt = os.path.join(save_path, f"merit_step{step:06d}.pth")
                safe_save(model.state_dict(), ckpt, need_gb=1.0)
                print(f"saved {ckpt}")
            if step % latest_every == 0:
                safe_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "step": step,
                           "loss_ema": loss_ema},
                          os.path.join(save_path, "latest.pth"), need_gb=4.0)

    final_path = os.path.join(save_path, "merit_final.pth")
    safe_save(model.state_dict(), final_path, need_gb=1.0)
    return final_path