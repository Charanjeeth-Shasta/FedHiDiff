import math
import os
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from training.merit_pretrain import _prepare, valid_classes_for
from utils.label_remap import remap_mask


def adapter_state(model, include_bn=False):
    """LoRA tensors (+ BN affine params if the FedBN arm trains them). BN running stats excluded."""
    sd = model.state_dict()
    keys = {k for k in sd if "lora_" in k}
    if include_bn:
        for n, m in model.named_modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                keys |= {f"{n}.weight", f"{n}.bias"}
    return {k: sd[k].detach().cpu().clone() for k in sorted(keys) if k in sd}


def train_lora(model, dataloader, device, lr=5e-4, weight_decay=1e-4, max_steps=1500,
               warmup_steps=100, accum_steps=4, grad_clip=1.0, save_path="./outputs/lora",
               save_every=500, log_every=25, include_bn=False):
    os.makedirs(save_path, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    assert params, "no trainable parameters"
    optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(s):
        if s < warmup_steps:
            return (s + 1) / warmup_steps
        p = (s - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p))

    scheduler = LambdaLR(optimizer, lr_lambda)
    model.train()
    size = model.img_size_s1
    loss_ema, t0 = {}, time.time()
    optimizer.zero_grad()

    for micro, batch in enumerate(dataloader):
        if micro // accum_steps >= max_steps:
            break
        image = batch["image"].to(device)
        mask = batch["mask"].to(device)
        name = batch["dataset_name"]
        if isinstance(name, (list, tuple)):
            name = name[0]

        image, mask = _prepare(image, mask, name, size)
        _, _, loss = model(image, mask=remap_mask(mask, name), valid_classes=valid_classes_for(name))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at micro-step {micro} ({name})")
        (loss / accum_steps).backward()

        prev = loss_ema.get(name, loss.item())
        loss_ema[name] = 0.95 * prev + 0.05 * loss.item()

        if (micro + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step = (micro + 1) // accum_steps

            if step % log_every == 0:
                ema = " ".join(f"{k}={v:.3f}" for k, v in sorted(loss_ema.items()))
                sec = (time.time() - t0) / step
                print(f"step {step}/{max_steps} lr {scheduler.get_last_lr()[0]:.2e} "
                      f"{sec:.2f}s/step ema: {ema}", flush=True)
            if step % save_every == 0 and step < max_steps:
                torch.save(adapter_state(model, include_bn), os.path.join(save_path, f"lora_step{step:06d}.pth"))

    final = os.path.join(save_path, "lora_final.pth")
    torch.save(adapter_state(model, include_bn), final)
    return final