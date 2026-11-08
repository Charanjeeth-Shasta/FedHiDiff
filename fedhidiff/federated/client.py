"""fedhidiff/federated/client.py - Phase 4.2: federated client.

One shared model lives on the GPU; a Client owns only its data shard, its last adapter
(LoRA + BN affine, on CPU) and bookkeeping. BN running stats are never exchanged
(training uses batch stats; eval recalibrates per dataset on the client's own shard).
Modes: fedavg | fedbn | local | scaffold (fedbn + SCAFFOLD control variates on LoRA tensors).
"""
import contextlib
import copy
import io
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from fedhidiff_data.central_dataloader import CentralDataLoader
from model.lora.lora_layers import load_lora_state_dict
from scripts.train_merit_pretrain import build_dataset
from training.lora_finetune import adapter_state
from training.merit_pretrain import CROP_DATASETS, _prepare, valid_classes_for
from utils.label_remap import remap_mask

_BN = nn.modules.batchnorm._BatchNorm


def is_bn_key(k):
    """Adapter keys: LoRA tensors contain 'lora_'; every other adapter key is BN affine."""
    return "lora_" not in k


def split_adapter(ad):
    return ({k: v for k, v in ad.items() if not is_bn_key(k)},
            {k: v for k, v in ad.items() if is_bn_key(k)})


def _opt_cpu(sd):
    st = {i: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in s.items()}
          for i, s in sd["state"].items()}
    return {"state": st, "param_groups": copy.deepcopy(sd["param_groups"])}


def restore_bn(token):
    for m, rm, rv, nb, mom in token:
        m.running_mean.copy_(rm)
        m.running_var.copy_(rv)
        m.num_batches_tracked.copy_(nb)
        m.momentum = mom


class Client:
    def __init__(self, cid, shard, dataset_config_dir, lr=5e-4, weight_decay=1e-4,
                 batch_size=2, accum_steps=4, warmup_steps=20, total_steps=1500,
                 weighting="sqrt", num_workers=2, seed=0, persist_opt=False):
        self.cid = cid
        self.shard = {n: ids for n, ids in shard.items() if ids}
        self.cfg_dir = dataset_config_dir
        self.lr, self.wd = lr, weight_decay
        self.bs, self.accum = batch_size, accum_steps
        self.warmup, self.total = warmup_steps, total_steps
        self.weighting, self.nw, self.seed = weighting, num_workers, seed
        self.persist_opt = persist_opt
        self.datasets = {
            n: build_dataset(n, f"{dataset_config_dir}/{n}.yaml", split="train",
                             augment=True, case_ids=ids)
            for n, ids in self.shard.items()
        }
        self.n_samples = {n: len(d) for n, d in self.datasets.items()}
        self.step = 0            # cumulative optimizer steps -> global LR schedule
        self.private = None      # last full adapter (LoRA + BN affine) this client produced
        self.opt_state = None
        self.c_i = None          # SCAFFOLD client control variate (LoRA keys, CPU)

    def _lr(self, s):
        if s < self.warmup:
            return self.lr * (s + 1) / self.warmup
        p = min(1.0, (s - self.warmup) / max(1, self.total - self.warmup))
        return self.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))

    def _load(self, model, global_adapter, mode):
        if mode == "fedavg":
            ad = global_adapter
        elif mode in ("fedbn", "scaffold"):   # global LoRA + this client's own BN affine
            ad = dict(global_adapter)
            if self.private is not None:
                ad.update({k: v for k, v in self.private.items() if is_bn_key(k)})
        elif mode == "local":      # never sees the global adapter after round 0
            ad = self.private if self.private is not None else global_adapter
        else:
            raise ValueError(f"unknown mode: {mode}")
        load_lora_state_dict(model, ad)

    def local_train(self, model, device, global_adapter, steps, mode, grad_hook=None,
                    grad_clip=1.0, c_global=None):
        """Run `steps` optimizer steps (each = accum_steps micro-batches). grad_hook(params) is
        called after backward, before clipping. mode='scaffold' installs its own hook:
        g <- g - c_i + c on LoRA tensors, and c_i_new = mean raw gradient over the local steps."""
        self._load(model, global_adapter, mode)
        model.train()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        names = [n for n, _ in named]
        params = [p for _, p in named]

        g_sum = None
        if mode == "scaffold":
            assert c_global is not None, "scaffold needs c_global"
            miss = [k for k in c_global if k not in set(names)]
            assert not miss, f"control-variate keys not trainable params: {miss[:3]}"
            if self.c_i is None:
                self.c_i = {k: torch.zeros_like(v) for k, v in c_global.items()}
            corr = {k: (c_global[k] - self.c_i[k]).to(device) for k in c_global}
            g_sum = {k: torch.zeros_like(v, device=device) for k, v in c_global.items()}

            def grad_hook(ps):
                for n, p in zip(names, ps):
                    if n in corr and p.grad is not None:
                        g_sum[n].add_(p.grad)      # raw gradient, before correction
                        p.grad.add_(corr[n])       # g - c_i + c

        opt = AdamW(params, lr=self.lr, weight_decay=self.wd)
        if self.persist_opt and self.opt_state is not None:
            opt.load_state_dict(self.opt_state)

        with contextlib.redirect_stdout(io.StringIO()):     # silence per-round weight print
            loader = CentralDataLoader(self.datasets, batch_size=self.bs, num_workers=self.nw,
                                       weighting=self.weighting, seed=self.seed * 100003 + self.step)
        size = model.img_size_s1
        ema, n_micro, done = {}, 0, 0
        opt.zero_grad()
        for batch in loader:
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            name = batch["dataset_name"]
            if isinstance(name, (list, tuple)):
                name = name[0]
            image, mask = _prepare(image, mask, name, size)
            _, _, loss = model(image, mask=remap_mask(mask, name), valid_classes=valid_classes_for(name))
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{self.cid}] non-finite loss ({name}) at step {self.step}")
            (loss / self.accum).backward()
            prev = ema.get(name, loss.item())
            ema[name] = 0.95 * prev + 0.05 * loss.item()
            n_micro += 1
            if n_micro % self.accum == 0:
                if grad_hook is not None:
                    grad_hook(params)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
                for g in opt.param_groups:
                    g["lr"] = self._lr(self.step)
                opt.step()
                opt.zero_grad()
                self.step += 1
                done += 1
                if done >= steps:
                    break
        loader = None   # let DataLoader workers shut down

        out = adapter_state(model, include_bn=True)          # CPU clones, no running stats
        self.private = out
        if self.persist_opt:
            self.opt_state = _opt_cpu(opt.state_dict())
        res = {"adapter": out, "n": sum(self.n_samples.values()), "loss": ema, "steps": done}
        if mode == "scaffold":
            new_ci = {k: (v / max(done, 1)).cpu() for k, v in g_sum.items()}
            res["dc"] = {k: new_ci[k] - self.c_i[k] for k in new_ci}
            self.c_i = new_ci
        return res

    def recalibrate_bn(self, model, name, device, size, n_batches=40, bs=4):
        """Re-estimate BN running stats IN PLACE on this client's un-augmented train shard of
        one dataset (random native-res crops for vessel sets, like training). Returns a token;
        call restore_bn(token) after evaluating."""
        tiled = name in CROP_DATASETS
        ds = build_dataset(name, f"{self.cfg_dir}/{name}.yaml", split="train",
                           augment=False, case_ids=self.shard[name])
        bs = min(bs, len(ds))
        idx = sorted(random.Random(0).sample(range(len(ds)), min(len(ds), n_batches * bs)))
        loader = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=0,
                            drop_last=len(idx) > bs)
        reps = min(20, max(1, (n_batches * bs) // len(idx))) if tiled else 1
        rng = random.Random(0)
        bns = [m for m in model.modules() if isinstance(m, _BN) and m.running_mean is not None]
        token = [(m, m.running_mean.clone(), m.running_var.clone(),
                  m.num_batches_tracked.clone(), m.momentum) for m in bns]
        model.eval()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad():
            for _ in range(reps):
                for b in loader:
                    img = b["image"].to(device)
                    if tiled:
                        t = rng.randint(0, img.shape[2] - size[0])
                        l = rng.randint(0, img.shape[3] - size[1])
                        img = img[:, :, t:t + size[0], l:l + size[1]]
                    else:
                        img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)
                    model(img.contiguous())
                    if hasattr(ds, "_volume_cache") and len(ds._volume_cache) > 2:
                        ds._volume_cache.clear()
        for m in bns:
            m.eval()
        return token