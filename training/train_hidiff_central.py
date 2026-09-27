"""
training/train_hidiff_central.py

Stage 3 of Phase 2: joint alternate-collaborative training of BBDM and
MeritInterface, following HiDiff's own TrainLoop.run_step exactly - two
optimizers, MERIT detached for the BBDM step, BBDM frozen for the MERIT step.

Requires a MERIT checkpoint already produced by training/merit_pretrain.py
(stage 2) - this fine-tunes that checkpoint jointly with BBDM, it does not
train MERIT from scratch.

Per-dataset image stems (model/hidiff_blocks/modality_stem.py) handle the
1-vs-3-channel mismatch between Synapse and the RGB datasets, applied only to
the "img" fed into BBDM - MeritInterface gets the raw, unstemmed image.
"""

import os

import torch
from torch.optim import AdamW

from model.hidiff_blocks.BBDM_binary import UNetModel
from model.hidiff_blocks.merit_inheritance import MeritInterface
from model.hidiff_blocks.modality_stem import build_stems
from diffusion.prior_binomial_diffusion import (
    PriorBinomialDiffusion,
    ModelMeanType,
    LossType,
    get_named_beta_schedule,
)
from utils.label_remap import remap_mask, remap_and_one_hot, NUM_CLASSES


def build_diffusion(config):
    d = config["diffusion"]
    betas = get_named_beta_schedule(d["noise_schedule"], d["steps"])
    return PriorBinomialDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType[d["mean_type"].upper()],
        loss_type=LossType[d["ltype"].upper()],
        rescale_timesteps=d["rescale_timesteps"],
    )


def build_bbdm(config):
    b = config["bbdm"]
    return UNetModel(
        out_channels=NUM_CLASSES,
        in_channels=b["img_channels"] + NUM_CLASSES * 2,
        condition_dim_list=b["condition_dim_list"],
        model_channels=b["num_channels"],
    )


def build_merit(config, checkpoint_path, device):
    m = config["merit"]
    model = MeritInterface(
        n_class=NUM_CLASSES,
        img_size_s1=tuple(m["img_size_s1"]),
        img_size_s2=tuple(m["img_size_s2"]),
        model_scale=m["model_scale"],
        decoder_aggregation=m["decoder_aggregation"],
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model


class CentralTrainLoop:
    """Adapted from HiDiff's training/train_utils.py::TrainLoop.run_step -
    same two-optimizer alternate-collaborative structure, generalized to
    consume dict-based, multi-dataset batches."""

    def __init__(self, bbdm, merit, diffusion, dataloader, device,
                 img_channels=3, lr=1e-4, weight_decay=0.0, diff_weight=0.0,
                 save_path="./outputs/checkpoints/hidiff_central", save_interval=1000):
        self.bbdm = bbdm.to(device)
        self.merit = merit.to(device)
        self.stems = build_stems(out_channels=img_channels).to(device)
        self.diffusion = diffusion
        self.dataloader = dataloader
        self.device = device
        self.diff_weight = diff_weight
        self.save_path = save_path
        self.save_interval = save_interval
        os.makedirs(save_path, exist_ok=True)

        # stems feed directly into BBDM's input, so they're optimized alongside it
        bbdm_params = list(self.bbdm.parameters()) + list(self.stems.parameters())
        self.opt_bbdm = AdamW(bbdm_params, lr=lr, weight_decay=weight_decay)
        self.opt_merit = AdamW(self.merit.parameters(), lr=lr, weight_decay=weight_decay)
        self.step = 0

    def _sample_t(self, batch_size):
        t = torch.randint(0, self.diffusion.num_timesteps, (batch_size,), device=self.device)
        weights = torch.ones_like(t, dtype=torch.float32)
        return t, weights

    def run_step(self, batch):
        image = batch["image"].to(self.device)          # raw, native channel count - goes to MERIT as-is
        mask = batch["mask"].to(self.device)
        dataset_name = batch["dataset_name"]
        if isinstance(dataset_name, (list, tuple)):
            dataset_name = dataset_name[0]

        stemmed_image = self.stems[dataset_name](image)  # fixed-width - goes to BBDM's "img" kwarg only

        y_start = remap_and_one_hot(mask, dataset_name)          # [B, 13, H, W] float
        index_mask = remap_mask(mask, dataset_name)               # [B, H, W] long

        # --- step 1: train BBDM (+ stems), MERIT detached ---
        self.opt_bbdm.zero_grad()
        feature_list, logits, _ = self.merit(image)                # raw image, mask=None: skip prior_loss here
        prior = torch.softmax(logits, dim=1)
        kwargs = {
            "feature_list": [f.detach() for f in feature_list],
            "p": prior.detach(),
            "img": stemmed_image,
        }
        t, weights = self._sample_t(y_start.shape[0])
        losses = self.diffusion.training_losses(self.bbdm, y_start, t, model_kwargs=kwargs)
        loss_bbdm = (losses["loss"] * weights).mean()
        loss_bbdm.backward()
        self.opt_bbdm.step()

        # --- step 2: train MERIT, BBDM (+ stems) frozen ---
        self.opt_merit.zero_grad()
        feature_list, logits, prior_loss = self.merit(image, mask=index_mask)
        prior = torch.softmax(logits, dim=1)
        kwargs = {"feature_list": feature_list, "p": prior, "img": stemmed_image.detach()}
        losses = self.diffusion.training_losses(self.bbdm, y_start, t, model_kwargs=kwargs)
        loss_diff = (losses["loss"] * weights).mean()
        loss_total = prior_loss + self.diff_weight * loss_diff
        loss_total.backward()
        self.opt_merit.step()

        self.step += 1
        if self.step % self.save_interval == 0:
            self.save()

        return {"loss_bbdm": loss_bbdm.item(), "loss_merit": prior_loss.item(), "loss_diff": loss_diff.item()}

    def run_loop(self, max_steps):
        data_iter = iter(self.dataloader)
        while self.step < max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                batch = next(data_iter)
            logs = self.run_step(batch)
            if self.step % 100 == 0:
                print(f"step {self.step}: {logs}")

    def save(self):
        torch.save(self.bbdm.state_dict(), os.path.join(self.save_path, f"bbdm_{self.step:06d}.pt"))
        torch.save(self.merit.state_dict(), os.path.join(self.save_path, f"merit_{self.step:06d}.pt"))
        torch.save(self.stems.state_dict(), os.path.join(self.save_path, f"stems_{self.step:06d}.pt"))