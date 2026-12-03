"""Quiet (dict-returning) evaluation of the MERIT backbone: Dice / IoU / precision / recall / HD95.

Same protocol as scripts/eval_merit.py (restricted argmax over the dataset's own channels, per-dataset BN
recalibration, native-res tiling for DRIVE/CHASE, Synapse slices pooled per volume), but returns numbers.
"""
import warnings
from collections import defaultdict

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Subset

from fedhidiff_data.synapse_dataset import EVAL_CLASS_NAMES
from scripts.eval_merit import counts, fg_channels, predict_logits, recalibrate_bn
from scripts.train_merit_pretrain import build_dataset
from training.merit_pretrain import CROP_DATASETS
from utils.label_remap import NUM_CLASSES, remap_mask

METRICS = ("dice", "iou", "precision", "recall")


def prf(c):
    """c: [3, K] = (intersection, pred_sum, gt_sum) -> per-class metrics (NaN where the class is absent in GT)."""
    I, P, G = c.float().cpu().numpy()
    nan = np.full_like(I, np.nan)
    return {"dice": np.where(G > 0, 2 * I / np.maximum(P + G, 1), nan),
            "iou": np.where(G > 0, I / np.maximum(P + G - I, 1), nan),
            "precision": np.where(G > 0, np.where(P > 0, I / np.maximum(P, 1), 0.0), nan),
            "recall": np.where(G > 0, I / np.maximum(G, 1), nan)}


def hd95(pred, gt):
    if not pred.any() or not gt.any():
        return np.nan
    ps, gs = pred ^ ndi.binary_erosion(pred), gt ^ ndi.binary_erosion(gt)
    d = np.concatenate([ndi.distance_transform_edt(~gs)[ps], ndi.distance_transform_edt(~ps)[gs]])
    return float(np.percentile(d, 95))


def monitor_subset(ds, name, max_items=100):
    """Cheap, deterministic subset for in-training monitoring (vessel sets are tiny, keep them whole)."""
    if name == "synapse":
        return Subset(ds, [i for i, s in enumerate(ds.slice_index) if s["slice_idx"] % 4 == 0])
    n = len(ds)
    return Subset(ds, list(range(0, n, max(1, n // max_items)))) if n > max_items else ds


@torch.no_grad()
def evaluate(model, name, ds, device, size, tiled, bs=4, want_hd95=False, n_samples=0):
    K, fg = NUM_CLASSES, fg_channels(name)
    allowed = torch.tensor([0] + fg, device=device)
    vol = name == "synapse"
    base = ds.dataset if isinstance(ds, Subset) else ds
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0 if vol else 2)
    grp = {"r": defaultdict(int), "f": defaultdict(int)}
    conf, hds, samples = torch.zeros(K, device=device), [], []
    for batch in loader:
        img = batch["image"].to(device)
        gt = remap_mask(batch["mask"].to(device), name)
        logits = predict_logits(model, img, size, tiled)
        pred = {"f": logits.argmax(1), "r": allowed[logits[:, allowed].argmax(1)]}
        for b, cid in enumerate(batch["case_id"]):
            key = cid.rsplit("_", 1)[0] if vol else cid
            for t in ("r", "f"):
                grp[t][key] = grp[t][key] + torch.stack(counts(pred[t][b], gt[b]))
            conf += torch.bincount(pred["f"][b][gt[b] > 0], minlength=K).float()
            if want_hd95 and not vol:
                hds.append(hd95((pred["r"][b] == fg[0]).cpu().numpy(), (gt[b] == fg[0]).cpu().numpy()))
            if len(samples) < n_samples and len(torch.unique(gt[b])) >= (6 if vol else 2) \
                    and (not samples or samples[-1]["case"].split("_")[0] != cid.split("_")[0]):
                samples.append({"image": img[b].cpu().numpy(), "gt": gt[b].cpu().numpy(),
                                "pred": pred["r"][b].cpu().numpy(), "case": cid})
        if vol and len(base._volume_cache) > 2:
            base._volume_cache.clear()

    names = EVAL_CLASS_NAMES if vol else None
    out = {"n": len(grp["r"])}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in ("r", "f"):
            keys = sorted(grp[t])
            M = [prf(grp[t][k]) for k in keys]
            A = {m: np.stack([x[m] for x in M])[:, fg] for m in METRICS}        # [cases, fg classes]
            if t == "f":
                out["dice_free"] = float(np.nanmean(np.nanmean(A["dice"], 0)))
                continue
            for m in METRICS:
                out[m] = float(np.nanmean(np.nanmean(A[m], 0)))
            out["per_case_dice"] = [float(v) for v in np.nanmean(A["dice"], 1)]
            out["dice_std"] = float(np.nanstd(out["per_case_dice"]))
            out["per_class"] = {(names[c] if vol else "foreground"): {m: float(np.nanmean(A[m][:, j])) for m in METRICS}
                                for j, c in enumerate(fg)}
        out["hd95"] = float(np.nanmean(hds)) if hds else None
        out["fg_share"] = [float(v) for v in (conf / conf.sum().clamp(min=1)).cpu().numpy()]
    out["_samples"] = samples
    return out


class Evaluator:
    """Builds the val sets once; run(model) -> {dataset: metrics, '_score': mean Dice over datasets}."""

    def __init__(self, cfg_dir, device, size, names, monitor=True, bn_batches=12, want_hd95=False, n_samples=0,
                 recal=True):
        self.bn_batches, self.want_hd95, self.n_samples, self.recal = bn_batches, want_hd95, n_samples, recal
        self.cfg_dir, self.device, self.size, self.names = cfg_dir, device, size, list(names)
        self.sets = {}
        for n in self.names:
            ds = build_dataset(n, f"{cfg_dir}/{n}.yaml", split="val")
            self.sets[n] = monitor_subset(ds, n) if monitor else ds

    def run(self, model):
        out = {}
        for n, ds in self.sets.items():
            tiled = n in CROP_DATASETS
            m = (recalibrate_bn(model, n, self.cfg_dir, self.device, self.size, tiled, n_batches=self.bn_batches)
                 if self.recal else model.eval())      # recal=False: the model's own (stage-2) BN statistics
            out[n] = evaluate(m, n, ds, self.device, self.size, tiled, want_hd95=self.want_hd95,
                              n_samples=self.n_samples)
            del m
            torch.cuda.empty_cache()
        out["_score"] = float(np.mean([out[n]["dice"] for n in self.names]))
        return out


def compact(res):
    """JSON-safe summary (drops samples and per-case lists)."""
    return {k: ({a: b for a, b in v.items() if a not in ("_samples", "per_case_dice")} if isinstance(v, dict) else v)
            for k, v in res.items()}