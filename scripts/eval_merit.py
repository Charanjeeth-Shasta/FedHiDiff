"""scripts/eval_merit.py - full-val eval of a stage-2 MERIT checkpoint."""
import argparse, copy, os, random, sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_merit_pretrain import build_dataset, load_yaml, ensure_maxvit_weights, DATASET_BUILDERS
from training.merit_pretrain import build_merit
from utils.label_remap import DATASET_LABEL_MAPS, NUM_CLASSES, remap_mask
from fedhidiff_data.synapse_dataset import EVAL_CLASS_NAMES


def fg_channels(name):
    return sorted(v for v in DATASET_LABEL_MAPS[name].values() if v != 0)


def counts(pred, gt):
    K = NUM_CLASSES
    return (torch.bincount(gt[pred == gt], minlength=K),
            torch.bincount(pred.flatten(), minlength=K),
            torch.bincount(gt.flatten(), minlength=K))


def dice_per_class(c):                      # c: [3, K] = inter, pred_sum, gt_sum
    inter, p, g = c.float()
    d = 2 * inter / (p + g).clamp(min=1)
    return torch.where(g > 0, d, torch.full_like(d, float("nan")))   # NaN = class absent in GT


@torch.no_grad()
def predict_logits(model, image, size, tiled, stride=128):
    B, _, H, W = image.shape
    if not tiled:                           # same preprocessing the model was trained with
        x = F.interpolate(image, size=size, mode="bilinear", align_corners=False).contiguous()
        return F.interpolate(model(x)[1], size=(H, W), mode="bilinear", align_corners=False)
    th, tw = size                           # native-res sliding window, logits averaged
    out = torch.zeros(B, NUM_CLASSES, H, W, device=image.device)
    cnt = torch.zeros(1, 1, H, W, device=image.device)
    tops = list(range(0, H - th + 1, stride)); tops += [H - th] if tops[-1] != H - th else []
    lefts = list(range(0, W - tw + 1, stride)); lefts += [W - tw] if lefts[-1] != W - tw else []
    for t in tops:
        for l in lefts:
            out[:, :, t:t+th, l:l+tw] += model(image[:, :, t:t+th, l:l+tw].contiguous())[1]
            cnt[:, :, t:t+th, l:l+tw] += 1
    return out / cnt


def recalibrate_bn(model, name, cfg_dir, device, size, tiled, n_batches=40, bs=4):
    """Re-estimate BatchNorm running stats on ONE dataset's train images (BN modules only
    in train mode, so dropout/drop-path stay off)."""
    random.seed(0)
    ds = build_dataset(name, f"{cfg_dir}/{name}.yaml", split="train")
    idx = sorted(random.sample(range(len(ds)), min(len(ds), n_batches * bs)))
    loader = DataLoader(Subset(ds, idx), batch_size=bs, shuffle=False, num_workers=0, drop_last=True)
    m = copy.deepcopy(model).eval()
    for bn in [x for x in m.modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)]:
        bn.reset_running_stats(); bn.momentum = None; bn.train()
    with torch.no_grad():
        for b in loader:
            img = b["image"].to(device)
            if tiled:
                t = random.randint(0, img.shape[2] - size[0]); l = random.randint(0, img.shape[3] - size[1])
                img = img[:, :, t:t+size[0], l:l+size[1]]
            else:
                img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)
            m(img.contiguous())
            if name == "synapse" and len(ds._volume_cache) > 2:
                ds._volume_cache.clear()
    return m.eval()


@torch.no_grad()
def evaluate(model, name, ds, device, size, tiled, bs=4):
    K, fg = NUM_CLASSES, fg_channels(name)
    allowed = torch.tensor([0] + fg, device=device)
    is_vol = name == "synapse"
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0 if is_vol else 2)
    groups = {"r": defaultdict(int), "f": defaultdict(int)}   # r = restricted, f = free argmax
    conf = torch.zeros(K, device=device)
    for batch in loader:
        img = batch["image"].to(device)
        gt = remap_mask(batch["mask"].to(device), name)
        logits = predict_logits(model, img, size, tiled)
        preds = {"f": logits.argmax(1), "r": allowed[logits[:, allowed].argmax(1)]}
        for b, cid in enumerate(batch["case_id"]):
            key = cid.rsplit("_", 1)[0] if is_vol else cid     # Synapse: pool slices per volume
            for tag in ("r", "f"):
                groups[tag][key] = groups[tag][key] + torch.stack(counts(preds[tag][b], gt[b]))
            conf += torch.bincount(preds["f"][b][gt[b] > 0], minlength=K).float()
        if is_vol and len(ds._volume_cache) > 2:               # num_workers=0 -> safe to trim
            ds._volume_cache.clear()

    res = {}
    for tag in ("r", "f"):
        keys = sorted(groups[tag])
        D = np.stack([dice_per_class(groups[tag][k]).cpu().numpy() for k in keys])[:, fg]
        per_class = np.nanmean(D, axis=0)
        res[tag] = (float(np.nanmean(per_class)), per_class, D)

    D = res["r"][2]
    extra = "" if is_vol else f"  std={np.nanstd(D[:, 0]):.3f}  n_with_fg={int(np.sum(~np.isnan(D[:, 0])))}"
    print(f"{name:<13} n={D.shape[0]:<4} dice_restricted={res['r'][0]:.3f}  dice_free={res['f'][0]:.3f}{extra}")
    if is_vol:
        print("   per-organ (restricted):", ", ".join(
            f"{EVAL_CLASS_NAMES[c]}={v:.3f}" for c, v in zip(fg, res['r'][1])))
    share = (conf / conf.sum().clamp(min=1)).cpu().numpy()
    print("   GT-foreground pixels predicted as:",
          ", ".join(f"ch{c}={share[c]*100:.1f}%" for c in np.argsort(-share)[:3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--bn_recal", action="store_true")
    ap.add_argument("--tile_datasets", nargs="*", default=[],
                    help="datasets evaluated with native-res tiling (use for drive chase_db1 AFTER retraining with crops)")
    ap.add_argument("--datasets", nargs="*", default=list(DATASET_BUILDERS))
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    ap.add_argument("--lora_adapter", default=None)
    ap.add_argument("--lora_config", default="configs/model/lora.yaml")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_yaml(args.backbone_config)
    ensure_maxvit_weights(config)
    model = build_merit(config, device)
    sd = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(sd.get("model", sd))
    if args.lora_adapter:
        from model.lora.lora_layers import inject_lora, load_lora_state_dict
        lc = load_yaml(args.lora_config)["lora"]
        inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=0.0,
                    include_conv=lc["include_conv"])
        load_lora_state_dict(model, torch.load(args.lora_adapter, map_location=device))
    model.eval()
    size = tuple(config["merit"]["img_size_s1"])

    for name in args.datasets:
        tiled = name in args.tile_datasets
        ds = build_dataset(name, f"{args.dataset_config_dir}/{name}.yaml", split=args.split)
        m = recalibrate_bn(model, name, args.dataset_config_dir, device, size, tiled) if args.bn_recal else model
        evaluate(m, name, ds, device, size, tiled)
        if m is not model:
            del m


if __name__ == "__main__":
    main()