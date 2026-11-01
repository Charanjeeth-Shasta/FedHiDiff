"""Why is CHASE Dice 0.000? Per-channel logits + Dice under alternative vessel channels."""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.getcwd())
from scripts.eval_merit import predict_logits, recalibrate_bn
from scripts.train_merit_pretrain import build_dataset, ensure_maxvit_weights, load_yaml
from training.merit_pretrain import build_merit


def dice(p, g):
    s = p.sum().item() + g.sum().item()
    return 2 * (p & g).sum().item() / s if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", default="chase_db1")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    a = ap.parse_args()

    dev = torch.device("cuda")
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    model = build_merit(cfg, dev)
    sd = torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    model.eval()
    size = tuple(cfg["merit"]["img_size_s1"])

    m = recalibrate_bn(model, a.dataset, a.dataset_config_dir, dev, size, False)
    ds = build_dataset(a.dataset, f"{a.dataset_config_dir}/{a.dataset}.yaml", split="val")
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)

    fg_sum, bg_sum, n = torch.zeros(13), torch.zeros(13), 0
    dices = {9: [], 10: []}
    with torch.no_grad():
        for b in loader:
            img, gt = b["image"].to(dev), b["mask"].to(dev) > 0
            lg = predict_logits(m, img, size, False)              # [B, 13, H, W]
            for i in range(lg.shape[0]):
                l, g = lg[i], gt[i]
                if g.sum() == 0:
                    continue
                fg_sum += l[:, g].mean(1).cpu()
                bg_sum += l[:, ~g].mean(1).cpu()
                n += 1
                for c in (9, 10):
                    dices[c].append(dice(l[[0, c]].argmax(0) == 1, g))

    fg, bg = fg_sum / n, bg_sum / n
    print(f"{a.dataset}: {n} images with foreground")
    print(f"{'mean logit':<12}{'ch0':>9}{'ch9':>9}{'ch10':>9}")
    print(f"{'on GT fg':<12}{fg[0]:>9.2f}{fg[9]:>9.2f}{fg[10]:>9.2f}")
    print(f"{'on GT bg':<12}{bg[0]:>9.2f}{bg[9]:>9.2f}{bg[10]:>9.2f}")
    print(f"Dice treating ch9  as vessel: {np.nanmean(dices[9]):.3f}")
    print(f"Dice treating ch10 as vessel: {np.nanmean(dices[10]):.3f}")


if __name__ == "__main__":
    main()