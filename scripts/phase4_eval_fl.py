"""Re-evaluate saved FL arms (no retraining) with tiled vessel eval + frozen-backbone baseline.
--no_recal: skip BN recalibration (use the BN running stats stored in the model)."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.client import Client
from fedhidiff.federated.partition import make_partition
from fedhidiff.federated.server import _print_table, eval_clients, eval_dataset, summarize
from model.lora.lora_layers import inject_lora
from scripts.eval_merit import recalibrate_bn
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import (DATASET_BUILDERS, build_dataset,
                                          ensure_maxvit_weights, load_yaml)
from training.merit_pretrain import CROP_DATASETS, build_merit

MODES = ("fedbn", "fedavg", "local", "scaffold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--root", default="/kaggle/working/outputs/fl")
    ap.add_argument("--regime", default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_baseline", action="store_true")
    ap.add_argument("--no_recal", action="store_true")
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--lora_config", default="configs/model/lora_wide.yaml")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    a = ap.parse_args()

    dev = torch.device("cuda")
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    model = build_merit(cfg, dev)
    sd = torch.load(a.init_ckpt or find_ckpt(NOSYN), map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    size = tuple(cfg["merit"]["img_size_s1"])
    names = list(DATASET_BUILDERS)
    val_cache = {}

    def _val(n):
        if n not in val_cache:
            val_cache[n] = build_dataset(n, f"{a.dataset_config_dir}/{n}.yaml", split="val")
        return val_cache[n]

    if not a.no_baseline:
        model.eval()
        base = {}
        for n in names:
            if a.no_recal:
                base[n] = (eval_dataset(model, n, _val(n), dev, size), 0.0)
            else:
                m = recalibrate_bn(model, n, a.dataset_config_dir, dev, size, n in CROP_DATASETS)
                base[n] = (eval_dataset(m, n, _val(n), dev, size), 0.0)
                del m
                torch.cuda.empty_cache()
        base["mean"] = sum(v[0] for v in base.values()) / len(names)
        _print_table(base, names, "frozen_norecal" if a.no_recal else "frozen")

    lc = load_yaml(a.lora_config)["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    part, _ = make_partition(dataset_config_dir=a.dataset_config_dir,
                             regime=a.regime, alpha=a.alpha, seed=a.seed)
    clients = [Client(cid, part[cid], a.dataset_config_dir, num_workers=0) for cid in part]

    for tag in a.tags:
        mode = next((m for m in MODES if m in tag.split("_")), None)
        assert mode, f"cannot infer FL mode from tag {tag}"
        path = f"{a.root}/{tag}/state.pth"
        if not os.path.exists(path):
            print(f"MISSING {path} (session wiped?); skipping")
            continue
        st = torch.load(path, map_location="cpu")
        for c in clients:
            c.private, c.step = st["private"][c.cid], st["steps"][c.cid]
        res = eval_clients(model, clients, st["global"], mode, dev, a.dataset_config_dir,
                           names, val_cache, recal=not a.no_recal)
        summ = summarize(res, names)
        _print_table(summ, names, tag[:12])
        out = "eval_norecal.json" if a.no_recal else "eval_tiled.json"
        with open(f"{a.root}/{tag}/{out}", "w") as f:
            json.dump({"eval": summ, "per_client": res}, f, indent=1)


if __name__ == "__main__":
    main()