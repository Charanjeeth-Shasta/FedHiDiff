import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from scripts.train_merit_pretrain import (load_yaml, ensure_maxvit_weights,
                                          build_dataset, DATASET_BUILDERS)
from fedhidiff_data.central_dataloader import CentralDataLoader
from training.merit_pretrain import build_merit
from training.lora_finetune import train_lora
from model.lora.lora_layers import inject_lora, count_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", required=True)
    ap.add_argument("--datasets", nargs="+", required=True, choices=list(DATASET_BUILDERS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out_dir", default="./outputs/lora")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--lora_config", default="configs/model/lora.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--accum_steps", type=int, default=4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--weighting", default="sqrt", choices=["by_size", "sqrt", "uniform"])
    ap.add_argument("--rank", type=int, default=None, help="override lora r (alpha scales with it)")
    ap.add_argument("--train_bn", action="store_true", help="train BN affine params (FedBN arm)")
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(a.backbone_config)
    lc = load_yaml(a.lora_config)["lora"]
    r = a.rank or lc["r"]
    alpha = lc["alpha"] * r / lc["r"]
    ensure_maxvit_weights(cfg)

    tag = a.tag or f"{'_'.join(a.datasets)}_r{r}_s{a.seed}{'_bn' if a.train_bn else ''}"
    out = os.path.join(a.out_dir, tag)
    os.makedirs(out, exist_ok=True)

    datasets = {n: build_dataset(n, f"{a.dataset_config_dir}/{n}.yaml", split="train",
                                 augment=not a.no_augment) for n in a.datasets}
    loader = CentralDataLoader(datasets, batch_size=a.batch_size, num_workers=a.num_workers,
                               weighting=a.weighting, seed=a.seed)

    model = build_merit(cfg, dev)
    sd = torch.load(a.init_ckpt, map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    names = inject_lora(model, lc["target_regex"], r=r, alpha=alpha, dropout=lc["dropout"],
                        include_conv=lc["include_conv"], train_bn=a.train_bn or lc["train_bn"])
    tr, tot = count_params(model)
    print(f"LoRA r={r} alpha={alpha}: wrapped {len(names)}, trainable {tr:,}/{tot:,} ({100 * tr / tot:.2f}%)")

    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    final = train_lora(model, loader, dev, lr=a.lr, max_steps=a.max_steps,
                       warmup_steps=a.warmup_steps, accum_steps=a.accum_steps,
                       save_path=out, save_every=a.save_every,
                       include_bn=a.train_bn or lc["train_bn"])
    print(f"done. adapter: {final}")


if __name__ == "__main__":
    main()