import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.client import Client
from fedhidiff.federated.partition import make_partition
from fedhidiff.federated.server import run_federated
from model.lora.lora_layers import count_params, inject_lora
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import DATASET_BUILDERS, ensure_maxvit_weights, load_yaml
from training.lora_finetune import adapter_state
from training.merit_pretrain import build_merit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fedavg", "fedbn", "local", "scaffold"])
    ap.add_argument("--regime", default="dirichlet", choices=["dirichlet", "equal"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--local_steps", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=4)
    ap.add_argument("--eval_datasets", nargs="+", default=list(DATASET_BUILDERS))
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--no_recal", action="store_true", help="eval with the model's BN running stats (no recalibration)")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", default="/kaggle/working/outputs/fl")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--monitor_every", type=int, default=0, help="rounds between cheap val scores for best-round tracking; 0 = off")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max_rollbacks", type=int, default=2)
    ap.add_argument("--final_full", action="store_true", help="full-val metric-rich eval of the final model -> final_metrics.json")
    ap.add_argument("--dp_eps", default=None, help="float, or 'inf' = clip without noise; omit = non-DP")
    ap.add_argument("--dp_clip", type=float, default=1.0)
    ap.add_argument("--dp_batch", type=int, default=8)
    ap.add_argument("--dp_delta", type=float, default=1e-5)
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--ckpt_root", default=NOSYN)
    ap.add_argument("--lora_config", default="configs/model/lora_wide.yaml")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    a = ap.parse_args()

    tag = a.tag or (f"dp_eps{a.dp_eps}_" if a.dp_eps is not None else "") + f"{a.mode}_{a.regime}" + (f"_a{a.alpha}" if a.regime == "dirichlet" else "") + f"_s{a.seed}"
    out_dir = os.path.join(a.out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = a.init_ckpt or find_ckpt(a.ckpt_root)
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    model = build_merit(cfg, dev)
    sd = torch.load(ckpt, map_location=dev)
    model.load_state_dict(sd.get("model", sd))

    torch.manual_seed(a.seed)    # identical LoRA-A init for every arm / client
    lc = load_yaml(a.lora_config)["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    tr, tot = count_params(model)
    print(f"[{tag}] ckpt={os.path.basename(ckpt)} trainable {tr:,}/{tot:,}")

    part, ppath = make_partition(dataset_config_dir=a.dataset_config_dir,
                                 regime=a.regime, alpha=a.alpha, seed=a.seed)
    print("partition:", ppath)
    total_steps = a.rounds * a.local_steps
    if a.dp_eps is not None:
        assert a.mode == "fedbn", "DP arm is FedBN only"
        from fedhidiff.privacy.dp_client import DPClient
        eps = float("inf") if a.dp_eps == "inf" else float(a.dp_eps)
        clients = [DPClient(cid, part[cid], a.dataset_config_dir, lr=a.lr, total_steps=total_steps,
                            warmup_steps=a.warmup, num_workers=a.num_workers, seed=a.seed * 10 + i,
                            dp_eps=eps, dp_delta=a.dp_delta, dp_clip=a.dp_clip, dp_batch=a.dp_batch)
                   for i, cid in enumerate(part)]
    else:
        clients = [Client(cid, part[cid], a.dataset_config_dir, lr=a.lr, total_steps=total_steps,
                          warmup_steps=a.warmup, num_workers=a.num_workers, seed=a.seed * 10 + i)
                   for i, cid in enumerate(part)]
    for c in clients:
        print(c.cid, c.n_samples)

    g0 = adapter_state(model, include_bn=True)
    run_federated(model, clients, dev, a.mode, a.rounds, a.local_steps, out_dir, a.eval_every,
                  a.eval_datasets, a.dataset_config_dir, g0, resume=not a.no_resume,
                  eval_recal=not a.no_recal, monitor_every=a.monitor_every, margin=a.margin,
                  patience=a.patience, max_rollbacks=a.max_rollbacks, final_full=a.final_full)
                
    print("done:", out_dir)


if __name__ == "__main__":
    main()