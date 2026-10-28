import argparse
import glob
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.client import Client, is_bn_key, restore_bn, split_adapter
from fedhidiff.federated.partition import make_partition
from model.lora.lora_layers import count_params, inject_lora
from scripts.train_merit_pretrain import ensure_maxvit_weights, load_yaml
from training.lora_finetune import adapter_state
from training.merit_pretrain import build_merit

NOSYN = "/kaggle/input/datasets/charanjeethshasta/fedhidiff-merit-nosyn-ckpt"


def find_ckpt(root):
    c = sorted(glob.glob(f"{root}/**/*.pth", recursive=True))
    print("checkpoints found:", *c, sep="\n  ")
    pick = [p for p in c if "final" in os.path.basename(p)]
    assert len(pick) == 1 or len(c) == 1, "several candidates: pass --init_ckpt explicitly"
    return (pick or c)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--ckpt_root", default=NOSYN)
    ap.add_argument("--lora_config", default="configs/model/lora_wide.yaml")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    ap.add_argument("--client", default="c0")
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()

    if not os.path.exists(a.lora_config):
        print("lora config not found; configs/model has:", os.listdir("configs/model"))
        raise SystemExit
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = a.init_ckpt or find_ckpt(a.ckpt_root)

    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    model = build_merit(cfg, dev)
    sd = torch.load(ckpt, map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    lc = load_yaml(a.lora_config)["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    tr, tot = count_params(model)
    print(f"ckpt: {ckpt}\ntrainable {tr:,}/{tot:,} ({100 * tr / tot:.2f}%)")

    part, _ = make_partition(dataset_config_dir=a.dataset_config_dir,
                             regime="dirichlet", alpha=0.5, seed=0)
    cl = Client(a.client, part[a.client], a.dataset_config_dir, total_steps=10 * 150)
    print("client", a.client, "samples:", cl.n_samples)

    g = adapter_state(model, include_bn=True)
    lo, bn = split_adapter(g)
    print(f"payload: LoRA {sum(v.numel() for v in lo.values()):,} | BN affine {sum(v.numel() for v in bn.values()):,}")

    # 1) _load semantics for the three modes
    gb = {k: (v + 1 if is_bn_key(k) else v) for k, v in g.items()}
    cl.private = {k: (v + 2 if is_bn_key(k) else v) for k, v in g.items()}
    probe = next(k for k in g if is_bn_key(k))
    cur = lambda: model.state_dict()[probe].detach().cpu()
    cl._load(model, gb, "fedavg"); ok1 = torch.allclose(cur(), gb[probe])
    cl._load(model, gb, "fedbn"); ok2 = torch.allclose(cur(), cl.private[probe])
    cl._load(model, gb, "local"); ok3 = torch.allclose(cur(), cl.private[probe])
    print(f"_load  fedavg={ok1}  fedbn={ok2}  local={ok3}")
    assert ok1 and ok2 and ok3
    cl.private = None

    # 2) real local training in both federated modes
    for mode in ["fedavg", "fedbn"]:
        t = time.time()
        out = cl.local_train(model, dev, g, a.steps, mode)
        print(f"{mode}: steps={out['steps']} {(time.time() - t) / max(1, out['steps']):.2f}s/step "
              f"loss={ {k: round(v, 3) for k, v in out['loss'].items()} } adapter_keys={len(out['adapter'])}")

    # 3) per-shard BN recalibration round trip
    name = next(iter(cl.shard))
    tok = cl.recalibrate_bn(model, name, dev, tuple(cfg["merit"]["img_size_s1"]))
    restore_bn(tok)
    print("recal round trip OK on", name)


if __name__ == "__main__":
    main()