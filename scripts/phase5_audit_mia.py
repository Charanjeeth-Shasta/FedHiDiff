"""Phase 5.3: loss-based membership-inference audit of saved FL states.
members = a client's own train shard, non-members = held-out val subset. The frozen backbone is scored on the
same samples: delta AUC isolates what the adapter memorized from train/val shift. BN running stats = those in
the model (stage-2), no recalibration."""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.client import is_bn_key
from fedhidiff.federated.partition import make_partition
from model.lora.lora_layers import inject_lora, load_lora_state_dict
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import build_dataset, ensure_maxvit_weights, load_yaml
from training.merit_pretrain import _prepare, build_merit, valid_classes_for
from utils.label_remap import remap_mask

MODES = ("fedbn", "fedavg", "local", "scaffold")


def auc(m, n):
    """P(member loss < non-member loss), ties = 0.5 (score = -loss)."""
    r = rankdata(-np.concatenate([m, n]))
    nm = len(m)
    return float((r[:nm].sum() - nm * (nm + 1) / 2) / (nm * len(n)))


def auc_ci(m, n, B=500, seed=0):
    rng = np.random.default_rng(seed)
    v = [auc(rng.choice(m, len(m)), rng.choice(n, len(n))) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


@torch.no_grad()
def losses(model, ds, idx, name, dev, size):
    out = []
    for i in idx:
        s = ds[int(i)]
        img, mask = _prepare(s["image"].unsqueeze(0).to(dev), s["mask"].unsqueeze(0).to(dev), name, size)
        _, _, loss = model(img, mask=remap_mask(mask, name), valid_classes=valid_classes_for(name))
        out.append(float(loss))
        if hasattr(ds, "_volume_cache") and len(ds._volume_cache) > 2:
            ds._volume_cache.clear()
    return np.array(out)


def adapter_for(st, cid, mode):
    g, p = st["global"], st["private"][cid]
    if mode == "fedavg":
        return g
    if mode == "local":
        return p
    ad = dict(g)
    ad.update({k: v for k, v in p.items() if is_bn_key(k)})
    return ad


def summarize(plan, get):
    out = {}
    for n, d in plan.items():
        cids = [c for c in d if c != "val"]
        ms = [get(n, c)[0] for c in cids]
        ns = [get(n, c)[1] for c in cids]
        M, N = np.concatenate(ms), np.concatenate(ns)
        out[n] = {"auc": auc(M, N), "ci": auc_ci(M, N), "n_members": int(len(M)), "n_non": int(len(N)),
                  "loss_member": float(M.mean()), "loss_non": float(N.mean()),
                  "per_client": {c: auc(m, k) for c, m, k in zip(cids, ms, ns)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--root", default="/kaggle/working/outputs/fl")
    ap.add_argument("--datasets", nargs="+", default=["kvasir_seg", "cvc_clinicdb", "synapse"])
    ap.add_argument("--n_per_group", type=int, default=150)
    ap.add_argument("--regime", default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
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
    model.eval()
    size = tuple(cfg["merit"]["img_size_s1"])
    part, _ = make_partition(dataset_config_dir=a.dataset_config_dir, regime=a.regime,
                             alpha=a.alpha, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    plan = {}
    for n in a.datasets:
        cfgp = f"{a.dataset_config_dir}/{n}.yaml"
        val = build_dataset(n, cfgp, split="val")
        plan[n] = {"val": (val, np.sort(rng.choice(len(val), min(a.n_per_group, len(val)), replace=False)))}
        for cid in part:
            ids = part[cid].get(n)
            if ids:
                ds = build_dataset(n, cfgp, split="train", augment=False, case_ids=ids)
                plan[n][cid] = (ds, np.sort(rng.choice(len(ds), min(a.n_per_group, len(ds)), replace=False)))
    print({n: {c: len(v[1]) for c, v in d.items()} for n, d in plan.items()}, flush=True)

    frozen = {n: {k: losses(model, ds, idx, n, dev, size) for k, (ds, idx) in d.items()}
              for n, d in plan.items()}
    fz = summarize(plan, lambda n, c: (frozen[n][c], frozen[n]["val"]))
    print("frozen reference AUC:", {n: round(v["auc"], 3) for n, v in fz.items()}, flush=True)

    lc = load_yaml(a.lora_config)["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    model.eval()

    for tag in a.tags:
        mode = next((m for m in MODES if m in tag.split("_")), None)
        path = f"{a.root}/{tag}/state.pth"
        if not (mode and os.path.exists(path)):
            print(f"SKIP {tag}")
            continue
        st = torch.load(path, map_location="cpu")
        tl = {n: {} for n in plan}
        for cid in part:
            load_lora_state_dict(model, adapter_for(st, cid, mode))
            for n, d in plan.items():
                if cid in d:
                    (ds, idx), (vds, vidx) = d[cid], d["val"]
                    tl[n][cid] = (losses(model, ds, idx, n, dev, size), losses(model, vds, vidx, n, dev, size))
        res = summarize(plan, lambda n, c: tl[n][c])
        print(f"\n{tag}  (AUC 0.5 = no membership signal)")
        for n in plan:
            r, f = res[n], fz[n]
            print(f"  {n:<13} AUC {r['auc']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]  frozen {f['auc']:.3f}  "
                  f"delta {r['auc'] - f['auc']:+.3f}  loss mem/non {r['loss_member']:.2f}/{r['loss_non']:.2f}  "
                  f"n={r['n_members']}/{r['n_non']}", flush=True)
        with open(f"{a.root}/{tag}/audit_mia.json", "w") as fh:
            json.dump({"tag": tag, "adapter": res, "frozen": fz, "n_per_group": a.n_per_group}, fh, indent=1)


if __name__ == "__main__":
    main()