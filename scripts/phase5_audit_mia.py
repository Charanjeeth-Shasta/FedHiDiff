"""Phase 5: loss-based membership-inference audit of saved FL states (v2).
members = a client's own train shard, non-members = held-out val subset; the frozen backbone is scored on the same
samples (delta AUC = what the adapter memorized beyond train/val shift). Per tag: partition/seed/LoRA config come
from <tag>/args.json (fallback: parsed from the tag). BN: DP tags (dp*) use the model's stage-2 statistics; other
tags are recalibrated per client/dataset (they were trained with batch-statistic BN). Override with --recal/--no_recal.
python scripts/phase5_audit_mia.py --tags TAG... --root OUT [--search /kaggle/input]"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, os.getcwd())
from fedhidiff.federated.client import Client, is_bn_key, restore_bn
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
        ms, ns = [get(n, c)[0] for c in cids], [get(n, c)[1] for c in cids]
        M, N = np.concatenate(ms), np.concatenate(ns)
        out[n] = {"auc": auc(M, N), "ci": auc_ci(M, N), "n_members": int(len(M)), "n_non": int(len(N)),
                  "loss_member": float(M.mean()), "loss_non": float(N.mean()),
                  "per_client": {c: auc(m, k) for c, m, k in zip(cids, ms, ns)}}
    return out


def find_dir(tag, root, search):
    for d in [f"{root}/{tag}"] + [os.path.dirname(p) for p in glob.glob(f"{search}/**/{tag}/state*.pth", recursive=True)]:
        if os.path.exists(f"{d}/state_best.pth") or os.path.exists(f"{d}/state.pth"):
            return d
    return None


def tag_settings(tag, d):
    ap = json.load(open(f"{d}/args.json")) if os.path.exists(f"{d}/args.json") else {}
    toks = tag.split("_")
    seed = ap.get("seed", next((int(t[1:]) for t in toks if len(t) == 2 and t[0] == "s" and t[1].isdigit()), 0))
    return {"regime": ap.get("regime", "equal" if "equal" in toks else "dirichlet"), "alpha": ap.get("alpha", 0.5),
            "seed": seed, "lora_config": ap.get("lora_config", "configs/model/lora_wide.yaml"),
            "mode": ap.get("mode") or next((m for m in MODES if m in toks), None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--root", default="/kaggle/working/outputs/fl_phase5")
    ap.add_argument("--search", default="/kaggle/input")
    ap.add_argument("--datasets", nargs="+", default=["kvasir_seg", "cvc_clinicdb", "synapse"])
    ap.add_argument("--n_per_group", type=int, default=150)
    ap.add_argument("--recal", dest="recal", action="store_true", default=None)
    ap.add_argument("--no_recal", dest="recal", action="store_false")
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--dataset_config_dir", default="configs/datasets")
    a = ap.parse_args()

    dev = torch.device("cuda")
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    ckpt = a.init_ckpt or find_ckpt(NOSYN)
    size = tuple(cfg["merit"]["img_size_s1"])

    def fresh():
        m = build_merit(cfg, dev)
        sd = torch.load(ckpt, map_location=dev)
        m.load_state_dict(sd.get("model", sd))
        return m.eval()

    plans, clients, frozen = {}, {}, {}

    def get_plan(s):
        key = (s["regime"], s["alpha"], s["seed"])
        if key not in plans:
            part, _ = make_partition(dataset_config_dir=a.dataset_config_dir, regime=s["regime"], alpha=s["alpha"], seed=s["seed"])
            rng, plan = np.random.default_rng(s["seed"]), {}
            for n in a.datasets:
                cp = f"{a.dataset_config_dir}/{n}.yaml"
                val = build_dataset(n, cp, split="val")
                plan[n] = {"val": (val, np.sort(rng.choice(len(val), min(a.n_per_group, len(val)), replace=False)))}
                for cid in part:
                    ids = part[cid].get(n)
                    if ids:
                        ds = build_dataset(n, cp, split="train", augment=False, case_ids=ids)
                        plan[n][cid] = (ds, np.sort(rng.choice(len(ds), min(a.n_per_group, len(ds)), replace=False)))
            plans[key] = (part, plan)
        return key, plans[key]

    def client_losses(model, plan, part, key, cid, n, recal):
        (ds, idx), (vds, vidx) = plan[n][cid], plan[n]["val"]
        tok = None
        if recal:
            if (key, cid) not in clients:
                clients[(key, cid)] = Client(cid, part[cid], a.dataset_config_dir, num_workers=0, seed=key[2])
            tok = clients[(key, cid)].recalibrate_bn(model, n, dev, size)
        out = (losses(model, ds, idx, n, dev, size), losses(model, vds, vidx, n, dev, size))
        if tok is not None:
            restore_bn(tok)
        return out

    for tag in a.tags:
        d = find_dir(tag, a.root, a.search)
        if d is None:
            print(f"SKIP {tag}: no state found")
            continue
        s = tag_settings(tag, d)
        recal = (not tag.startswith("dp")) if a.recal is None else a.recal
        key, (part, plan) = get_plan(s)
        if (key, recal) not in frozen:
            base = fresh()
            tl = {n: {c: client_losses(base, plan, part, key, c, n, recal) for c in plan[n] if c != "val"} for n in plan}
            frozen[(key, recal)] = summarize(plan, lambda n, c: tl[n][c])
            print(f"frozen reference AUC {key} recal={recal}:", {n: round(v["auc"], 3) for n, v in frozen[(key, recal)].items()}, flush=True)
            del base
        fz = frozen[(key, recal)]

        model = fresh()
        lc = load_yaml(s["lora_config"])["lora"]
        inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                    include_conv=lc["include_conv"], train_bn=True)
        model.eval()
        sp = f"{d}/state_best.pth" if os.path.exists(f"{d}/state_best.pth") else f"{d}/state.pth"
        st = torch.load(sp, map_location="cpu")
        tl = {n: {} for n in plan}
        for cid in part:
            load_lora_state_dict(model, adapter_for(st, cid, s["mode"]))
            for n in plan:
                if cid in plan[n]:
                    tl[n][cid] = client_losses(model, plan, part, key, cid, n, recal)
        res = summarize(plan, lambda n, c: tl[n][c])
        print(f"\n{tag}  recal={recal}  (AUC 0.5 = no membership signal)")
        for n in plan:
            r, f = res[n], fz[n]
            print(f"  {n:<13} AUC {r['auc']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]  frozen {f['auc']:.3f}  "
                  f"delta {r['auc'] - f['auc']:+.3f}  loss mem/non {r['loss_member']:.2f}/{r['loss_non']:.2f}  "
                  f"n={r['n_members']}/{r['n_non']}", flush=True)
        os.makedirs(f"{a.root}/{tag}", exist_ok=True)
        with open(f"{a.root}/{tag}/audit_mia.json", "w") as fh:
            json.dump({"tag": tag, "recal": recal, "settings": s, "adapter": res, "frozen": fz, "n_per_group": a.n_per_group}, fh, indent=1)
        del model, st


if __name__ == "__main__":
    main()