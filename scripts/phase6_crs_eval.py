"""Phase 6.2: score the CRS gate on REAL data and controlled failures (kvasir_seg, cvc_clinicdb, synapse).
Per dataset: owner client = client with most cases; its train shard is split BY CASE into reference (fits the
three scorers) and calibration (real null for the gate); candidates = n_cand val samples, clean + 11 controlled
failures. Critic = a saved FL state (default: eps=inf long control: frozen stage-2 BN stats, no recalibration):
its encoder gives the KID/feature space, its prediction gives the agreement Dice (utility proxy).
Writes <out>/<dataset>_scores.npz and <out>/<dataset>_meta.json."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from fedhidiff.crs import KIDScorer, MorphScorer, RadiomicsExtractor, RadiomicsScorer, kid
from fedhidiff.crs.pipeline import (CONDITIONS, IMAGE_KINDS, agreement_dice, case_split,
                                    corrupt_image, corrupt_mask, parse)
from fedhidiff.federated.client import is_bn_key
from fedhidiff.federated.partition import make_partition
from model.lora.lora_layers import inject_lora, load_lora_state_dict
from scripts.eval_merit import fg_channels
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import build_dataset, ensure_maxvit_weights, load_yaml
from training.merit_pretrain import build_merit
from utils.label_remap import DATASET_LABEL_MAPS


def adapter_for(st, cid):                      # fedbn: global LoRA + this client's private BN affine
    ad = dict(st["global"])
    ad.update({k: v for k, v in st["private"][cid].items() if is_bn_key(k)})
    return ad


def to_shared(mask, name):
    out = np.zeros_like(mask)
    for k, v in DATASET_LABEL_MAPS[name].items():
        out[mask == k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critic_tag", default="dp_epsinf_fedbn_pilot_lr2e-3_r10x100")
    ap.add_argument("--root", default="/kaggle/working/outputs/fl")
    ap.add_argument("--out", default="/kaggle/working/outputs/crs")
    ap.add_argument("--datasets", nargs="+", default=["kvasir_seg", "cvc_clinicdb", "synapse"])
    ap.add_argument("--shard", default="owner", choices=["owner", "all"])
    ap.add_argument("--n_cand", type=int, default=150)
    ap.add_argument("--ref_fraction", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--radiomics_backend", default="auto")
    ap.add_argument("--regime", default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--part_seed", type=int, default=0)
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
    lc = load_yaml(a.lora_config)["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    st = torch.load(f"{a.root}/{a.critic_tag}/state.pth", map_location="cpu")
    part, _ = make_partition(dataset_config_dir=a.dataset_config_dir, regime=a.regime, alpha=a.alpha, seed=a.part_seed)
    ex = RadiomicsExtractor(a.radiomics_backend)
    print(f"radiomics backend: {ex.backend} ({len(ex.names)} features) | critic: {a.critic_tag}", flush=True)
    store = {}
    model.backbone1.register_forward_hook(lambda m, i, o: store.__setitem__("f", o))
    os.makedirs(a.out, exist_ok=True)

    for name in a.datasets:
        t0 = time.time()
        cfgp = f"{a.dataset_config_dir}/{name}.yaml"
        fg, native_fg = fg_channels(name), [k for k in DATASET_LABEL_MAPS[name] if k != 0]
        owner = max(part, key=lambda c: len(part[c].get(name) or []))
        load_lora_state_dict(model, adapter_for(st, owner))
        model.eval()
        allowed = torch.tensor([0] + fg, device=dev)
        train = build_dataset(name, cfgp, split="train", augment=False,
                              case_ids=part[owner][name] if a.shard == "owner" else None)
        val = build_dataset(name, cfgp, split="val")

        @torch.no_grad()
        def fwd(imgs):
            _, logits, _ = model(torch.from_numpy(np.ascontiguousarray(imgs)).to(dev))
            t = store["f"][3].float()                              # coarsest encoder stage of backbone1
            f = t.mean((2, 3)) if t.dim() == 4 else t.mean(1)      # global average pool -> [B, C]
            pred = allowed[logits[:, allowed].argmax(1)]
            return f.cpu().numpy().astype(np.float64), pred.cpu().numpy()

        print(f"[{name}] owner {owner}, shard {len(train)} samples, val {len(val)}", flush=True)

        def get(ds, i):
            s = ds[int(i)]
            img = F.interpolate(s["image"][None], size=size, mode="bilinear", align_corners=False)[0].numpy()
            m = F.interpolate(s["mask"][None, None].float(), size=size, mode="nearest")[0, 0].long().numpy()
            if hasattr(ds, "_volume_cache") and len(ds._volume_cache) > 2:
                ds._volume_cache.clear()
            return img, m, s["case_id"]

        def fwd_all(imgs):
            fs, ps = zip(*[fwd(imgs[b:b + a.bs]) for b in range(0, len(imgs), a.bs)])
            return np.concatenate(fs), np.concatenate(ps)

        # ---- owner train shard: features, radiomics, masks (one streaming pass) ----
        feats, radf, masks, keys, buf = [], [], [], [], []
        for n in range(len(train)):
            img, m, cid = get(train, n)
            buf.append(img); masks.append(m.astype(np.uint8)); radf.append(ex(img, m))
            keys.append(cid.rsplit("_", 1)[0] if name == "synapse" else cid)
            if len(buf) == a.bs:
                feats.append(fwd(np.stack(buf))[0]); buf = []
            if n % 200 == 0:
                print(f"[{name}] shard {n}/{len(train)}  {time.time() - t0:.0f}s", flush=True)
        if buf:
            feats.append(fwd(np.stack(buf))[0])
        feats, radf = np.concatenate(feats), np.stack(radf)
        is_ref = case_split(keys, a.ref_fraction, a.seed)
        kid_sc = KIDScorer().fit(feats[is_ref])
        rad_sc = RadiomicsScorer().fit(radf[is_ref])
        morph_sc = MorphScorer(native_fg).fit([masks[i] for i in np.where(is_ref)[0]])

        def signals(f, r, ms):
            return {"kid": kid_sc.sample_scores(f), "rad": rad_sc.score(r), "morph": morph_sc.score(ms)}

        cal = np.where(~is_ref)[0]
        arrays = {f"calib/{k}": v for k, v in signals(feats[cal], radf[cal], [masks[i] for i in cal]).items()}
        set_kid = {"calib": kid(kid_sc.R, kid_sc._z(feats[cal]))}

        # ---- candidates: clean val samples + controlled failures ----
        rng = np.random.default_rng(a.seed)
        cidx = np.sort(rng.choice(len(val), min(a.n_cand, len(val)), replace=False))
        items = [get(val, i) for i in cidx]
        imgs, cmasks = np.stack([x[0] for x in items]), [x[1] for x in items]
        N = len(items)
        cf, cp = fwd_all(imgs)
        print(f"[{name}] encoder feature map {tuple(store['f'][3].shape)} -> feature dim {cf.shape[1]}", flush=True)

        def record(cond, f, ims, ms, pred):
            r = np.stack([ex(ims[j], ms[j]) for j in range(N)])
            for k, v in signals(f, r, ms).items():
                arrays[f"{cond}/{k}"] = v
            arrays[f"{cond}/agree"] = np.array([agreement_dice(pred[j], to_shared(ms[j], name), fg) for j in range(N)])
            set_kid[cond] = kid(kid_sc.R, kid_sc._z(f))

        record("real", cf, imgs, cmasks, cp)
        for ci, cond in enumerate(CONDITIONS):
            kind, sev = parse(cond)
            rngs = [np.random.default_rng([a.seed, j, ci]) for j in range(N)]
            if kind in IMAGE_KINDS:
                cim = np.stack([corrupt_image(kind, sev, imgs[j], rngs[j]) for j in range(N)])
                f, p = fwd_all(cim)
                record(cond, f, cim, cmasks, p)
            else:
                cm = [corrupt_mask(kind, sev, cmasks[j], rngs[j], native_fg, other_mask=cmasks[(j + N // 2) % N])
                      for j in range(N)]
                record(cond, cf, imgs, cm, cp)
            print(f"[{name}] {cond} done  {time.time() - t0:.0f}s", flush=True)

        np.savez_compressed(f"{a.out}/{name}_scores.npz", **arrays)
        meta = {"dataset": name, "owner": owner, "shard": a.shard, "critic_tag": a.critic_tag,
                "n_shard": len(train), "n_ref": int(is_ref.sum()), "n_calib": int((~is_ref).sum()),
                "n_cases_ref": len({k for k, r in zip(keys, is_ref) if r}),
                "n_cases_calib": len({k for k, r in zip(keys, is_ref) if not r}),
                "n_cand": N, "radiomics_backend": ex.backend, "n_radiomics_features": len(ex.names),
                "feat_dim": int(feats.shape[1]), "set_kid": set_kid, "seconds": round(time.time() - t0)}
        json.dump(meta, open(f"{a.out}/{name}_meta.json", "w"), indent=1)
        print(f"[{name}] saved. real agree median {np.median(arrays['real/agree']):.3f}  "
              f"set-KID calib {set_kid['calib'][0]:.4f} real-val {set_kid['real'][0]:.4f}", flush=True)


if __name__ == "__main__":
    main()