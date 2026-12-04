"""Phase 6.2: score the CRS gate on REAL data and controlled failures (kvasir_seg, cvc_clinicdb, synapse).
Per dataset: owner client = client with most cases; candidates = n_cand val samples, clean + 11 controlled failures.
Calibration null (--calib):
  cv    (default) K-fold cross-fitting BY CASE over the owner's whole shard: each fold's scorers are fit on the other
        folds and score the held-out fold, so every shard sample gets an out-of-fold real null score (Synapse: 10
        volumes instead of 3). Candidates are scored by every fold's scorers and averaged.
  split one 70/30 case split: scorers fit on 70%, null from the other 30% (the earlier protocol).
Critic = a saved FL state found under --root or --search (state_best.pth preferred); its encoder gives the KID feature
space, its prediction the agreement Dice (utility proxy). BN: recalibrated on the owner's shard unless the tag is a DP
run (dp*), which keeps the stage-2 statistics. Partition/seed/LoRA config come from the critic's args.json.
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
from fedhidiff.crs import SIGNALS, KIDScorer, MorphScorer, RadiomicsExtractor, RadiomicsScorer, kid
from fedhidiff.crs.pipeline import (CONDITIONS, IMAGE_KINDS, agreement_dice, case_folds, case_split,
                                    corrupt_image, corrupt_mask, parse)
from fedhidiff.federated.client import Client, is_bn_key, restore_bn
from fedhidiff.federated.partition import make_partition
from model.lora.lora_layers import inject_lora, load_lora_state_dict
from scripts.eval_merit import fg_channels
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.phase5_audit_mia import find_dir, tag_settings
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
    ap.add_argument("--critic_tag", default="fedbn_r12x100")
    ap.add_argument("--root", default="/kaggle/working/outputs/fl")
    ap.add_argument("--search", default="/kaggle/input")
    ap.add_argument("--calib", default="cv", choices=["cv", "split"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--recal", dest="recal", action="store_true", default=None)
    ap.add_argument("--no_recal", dest="recal", action="store_false")
    ap.add_argument("--max_shard", type=int, default=0, help="smoke tests: use only the first N shard samples")
    ap.add_argument("--out", default="/kaggle/working/outputs/crs")
    ap.add_argument("--datasets", nargs="+", default=["kvasir_seg", "cvc_clinicdb", "synapse"])
    ap.add_argument("--shard", default="owner", choices=["owner", "all"])
    ap.add_argument("--n_cand", type=int, default=150)
    ap.add_argument("--ref_fraction", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--radiomics_backend", default="auto")
    ap.add_argument("--init_ckpt", default=None)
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
    cdir = find_dir(a.critic_tag, a.root, a.search)
    assert cdir, f"critic state '{a.critic_tag}' not found under {a.root} or {a.search}"
    cs = tag_settings(a.critic_tag, cdir)
    recal = (not a.critic_tag.startswith("dp")) if a.recal is None else a.recal
    lc = load_yaml(cs["lora_config"])["lora"]
    inject_lora(model, lc["target_regex"], r=lc["r"], alpha=lc["alpha"], dropout=lc["dropout"],
                include_conv=lc["include_conv"], train_bn=True)
    sp = f"{cdir}/state_best.pth" if os.path.exists(f"{cdir}/state_best.pth") else f"{cdir}/state.pth"
    st = torch.load(sp, map_location="cpu")
    part, _ = make_partition(dataset_config_dir=a.dataset_config_dir, regime=cs["regime"], alpha=cs["alpha"], seed=cs["seed"])
    ex = RadiomicsExtractor(a.radiomics_backend)
    print(f"radiomics backend: {ex.backend} ({len(ex.names)} features) | critic: {a.critic_tag} ({os.path.basename(sp)}) "
          f"| BN recal: {recal} | calibration: {a.calib}", flush=True)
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
        tok = (Client(owner, part[owner], a.dataset_config_dir, num_workers=0, seed=cs["seed"])
               .recalibrate_bn(model, name, dev, size) if recal else None)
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
        n_shard = min(len(train), a.max_shard) if a.max_shard else len(train)
        for n in range(n_shard):
            img, m, cid = get(train, n)
            buf.append(img); masks.append(m.astype(np.uint8)); radf.append(ex(img, m))
            keys.append(cid.rsplit("_", 1)[0] if name == "synapse" else cid)
            if len(buf) == a.bs:
                feats.append(fwd(np.stack(buf))[0]); buf = []
            if n % 200 == 0:
                print(f"[{name}] shard {n}/{n_shard}  {time.time() - t0:.0f}s", flush=True)
        if buf:
            feats.append(fwd(np.stack(buf))[0])
        feats, radf = np.concatenate(feats), np.stack(radf)
        feats, radf = feats[:len(keys)], radf[:len(keys)]

        def fit_scorers(sel):
            return (KIDScorer().fit(feats[sel]), RadiomicsScorer().fit(radf[sel]),
                    MorphScorer(native_fg).fit([masks[i] for i in np.where(sel)[0]]))

        def sig_with(sc, f, r, ms):
            return {"kid": sc[0].sample_scores(f), "rad": sc[1].score(r), "morph": sc[2].score(ms)}

        if a.calib == "split":
            is_ref = case_split(keys, a.ref_fraction, a.seed)
            scs = [fit_scorers(is_ref)]
            cal_parts = [(scs[0], ~is_ref)]
            kid_ref = scs[0][0]
        else:
            folds = case_folds(keys, a.folds, a.seed)
            scs = [fit_scorers(folds != k) for k in range(a.folds)]
            cal_parts = [(scs[k], folds == k) for k in range(a.folds)]
            kid_ref = KIDScorer().fit(feats)                       # full-shard reference for set-level KID of candidates

        def signals(f, r, ms):                                      # mean over the (fold) scorers
            outs = [sig_with(sc, f, r, ms) for sc in scs]
            return {k: np.mean([o[k] for o in outs], 0) for k in SIGNALS}

        cal_sig = [sig_with(sc, feats[np.where(sel)[0]], radf[np.where(sel)[0]], [masks[i] for i in np.where(sel)[0]])
                   for sc, sel in cal_parts]
        arrays = {f"calib/{k}": np.concatenate([c[k] for c in cal_sig]) for k in SIGNALS}
        sk = [kid(sc[0].R, sc[0]._z(feats[np.where(sel)[0]])) for sc, sel in cal_parts]
        set_kid = {"calib": [float(np.mean([x[0] for x in sk])), float(np.mean([x[1] for x in sk]))]}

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
            set_kid[cond] = kid(kid_ref.R, kid_ref._z(f))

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
                "n_shard": n_shard, "calibration": a.calib, "bn_recal": recal,
                "n_ref": int((~cal_parts[0][1]).sum()),                # samples each (first) scorer is fit on
                "n_calib": int(sum(int(sel.sum()) for _, sel in cal_parts)),
                "n_cases_ref": len({k for k, f in zip(keys, cal_parts[0][1]) if not f}),
                "n_cases_calib": len({k for _, sel in cal_parts for k, f in zip(keys, sel) if f}),
                "n_cand": N, "radiomics_backend": ex.backend, "n_radiomics_features": len(ex.names),
                "feat_dim": int(feats.shape[1]), "set_kid": set_kid, "seconds": round(time.time() - t0)}
        json.dump(meta, open(f"{a.out}/{name}_meta.json", "w"), indent=1)
        if tok is not None:
            restore_bn(tok)
        print(f"[{name}] saved. real agree median {np.median(arrays['real/agree']):.3f}  "
              f"set-KID calib {set_kid['calib'][0]:.4f} real-val {set_kid['real'][0]:.4f}", flush=True)


if __name__ == "__main__":
    main()