"""fedhidiff/federated/server.py - Phase 4.3: aggregation, round loop, per-client evaluation."""
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from fedhidiff.federated.client import is_bn_key, restore_bn
from scripts.eval_merit import counts, dice_per_class, fg_channels, predict_logits
from scripts.train_merit_pretrain import build_dataset
from training.merit_pretrain import CROP_DATASETS
from utils.label_remap import remap_mask


def aggregate(results, mode):
    """Sample-weighted mean. fedavg: LoRA + BN affine. fedbn/scaffold: LoRA only (BN affine stays local)."""
    tot = sum(r["n"] for r in results)
    out = {}
    for k in results[0]["adapter"]:
        if mode in ("fedbn", "scaffold") and is_bn_key(k):
            continue
        out[k] = sum(r["adapter"][k].float() * (r["n"] / tot) for r in results)
    return out


def update_c_global(c_global, results):
    """c <- c + sum_i w_i (c_i_new - c_i_old)  (w_i = n_i / N); keeps c = weighted mean of c_i."""
    tot = sum(r["n"] for r in results)
    for k in c_global:
        c_global[k] = c_global[k] + sum(r["dc"][k] * (r["n"] / tot) for r in results)


@torch.no_grad()
def eval_dataset(model, name, ds, device, size, bs=4):
    """Restricted-argmax Dice, per-volume pooled for Synapse; mean over classes of per-case means."""
    fg = fg_channels(name)
    allowed = torch.tensor([0] + fg, device=device)
    is_vol = name == "synapse"
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0 if is_vol else 2)
    groups = defaultdict(int)
    for batch in loader:
        img = batch["image"].to(device)
        gt = remap_mask(batch["mask"].to(device), name)
        logits = predict_logits(model, img, size, name in CROP_DATASETS)
        pred = allowed[logits[:, allowed].argmax(1)]
        for b, cid in enumerate(batch["case_id"]):
            key = cid.rsplit("_", 1)[0] if is_vol else cid
            groups[key] = groups[key] + torch.stack(counts(pred[b], gt[b]))
        if is_vol and len(ds._volume_cache) > 2:
            ds._volume_cache.clear()
    D = np.stack([dice_per_class(groups[k]).cpu().numpy() for k in sorted(groups)])[:, fg]
    return float(np.nanmean(np.nanmean(D, axis=0)))


def eval_clients(model, clients, global_adapter, mode, device, cfg_dir, names, val_cache, recal=True):
    """Each client's model (per mode) on the shared val sets. recal=True: BN recalibrated on that
    client's own train shard of the dataset being evaluated. recal=False: use the BN running stats
    currently in the model (no data-dependent statistics)."""
    size = tuple(model.img_size_s1)
    res = {}
    for c in clients:
        c._load(model, global_adapter, mode)
        res[c.cid] = {}
        for n in names:
            if n not in c.shard:
                continue
            if n not in val_cache:
                val_cache[n] = build_dataset(n, f"{cfg_dir}/{n}.yaml", split="val")
            if recal:
                tok = c.recalibrate_bn(model, n, device, size)
            else:
                model.eval()
            res[c.cid][n] = eval_dataset(model, n, val_cache[n], device, size)
            if recal:
                restore_bn(tok)
    return res


def summarize(res, names):
    out = {}
    for n in names:
        v = [r[n] for r in res.values() if n in r]
        out[n] = (float(np.mean(v)), float(np.std(v)))
    out["mean"] = float(np.mean([out[n][0] for n in names]))
    return out


def _print_table(summ, names, tag):
    print(f"{tag:<12}" + "".join(f"{n[:12]:>14}" for n in names) + f"{'mean':>8}")
    print(" " * 12 + "".join(f"{summ[n][0]:>8.3f}±{summ[n][1]:.2f}" for n in names)
          + f"{summ['mean']:>8.3f}", flush=True)


def run_federated(model, clients, device, mode, rounds, local_steps, out_dir, eval_every,
                  eval_names, cfg_dir, global_adapter, resume=True, eval_recal=True):
    os.makedirs(out_dir, exist_ok=True)
    state_path = os.path.join(out_dir, "state.pth")
    log_path = os.path.join(out_dir, "log.jsonl")
    start, val_cache = 0, {}

    c_global = None
    if mode == "scaffold":
        c_global = {k: torch.zeros_like(v) for k, v in global_adapter.items() if not is_bn_key(k)}

    if resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu")
        global_adapter, start = st["global"], st["round"]
        for c in clients:
            c.private, c.step = st["private"][c.cid], st["steps"][c.cid]
        if mode == "scaffold":
            c_global = st["c_global"]
            for c in clients:
                c.c_i = st["c_i"][c.cid]
        print(f"resumed from round {start}")

    for r in range(start, rounds):
        t0 = time.time()
        results = []
        for c in clients:
            out = c.local_train(model, device, global_adapter, local_steps, mode, c_global=c_global)
            results.append(out)
            print(f"[r{r + 1}/{rounds}] {c.cid} n={out['n']} "
                  f"loss={ {k: round(v, 3) for k, v in out['loss'].items()} }", flush=True)
        if mode != "local":
            global_adapter.update(aggregate(results, mode))
        if mode == "scaffold":
            update_c_global(c_global, results)

        state = {"round": r + 1, "global": global_adapter,
                 "private": {c.cid: c.private for c in clients},
                 "steps": {c.cid: c.step for c in clients}}
        if mode == "scaffold":
            state["c_global"] = c_global
            state["c_i"] = {c.cid: c.c_i for c in clients}
        tmp = state_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, state_path)

        rec = {"round": r + 1, "mode": mode, "train_s": round(time.time() - t0, 1),
               "loss": {c.cid: res["loss"] for c, res in zip(clients, results)}}
        if results and "dp" in results[0]:
            rec["dp"] = {c.cid: r_["dp"] for c, r_ in zip(clients, results)}
        if mode == "scaffold":
            rec["c_norm"] = math.sqrt(sum(float(v.double().pow(2).sum()) for v in c_global.values()))
        if (r + 1) % eval_every == 0 or r + 1 == rounds:
            t1 = time.time()
            res = eval_clients(model, clients, global_adapter, mode, device, cfg_dir,
                               eval_names, val_cache, recal=eval_recal)
            summ = summarize(res, eval_names)
            rec.update({"eval_per_client": res, "eval": summ, "eval_s": round(time.time() - t1, 1)})
            _print_table(summ, eval_names, f"{mode} r{r + 1}")
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"round {r + 1} done in {time.time() - t0:.0f}s", flush=True)
    return global_adapter