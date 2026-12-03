"""Stage-2 MERIT pretraining with EMA weights, periodic validation, best-checkpoint tracking and guarded rollback.

Every `eval_every` optimizer steps the EMA model is scored on the validation monitor (mean Dice over datasets).
  * new best score          -> EMA weights saved as the best checkpoint
  * score < best - margin   -> counted as a regression; after `patience` consecutive regressions the best weights
                               are restored into model + EMA, Adam moments are reset and the LR multiplier is halved
  * within `margin` of best -> ignored (validation sets of 4-6 vessel images are noisy; reacting to every dip
                               would just chase noise and overfit the monitor)
"""
import copy
import json
import math
import os
import time

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from evaluation.merit_eval import compact
from training.merit_pretrain import _prepare, valid_classes_for
from utils.label_remap import remap_mask
from utils.safe_io import require_free_gb, safe_save


class EMA:
    def __init__(self, model, decay):
        self.m, self.decay, self.n = copy.deepcopy(model).eval(), decay, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.m.parameters(), model.parameters()):
            if p.requires_grad:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.m.buffers(), model.buffers()):
            e.copy_(b)


def train_tracked(model, loader, device, evaluator, out_dir, best_name="merit_final.pth", lr=1e-4,
                  weight_decay=1e-4, max_steps=15000, warmup=250, accum=4, clip=1.0, eval_every=500,
                  log_every=50, ema_decay=0.999, margin=0.02, patience=2, max_rollbacks=3,
                  latest_every=2000, resume=False, params=None, save_state=None, load_state=None):
    """params: tensors to optimise (default all). save_state/load_state: what a 'checkpoint' is (default the full
    state_dict; for LoRA runs pass adapter-only functions so best/rollback files are ~10 MB)."""
    params = params or list(model.parameters())
    save_state = save_state or (lambda m: m.state_dict())
    load_state = load_state or (lambda m, sd: m.load_state_dict(sd))
    os.makedirs(out_dir, exist_ok=True)
    best_path, log_path, latest = (os.path.join(out_dir, n) for n in (best_name, "log.jsonl", "latest.pth"))
    require_free_gb(out_dir, 8.0)
    st = {"step": 0, "best": {"score": -1.0, "step": 0}, "lr_mult": 1.0, "rollbacks": 0, "bad": 0, "loss_ema": {}}
    opt = AdamW(params, lr=lr, weight_decay=weight_decay)

    def lr_fn(s):
        w = (s + 1) / warmup if s < warmup else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, max_steps - warmup)))
        return st["lr_mult"] * w

    sched, ema = LambdaLR(opt, lr_fn), EMA(model, ema_decay)
    if resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); st = ck["st"]
        print(f"resumed at step {st['step']}")
    elif os.path.exists(log_path):
        os.remove(log_path)

    def log(rec):
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def validate(src, tag):
        res = evaluator.run(src)
        score = res["_score"]
        row = " ".join(f"{k}={v['dice']:.3f}" for k, v in res.items() if k != "_score")
        print(f"[eval {tag} step {st['step']}] score={score:.4f} | {row}", flush=True)
        return res, score

    model.train()
    opt.zero_grad()
    micro, nonfinite, t0, t_step0 = 0, 0, time.time(), st["step"]
    for batch in loader:
        if st["step"] >= max_steps:
            break
        image, mask, name = batch["image"].to(device), batch["mask"].to(device), batch["dataset_name"]
        name = name[0] if isinstance(name, (list, tuple)) else name
        image, mask = _prepare(image, mask, name, model.img_size_s1)
        _, _, loss = model(image, mask=remap_mask(mask, name), valid_classes=valid_classes_for(name))
        if not torch.isfinite(loss):
            opt.zero_grad(); micro = 0; nonfinite += 1
            continue
        (loss / accum).backward()
        micro += 1
        prev = st["loss_ema"].get(name, loss.item())
        st["loss_ema"][name] = 0.95 * prev + 0.05 * loss.item()
        if micro < accum:
            continue
        micro = 0
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step(); sched.step(); opt.zero_grad(); ema.update(model)
        st["step"] += 1
        step = st["step"]

        if step % log_every == 0:
            sps = (time.time() - t0) / max(1, step - t_step0)
            log({"type": "train", "step": step, "lr": sched.get_last_lr()[0], "loss": dict(st["loss_ema"]),
                 "nonfinite": nonfinite})
            print(f"step {step}/{max_steps} lr {sched.get_last_lr()[0]:.2e} {sps:.2f}s/step "
                  f"ETA {(max_steps - step) * sps / 3600:.1f}h loss " +
                  " ".join(f"{k}={v:.3f}" for k, v in sorted(st["loss_ema"].items())), flush=True)

        if step % eval_every == 0 or step == max_steps:
            res, score = validate(ema.m, "ema")
            event, improved = None, score > st["best"]["score"] + 1e-4
            if improved:
                st["best"] = {"score": score, "step": step}
                safe_save(save_state(ema.m), best_path, need_gb=1.0)
                st["bad"], event = 0, "best"
            elif score < st["best"]["score"] - margin:
                st["bad"] += 1
            else:
                st["bad"] = 0
            if st["bad"] >= patience and st["rollbacks"] < max_rollbacks:
                sd = torch.load(best_path, map_location=device)
                load_state(model, sd); load_state(ema.m, sd)
                opt.state.clear()
                st["lr_mult"] *= 0.5; st["rollbacks"] += 1; st["bad"] = 0; event = "rollback"
                print(f"ROLLBACK -> best step {st['best']['step']} (score {st['best']['score']:.4f}), "
                      f"lr x{st['lr_mult']:.3f}", flush=True)
            log({"type": "eval", "step": step, "score": score, "event": event, "best": st["best"]["score"],
                 "metrics": compact(res)})
            model.train()

        if latest_every and step % latest_every == 0:
            safe_save({"model": model.state_dict(), "ema": ema.m.state_dict(), "ema_n": ema.n,
                       "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, latest, need_gb=5.0)

    # the raw (non-EMA) final weights get one chance to beat the best EMA checkpoint
    res, score = validate(model, "raw-final")
    event = None
    if score > st["best"]["score"] + 1e-4:
        st["best"] = {"score": score, "step": st["step"]}
        safe_save(save_state(model), best_path, need_gb=1.0)
        event = "best_raw"
    log({"type": "eval", "step": st["step"], "score": score, "event": event or "raw_final",
         "best": st["best"]["score"], "metrics": compact(res)})
    return best_path, st