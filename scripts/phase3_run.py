"""Phase 3: adaptation study on held-out Synapse (nosyn backbone): frozen / LoRA variants / full fine-tune.

  python -u scripts/phase3_run.py --arm wide_r8            # one arm; see ARMS for the list
  python -u scripts/phase3_run.py --arm best_long          # 4000 steps with the best wide-LoRA rank found so far
  add --smoke to push 8 steps through training, monitor, rollback code, final eval, plots (~5 min)
Every trained arm: EMA weights, periodic validation, best adapter/checkpoint tracking with guarded rollback
(training/merit_tracked.py), then a full Synapse-val evaluation, figures and per-volume Dice.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from evaluation.merit_eval import Evaluator, compact
from evaluation.plots import make_all
from fedhidiff_data.central_dataloader import CentralDataLoader
from model.lora.lora_layers import count_params, inject_lora
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import build_dataset, ensure_maxvit_weights, load_yaml
from training.lora_finetune import adapter_state
from training.merit_pretrain import build_merit
from training.merit_tracked import train_tracked
from utils.seed import set_seed

L = dict(kind="lora", cfg="lora_wide.yaml", rank=8, bn=False, lr=2e-3, seed=0)
ARMS = {
    "frozen": dict(kind="frozen", seed=0),
    "lora_plain": {**L, "cfg": "lora.yaml"},
    "wide_r8": dict(L),
    "wide_r16": {**L, "rank": 16},
    "wide_r32": {**L, "rank": 32},
    "wide_r8_bn": {**L, "bn": True},
    "full_ft": dict(kind="ft", lr=1e-4, seed=0),
    "wide_r8_s1": {**L, "seed": 1},
    "full_ft_s1": dict(kind="ft", lr=1e-4, seed=1),
}
LONG = ("best_long", "best_long_s1")


def resolve(arm, root):
    if arm in LONG:                      # best wide-LoRA rank (by full-val Dice), trained 4000 steps
        cand = {n: json.load(open(f"{root}/{n}/final_metrics.json"))["synapse"]["dice"]
                for n in ("wide_r8", "wide_r16", "wide_r32") if os.path.exists(f"{root}/{n}/final_metrics.json")}
        assert cand, "run wide_r8 / wide_r16 / wide_r32 first"
        pick = max(cand, key=cand.get)
        return {**ARMS[pick], "seed": int(arm.endswith("_s1")), "picked": pick, "steps": 4000}
    return dict(ARMS[arm])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS) + list(LONG))
    ap.add_argument("--init_ckpt", default=None, help="default: the nosyn backbone found like Phases 4-6")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--cfg_dir", default="configs/datasets")
    ap.add_argument("--out_root", default="/kaggle/working/outputs/phase3")
    a = ap.parse_args()

    spec = resolve(a.arm, a.out_root)
    steps = a.steps or spec.get("steps", 1500)
    eval_every, margin, patience, rollbacks = (250 if steps <= 1500 else 500), 0.02, 2, 3
    if a.smoke:
        steps, eval_every, margin, patience, rollbacks = 8, 2, -1.0, 1, 1
        a.out_root += "_smoke"
    out = os.path.join(a.out_root, a.arm)
    os.makedirs(out, exist_ok=True)

    set_seed(spec["seed"])
    dev = torch.device("cuda")
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    size = tuple(cfg["merit"]["img_size_s1"])
    init = a.init_ckpt or find_ckpt(NOSYN)
    model = build_merit(cfg, dev)
    sd = torch.load(init, map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    del sd

    kind, t0 = spec["kind"], time.time()
    if kind == "lora":
        lc = load_yaml(f"configs/model/{spec['cfg']}")["lora"]
        r = spec["rank"]
        inject_lora(model, lc["target_regex"], r=r, alpha=lc["alpha"] * r / lc["r"], dropout=lc["dropout"],
                    include_conv=lc["include_conv"], train_bn=spec["bn"] or lc["train_bn"])
    elif kind == "frozen":
        for p in model.parameters():
            p.requires_grad = False
    tr, tot = count_params(model)
    print(f"arm {a.arm}: {spec} | trainable {tr:,}/{tot:,} | steps {steps}", flush=True)

    best_path, st = None, {"best": {"score": None, "step": 0}, "rollbacks": 0}
    if kind != "frozen":
        loader = CentralDataLoader({"synapse": build_dataset("synapse", f"{a.cfg_dir}/synapse.yaml", split="train",
                                                            augment=True)},
                                   batch_size=2, num_workers=a.num_workers, weighting="uniform", seed=spec["seed"])
        monitor = Evaluator(a.cfg_dir, dev, size, ["synapse"], monitor=True, bn_batches=12)
        lora = kind == "lora"
        best_path, st = train_tracked(
            model, loader, dev, monitor, out, best_name="lora_final.pth" if lora else f"merit_{a.arm}_final.pth",
            lr=spec["lr"], max_steps=steps, warmup=100, eval_every=eval_every, ema_decay=0.995, margin=margin,
            patience=patience, max_rollbacks=rollbacks, latest_every=0,
            params=[p for p in model.parameters() if p.requires_grad],
            save_state=(lambda m: adapter_state(m, spec["bn"])) if lora else None,
            load_state=(lambda m, s: m.load_state_dict(s, strict=False)) if lora else None)
        model.load_state_dict(torch.load(best_path, map_location=dev), strict=not lora)
        print(f"training done: best {st['best']['score']:.4f} at step {st['best']['step']}, "
              f"rollbacks {st['rollbacks']}", flush=True)

    # ---- full Synapse-val evaluation of the best weights (12 volumes), figures, per-volume Dice
    res = Evaluator(a.cfg_dir, dev, size, ["synapse"], monitor=a.smoke, bn_batches=40, n_samples=3).run(model)
    samples = {"synapse": res["synapse"].pop("_samples")}
    json.dump(compact(res), open(f"{out}/final_metrics.json", "w"), indent=2)
    json.dump({"synapse": res["synapse"]["per_case_dice"]}, open(f"{out}/per_case_dice.json", "w"), indent=2)
    make_all(out, res, samples)
    json.dump({"arm": a.arm, "spec": spec, "steps": steps, "init_ckpt": init, "trainable": tr, "total": tot,
               "best": st["best"], "rollbacks": st["rollbacks"], "train_sec": round(time.time() - t0)},
              open(f"{out}/config.json", "w"), indent=2)
    s = res["synapse"]
    print(f"FINAL {a.arm}: dice {s['dice']:.4f} iou {s['iou']:.4f} prec {s['precision']:.4f} rec {s['recall']:.4f} | "
          + " ".join(f"{k}={v['dice']:.3f}" for k, v in s["per_class"].items()), flush=True)


if __name__ == "__main__":
    main()