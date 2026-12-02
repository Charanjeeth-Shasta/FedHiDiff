"""Phase 2 / stage 2: MERIT pretraining with validation-tracked best checkpoint, full evaluation, figures, zips.

  python -u scripts/phase2_run.py --arm all5    # centralized backbone, all 5 datasets (upper-bound baseline)
  python -u scripts/phase2_run.py --arm nosyn   # Synapse held out -> starting point for the federated phases
  add --smoke for an ~8-step end-to-end check of every stage (training, monitor, rollback code path, final eval, plots, zips)
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from evaluation.merit_eval import Evaluator, compact
from evaluation.plots import make_all
from fedhidiff_data.central_dataloader import CentralDataLoader
from scripts.train_merit_pretrain import DATASET_BUILDERS, build_dataset, ensure_maxvit_weights, load_yaml
from training.merit_pretrain import build_merit
from training.merit_tracked import train_tracked
from utils.kaggle_io import pack
from utils.seed import set_seed

HELD_OUT = {"all5": [], "nosyn": ["synapse"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(HELD_OUT))
    ap.add_argument("--max_steps", type=int, default=15000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--accum_steps", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weighting", default="sqrt", choices=["by_size", "sqrt", "uniform"])
    ap.add_argument("--min_weight", type=float, default=0.08)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max_rollbacks", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--cfg_dir", default="configs/datasets")
    ap.add_argument("--out_root", default="/kaggle/working/outputs/phase2")
    ap.add_argument("--zip_dir", default="/kaggle/working")
    a = ap.parse_args()
    if a.smoke:   # tiny run through every stage; margin<0 + patience 1 makes any non-improving eval trigger a rollback
        a.max_steps, a.eval_every, a.accum_steps, a.margin, a.patience, a.max_rollbacks = 8, 2, 1, -1.0, 1, 1
        a.out_root += "_smoke"

    set_seed(a.seed)
    device = torch.device("cuda")
    cfg = load_yaml(a.backbone_config)
    ensure_maxvit_weights(cfg)
    size = tuple(cfg["merit"]["img_size_s1"])
    names = [n for n in DATASET_BUILDERS if n not in HELD_OUT[a.arm]]
    out = os.path.join(a.out_root, a.arm)
    best_name = f"merit_{a.arm}_final.pth"          # 'final' in the name: scripts/phase4_smoke_client.find_ckpt picks it up

    train_sets = {n: build_dataset(n, f"{a.cfg_dir}/{n}.yaml", split="train", augment=True) for n in names}
    loader = CentralDataLoader(train_sets, batch_size=a.batch_size, num_workers=a.num_workers,
                               weighting=a.weighting, min_weight=a.min_weight, seed=a.seed)
    model = build_merit(cfg, device)
    monitor = Evaluator(a.cfg_dir, device, size, names, monitor=True, bn_batches=12)
    best_path, st = train_tracked(model, loader, device, monitor, out, best_name=best_name, lr=a.lr,
                                  max_steps=a.max_steps, accum=a.accum_steps, eval_every=a.eval_every,
                                  ema_decay=a.ema_decay, margin=a.margin, patience=a.patience,
                                  max_rollbacks=a.max_rollbacks, resume=a.resume)
    print(f"training done: best score {st['best']['score']:.4f} at step {st['best']['step']}, "
          f"rollbacks {st['rollbacks']}", flush=True)

    # ---- final evaluation of the best checkpoint on the FULL validation sets (+ HD95, qualitative samples)
    del model, loader, train_sets
    torch.cuda.empty_cache()
    model = build_merit(cfg, device)
    model.load_state_dict(torch.load(best_path, map_location=device))
    final_ev = Evaluator(a.cfg_dir, device, size, names, monitor=a.smoke, bn_batches=40, want_hd95=True, n_samples=2)
    res = final_ev.run(model)
    samples = {n: res[n].pop("_samples") for n in names}
    per_case = {n: res[n]["per_case_dice"] for n in names}
    json.dump(compact(res), open(f"{out}/final_metrics.json", "w"), indent=2)
    json.dump(per_case, open(f"{out}/per_case_dice.json", "w"), indent=2)
    make_all(out, res, samples)
    try:
        commit = subprocess.run("git rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    json.dump({"args": vars(a), "git_commit": commit or "unknown", "torch": torch.__version__,
               "best": st["best"], "rollbacks": st["rollbacks"], "datasets": names},
              open(f"{out}/config.json", "w"), indent=2)

    # ---- two zips: small results zip + checkpoint zip (stored, weights do not compress)
    res_files = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs if f.endswith((".json", ".jsonl", ".csv", ".png"))]
    pack(f"{a.zip_dir}/phase2_{a.arm}_results.zip", res_files)
    pack(f"{a.zip_dir}/phase2_{a.arm}_checkpoint.zip", [best_path], stored=True)
    print("FINAL (full val):", " ".join(f"{n}={res[n]['dice']:.3f}" for n in names), f"| mean {res['_score']:.4f}")
    print(f"ZIPS: {a.zip_dir}/phase2_{a.arm}_results.zip, {a.zip_dir}/phase2_{a.arm}_checkpoint.zip")


if __name__ == "__main__":
    main()