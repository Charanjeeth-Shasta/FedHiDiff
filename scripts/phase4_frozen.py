"""Frozen-backbone baseline for Phase 4 (no adaptation, per-dataset BN recalibration, tiled vessel eval).
Writes <out_dir>/frozen/final_metrics.json in the same schema as an FL arm."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from evaluation.merit_eval import METRICS, Evaluator
from scripts.phase4_smoke_client import NOSYN, find_ckpt
from scripts.train_merit_pretrain import DATASET_BUILDERS, ensure_maxvit_weights, load_yaml
from training.merit_pretrain import build_merit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/kaggle/working/outputs/fl")
    ap.add_argument("--init_ckpt", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no_recal", action="store_true", help="use the stage-2 BN statistics (the DP pipeline's eval protocol)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    cfg = load_yaml("configs/model/hidiff_backbone.yaml")
    ensure_maxvit_weights(cfg)
    model = build_merit(cfg, dev)
    sd = torch.load(a.init_ckpt or find_ckpt(NOSYN), map_location=dev)
    model.load_state_dict(sd.get("model", sd))
    names = list(DATASET_BUILDERS)
    res = Evaluator("configs/datasets", dev, tuple(cfg["merit"]["img_size_s1"]), names, monitor=a.smoke,
                    bn_batches=40, want_hd95=True, recal=not a.no_recal).run(model.eval())
    summ = {n: {**{m: [res[n][m], 0.0] for m in METRICS}, "hd95": [res[n]["hd95"], 0.0] if res[n]["hd95"] is not None else None,
                "n_clients": 1} for n in names}
    summ["mean"] = float(np.mean([res[n]["dice"] for n in names]))
    out = os.path.join(a.out_dir, "frozen_norecal" if a.no_recal else "frozen")
    os.makedirs(out, exist_ok=True)
    json.dump({"summary": summ, "best_round": 0, "rollbacks": 0, "per_client": {},
               "per_case_dice": {"global": {n: res[n]["per_case_dice"] for n in names}}},
              open(f"{out}/final_metrics.json", "w"), indent=1)
    print("FROZEN:", " ".join(f"{n}={res[n]['dice']:.3f}" for n in names), f"| mean {summ['mean']:.4f}")


if __name__ == "__main__":
    main()