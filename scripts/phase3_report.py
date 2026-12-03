"""Phase 3 cross-arm report: table, comparison figures, paired Wilcoxon on per-volume Dice, zips.
  python scripts/phase3_report.py [--root /kaggle/working/outputs/phase3]"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from utils.kaggle_io import pack

ORDER = ["frozen", "lora_plain", "wide_r8", "wide_r16", "wide_r32", "wide_r8_bn", "full_ft",
         "wide_r8_s1", "full_ft_s1", "best_long", "best_long_s1"]
PAIRS = [("wide_r8", "lora_plain"), ("wide_r8", "full_ft"), ("wide_r16", "wide_r8"), ("wide_r32", "wide_r8"),
         ("wide_r8_bn", "wide_r8"), ("best_long", "full_ft"), ("best_long", "wide_r8")]


def load(root):
    arms = {}
    for a in ORDER:
        d = f"{root}/{a}"
        if os.path.exists(f"{d}/final_metrics.json"):
            arms[a] = {"m": json.load(open(f"{d}/final_metrics.json"))["synapse"],
                       "cfg": json.load(open(f"{d}/config.json")),
                       "case": json.load(open(f"{d}/per_case_dice.json"))["synapse"],
                       "log": [json.loads(l) for l in open(f"{d}/log.jsonl")] if os.path.exists(f"{d}/log.jsonl") else []}
    return arms


def save(fig, d, n):
    fig.tight_layout(); fig.savefig(f"{d}/{n}", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/working/outputs/phase3")
    ap.add_argument("--zip_dir", default="/kaggle/working")
    a = ap.parse_args()
    arms = load(a.root)
    assert arms, f"no finished arms under {a.root}"
    out = f"{a.root}/_report"
    os.makedirs(out, exist_ok=True)
    names = list(arms)
    organs = list(arms[names[0]]["m"]["per_class"])

    with open(f"{out}/phase3_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "trainable_params", "seed", "best_step", "dice", "dice_std", "iou", "precision", "recall",
                    *[f"dice_{o}" for o in organs], "train_min"])
        for n in names:
            m, c = arms[n]["m"], arms[n]["cfg"]
            w.writerow([n, c["trainable"], c["spec"]["seed"], c["best"]["step"], *[round(m[k], 4) for k in
                        ("dice", "dice_std", "iou", "precision", "recall")],
                        *[round(m["per_class"][o]["dice"], 4) for o in organs], round(c["train_sec"] / 60)])

    fig, ax = plt.subplots(figsize=(13, 4.5))
    x, wd = np.arange(len(organs)), 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * wd, [arms[n]["m"]["per_class"][o]["dice"] for o in organs], wd, label=n)
    ax.set(xticks=x, xticklabels=organs, ylim=(0, 1.02), title="Held-out Synapse: per-organ Dice by arm")
    ax.legend(ncol=4, fontsize=7)
    save(fig, out, "organ_dice_by_arm.png")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.boxplot([arms[n]["case"] for n in names], showmeans=True)       # no labels= kw: renamed across matplotlib versions
    ax.set(xticks=range(1, len(names) + 1), xticklabels=names, ylabel="Dice per volume (mean over organs)",
           title="Per-volume Dice (12 volumes) by arm")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, out, "per_volume_dice_boxplot.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for n in names:
        ax.scatter(max(arms[n]["cfg"]["trainable"], 1e4), arms[n]["m"]["dice"], s=50)
        ax.annotate(n, (max(arms[n]["cfg"]["trainable"], 1e4), arms[n]["m"]["dice"]), fontsize=7)
    ax.set(xscale="log", xlabel="trainable parameters", ylabel="mean Dice", title="Parameter efficiency (frozen plotted at 1e4)")
    save(fig, out, "params_vs_dice.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names:
        ev = [r for r in arms[n]["log"] if r["type"] == "eval"]
        if ev:
            ax.plot([r["step"] for r in ev], [r["score"] for r in ev], marker="o", ms=3, label=n)
    ax.set(xlabel="optimizer step", ylabel="monitor Dice (EMA)", title="Validation-monitor Dice during training")
    ax.legend(ncol=2, fontsize=7); ax.grid(alpha=.3)
    save(fig, out, "monitor_curves_overlay.png")

    tests = {}
    for p, q in PAIRS:
        if p in arms and q in arms:
            d = np.array(arms[p]["case"]) - np.array(arms[q]["case"])
            try:
                pv = float(stats.wilcoxon(d).pvalue)
            except ValueError:
                pv = None
            tests[f"{p} vs {q}"] = {"mean_diff": float(d.mean()), "wilcoxon_p_two_sided": pv, "n_volumes": len(d)}
    json.dump(tests, open(f"{out}/paired_tests.json", "w"), indent=2)

    small = [os.path.join(r, f) for r, _, fs in os.walk(a.root) for f in fs
             if os.path.getsize(os.path.join(r, f)) < 50e6 and f.endswith((".json", ".jsonl", ".csv", ".png", ".pth"))]
    pack(f"{a.zip_dir}/phase3_results.zip", small)
    big = [os.path.join(r, f) for r, _, fs in os.walk(a.root) for f in fs
           if f.startswith("merit_") and f.endswith("_final.pth")]
    for b in big:
        pack(f"{a.zip_dir}/phase3_{os.path.basename(os.path.dirname(b))}_checkpoint.zip", [b], stored=True)
    print(open(f"{out}/phase3_table.csv").read())
    print(json.dumps(tests, indent=1))
    print("ZIPS:", f"{a.zip_dir}/phase3_results.zip", *[f"{a.zip_dir}/phase3_{os.path.basename(os.path.dirname(b))}_checkpoint.zip" for b in big])


if __name__ == "__main__":
    main()