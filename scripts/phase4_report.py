"""Phase 4 cross-arm report: table, figures, paired tests (per dataset, Holm-adjusted), zips.
  python scripts/phase4_report.py [--root /kaggle/working/outputs/fl]"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from utils.kaggle_io import pack

DS = ["drive", "chase_db1", "kvasir_seg", "cvc_clinicdb", "synapse"]
MET = ["dice", "iou", "precision", "recall"]
ORDER = ["frozen", "local", "fedavg", "fedbn", "scaffold", "fedbn_equal", "fedbn_s1", "local_s1"]
PAIRS = [("fedbn", "local"), ("fedavg", "local"), ("fedbn", "fedavg"), ("scaffold", "fedbn"), ("fedbn_equal", "fedbn"),
         ("fedbn_s1", "local_s1")]


def arm_of(tag):
    return next((a for a in sorted(ORDER, key=len, reverse=True) if tag == a or tag.startswith(a + "_r")), None)


def load(root):
    arms = {}
    for d in sorted(glob.glob(f"{root}/*/final_metrics.json")):
        tag = os.path.basename(os.path.dirname(d))
        a = arm_of(tag)
        if a:
            lp = f"{root}/{tag}/log.jsonl"
            arms[a] = {"tag": tag, "f": json.load(open(d)),
                       "log": [json.loads(l) for l in open(lp)] if os.path.exists(lp) else []}
    return {a: arms[a] for a in ORDER if a in arms}


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def case_means(f, ds):
    """Per-case Dice averaged over the clients that hold `ds` (cases are aligned: same val set)."""
    rows = [v[ds] for v in f["per_case_dice"].values() if ds in v]
    return np.mean(rows, axis=0) if rows else None


def save(fig, d, n):
    fig.tight_layout(); fig.savefig(f"{d}/{n}", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/working/outputs/fl")
    ap.add_argument("--zip_dir", default="/kaggle/working")
    a = ap.parse_args()
    arms = load(a.root)
    assert arms, f"no finished arms under {a.root}"
    out = f"{a.root}/_report"
    os.makedirs(out, exist_ok=True)
    names = list(arms)
    S = {n: arms[n]["f"]["summary"] for n in names}

    with open(f"{out}/phase4_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "mean_dice", *[f"dice_{d}" for d in DS], *[f"dice_std_clients_{d}" for d in DS],
                    "mean_iou", "mean_precision", "mean_recall", "mean_hd95_binary", "best_round", "rollbacks", "train_min"])
        for n in names:
            s = S[n]
            hd = [s[d]["hd95"][0] for d in DS if s[d].get("hd95")]
            tmin = sum(r.get("train_s", 0) for r in arms[n]["log"]) / 60
            w.writerow([n, round(s["mean"], 4), *[round(s[d]["dice"][0], 4) for d in DS],
                        *[round(s[d]["dice"][1], 4) for d in DS],
                        *[round(float(np.mean([s[d][m][0] for d in DS])), 4) for m in ("iou", "precision", "recall")],
                        round(float(np.mean(hd)), 2) if hd else "", arms[n]["f"]["best_round"],
                        arms[n]["f"]["rollbacks"], round(tmin)])

    fig, ax = plt.subplots(figsize=(13, 4.5))
    x, wd = np.arange(len(DS)), 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * wd, [S[n][d]["dice"][0] for d in DS], wd,
               yerr=[S[n][d]["dice"][1] for d in DS], capsize=1.5, label=n)
    ax.set(xticks=x, xticklabels=DS, ylim=(0, 1.02), title="Final Dice by dataset (bars: mean over clients, whiskers: std over clients)")
    ax.legend(ncol=4, fontsize=7)
    save(fig, out, "dice_by_dataset.png")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    H = np.array([[S[n][d]["dice"][0] for d in DS] for n in names])
    im = ax[0].imshow(H, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax[0].set(xticks=range(len(DS)), xticklabels=DS, yticks=range(len(names)), yticklabels=names, title="Dice: arm x dataset")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax[0].text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax[0])
    xs, wd = np.arange(len(names)), 0.2
    for k, m in enumerate(MET):
        ax[1].bar(xs + (k - 1.5) * wd, [np.mean([S[n][d][m][0] for d in DS]) for n in names], wd, label=m)
    ax[1].set(xticks=xs, xticklabels=names, ylim=(0, 1.02), title="Macro mean over datasets")
    ax[1].legend(ncol=4, fontsize=7); plt.setp(ax[1].get_xticklabels(), rotation=30, ha="right")
    save(fig, out, "heatmap_and_metrics.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for n in names:
        mon = [r for r in arms[n]["log"] if "monitor" in r]
        if mon:
            ax[0].plot([r["round"] for r in mon], [r["monitor"]["score"] for r in mon], marker="o", ms=3, label=n)
            for r in mon:
                if r["monitor"]["event"] == "rollback":
                    ax[0].axvline(r["round"], color="red", ls=":", alpha=.5)
        lo = [(r["round"], np.mean([v for c in r["loss"].values() for v in c.values()])) for r in arms[n]["log"] if "loss" in r]
        if lo:
            ax[1].plot(*zip(*lo), label=n)
    ax[0].set(title="Validation-monitor mean Dice per round (red dotted: rollback)", xlabel="round")
    ax[1].set(title="Mean training loss (EMA, over clients and datasets)", xlabel="round", yscale="log")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3)
    save(fig, out, "round_curves.png")

    fl = [n for n in names if arms[n]["f"]["per_client"]]
    if fl:
        cols = min(4, len(fl)); rows = int(np.ceil(len(fl) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.2 * rows), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for ax, n in zip(axs.ravel(), fl):
            pc = arms[n]["f"]["per_client"]
            cl = sorted(pc)
            M = np.array([[pc[c][d]["dice"] if d in pc[c] else np.nan for d in DS] for c in cl])
            ax.axis("on"); ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
            ax.set(xticks=range(len(DS)), xticklabels=[d[:5] for d in DS], yticks=range(len(cl)), yticklabels=cl, title=n)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if not np.isnan(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=7)
        save(fig, out, "per_client_dice.png")

    tests, flat = {}, []
    for p, q in PAIRS:
        if p in arms and q in arms:
            for d in DS:
                cp, cq = case_means(arms[p]["f"], d), case_means(arms[q]["f"], d)
                if cp is None or cq is None or len(cp) != len(cq):
                    continue
                diff = cp - cq
                try:
                    pv = float(stats.wilcoxon(diff).pvalue)
                except ValueError:
                    pv = 1.0
                tests[f"{p} vs {q} | {d}"] = {"mean_diff": float(diff.mean()), "n_cases": len(diff), "p": pv}
                flat.append(f"{p} vs {q} | {d}")
    if flat:
        for k, v in zip(flat, holm(np.array([tests[k]["p"] for k in flat]))):
            tests[k]["p_holm"] = float(v)
    json.dump(tests, open(f"{out}/paired_tests.json", "w"), indent=2)
    if "fedbn" in arms and "local" in arms:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        diffs = [tests.get(f"fedbn vs local | {d}", {}).get("mean_diff", 0) for d in DS]
        b = ax.bar(DS, diffs, color=["#2ca02c" if v >= 0 else "#d62728" for v in diffs])
        for rect, d in zip(b, DS):
            t = tests.get(f"fedbn vs local | {d}")
            if t:
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), "*" if t["p_holm"] < 0.05 else "ns",
                        ha="center", va="bottom")
        ax.axhline(0, color="k", lw=.6)
        ax.set(title="FedBN minus local, per-case paired (*: Holm-adjusted p<0.05)", ylabel="Dice difference")
        save(fig, out, "fedbn_vs_local_gain.png")

    pdir = f"{a.root}/partitions"
    os.makedirs(pdir, exist_ok=True)
    for f in glob.glob("configs/clients/partition_*.json"):
        shutil.copy(f, pdir)
    small = [os.path.join(r, f) for r, _, fs in os.walk(a.root) for f in fs if f.endswith((".json", ".jsonl", ".csv", ".png"))]
    pack(f"{a.zip_dir}/phase4_results.zip", small)
    zips = [f"{a.zip_dir}/phase4_results.zip"]
    for n in names:
        sp = [p for p in (f"{a.root}/{arms[n]['tag']}/state.pth", f"{a.root}/{arms[n]['tag']}/state_best.pth") if os.path.exists(p)]
        if sp:
            zips.append(pack(f"{a.zip_dir}/phase4_{arms[n]['tag']}_states.zip", sp, stored=True))
    print(open(f"{out}/phase4_table.csv").read())
    print("ZIPS:", *zips)


if __name__ == "__main__":
    main()