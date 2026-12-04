"""Phase 6 report (CPU): runs the CRS analysis on <dir>/*_scores.npz, writes tables, figures and zips.
  python scripts/phase6_crs_report.py [--dir /kaggle/working/outputs/crs]"""
import argparse
import contextlib
import csv
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fedhidiff.crs import SIGNALS, CRSGate
from fedhidiff.crs.pipeline import CONDITIONS
from scripts.phase6_crs_analyze import SETS, analyze, show
from utils.kaggle_io import pack


def save(fig, d, n):
    fig.tight_layout(); fig.savefig(f"{d}/{n}", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/kaggle/working/outputs/crs")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--zip_dir", default="/kaggle/working")
    a = ap.parse_args()
    names = sorted(f[:-len("_scores.npz")] for f in os.listdir(a.dir) if f.endswith("_scores.npz"))
    assert names, f"no *_scores.npz in {a.dir}"
    fig_dir = f"{a.dir}/figures"
    os.makedirs(fig_dir, exist_ok=True)
    res, buf = {}, io.StringIO()
    with contextlib.redirect_stdout(buf):
        for n in names:
            res[n] = analyze(a.dir, n, a.alpha)
            show(n, res[n])
    print(buf.getvalue())
    open(f"{a.dir}/analysis.txt", "w").write(buf.getvalue())
    json.dump(res, open(f"{a.dir}/crs_summary.json", "w"), indent=1)
    sets, D = list(SETS), len(names)

    with open(f"{a.dir}/crs_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "condition", *[f"auroc_{k}" for k in sets], *[f"reject_{k}" for k in sets],
                    "p_holm_crs_max", "set_kid"])
        for n in names:
            w.writerow([n, "real(false-reject)", *[""] * len(sets), *[round(res[n]["frr_real"][k], 3) for k in sets], "", ""])
            for c, r in res[n]["conds"].items():
                w.writerow([n, c, *[round(r["auroc"][k], 3) for k in sets], *[round(r["reject"][k], 3) for k in sets],
                            f"{r['p_holm']['crs_max']:.2e}", round(r["set_kid"], 4)])
    with open(f"{a.dir}/utility_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "signal_set", "spearman", "sp_lo", "sp_hi", "auroc_bad", "au_lo", "au_hi"])
        for n in names:
            for k in sets:
                u = res[n]["utility"][k]
                w.writerow([n, k, round(u["spearman"], 3), *[round(x, 3) for x in u["spearman_ci"]],
                            round(u["auroc_bad"], 3), *[round(x, 3) for x in u["auroc_bad_ci"]]])

    # 1. AUROC heatmaps (failure vs real) per dataset
    fig, axs = plt.subplots(1, D, figsize=(6.2 * D, 5), squeeze=False)
    for ax, n in zip(axs[0], names):
        conds = list(res[n]["conds"])
        M = np.array([[res[n]["conds"][c]["auroc"][k] for k in sets] for c in conds])
        im = ax.imshow(M, cmap="viridis", vmin=.4, vmax=1, aspect="auto")
        ax.set(xticks=range(len(sets)), xticklabels=sets, yticks=range(len(conds)), yticklabels=conds, title=f"{n}: AUROC (failure vs real)")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=.04)
    save(fig, fig_dir, "auroc_heatmaps.png")

    # 2. rejection rate per condition: single signals vs joint gate, false-reject on real
    fig, axs = plt.subplots(1, D, figsize=(6.2 * D, 4.4), squeeze=False)
    for ax, n in zip(axs[0], names):
        conds, x, w_ = list(res[n]["conds"]), np.arange(len(res[n]["conds"])), .2
        for i, k in enumerate(["kid", "rad", "morph", "crs_max"]):
            ax.bar(x + (i - 1.5) * w_, [res[n]["conds"][c]["reject"][k] for c in conds], w_, label=k)
        ax.axhline(res[n]["frr_real"]["crs_max"], color="k", ls="--", label="real false-reject (crs_max)")
        ax.set(xticks=x, xticklabels=conds, ylim=(0, 1.05), title=f"{n}: rejection rate at alpha={a.alpha}")
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=7)
    axs[0][0].legend(fontsize=7)
    save(fig, fig_dir, "rejection_rates.png")

    # 3. null vs real candidates (gate score) and the threshold
    fig, axs = plt.subplots(1, D, figsize=(5.4 * D, 3.8), squeeze=False)
    for ax, n in zip(axs[0], names):
        z = np.load(f"{a.dir}/{n}_scores.npz")
        g = CRSGate(alpha=a.alpha).fit({k: z[f"calib/{k}"] for k in SIGNALS})
        ax.hist(g.combined(g.null), bins=30, alpha=.6, density=True, label=f"calibration null (n={len(z['calib/kid'])})")
        ax.hist(g.combined({k: z[f"real/{k}"] for k in SIGNALS}), bins=30, alpha=.6, density=True, label="real val candidates")
        ax.axvline(g.tau(), color="r", label=f"tau (alpha={a.alpha})")
        ax.set(title=f"{n}: crs_max score", xlabel="asinh-robust-z, max over signals")
    axs[0][0].legend(fontsize=7)
    save(fig, fig_dir, "null_vs_real.png")

    # 4. utility link: gate score vs critic agreement Dice (all conditions pooled)
    fig, axs = plt.subplots(1, D, figsize=(5.4 * D, 4.2), squeeze=False)
    for ax, n in zip(axs[0], names):
        z = np.load(f"{a.dir}/{n}_scores.npz")
        g = CRSGate(alpha=a.alpha).fit({k: z[f"calib/{k}"] for k in SIGNALS})
        for c in ["real"] + list(res[n]["conds"]):
            ax.scatter(g.combined({k: z[f"{c}/{k}"] for k in SIGNALS}), z[f"{c}/agree"], s=6, alpha=.5,
                       color="k" if c == "real" else None, label=c if c == "real" else None)
        u = res[n]["utility"]["crs_max"]
        ax.axvline(g.tau(), color="r", ls="--")
        ax.set(title=f"{n}: Spearman {u['spearman']:+.2f}", xlabel="crs_max score", ylabel="critic agreement Dice")
    axs[0][0].legend(fontsize=7)
    save(fig, fig_dir, "utility_scatter.png")

    # 5. set-level KID per condition (log) vs calibration null
    fig, axs = plt.subplots(1, D, figsize=(5.8 * D, 4), squeeze=False)
    for ax, n in zip(axs[0], names):
        conds = list(res[n]["conds"])
        ax.bar(range(len(conds)), [max(res[n]["conds"][c]["set_kid"], 1e-5) for c in conds])
        ax.axhline(max(res[n]["meta"]["set_kid"].get("calib", [1e-5])[0], 1e-5), color="r", ls="--", label="calibration null")
        ax.axhline(max(res[n]["meta"]["set_kid"].get("real", [1e-5])[0], 1e-5), color="g", ls=":", label="real val")
        ax.set(yscale="log", xticks=range(len(conds)), xticklabels=conds, title=f"{n}: set-level KID")
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=7)
    axs[0][0].legend(fontsize=7)
    save(fig, fig_dir, "set_kid.png")

    files = [os.path.join(r, f) for r, _, fs in os.walk(a.dir) for f in fs if f.endswith((".json", ".csv", ".png", ".txt", ".npz"))]
    pack(f"{a.zip_dir}/crs_results.zip", files)
    print("ZIPS:", f"{a.zip_dir}/crs_results.zip")


if __name__ == "__main__":
    main()