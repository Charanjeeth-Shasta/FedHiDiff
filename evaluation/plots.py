"""Figures + metric tables for a stage-2 run (reads log.jsonl and the final evaluation dict)."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ("dice", "iou", "precision", "recall")
COLORS = {"dice": "#1f77b4", "iou": "#2ca02c", "precision": "#ff7f0e", "recall": "#d62728"}


def read_log(path):
    return [json.loads(l) for l in open(path)]


def _save(fig, fig_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, name), dpi=140)
    plt.close(fig)


def loss_curves(recs, fig_dir):
    tr = [r for r in recs if r["type"] == "train"]
    if not tr:
        return
    names = sorted({k for r in tr for k in r["loss"]})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in names:
        pts = [(r["step"], r["loss"][n]) for r in tr if n in r["loss"]]
        ax[0].plot(*zip(*pts), label=n)
    ax[0].set(title="Training loss (EMA, MUTATION loss)", xlabel="optimizer step", ylabel="loss", yscale="log")
    ax[0].legend()
    ax[1].plot([r["step"] for r in tr], [r["lr"] for r in tr], color="k")
    ax[1].set(title="Learning rate", xlabel="optimizer step", ylabel="lr")
    _save(fig, fig_dir, "loss_and_lr.png")


def val_curves(recs, fig_dir):
    ev = [r for r in recs if r["type"] == "eval"]
    if not ev:
        return
    names = [k for k in ev[0]["metrics"] if k != "_score"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    axs = axs.ravel()
    steps = [r["step"] for r in ev]
    for ax, n in zip(axs, names):
        for m in METRICS:
            ax.plot(steps, [r["metrics"][n][m] for r in ev], marker="o", ms=3, label=m, color=COLORS[m])
        ax.set(title=f"{n} (validation monitor)", xlabel="optimizer step", ylim=(0, 1.02))
        ax.grid(alpha=.3)
    axs[0].legend()
    ax = axs[5]
    ax.plot(steps, [r["score"] for r in ev], marker="o", ms=3, label="score (mean Dice)")
    ax.plot(steps, [r["best"] for r in ev], ls="--", color="gray", label="best so far")
    for r in ev:
        if r["event"] in ("best", "best_raw"):
            ax.scatter(r["step"], r["score"], marker="*", s=120, color="gold", edgecolor="k", zorder=5)
        elif r["event"] == "rollback":
            ax.axvline(r["step"], color="red", ls=":", label="rollback")
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys())
    ax.set(title="Composite score, best (*) and rollbacks", xlabel="optimizer step")
    ax.grid(alpha=.3)
    for ax in axs[len(names):5]:
        ax.axis("off")
    _save(fig, fig_dir, "val_metrics_curves.png")


def final_bars(final, fig_dir):
    names = [k for k in final if k != "_score"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [3, 1.3]})
    x, w = np.arange(len(names)), 0.2
    for i, m in enumerate(METRICS):
        v = [final[n][m] for n in names]
        b = ax[0].bar(x + (i - 1.5) * w, v, w, label=m, color=COLORS[m])
        ax[0].bar_label(b, fmt="%.2f", fontsize=7)
    ax[0].set(xticks=x, xticklabels=names, ylim=(0, 1.08), title="Final validation metrics (best checkpoint)")
    ax[0].legend(ncol=4)
    hn = [n for n in names if final[n].get("hd95") is not None]
    if hn:
        b = ax[1].bar(hn, [final[n]["hd95"] for n in hn], color="#9467bd")
        ax[1].bar_label(b, fmt="%.1f", fontsize=8)
    ax[1].set(title="HD95 (px @512, binary datasets)")
    _save(fig, fig_dir, "final_metrics.png")


def synapse_organs(final, fig_dir):
    if "synapse" not in final:
        return
    pc = final["synapse"]["per_class"]
    fig, ax = plt.subplots(figsize=(10, 4))
    x, w = np.arange(len(pc)), 0.2
    for i, m in enumerate(METRICS):
        ax.bar(x + (i - 1.5) * w, [pc[k][m] for k in pc], w, label=m, color=COLORS[m])
    ax.set(xticks=x, xticklabels=list(pc), ylim=(0, 1.05), title="Synapse per-organ metrics")
    ax.legend(ncol=4)
    _save(fig, fig_dir, "synapse_per_organ.png")


def fg_share(final, fig_dir):
    names = [k for k in final if k != "_score"]
    M = np.array([final[n]["fg_share"] for n in names]) * 100
    fig, ax = plt.subplots(figsize=(11, 3.2))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set(xticks=range(M.shape[1]), yticks=range(len(names)), yticklabels=names,
           xlabel="predicted channel (free argmax)", title="Where GT-foreground pixels are predicted (%)")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 1:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w", fontsize=7)
    fig.colorbar(im)
    _save(fig, fig_dir, "channel_leakage.png")


def qualitative(samples, fig_dir):
    rows = [(n, s) for n, ss in samples.items() for s in ss]
    if not rows:
        return
    fig, axs = plt.subplots(len(rows), 3, figsize=(8, 2.6 * len(rows)), squeeze=False)
    for r, (n, s) in enumerate(rows):
        img = s["image"]
        img = img[0] if img.shape[0] == 1 else img.transpose(1, 2, 0)
        for c, (a, t) in enumerate([(img, "image"), (s["gt"], "ground truth"), (s["pred"], "prediction")]):
            axs[r, c].imshow(a, cmap="gray" if a.ndim == 2 and c == 0 else "tab20", vmin=0 if c else None,
                             vmax=12 if c else None, interpolation="nearest")
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(t)
        axs[r, 0].set_ylabel(f"{n}\n{s['case']}", fontsize=8)
    _save(fig, fig_dir, "qualitative.png")


def write_table(final, path):
    cols = ["dataset", "n", "dice", "dice_std", "iou", "precision", "recall", "hd95", "dice_free"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for n in [k for k in final if k != "_score"]:
            w.writerow([n] + [("" if final[n].get(c) is None else round(final[n][c], 4)) for c in cols[1:]])
        w.writerow(["mean_dice_over_datasets", "", round(final["_score"], 4)])


def make_all(out_dir, final, samples=None):
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "log.jsonl")):      # eval-only runs (frozen baseline) have no log
        recs = read_log(os.path.join(out_dir, "log.jsonl"))
        loss_curves(recs, fig_dir)
        val_curves(recs, fig_dir)
    final_bars(final, fig_dir)
    synapse_organs(final, fig_dir)
    fg_share(final, fig_dir)
    qualitative(samples or {}, fig_dir)
    write_table(final, os.path.join(out_dir, "metrics_table.csv"))