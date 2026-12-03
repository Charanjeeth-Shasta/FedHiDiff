"""Phase 5 report: Dice-vs-epsilon, noise/SNR diagnostics, membership-audit AUC-vs-epsilon, tables, zips.
  python scripts/phase5_report.py [--root /kaggle/working/outputs/fl_phase5]"""
import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.kaggle_io import pack

DS = ["drive", "chase_db1", "kvasir_seg", "cvc_clinicdb", "synapse"]
AUD = ["kvasir_seg", "cvc_clinicdb", "synapse"]
FAM = {"dp": "wide LoRA (3.2M params)", "dpr1": "rank-1 LoRA (~0.3M params)"}


def parse(tag):
    m = re.match(r"(dpr?1?)_fedbn_eps([\d.]+|inf)_", tag)
    return (m.group(1), float("inf") if m.group(2) == "inf" else float(m.group(2))) if m else (None, None)


def load(root):
    arms = {}
    for d in glob.glob(f"{root}/*/final_metrics.json"):
        tag = os.path.basename(os.path.dirname(d))
        fam, eps = parse(tag)
        lp = f"{root}/{tag}/log.jsonl"
        log = [json.loads(l) for l in open(lp)] if os.path.exists(lp) else []
        dps = [r["dp"] for r in log if "dp" in r]
        last = dps[-1] if dps else {}
        arms[tag] = {"fam": fam, "eps": eps, "f": json.load(open(d)), "log": log, "dps": dps,
                     "eps_ach": max([v["eps"] for v in last.values() if v.get("eps") is not None], default=float("inf")),
                     "sigma": {c: v["sigma"] for c, v in last.items()},
                     "audit": json.load(open(f"{root}/{tag}/audit_mia.json")) if os.path.exists(f"{root}/{tag}/audit_mia.json") else None}
    for d in glob.glob(f"{root}/*/audit_mia.json"):       # audits of non-DP states (no final_metrics here)
        tag = os.path.basename(os.path.dirname(d))
        if tag not in arms:
            arms[tag] = {"fam": None, "eps": None, "f": None, "log": [], "dps": [], "eps_ach": None, "sigma": {},
                         "audit": json.load(open(d))}
    return arms


def save(fig, d, n):
    fig.tight_layout(); fig.savefig(f"{d}/{n}", dpi=140); plt.close(fig)


def xpos(eps_list):
    fin = [e for e in eps_list if np.isfinite(e)]
    return {e: (e if np.isfinite(e) else (max(fin) * 4 if fin else 1.0)) for e in eps_list}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/working/outputs/fl_phase5")
    ap.add_argument("--zip_dir", default="/kaggle/working")
    a = ap.parse_args()
    arms = load(a.root)
    assert arms, f"nothing under {a.root}"
    out = f"{a.root}/_report"
    os.makedirs(out, exist_ok=True)
    dp = {t: v for t, v in arms.items() if v["fam"] and v["f"]}
    frozen = arms.get("frozen_norecal", {}).get("f")

    with open(f"{out}/dp_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "family", "eps_nominal", "eps_achieved_worst_client", "sigma_by_client", "mean_dice",
                    *[f"dice_{d}" for d in DS], "mean_iou", "mean_precision", "mean_recall", "clip_frac_last", "snr_last"])
        for t, v in sorted(dp.items(), key=lambda kv: (kv[1]["fam"], kv[1]["eps"])):
            s, last = v["f"]["summary"], (v["dps"][-1] if v["dps"] else {})
            cf = [x["clip_frac"] for x in last.values()]
            sn = [x["snr_mean"] for x in last.values() if x.get("snr_mean") is not None]
            w.writerow([t, v["fam"], v["eps"], round(v["eps_ach"], 2) if np.isfinite(v["eps_ach"]) else "inf",
                        json.dumps({c: round(x, 3) for c, x in v["sigma"].items()}), round(s["mean"], 4),
                        *[round(s[d]["dice"][0], 4) for d in DS],
                        *[round(float(np.mean([s[d][m][0] for d in DS])), 4) for m in ("iou", "precision", "recall")],
                        round(float(np.mean(cf)), 3) if cf else "", round(float(np.mean(sn)), 4) if sn else ""])

    if dp:
        eps_all = [v["eps_ach"] for v in dp.values()]
        xp = xpos(eps_all)
        fig, axs = plt.subplots(2, 3, figsize=(16, 8))
        axs = axs.ravel()
        for ax, key in zip(axs, ["mean"] + DS):
            for fam, lab in FAM.items():
                rows = sorted([(v["eps_ach"], v["f"]["summary"]["mean"] if key == "mean" else v["f"]["summary"][key]["dice"][0])
                               for v in dp.values() if v["fam"] == fam])
                if rows:
                    ax.plot([xp[e] for e, _ in rows], [y for _, y in rows], marker="o", label=lab)
            if frozen:
                ax.axhline(frozen["summary"]["mean"] if key == "mean" else frozen["summary"][key]["dice"][0],
                           color="gray", ls="--", label="frozen backbone (stage-2 BN)")
            ax.set(xscale="log", ylim=(0, 1), title=("mean Dice" if key == "mean" else key),
                   xlabel="achieved epsilon, worst client (rightmost = no noise)")
            ax.grid(alpha=.3)
        axs[0].legend(fontsize=7)
        save(fig, out, "dice_vs_epsilon.png")

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for fam, lab in FAM.items():
            rows = sorted([(v["eps_ach"], v) for v in dp.values() if v["fam"] == fam and np.isfinite(v["eps_ach"])], key=lambda r: r[0])
            if rows:
                ax[0].plot([r[0] for r in rows], [np.mean(list(r[1]["sigma"].values())) for r in rows], marker="o", label=lab)
                sn = [np.mean([x["snr_mean"] for x in r[1]["dps"][-1].values() if x.get("snr_mean") is not None]) for r in rows]
                ax[1].plot([r[0] for r in rows], sn, marker="o", label=lab)
        ax[0].set(xscale="log", xlabel="achieved epsilon", ylabel="noise multiplier sigma (mean over clients)", title="Noise level")
        ax[1].set(xscale="log", yscale="log", xlabel="achieved epsilon", ylabel="signal / noise norm (last round)", title="Per-step SNR")
        for x in ax:
            x.grid(alpha=.3); x.legend(fontsize=7)
        save(fig, out, "noise_and_snr.png")

    aud = {t: v["audit"] for t, v in arms.items() if v["audit"]}
    if aud:
        def label(t):
            fam, eps = parse(t)
            return t if fam is None else f"{fam} eps={'inf' if eps == float('inf') else int(eps)}"
        order = sorted(aud, key=lambda t: (parse(t)[0] or "zz", parse(t)[1] if parse(t)[1] is not None else 0))
        fig, axs = plt.subplots(1, len(AUD), figsize=(5.2 * len(AUD), 4.4), squeeze=False)
        with open(f"{out}/audit_table.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tag", "recal", "dataset", "auc", "ci_lo", "ci_hi", "frozen_auc", "delta_auc", "loss_member", "loss_non"])
            for ax, n in zip(axs.ravel(), AUD):
                for i, t in enumerate(order):
                    r = aud[t]["adapter"].get(n)
                    if not r:
                        continue
                    ax.errorbar(i, r["auc"], yerr=[[r["auc"] - r["ci"][0]], [r["ci"][1] - r["auc"]]], fmt="o", capsize=3)
                    fz = aud[t]["frozen"][n]["auc"]
                    ax.hlines(fz, i - .3, i + .3, color="gray", ls="--")
                    w.writerow([t, aud[t]["recal"], n, round(r["auc"], 4), round(r["ci"][0], 4), round(r["ci"][1], 4),
                                round(fz, 4), round(r["auc"] - fz, 4), round(r["loss_member"], 3), round(r["loss_non"], 3)])
                ax.axhline(.5, color="k", lw=.6)
                ax.set(xticks=range(len(order)), xticklabels=[label(t) for t in order], title=f"{n}: membership AUC (dashed: frozen reference)", ylim=(.3, .95))
                plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=7)
        save(fig, out, "audit_auc.png")

    small = [os.path.join(r, f) for r, _, fs in os.walk(a.root) for f in fs if f.endswith((".json", ".jsonl", ".csv", ".png"))]
    pack(f"{a.zip_dir}/phase5_results.zip", small)
    zips = [f"{a.zip_dir}/phase5_results.zip"]
    for t, v in dp.items():
        sp = f"{a.root}/{t}/state.pth"
        if os.path.exists(sp):
            zips.append(pack(f"{a.zip_dir}/phase5_{t}_states.zip", [sp], stored=True))
    if os.path.exists(f"{out}/dp_table.csv"):
        print(open(f"{out}/dp_table.csv").read())
    print("ZIPS:", *zips)


if __name__ == "__main__":
    main()