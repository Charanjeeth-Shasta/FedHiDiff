"""Phase 6.3: analysis of the CRS validation scores (CPU only, numpy/scipy).
Per dataset: AUROC (failure vs real, per signal / pairs / joint), gate false-reject and rejection rates,
paired Wilcoxon signed-rank (failure > real) with Holm correction, utility link (Spearman and AUROC of CRS
vs the agreement Dice of the critic). Writes <dir>/crs_summary.json.  --selftest runs on synthetic scores."""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

sys.path.insert(0, os.getcwd())
from fedhidiff.crs import SIGNALS, CRSGate
from fedhidiff.crs.pipeline import CONDITIONS

SETS = {"kid": (("kid",), "max"), "rad": (("rad",), "max"), "morph": (("morph",), "max"),
        "kid+rad": (("kid", "rad"), "max"), "kid+morph": (("kid", "morph"), "max"),
        "rad+morph": (("rad", "morph"), "max"), "crs_max": (SIGNALS, "max"), "crs_wsum": (SIGNALS, "wsum")}


def auc(neg, pos):
    """P(pos > neg), ties count 0.5."""
    r = rankdata(np.concatenate([neg, pos]))
    n, m = len(neg), len(pos)
    return float((r[n:].sum() - m * (m + 1) / 2) / (n * m))


def boot_ci(fn, n, B=300, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def wilcoxon_greater(a, b):
    d = np.asarray(a) - np.asarray(b)
    if not np.any(d != 0):
        return 1.0
    try:
        return float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def analyze(d, name, alpha):
    z, meta = np.load(f"{d}/{name}_scores.npz"), json.load(open(f"{d}/{name}_meta.json"))
    sc = lambda c: {k: z[f"{c}/{k}"] for k in SIGNALS}
    gate = CRSGate(alpha=alpha).fit(sc("calib"))
    real, conds = sc("real"), [c for c in CONDITIONS if f"{c}/kid" in z.files]
    n = len(real["kid"])
    comb = lambda s, k: gate.combined(s, *SETS[k])
    out = {"meta": meta, "tau_max": gate.tau(SIGNALS, "max"), "frr_real": {}, "conds": {}, "utility": {}}
    for k in SETS:
        out["frr_real"][k] = float(1 - gate.accept(real, *SETS[k]).mean())

    # ---- per condition: AUROC, rejection, paired Wilcoxon (family for Holm = all tests of this dataset) ----
    tests = []
    for c in conds:
        s, r = sc(c), {}
        r["auroc"] = {k: auc(comb(real, k), comb(s, k)) for k in SETS}
        r["auroc_ci_crs_max"] = boot_ci(lambda i: auc(comb(real, "crs_max")[i], comb(s, "crs_max")[i]), n)
        r["reject"] = {k: float(1 - gate.accept(s, *SETS[k]).mean()) for k in SETS}
        r["set_kid"] = meta["set_kid"][c][0]
        for k in ("kid", "rad", "morph", "crs_max"):
            tests.append((c, k, wilcoxon_greater(comb(s, k), comb(real, k))))
        out["conds"][c] = r
    adj = holm([t[2] for t in tests])
    for (c, k, p), pa in zip(tests, adj):
        out["conds"][c].setdefault("p_raw", {})[k] = p
        out["conds"][c].setdefault("p_holm", {})[k] = float(pa)

    # ---- utility link: CRS vs agreement Dice of the critic (cluster bootstrap over base samples) ----
    names = ["real"] + conds
    A = np.stack([z[f"{c}/agree"] for c in names])
    bad_thr = 0.5 * float(np.median(z["real/agree"]))
    for k in SETS:
        S = np.stack([comb(sc(c), k) for c in names])
        f_sp = lambda i, S=S: spearmanr(S[:, i].ravel(), A[:, i].ravel())[0]
        f_au = lambda i, S=S: auc(S[:, i][A[:, i] >= bad_thr], S[:, i][A[:, i] < bad_thr]) \
            if (A[:, i] < bad_thr).any() and (A[:, i] >= bad_thr).any() else np.nan
        out["utility"][k] = {"spearman": float(f_sp(np.arange(n))), "spearman_ci": boot_ci(f_sp, n),
                             "auroc_bad": float(f_au(np.arange(n))),
                             "auroc_bad_ci": [float(x) for x in boot_ci(lambda i: f_au(i), n)]}
    out["utility"]["bad_threshold"], out["utility"]["bad_fraction"] = bad_thr, float((A < bad_thr).mean())
    return out


def show(name, o):
    m = o["meta"]
    print(f"\n=== {name}  owner {m['owner']}  ref {m['n_ref']} ({m['n_cases_ref']} cases)  calib {m['n_calib']} "
          f"({m['n_cases_calib']} cases)  cand {m['n_cand']}  radiomics {m['radiomics_backend']}  tau_max {o['tau_max']:.2f}")
    print("real false-reject at alpha: " + "  ".join(f"{k} {v:.2f}" for k, v in o["frr_real"].items()))
    cols = list(SETS)
    print(f"{'AUROC (failure vs real)':<22}" + "".join(f"{k:>10}" for k in cols) + "   reject(crs_max)  holm p(crs_max)  set-KID")
    for c, r in o["conds"].items():
        print(f"{c:<22}" + "".join(f"{r['auroc'][k]:>10.3f}" for k in cols)
              + f"   {r['reject']['crs_max']:>14.2f}  {r['p_holm']['crs_max']:>14.4f}  {r['set_kid']:>7.3f}")
    print("utility link (agreement Dice of critic; bad = agree < "
          f"{o['utility']['bad_threshold']:.2f}, {o['utility']['bad_fraction'] * 100:.0f}% of pooled samples)")
    for k in cols:
        u = o["utility"][k]
        print(f"  {k:<10} Spearman {u['spearman']:+.3f} [{u['spearman_ci'][0]:+.3f},{u['spearman_ci'][1]:+.3f}]"
              f"   AUROC(bad) {u['auroc_bad']:.3f} [{u['auroc_bad_ci'][0]:.3f},{u['auroc_bad_ci'][1]:.3f}]")


def selftest(d):
    rng, n = np.random.default_rng(0), 120
    sig = lambda: {"kid": rng.lognormal(0, .4, n), "rad": rng.chisquare(3, n) / 3, "morph": (rng.random(n) < .05) * rng.random(n)}
    z = {f"calib/{k}": v for k, v in {**{k: np.r_[sig()[k], sig()[k]] for k in SIGNALS}}.items()}
    base = sig()
    agree = np.clip(rng.normal(.85, .05, n), 0, 1)
    z.update({f"real/{k}": v for k, v in base.items()}); z["real/agree"] = agree
    meta = {"dataset": "fake", "owner": "c0", "n_ref": 300, "n_calib": 240, "n_cases_ref": 30, "n_cases_calib": 12,
            "n_cand": n, "radiomics_backend": "fake", "set_kid": {"real": [0.0, 0.0]}}
    for c in CONDITIONS:
        s = {k: v.copy() for k, v in base.items()}
        if c.startswith(("noise", "blur", "gamma")):
            s["kid"] = base["kid"] * (3 if c.endswith("s2") else 1.5); s["rad"] = base["rad"] + 2
            a = agree - .3
        elif c.startswith("mask_damage"):
            s["morph"] = base["morph"] + 3; s["rad"] = base["rad"] + 1; a = agree - .2
        else:
            s["rad"] = base["rad"] + 2.5; a = agree - .5
        z.update({f"{c}/{k}": v for k, v in s.items()}); z[f"{c}/agree"] = np.clip(a, 0, 1)
        meta["set_kid"][c] = [0.1, 0.0]
    np.savez(f"{d}/fake_scores.npz", **z); json.dump(meta, open(f"{d}/fake_meta.json", "w"))
    o = analyze(d, "fake", 0.05)
    show("fake", o)
    ok = (o["conds"]["noise_s2"]["auroc"]["kid"] > .9 and o["conds"]["mask_damage_s2"]["auroc"]["morph"] > .9
          and o["conds"]["pair_shuffle_s1"]["auroc"]["rad"] > .9 and o["conds"]["noise_s2"]["auroc"]["morph"] < .6
          and o["conds"]["noise_s2"]["p_holm"]["morph"] == 1.0 and o["conds"]["noise_s2"]["p_holm"]["kid"] < .001
          and o["utility"]["rad"]["spearman"] < -.3 and o["utility"]["rad"]["auroc_bad"] > .7
          and abs(o["frr_real"]["crs_max"] - .05) < .05)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/kaggle/working/outputs/crs")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(tempfile.mkdtemp()) else 1)
    res = {}
    for f in sorted(os.listdir(a.dir)):
        if f.endswith("_scores.npz"):
            name = f[:-len("_scores.npz")]
            res[name] = analyze(a.dir, name, a.alpha)
            show(name, res[name])
    json.dump(res, open(f"{a.dir}/crs_summary.json", "w"), indent=1)