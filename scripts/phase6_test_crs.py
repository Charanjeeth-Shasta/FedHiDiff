"""Phase 6.1 CPU unit tests for the CRS modules (no GPU, no datasets). Prints PASS/FAIL per test."""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.getcwd())
from fedhidiff.crs import SIGNALS, CRSGate, KIDScorer, MorphScorer, RadiomicsExtractor, RadiomicsScorer
from fedhidiff.crs.kid import kid, poly_kernel
from fedhidiff.crs.pipeline import (CONDITIONS, agreement_dice, case_folds, case_split, corrupt_image, corrupt_mask,
                                    parse)
OK = True


def check(name, cond, info=""):
    global OK
    OK &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


def test_kid():
    rng = np.random.default_rng(0)
    X, Y0, Y1 = rng.normal(0, 1, (400, 32)), rng.normal(0, 1, (400, 32)), rng.normal(0.4, 1, (400, 32))
    k0, k1 = kid(X, Y0)[0], kid(X, Y1)[0]
    check("KID same dist ~ 0, shifted > 0", abs(k0) < 0.03 and k1 > 0.1 and k1 > 5 * abs(k0), f"{k0:.4f} vs {k1:.4f}")
    sc = KIDScorer().fit(X[:200])
    s_real, s_bad = sc.sample_scores(X[200:]), sc.sample_scores(Y1)
    auc = roc_auc_score(np.r_[np.zeros(200), np.ones(400)], np.r_[s_real, s_bad[:400]])
    # a centred polynomial-kernel witness is only weakly sensitive per sample to a mean shift (theory ~0.67);
    # KID is strong at SET level (checked above) -> the gate uses set-level KID + per-sample score
    check("per-sample KID score: weak-but-positive separation (expected ~0.67-0.7)", 0.6 < auc < 0.8, f"AUC {auc:.3f}")
    Z = sc._z(Y1)
    kzz = (np.sum(Z * Z, 1) / Z.shape[1] + 1) ** 3
    kzz_off = (poly_kernel(Z, Z).sum() - kzz.sum()) / (len(Z) * (len(Z) - 1))
    lhs = sc.sample_scores(Y1).mean() - (kzz.mean() - kzz_off)
    check("batch identity: mean sample score - within-set term == set KID", abs(lhs - sc.set_kid(Y1)) < 1e-8,
          f"{lhs:.6f} vs {sc.set_kid(Y1):.6f}")


def _img(rng, noise=0.0, gamma=1.0):
    base = 0.5 + 0.15 * gaussian_filter(rng.normal(0, 1, (96, 96)), 3) * 6
    img = np.clip(base, 0, 1) ** gamma + noise * rng.normal(0, 1, (96, 96))
    yy, xx = np.mgrid[:96, :96]
    cy, cx, r = rng.integers(30, 66, 2).tolist() + [int(rng.integers(10, 20))]
    return np.clip(img, 0, 1).astype(np.float32), ((yy - cy) ** 2 + (xx - cx) ** 2 < r * r).astype(np.int64)


def test_radiomics():
    for backend in ("auto", "skimage"):
        rng = np.random.default_rng(1)
        ex = RadiomicsExtractor(backend)
        ref = np.stack([ex(*_img(rng)) for _ in range(60)])
        clean = np.stack([ex(*_img(rng)) for _ in range(40)])
        noisy = np.stack([ex(*_img(rng, noise=0.25)) for _ in range(40)])
        sc = RadiomicsScorer().fit(ref)
        a, b = sc.score(clean), sc.score(noisy)
        auc = roc_auc_score(np.r_[np.zeros(40), np.ones(40)], np.r_[a, b])
        check(f"radiomics[{ex.backend}] {len(ex.names)} feats finite-ish, noisy > clean", auc > 0.9 and np.isfinite(a).all(),
              f"AUC {auc:.3f}, nan frac {np.isnan(ref).mean():.3f}")


def test_morph():
    rng = np.random.default_rng(2)
    ref = [_img(rng)[1] for _ in range(80)]
    sc = MorphScorer([1]).fit(ref)
    good = sc.score([_img(rng)[1] for _ in range(40)])
    frag = np.zeros((96, 96), np.int64)
    for _ in range(12):
        y, x = rng.integers(5, 90, 2)
        frag[y:y + 5, x:x + 5] = 1
    holed = ref[0].copy()
    holed[holed.shape[0] // 2 - 3:holed.shape[0] // 2 + 3, holed.shape[1] // 2 - 3:holed.shape[1] // 2 + 3] = 0
    empty = np.zeros((96, 96), np.int64)
    check("morph: real ~0, fragmented/empty > real", np.mean(good == 0) > 0.8 and sc.score_one(frag) > 1 and sc.score_one(empty) >= 1,
          f"real zero-rate {np.mean(good == 0):.2f}, frag {sc.score_one(frag):.2f}, empty {sc.score_one(empty):.2f}, holed {sc.score_one(holed):.2f}")


def test_gate():
    rng = np.random.default_rng(3)
    n = 20000
    null = {"kid": rng.lognormal(0, .5, n), "rad": rng.chisquare(3, n), "morph": (rng.random(n) < .1) * rng.random(n)}
    test = {"kid": rng.lognormal(0, .5, n), "rad": rng.chisquare(3, n), "morph": (rng.random(n) < .1) * rng.random(n)}
    g = CRSGate(alpha=0.05).fit(null)
    p_joint = g.accept(test).mean()
    naive = (test["kid"] <= np.quantile(null["kid"], .95)) & (test["rad"] <= np.quantile(null["rad"], .95))
    check("max-z gate: real pass-rate ~ 0.95 on held-out null", abs(p_joint - 0.95) < 0.01, f"{p_joint:.3f}")
    check("independent per-signal 95% thresholds pass only ~0.90 (2 sigs) -> joint calibration needed",
          abs(naive.mean() - 0.9025) < 0.01, f"{naive.mean():.3f}")
    shifted = {"kid": test["kid"] * 8, "rad": test["rad"], "morph": test["morph"]}
    check("gate rejects a shifted signal; single-signal ablation consistent",
          g.accept(shifted).mean() < 0.1 and g.accept(shifted, ("rad",)).mean() > 0.9, f"{g.accept(shifted).mean():.3f}")
    check("weighted-sum mode calibrated too", abs(g.accept(test, mode="wsum").mean() - 0.95) < 0.01,
          f"{g.accept(test, mode='wsum').mean():.3f}")

def test_pipeline():
    rng = np.random.default_rng(4)
    img, m = _img(rng)
    img3 = np.stack([img] * 3)
    n2, b2, g2 = (corrupt_image(k, 2, img3, rng) for k in ("noise", "blur", "gamma"))
    check("image failures: noise in [0,1] and larger change; blur smoother; gamma brighter",
          0 <= n2.min() and n2.max() <= 1 and np.abs(n2 - img3).mean() > 0.05 and np.abs(np.diff(b2, axis=2)).mean() < np.abs(np.diff(img3, axis=2)).mean()
          and g2.mean() > img3.mean(), f"d_noise {np.abs(n2 - img3).mean():.3f}")
    cen = lambda x: np.array(np.nonzero(x)).mean(1)
    sh = corrupt_mask("mask_shift", 2, m, rng, [1])
    other = np.zeros_like(m); other[5:15, 5:15] = 1
    dmg = corrupt_mask("mask_damage", 2, m, rng, [1])
    check("mask failures: shift moves ~25% of size; damage changes mask; shuffle returns the other mask",
          abs(np.linalg.norm(cen(sh) - cen(m)) - 0.25 * 96) < 8 and (dmg != m).sum() > 50
          and (corrupt_mask("pair_shuffle", 1, m, rng, [1], other_mask=other) == other).all(), "")
    a = np.zeros((20, 20), int); a[:10] = 1; b = np.zeros((20, 20), int); b[10:] = 1
    check("agreement dice: identical 1, disjoint 0, both empty 1",
          agreement_dice(a, a, [1]) == 1 and agreement_dice(a, b, [1]) == 0 and agreement_dice(a * 0, a * 0, [1]) == 1)
    keys = [f"c{i // 5}" for i in range(100)]
    r1, r2 = case_split(keys, .7, 0), case_split(keys, .7, 0)
    ref_k = {k for k, r in zip(keys, r1) if r}; cal_k = {k for k, r in zip(keys, r1) if not r}
    check("case_split: by case (no overlap), ~70/30, deterministic", not ref_k & cal_k and (r1 == r2).all()
          and abs(r1.mean() - .7) < .06 and len(CONDITIONS) == 11 and parse("noise_s2") == ("noise", 2), f"{r1.mean():.2f}")
    fo = case_folds(keys, 5, 0)
    per_fold = [{k for k, f in zip(keys, fo) if f == i} for i in range(5)]
    check("case_folds: every case in exactly one fold, balanced, deterministic",
          sum(len(x) for x in per_fold) == 20 and not any(per_fold[i] & per_fold[j] for i in range(5) for j in range(i))
          and (fo == case_folds(keys, 5, 0)).all() and set(len(x) for x in per_fold) == {4}, str([len(x) for x in per_fold]))

if __name__ == "__main__":
    test_kid()
    test_radiomics()
    test_morph()
    test_gate()
    test_pipeline()
    print("ALL PASS" if OK else "SOME FAILED")
    sys.exit(0 if OK else 1)