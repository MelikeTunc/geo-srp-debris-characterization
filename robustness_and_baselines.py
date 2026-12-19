#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baselines, representation ablation, robustness study, and confidence
intervals for the paper:

  "Physics-Informed Machine Learning for Geosynchronous Debris
   Attribution and Area-to-Mass Estimation"

This script reproduces the numbers added in revision:
  * Table (A/m baselines & ablation): dummy, single-feature, raw vs SRP
  * Robustness Fig. (noise sweep, sparsity sweep)
  * Wilson 95% confidence intervals for top-1 / top-5 attribution

It reuses the exact feature and model functions of the main pipeline
(space_debris_analysis.py), which must be in the same directory.

DATA: ESA Kelvins "Space Debris: the Origin" (Zenodo record 4986292).
      Provide the dataset folder (with sat/, deb_train/, labels_train.dat)
      via --data, or place space-debris-the-origin.zip next to this file.

USAGE:
      python robustness_and_baselines.py --data path/to/data
"""
import os, sys, glob, zipfile, argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold

import space_debris_analysis as S   # exact pipeline functions

AM = S.AM_CLIP
DEG = np.pi / 180.0

# The Sun-referenced decomposition lives in sun_frame.py so that this script,
# make_paper_figures.py and reproduce_all.py cannot drift apart. See the module
# docstring there for the derivation (paper Eqs. 10-12).
from sun_frame import (sun_longitude, sun_right_ascension, ecc_vector,
                       sun_frame_components, sun_frame_features,
                       inertial_matched_features, inertial_dispersion_features,
                       arc_span, analytical_am, FORCED_E_PER_AM)


def am_features_full(d, frame="ecliptic"):
    """14-component A/m descriptor: 10 scalar temporal + 4 Sun-frame (Eq. 15)."""
    return np.concatenate([S.am_features(d), sun_frame_features(d, frame=frame)])


# kept under its former name for readability of the ablation block below
vec_dispersion = inertial_dispersion_features


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def am_mae(tr_list, yam, est, seeds=5, feat=am_features_full):
    X = np.array([feat(d) for d in tr_list])
    yl = np.log10(yam)
    maes = []
    for s in range(seeds):
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            m = est(s)
            m.fit(X[a], yl[a])
            maes.append(np.mean(np.abs(np.clip(m.predict(X[b]), *AM) - yl[b])))
    return float(np.mean(maes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    args, _ = ap.parse_known_args()
    root = locate(args.data)
    sat = S.read_folder(root, "sat")
    tr = S.read_folder(root, "deb_train")
    lab = np.loadtxt(os.path.join(root, "labels_train.dat"))
    y = lab[:, 0].astype(int)
    yam = lab[:, 1]
    ylog = np.log10(yam)
    ctx = S.OriginContext(sat)
    dV = [S.orbital_vectors(d) for d in tr]

    # Every estimator factory takes the CV seed, so that the forest seed varies
    # with the split exactly as in the reported protocol.  Fixing the forest
    # seed instead shifts the ablation by ~0.002 in MAE.
    rf = lambda s=0: RandomForestRegressor(300, random_state=s, n_jobs=-1)
    dummy = lambda s=0: DummyRegressor(strategy="mean")
    linreg = lambda s=0: LinearRegression()

    # ---------------- A/m baselines & ablation ----------------
    Xsc = np.array([S.am_features(d) for d in tr])        # 10 scalar temporal
    Xsun = np.array([sun_frame_features(d) for d in tr])          # 4 Sun-frame
    Xin4 = np.array([inertial_matched_features(d) for d in tr])   # 4 MATCHED control
    Xvd = np.array([vec_dispersion(d) for d in tr])               # 4 inertial sd
    Xsp = np.array([arc_span(d) for d in tr])                     # 1 arc span
    Xfull = np.hstack([Xsc, Xsun])                                # 14, primary model

    def cv(Xmat, est):
        maes = []
        for s in range(5):
            for a, b in KFold(5, shuffle=True, random_state=s).split(Xmat):
                m = est(s); m.fit(Xmat[a], ylog[a])
                maes.append(np.mean(np.abs(np.clip(m.predict(Xmat[b]), *AM) - ylog[b])))
        return float(np.mean(maes))

    print("=== A/m baselines & ablation (5x5 CV, log10 MAE) ===")
    print(f"  Dummy (mean)                 {cv(Xsc, dummy):.3f}")
    print(f"  Linear, sigma_e only         {cv(Xsc[:, [3]], linreg):.3f}")
    print(f"  RF, instantaneous means      {cv(Xsc[:, [0, 1, 2, 9]], rf):.3f}")
    print(f"  RF, Delta_e only             {cv(Xsc[:, [5]], rf):.3f}")
    print(f"  RF, sigma_e only             {cv(Xsc[:, [3]], rf):.3f}")
    print(f"  RF, Sun-frame only (4)       {cv(Xsun, rf):.3f}")
    print(f"  RF, scalar temporal (10)     {cv(Xsc, rf):.3f}")
    print(f"  RF, scalar + inertial sd (14)   {cv(np.hstack([Xsc, Xvd]), rf):.3f}")
    print(f"  RF, scalar + inertial mean,sd (14) {cv(np.hstack([Xsc, Xin4]), rf):.3f}  <- MATCHED control")
    print(f"  RF, scalar + arc span (11)   {cv(np.hstack([Xsc, Xsp]), rf):.3f}")
    print(f"  RF, full descriptor (14)     {cv(Xfull, rf):.3f}   <- primary")
    _am = np.clip(Xsun[:, 0] / FORCED_E_PER_AM, 10 ** AM[0], 10 ** AM[1])
    print(f"  Analytical inversion, no fit {np.mean(np.abs(np.log10(_am) - ylog)):.3f}"
          f"   (Eq. 12 with the theoretical coefficient {FORCED_E_PER_AM:.5f})")

    # paired, per-seed test of the Sun-frame contribution
    try:
        from scipy.stats import wilcoxon
        per = {"sc": [], "full": []}
        for s in range(10):
            for key, Xm in (("sc", Xsc), ("full", Xfull)):
                e = []
                for a, b in KFold(5, shuffle=True, random_state=s).split(Xm):
                    m = rf(s); m.fit(Xm[a], ylog[a])
                    e.append(np.mean(np.abs(np.clip(m.predict(Xm[b]), *AM) - ylog[b])))
                per[key].append(np.mean(e))
        per["inert"] = []
        Xm = np.hstack([Xsc, Xin4])
        for s_ in range(10):
            e = []
            for a, b in KFold(5, shuffle=True, random_state=s_).split(Xm):
                m = rf(s_); m.fit(Xm[a], ylog[a])
                e.append(np.mean(np.abs(np.clip(m.predict(Xm[b]), *AM) - ylog[b])))
            per["inert"].append(np.mean(e))
        A, B = np.array(per["sc"]), np.array(per["full"])
        C = np.array(per["inert"])
        print(f"  inertial-matched -> +Sun-frame: {int((B < C).sum())}/10 seeds better, "
              f"gain {100*(1-B.mean()/C.mean()):.1f}%, p={wilcoxon(C, B).pvalue:.4f}")
        print(f"  scalar -> +Sun-frame: {int((B < A).sum())}/10 seeds better, "
              f"gain {100*(1-B.mean()/A.mean()):.1f}%, p={wilcoxon(A, B).pvalue:.4f}")
    except ImportError:
        print("  (scipy unavailable; paired test skipped)")

    # ------- physical validation of the Sun-frame decomposition (Fig. 4) -----
    # (a) rank correlation of the Sun-aligned component with the true ratio;
    # (b) phase sweep + per-object random phase, which must destroy the signal
    #     if (and only if) the correlation is due to the solar direction.
    try:
        from scipy.stats import spearmanr
        print("\n=== Sun-frame validation ===")
        print(f"  rho(mean e_par, log10 A/m) = {spearmanr(Xsun[:, 0], ylog).statistic:+.3f}")
        hh = np.array([ecc_vector(d)[0].mean() for d in tr])
        kk = np.array([ecc_vector(d)[1].mean() for d in tr])
        print(f"  rho(mean h, .)             = {spearmanr(hh, ylog).statistic:+.3f}")
        print(f"  rho(mean k, .)             = {spearmanr(kk, ylog).statistic:+.3f}")
        for deg in (0, 90, 180, 270):
            v = np.array([sun_frame_features(d, np.deg2rad(deg))[0] for d in tr])
            print(f"  phase {deg:3d} deg            = {spearmanr(v, ylog).statistic:+.3f}")
        rng = np.random.default_rng(0)
        rp = [abs(spearmanr(np.array([sun_frame_features(d, p)[0]
                                      for d, p in zip(tr, rng.uniform(0, 2*np.pi, len(tr)))]),
                            ylog).statistic) for _ in range(200)]
        print(f"  random per-object phase    : |rho| mean {np.mean(rp):.3f}, max {np.max(rp):.3f}")
    except ImportError:
        print("  (scipy unavailable; Sun-frame validation skipped)")

    # ---------------- Official Kelvins score + metric-matched variants ----------
    # G = (G1+1)(G2+1)-1 ; G1 = misattribution fraction ; G2 = linear-MSE of A/m.
    # G2 penalises squared error on the RAW ratio, while the primary model is
    # trained in log space: we therefore compare back-transforms and a
    # metric-matched (linear-target) forest.
    LO, HI = AM
    RLO, RHI = 10 ** LO, 10 ** HI
    N = len(yam)

    def oof_variants(seed):
        out = {k: np.zeros(N) for k in
               ["log_plain", "log_smear", "log_pertree", "linear"]}
        for a, b in KFold(5, shuffle=True, random_state=seed).split(Xfull):
            ml = rf(seed); ml.fit(Xfull[a], ylog[a])
            pl = np.clip(ml.predict(Xfull[b]), LO, HI)
            out["log_plain"][b] = 10 ** pl
            res = ylog[a] - np.clip(ml.predict(Xfull[a]), LO, HI)   # Duan smearing
            out["log_smear"][b] = np.clip((10 ** pl) * np.mean(10 ** res), RLO, RHI)
            pt = np.array([t.predict(Xfull[b]) for t in ml.estimators_])
            out["log_pertree"][b] = np.clip(
                np.mean(10 ** np.clip(pt, LO, HI), axis=0), RLO, RHI)
            mr = rf(seed); mr.fit(Xfull[a], yam[a])                  # metric-matched
            out["linear"][b] = np.clip(mr.predict(Xfull[b]), RLO, RHI)
        return out

    n_seeds = 10
    rows = {}
    for seed in range(n_seeds):
        for k, v in oof_variants(seed).items():
            rows.setdefault(k, []).append(
                (float(np.mean(np.abs(np.log10(v) - ylog))),
                 float(np.mean((yam - v) ** 2))))

    Fz = S.pair_matrix(tr, dV, ctx, enriched=True)
    top1 = np.mean([S.hybrid_cv(Fz, y, ctx, s)[0] / 100.0 for s in range(5)])
    G1 = 1 - top1
    Gscore = lambda g2, g1=G1: (g1 + 1) * (g2 + 1) - 1
    G2_dummy = float(np.mean((yam - yam.mean()) ** 2))

    print(f"\n=== Official Kelvins score  G=(G1+1)(G2+1)-1 (lower=better), G1={G1:.3f} ===")
    print(f"  {'mean-ratio baseline':30s} log10MAE=  n/a   G2={G2_dummy:6.1f}  G={Gscore(G2_dummy):6.1f}")
    for k in ["log_plain", "log_smear", "log_pertree", "linear"]:
        arr = np.array(rows[k])
        print(f"  {k:30s} log10MAE={arr[:,0].mean():.3f}  "
              f"G2={arr[:,1].mean():6.2f} (sd {arr[:,1].std(ddof=1):.2f})  "
              f"G={Gscore(arr[:,1].mean()):6.2f}")

    # paired comparison against the log-trained model (same folds per seed)
    try:
        from scipy.stats import wilcoxon
        base = np.array(rows["log_plain"])[:, 1]
        for k in ["log_smear", "log_pertree", "linear"]:
            v = np.array(rows[k])[:, 1]
            print(f"  paired Wilcoxon log_plain vs {k:12s}: "
                  f"better in {int((v < base).sum())}/{n_seeds} seeds, "
                  f"mean dG2={100*np.mean((base-v)/base):4.1f}%, "
                  f"p={wilcoxon(base, v).pvalue:.4f}")
    except ImportError:
        print("  (scipy unavailable; paired tests skipped)")

    # ---------------- Attribution Wilson CIs ----------------
    print("\n=== Attribution top-1/top-5 with Wilson 95% CI (n=100) ===")
    for seed in range(3):
        _, _, pred, ranks = S.hybrid_cv(Fz, y, ctx, seed)
        k1, k5 = int(np.sum(ranks == 1)), int(np.sum(ranks <= 5))
        p1, l1, u1 = wilson(k1, 100)
        p5, l5, u5 = wilson(k5, 100)
        print(f"  seed {seed}: top-1 {p1:.0f}% [{l1:.0f},{u1:.0f}]  "
              f"top-5 {p5:.0f}% [{l5:.0f},{u5:.0f}]")

    # ---------------- Robustness: noise ----------------
    SIG = {1: 1.0, 2: 1e-4, 3: 1e-3, 4: 1e-3, 5: 1e-3, 6: 1e-3}

    def add_noise(scale, seed=7):
        rng = np.random.default_rng(seed)
        out = []
        for d in tr:
            dd = d.copy()
            for c, sg in SIG.items():
                dd[:, c] += rng.normal(0, scale * sg, size=dd.shape[0])
            dd[:, 2] = np.clip(dd[:, 2], 1e-6, None)
            out.append(dd)
        return out

    def attrib(tr_list, seeds=3):
        dv = [S.orbital_vectors(d) for d in tr_list]
        Fz_ = S.pair_matrix(tr_list, dv, ctx, enriched=True)
        arr = np.array([S.hybrid_cv(Fz_, y, ctx, s)[:2] for s in range(seeds)])
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())

    print("\n=== Robustness: observation noise ===")
    for L in [0, 1, 3, 10]:
        trn = tr if L == 0 else add_noise(L)
        mae = am_mae(trn, yam, rf, seeds=3)
        t1, t5 = attrib(trn)
        print(f"  noise x{L:<2d}  A/m MAE={mae:.3f}  top-1={t1:.1f}  top-5={t5:.1f}")

    # ---------------- Robustness: sparsity ----------------
    def subsample(k, seed=11):
        rng = np.random.default_rng(seed)
        out = []
        for d in tr:
            n = len(d)
            out.append(d.copy() if n <= k else d[np.sort(rng.choice(n, k, replace=False))].copy())
        return out

    print("\n=== Robustness: observations per fragment (arc SPAN preserved) ===")
    for k in [2, 3, 5, 8]:
        trk = subsample(k)
        span = np.mean([d[:, 0].max() - d[:, 0].min() for d in trk])
        mae = am_mae(trk, yam, rf, seeds=3)
        t1, t5 = attrib(trk)
        print(f"  n_obs={k}  span={span:5.0f}d  A/m MAE={mae:.3f}  "
              f"top-1={t1:.1f}  top-5={t5:.1f}")

    # ------------- Robustness: arc SPAN truncation (count vs span) ----------
    # Subsampling keeps the baseline while thinning it; truncation shortens the
    # baseline itself.  Comparing the two at matched observation counts shows
    # that the span, not the sampling density, is what limits A/m recovery.
    def truncate(frac):
        out = []
        for d in tr:
            t0 = d[0, 0]
            tend = t0 + frac * (d[:, 0].max() - t0)
            m = d[:, 0] <= tend + 1e-9
            out.append(d[m].copy() if m.sum() >= 1 else d[:1].copy())
        return out

    print("\n=== Robustness: arc span truncation ===")
    for f in [0.25, 0.50, 0.75, 1.00]:
        trf = truncate(f)
        span = np.mean([d[:, 0].max() - d[:, 0].min() for d in trf])
        nobs = np.mean([len(d) for d in trf])
        mae = am_mae(trf, yam, rf, seeds=3)
        print(f"  span frac={f:.2f}  n_obs={nobs:4.1f}  span={span:5.0f}d  "
              f"A/m MAE={mae:.3f}")


if __name__ == "__main__":
    main()
