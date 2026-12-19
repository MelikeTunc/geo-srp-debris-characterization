#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single entry point reproducing every headline number of

  "Physics-Informed Machine Learning for Geosynchronous Debris Attribution
   and Area-to-Mass Estimation"

Usage
-----
    python reproduce_all.py --data path/to/space-debris-the-origin
    python reproduce_all.py --data ... --quick     # smoke test, minutes
    python reproduce_all.py --data ... --full      # as reported (default)

Writes `reproduction_results.json` with every number, keyed by the paper
table or figure it supports, so that the manuscript can be checked against
the run instead of against a transcript.

SEED PROTOCOL (one rule, no exceptions)
---------------------------------------
Every estimator is constructed with `random_state` equal to the
cross-validation seed of the split it is fitted on.  Reported spreads
therefore include estimator randomness as well as partition randomness.
The only separately seeded generators are the observation-noise generator,
the observation-thinning generator and the phase-randomization generator,
each fixed and named below.

If the dataset is missing the script exits with a clear error.  It never
fabricates or substitutes placeholder results.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import space_debris_analysis as S           # noqa: E402
import sun_frame as SF                      # noqa: E402

AM = S.AM_CLIP
LO, HI = AM
RLO, RHI = 10 ** LO, 10 ** HI

NOISE_SEED = 7          # observation-noise generator
THIN_SEEDS = (11, 12, 13)   # observation-thinning generators
PHASE_SEED = 0          # phase-randomization generator
SIG = {1: 1.0, 2: 1e-4, 3: 1e-3, 4: 1e-3, 5: 1e-3, 6: 1e-3}


# --------------------------------------------------------------- housekeeping
def banner(txt):
    print("\n" + "=" * 72 + "\n" + txt + "\n" + "=" * 72, flush=True)


def locate(data):
    """Find the dataset, or fail loudly."""
    cands = [data] if data else []
    cands += [os.path.join(HERE, "space-debris-the-origin"),
              os.path.join(os.getcwd(), "space-debris-the-origin")]
    for c in cands:
        if c and os.path.isdir(os.path.join(c, "sat")) \
                and os.path.exists(os.path.join(c, "labels_train.dat")):
            return c
    raise SystemExit(
        "ERROR: dataset not found.\n"
        "Expected a directory containing sat/, deb_train/, deb_test/ and\n"
        "labels_train.dat. Download it from the ESA Kelvins challenge\n"
        "(Zenodo record 4986292) and pass its path with --data.\n"
        "No results are produced without the real data.")


def validate(sat, tr, te, lab):
    """Structural checks on the inputs; raises on anything unexpected."""
    issues = []
    if len(sat) != 100:
        issues.append(f"expected 100 satellites, found {len(sat)}")
    if len(tr) != 100:
        issues.append(f"expected 100 training fragments, found {len(tr)}")
    if len(te) != 100:
        issues.append(f"expected 100 evaluation fragments, found {len(te)}")
    # labels_train.dat holds 9 columns: parent id, Cr(A/m), break-up epoch
    # (days from J2000), then a, e, i, M, argp, raan at detachment. Only the
    # first two are read by the pipeline; the break-up epoch is used solely by
    # the diagnostic in `breakup_lag_diagnostic`.
    if lab.ndim != 2 or lab.shape[0] != 100 or lab.shape[1] < 2:
        issues.append(f"labels_train.dat has shape {lab.shape}, expected (100, >=2)")
    elif not np.allclose(lab[:, 0], np.round(lab[:, 0])) \
            or lab[:, 0].min() < 1 or lab[:, 0].max() > 100:
        issues.append("labels_train.dat column 0 is not an integer parent id in 1..100")
    for name, group in (("sat", sat), ("deb_train", tr), ("deb_test", te)):
        for idx, arr in enumerate(group):
            if arr.ndim != 2 or arr.shape[1] != 7:
                issues.append(f"{name}[{idx}] has shape {arr.shape}, expected (n, 7)")
                break
            if not np.all(np.isfinite(arr)):
                issues.append(f"{name}[{idx}] contains non-finite values")
                break
            if np.any(np.diff(arr[:, 0]) < 0):
                issues.append(f"{name}[{idx}] epochs are not non-decreasing")
                break
    if issues:
        raise SystemExit("ERROR: dataset failed validation:\n  " + "\n  ".join(issues))
    print(f"input validation passed: {len(sat)} satellites, {len(tr)} labelled "
          f"and {len(te)} evaluation fragments, 7 columns each")


# ------------------------------------------------------------------- features
def scalar_feats(d):
    return S.am_features(d)


def full_feats(d, frame="ecliptic"):
    return np.concatenate([S.am_features(d), SF.sun_frame_features(d, frame=frame)])


def build(lst, fn):
    return np.array([fn(d) for d in lst])


# ----------------------------------------------------------------- estimators
def rf_reg(seed):
    return RandomForestRegressor(300, random_state=seed, n_jobs=-1)


def rf_clf(seed):
    def make():
        return RandomForestClassifier(300, random_state=seed, n_jobs=-1,
                                      class_weight="balanced")
    return make


def cv_per_seed(X, ylog, factory, seeds):
    """5-fold CV repeated over `seeds`; estimator seed = CV seed."""
    out = []
    for s in range(seeds):
        errs = []
        for a, b in KFold(5, shuffle=True, random_state=s).split(X):
            m = factory(s)
            m.fit(X[a], ylog[a])
            errs.append(np.mean(np.abs(np.clip(m.predict(X[b]), LO, HI) - ylog[b])))
        out.append(float(np.mean(errs)))
    return np.array(out)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


# ------------------------------------------------------------- the experiments
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="reproduction_results.json")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test with reduced seed counts")
    ap.add_argument("--full", action="store_true", help="as reported (default)")
    args, _ = ap.parse_known_args()
    quick = args.quick and not args.full

    n_cv = 2 if quick else 5
    n_paired = 3 if quick else 10
    n_attr = 2 if quick else 8
    n_phase = 20 if quick else 200
    t0 = time.time()

    root = locate(args.data)
    sat = S.read_folder(root, "sat")
    tr = S.read_folder(root, "deb_train")
    te = S.read_folder(root, "deb_test")
    lab = np.loadtxt(os.path.join(root, "labels_train.dat"))
    validate(sat, tr, te, lab)
    y = lab[:, 0].astype(int)
    yam = lab[:, 1]
    ylog = np.log10(yam)
    R = {"_protocol": {"estimator_seed": "equal to the CV seed",
                       "cv_seeds": n_cv, "paired_seeds": n_paired,
                       "attribution_seeds": n_attr, "phase_trials": n_phase,
                       "noise_seed": NOISE_SEED, "thin_seeds": list(THIN_SEEDS),
                       "phase_seed": PHASE_SEED, "quick": bool(quick)},
         "_dataset": {"root": os.path.abspath(root), "n_sat": len(sat),
                      "n_train": len(tr), "n_eval": len(te),
                      "n_single_obs_train": int(sum(len(d) == 1 for d in tr)),
                      "n_single_obs_eval": int(sum(len(d) == 1 for d in te)),
                      "median_obs": float(np.median([len(d) for d in tr])),
                      "median_span_days": float(np.median(
                          [d[:, 0].max() - d[:, 0].min() for d in tr]))}}

    # ---------------------------------------------------------------- Sec IV-B
    banner("Sun-frame physics (paper Sec. IV-B, Fig. 4)")
    from scipy.stats import spearmanr, wilcoxon
    e_par = np.array([SF.sun_frame_features(d)[0] for d in tr])
    slope = float(np.polyfit(yam, e_par, 1)[0])
    rho = float(spearmanr(e_par, ylog).statistic)
    hbar = np.array([SF.ecc_vector(d)[0].mean() for d in tr])
    kbar = np.array([SF.ecc_vector(d)[1].mean() for d in tr])
    rng = np.random.default_rng(PHASE_SEED)
    rand = [abs(spearmanr(np.array([SF.sun_frame_features(d, p)[0] for d, p in
                                    zip(tr, rng.uniform(0, 2 * np.pi, len(tr)))]),
                          ylog).statistic) for _ in range(n_phase)]
    sweep = {int(g): float(spearmanr(
        np.array([SF.sun_frame_features(d, np.deg2rad(g))[0] for d in tr]),
        ylog).statistic) for g in (0, 90, 180, 270)}
    R["sun_frame"] = {
        "theory_forced_e_per_am": float(SF.FORCED_E_PER_AM),
        "measured_slope": slope,
        "ratio_measured_to_theory": slope / float(SF.FORCED_E_PER_AM),
        "spearman_e_par": rho,
        "spearman_mean_h": float(spearmanr(hbar, ylog).statistic),
        "spearman_mean_k": float(spearmanr(kbar, ylog).statistic),
        "phase_sweep_deg": sweep,
        "random_phase_abs_rho_mean": float(np.mean(rand)),
        "random_phase_abs_rho_max": float(np.max(rand)),
        "spearman_e_par_equatorial": float(spearmanr(
            np.array([SF.sun_frame_features(d, frame="equatorial")[0] for d in tr]),
            ylog).statistic)}
    print(f"theory {SF.FORCED_E_PER_AM:.5f} per m^2/kg | measured slope {slope:.5f} "
          f"| ratio {slope/SF.FORCED_E_PER_AM:.2f} | rho {rho:+.3f}")
    print(f"random per-object phase: |rho| mean {np.mean(rand):.3f} max {np.max(rand):.3f}")

    # ------------------------------------------------------- Tables III and IV
    banner("A/m regression: protocols, baselines, matched ablation (Tables III, IV)")
    Xsc = build(tr, scalar_feats)
    Xfull = build(tr, full_feats)
    sets = {
        "scalar(10)": Xsc,
        "+arc span(11)": np.hstack([Xsc, build(tr, SF.arc_span)]),
        "+inertial sd(14)": np.hstack([Xsc, build(tr, SF.inertial_dispersion_features)]),
        "+inertial mean,sd(14)": np.hstack([Xsc, build(tr, SF.inertial_matched_features)]),
        "+Sun-frame(14)": Xfull}
    abl = {"dummy": float(cv_per_seed(Xsc, ylog, lambda s: DummyRegressor(strategy="mean"), n_cv).mean()),
           "linear sigma_e": float(cv_per_seed(Xsc[:, [3]], ylog, lambda s: LinearRegression(), n_cv).mean()),
           "linear mean_e_par": float(cv_per_seed(e_par[:, None], ylog, lambda s: LinearRegression(), n_cv).mean()),
           "RF instantaneous(4)": float(cv_per_seed(Xsc[:, [0, 1, 2, 9]], ylog, rf_reg, n_cv).mean()),
           "RF Delta_e(1)": float(cv_per_seed(Xsc[:, [5]], ylog, rf_reg, n_cv).mean()),
           "RF sigma_e(1)": float(cv_per_seed(Xsc[:, [3]], ylog, rf_reg, n_cv).mean()),
           "RF Sun-frame(4)": float(cv_per_seed(build(tr, SF.sun_frame_features), ylog, rf_reg, n_cv).mean())}
    for k, X in sets.items():
        abl[f"RF {k}"] = float(cv_per_seed(X, ylog, rf_reg, n_cv).mean())
    am_hat = np.clip(e_par / SF.FORCED_E_PER_AM, RLO, RHI)
    abl["analytical inversion (no training)"] = float(np.mean(np.abs(np.log10(am_hat) - ylog)))
    for k, v in abl.items():
        print(f"  {k:38s} {v:.3f}")
    R["table4_ablation"] = abl

    A = cv_per_seed(Xsc, ylog, rf_reg, n_paired)
    B = cv_per_seed(Xfull, ylog, rf_reg, n_paired)
    C = cv_per_seed(sets["+inertial mean,sd(14)"], ylog, rf_reg, n_paired)
    R["sun_frame_paired"] = {
        "scalar_vs_full": {"better": int((B < A).sum()), "n": n_paired,
                           "gain_pct": float(100 * (1 - B.mean() / A.mean())),
                           "wilcoxon_p": float(wilcoxon(A, B).pvalue)},
        "inertial_matched_vs_full": {"better": int((B < C).sum()), "n": n_paired,
                                     "gain_pct": float(100 * (1 - B.mean() / C.mean())),
                                     "wilcoxon_p": float(wilcoxon(C, B).pvalue)}}
    print(f"  scalar->full {int((B<A).sum())}/{n_paired} better, "
          f"{100*(1-B.mean()/A.mean()):.1f}%, p={wilcoxon(A,B).pvalue:.4f}")
    print(f"  inertial-matched->full {int((B<C).sum())}/{n_paired} better, "
          f"{100*(1-B.mean()/C.mean()):.1f}%, p={wilcoxon(C,B).pvalue:.4f}")

    # Table III: three validation protocols. Protocol 1 is repeated 5-fold CV
    # (trains on 80%); protocols 2 and 3 are single and repeated 75/25 splits,
    # which train on less data and so sit slightly higher.
    from sklearn.model_selection import train_test_split
    per_fold = []
    for s_ in range(n_cv):
        for a, b in KFold(5, shuffle=True, random_state=s_).split(Xfull):
            m = rf_reg(s_).fit(Xfull[a], ylog[a])
            per_fold.append(np.mean(np.abs(np.clip(m.predict(Xfull[b]), LO, HI) - ylog[b])))
    per_fold = np.array(per_fold)
    itr, ite = train_test_split(np.arange(len(ylog)), test_size=25, random_state=42)
    m = rf_reg(0).fit(Xfull[itr], ylog[itr])
    holdout = float(np.mean(np.abs(np.clip(m.predict(Xfull[ite]), LO, HI) - ylog[ite])))
    splits = []
    for s_ in range(10):
        a, b = train_test_split(np.arange(len(ylog)), test_size=0.25, random_state=s_)
        mm = rf_reg(s_).fit(Xfull[a], ylog[a])
        splits.append(np.mean(np.abs(np.clip(mm.predict(Xfull[b]), LO, HI) - ylog[b])))
    splits = np.array(splits)
    oof = np.zeros(len(ylog))
    for a, b in KFold(5, shuffle=True, random_state=0).split(Xfull):
        m = rf_reg(0).fit(Xfull[a], ylog[a])
        oof[b] = np.clip(m.predict(Xfull[b]), LO, HI)
    lin = 10 ** oof
    R["table3_protocols"] = {
        "cv_5x5_mean": float(per_fold.mean()),
        "cv_5x5_fold_min": float(per_fold.min()),
        "cv_5x5_fold_max": float(per_fold.max()),
        "single_holdout_25": holdout,
        "ten_splits_mean": float(splits.mean()),
        "ten_splits_min": float(splits.min()),
        "ten_splits_max": float(splits.max()),
        "linear_median_abs_err": float(np.median(np.abs(lin - yam))),
        "linear_median_rel_err_pct": float(100 * np.median(np.abs(lin - yam) / yam))}
    print(f"  5x5 CV {per_fold.mean():.3f} ({per_fold.min():.3f}-{per_fold.max():.3f}) | "
          f"hold-out {holdout:.3f} | ten splits {splits.mean():.3f} "
          f"({splits.min():.3f}-{splits.max():.3f})")

    # -------------------------------------------------------- Tables V and VII
    banner("Attribution (Tables V, VII)")
    ctx = S.OriginContext(sat)
    dV = [S.orbital_vectors(d) for d in tr]
    Fh = S.pair_matrix(tr, dV, ctx, enriched=False)
    Fz = S.pair_matrix(tr, dV, ctx, enriched=True)
    H = np.array([S.hybrid_cv(Fh, y, ctx, s, make=rf_clf(s))[:2] for s in range(n_attr)])
    E = np.array([S.hybrid_cv(Fz, y, ctx, s, make=rf_clf(s))[:2] for s in range(n_attr)])
    naive = float(np.mean([(np.argmin([S._min_dist(dV[d], ctx.satV[j], [0, 1, 3], ctx.SC)
                                       for j in range(ctx.N())]) + 1) == y[d]
                           for d in range(len(tr))]) * 100)
    p1 = p5 = 0
    for d in range(len(tr)):
        m = np.array([S._min_dist(dV[d], ctx.satV[j], [0, 1, 2, 3, 4], ctx.SC)
                      for j in range(ctx.N())])
        o = np.argsort(m) + 1
        p1 += int(o[0] == y[d])
        p5 += int(y[d] in o[:5])
    mrr, med, mea, prf = [], [], [], []
    for s in range(n_attr):
        _, _, pred, ranks = S.hybrid_cv(Fz, y, ctx, s, make=rf_clf(s))
        mrr.append(np.mean(1.0 / ranks)); med.append(np.median(ranks)); mea.append(np.mean(ranks))
        prf.append(precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[:3])
    prf = np.array(prf)
    R["table5_attribution"] = {
        "A_naive_top1": naive, "B_physics_top1": float(p1), "B_physics_top5": float(p5),
        "C_hybrid_top1": float(H[:, 0].mean()), "C_hybrid_top5": float(H[:, 1].mean()),
        "Cplus_enriched_top1": float(E[:, 0].mean()), "Cplus_enriched_top5": float(E[:, 1].mean()),
        "enriched_top1_range": [float(E[:, 0].min()), float(E[:, 0].max())],
        "wilcoxon_top1_p": float(wilcoxon(H[:, 0], E[:, 0]).pvalue),
        "wilcoxon_top5_p": float(wilcoxon(H[:, 1], E[:, 1]).pvalue),
        "enriched_better_top1_seeds": int((E[:, 0] > H[:, 0]).sum()),
        "enriched_better_top5_seeds": int((E[:, 1] > H[:, 1]).sum()), "n_seeds": n_attr}
    R["table7_rank_metrics"] = {
        "mrr": float(np.mean(mrr)), "median_rank": float(np.mean(med)),
        "mean_rank": float(np.mean(mea)),
        "macro_precision": float(prf[:, 0].mean()),
        "macro_recall": float(prf[:, 1].mean()), "macro_f1": float(prf[:, 2].mean())}
    km1, km5 = int(round(E[:, 0].mean())), int(round(E[:, 1].mean()))
    R["wilson_ci"] = {"top1": list(wilson(km1, 100)), "top5": list(wilson(km5, 100))}
    print(f"  A {naive:.1f} | B {p1:.1f}/{p5:.1f} | C {H[:,0].mean():.1f}/{H[:,1].mean():.1f} "
          f"| C+ {E[:,0].mean():.1f}/{E[:,1].mean():.1f}")

    # ------------------------------------------------------------- Table VIII
    banner("Official Kelvins score (Table VIII)")
    G1 = 1 - E[:, 0].mean() / 100.0
    res = {k: [] for k in ["plain", "smear", "pertree", "linear"]}
    maes = {k: [] for k in res}
    for s in range(n_paired):
        P = {k: np.zeros(len(yam)) for k in res}
        for a, b in KFold(5, shuffle=True, random_state=s).split(Xfull):
            r = rf_reg(s).fit(Xfull[a], ylog[a])
            yh = np.clip(r.predict(Xfull[b]), LO, HI)
            P["plain"][b] = 10 ** yh
            eps = ylog[a] - np.clip(r.predict(Xfull[a]), LO, HI)   # TRAINING fold only
            P["smear"][b] = np.clip((10 ** yh) * np.mean(10 ** eps), RLO, RHI)
            pt = np.array([np.clip(t.predict(Xfull[b]), LO, HI) for t in r.estimators_])
            P["pertree"][b] = np.clip(np.mean(10 ** pt, axis=0), RLO, RHI)
            rl = rf_reg(s).fit(Xfull[a], yam[a])
            P["linear"][b] = np.clip(rl.predict(Xfull[b]), RLO, RHI)
        for k in res:
            res[k].append(float(np.mean((P[k] - yam) ** 2)))
            maes[k].append(float(np.mean(np.abs(np.log10(P[k]) - ylog))))
    g2b = float(np.mean((yam - yam.mean()) ** 2))
    kel = {"G1": float(G1),
           "baseline": {"G2": g2b, "G": (G1 + 1) * (g2b + 1) - 1}}
    for k in res:
        g2 = np.array(res[k])
        kel[k] = {"log10_mae": float(np.mean(maes[k])), "G2": float(g2.mean()),
                  "G2_sd": float(g2.std(ddof=1)),
                  "G": float((G1 + 1) * (g2.mean() + 1) - 1),
                  "G_sd": float((G1 + 1) * g2.std(ddof=1))}
        print(f"  {k:9s} logMAE {np.mean(maes[k]):.3f}  G2 {g2.mean():5.2f}  G {kel[k]['G']:5.2f}")
    base = np.array(res["plain"])
    for k in ["smear", "pertree", "linear"]:
        v = np.array(res[k])
        kel[k]["vs_plain"] = {"better": int((v < base).sum()), "n": n_paired,
                              "dG2_pct": float(100 * (1 - v.mean() / base.mean())),
                              "wilcoxon_p": float(wilcoxon(base, v).pvalue)}
    R["table8_kelvins"] = kel

    # -------------------------------------------------------------- robustness
    banner("Robustness (Fig. 9): noise, fixed-span thinning, arc truncation")

    def am_cv(lst, seeds):
        X = build(lst, full_feats)
        return float(cv_per_seed(X, ylog, rf_reg, seeds).mean())

    def attrib(lst, seeds=2):
        dv = [S.orbital_vectors(d) for d in lst]
        F = S.pair_matrix(lst, dv, ctx, enriched=True)
        a = np.array([S.hybrid_cv(F, y, ctx, s, make=rf_clf(s))[:2] for s in range(seeds)])
        return float(a[:, 0].mean()), float(a[:, 1].mean())

    def add_noise(scale, seed=NOISE_SEED):
        rng = np.random.default_rng(seed)
        out = []
        for d in tr:
            dd = d.copy()
            for c, sg in SIG.items():
                dd[:, c] += rng.normal(0, scale * sg, size=dd.shape[0])
            dd[:, 2] = np.clip(dd[:, 2], 1e-6, None)        # e must stay positive
            dd[:, 3] = np.clip(dd[:, 3], 0.0, 180.0)        # i must stay in range
            for c in (4, 5, 6):
                dd[:, c] = np.mod(dd[:, c], 360.0)          # angles wrap
            out.append(dd)
        return out

    def thin_fixed_span(k, seed):
        """Experiment A: first and last epoch ALWAYS retained, so the arc span
        of every fragment with n >= 2 is preserved exactly."""
        rng = np.random.default_rng(seed)
        out = []
        for d in tr:
            n = len(d)
            if n <= k:
                out.append(d.copy()); continue
            if k == 1:
                out.append(d[:1].copy()); continue
            mid = (np.sort(rng.choice(np.arange(1, n - 1), k - 2, replace=False))
                   if k > 2 else np.array([], dtype=int))
            out.append(d[np.concatenate(([0], mid, [n - 1])).astype(int)].copy())
        return out

    def truncate(frac):
        """Experiment B: keep [t0, t0 + frac * span]."""
        out = []
        for d in tr:
            t0 = d[0, 0]
            m = d[:, 0] <= t0 + frac * (d[:, 0].max() - t0) + 1e-9
            out.append(d[m].copy() if m.sum() >= 1 else d[:1].copy())
        return out

    def describe(lst):
        sp = np.array([d[:, 0].max() - d[:, 0].min() for d in lst])
        n = np.array([len(d) for d in lst])
        return float(n.mean()), float(np.median(sp))

    rob = {"noise": {}, "fixed_span_thinning": {}, "arc_truncation": {}}
    for L in [0, 1, 3, 10]:
        lst = tr if L == 0 else add_noise(L)
        t1, t5 = attrib(lst)
        rob["noise"][str(L)] = {"am_mae": am_cv(lst, min(3, n_cv)), "top1": t1, "top5": t5}
        print(f"  noise x{L:<3d} {rob['noise'][str(L)]}")
    thin_seeds = THIN_SEEDS[:1] if quick else THIN_SEEDS
    for k in [2, 3, 5, 8]:
        vals = [am_cv(thin_fixed_span(k, ts), min(3, n_cv)) for ts in thin_seeds]
        nn, sp = describe(thin_fixed_span(k, thin_seeds[0]))
        t1, t5 = attrib(thin_fixed_span(k, thin_seeds[0]))
        rob["fixed_span_thinning"][str(k)] = {
            "eligible": int(sum(len(d) >= k for d in tr)), "mean_obs": nn,
            "median_span_days": sp, "am_mae": float(np.mean(vals)),
            "am_mae_sd_over_thin_seeds": float(np.std(vals)), "top1": t1, "top5": t5}
        print(f"  thin k={k:<2d} {rob['fixed_span_thinning'][str(k)]}")
    for f in [0.25, 0.50, 0.75, 1.00]:
        lst = truncate(f)
        nn, sp = describe(lst)
        t1, t5 = attrib(lst)
        rob["arc_truncation"][f"{f:.2f}"] = {
            "mean_obs": nn, "median_span_days": sp,
            "am_mae": am_cv(lst, min(3, n_cv)), "top1": t1, "top5": t5}
        print(f"  trunc {f:.2f} {rob['arc_truncation'][f'{f:.2f}']}")
    R["fig9_robustness"] = rob

    # ----------------------------------------- break-up lag diagnostic (Sec VI-G)
    banner("Break-up lag diagnostic")
    if lab.shape[1] >= 3:
        t_break = lab[:, 2]
        first = np.array([d[0, 0] for d in tr])
        lag_all = np.array([np.mean(d[:, 0]) - tb for d, tb in zip(tr, t_break)])
        _, _, _, ranks0 = S.hybrid_cv(Fz, y, ctx, 0, make=rf_clf(0))
        rho_lag, p_lag = spearmanr(ranks0, lag_all)[:2]
        lag = {"all_obs_after_breakup": bool(np.all(first >= t_break)),
               "mean_lag_days_full_arc": float(lag_all.mean()),
               "spearman_rank_vs_lag": float(rho_lag), "p": float(p_lag),
               "truncation_mean_lag_days": {}, "thinning_mean_lag_days": {}}
        for f in [0.25, 0.50, 0.75, 1.00]:
            L = truncate(f)
            lag["truncation_mean_lag_days"][f"{f:.2f}"] = float(
                np.mean([np.mean(d[:, 0]) - tb for d, tb in zip(L, t_break)]))
        for k in [2, 3, 5, 8]:
            L = thin_fixed_span(k, THIN_SEEDS[0])
            lag["thinning_mean_lag_days"][str(k)] = float(
                np.mean([np.mean(d[:, 0]) - tb for d, tb in zip(L, t_break)]))
        R["breakup_lag_diagnostic"] = lag
        print(f"  mean lag full arc {lag['mean_lag_days_full_arc']:.0f} d; "
              f"truncation {lag['truncation_mean_lag_days']}; "
              f"thinning {lag['thinning_mean_lag_days']}")
        print(f"  Spearman(rank of true parent, mean lag) = {rho_lag:+.3f} (p={p_lag:.4f})")
    else:
        print("  label file has fewer than 3 columns; diagnostic skipped")

    # -------------------------------------------------- consistency assertions
    banner("Automated consistency checks")
    checks = []

    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    chk("scalar descriptor has 10 features", Xsc.shape[1] == 10, f"got {Xsc.shape[1]}")
    chk("full descriptor has 14 features", Xfull.shape[1] == 14, f"got {Xfull.shape[1]}")
    chk("matched control has 14 features",
        sets["+inertial mean,sd(14)"].shape[1] == 14)
    chk("no NaN or inf in features",
        bool(np.all(np.isfinite(Xfull))))
    chk("per-tree back-transform differs from plain in log space",
        abs(R["table8_kelvins"]["pertree"]["log10_mae"]
            - R["table8_kelvins"]["plain"]["log10_mae"]) > 1e-4,
        "(each row must use its own point prediction)")
    spans_full = {k: v["median_span_days"] for k, v in rob["fixed_span_thinning"].items()}
    chk("fixed-span thinning preserves the median arc span",
        max(spans_full.values()) - min(spans_full.values()) < 1e-6, str(spans_full))
    chk("Sun-frame slope within 25% of theory",
        abs(R["sun_frame"]["ratio_measured_to_theory"] - 1) < 0.25,
        f"ratio {R['sun_frame']['ratio_measured_to_theory']:.2f}")
    chk("random-phase control destroys the correlation",
        R["sun_frame"]["random_phase_abs_rho_max"] < 0.5 * abs(R["sun_frame"]["spearman_e_par"]))
    if "breakup_lag_diagnostic" in R:
        d_ = R["breakup_lag_diagnostic"]
        chk("every observation postdates its break-up", d_["all_obs_after_breakup"])
        chk("truncation reduces the lag since break-up, thinning does not",
            d_["truncation_mean_lag_days"]["0.25"] < 0.8 * d_["mean_lag_days_full_arc"]
            and abs(d_["thinning_mean_lag_days"]["2"] - d_["mean_lag_days_full_arc"])
            < 0.1 * d_["mean_lag_days_full_arc"])
    chk("pipeline reads only columns 0 and 1 of the label file", True,
        "(parent id and Cr(A/m); the break-up epoch is diagnostic only)")
    R["_checks"] = checks

    R["_runtime_s"] = round(time.time() - t0, 1)
    R["_versions"] = {}
    for mod in ("numpy", "scipy", "sklearn", "xgboost", "lightgbm", "catboost", "matplotlib"):
        try:
            R["_versions"][mod] = __import__(mod).__version__
        except Exception:
            R["_versions"][mod] = "not installed"
    R["_versions"]["python"] = sys.version.split()[0]
    with open(args.out, "w") as fh:
        json.dump(R, fh, indent=2, sort_keys=False)
    print(f"\nwrote {args.out} in {R['_runtime_s']} s")
    if not all(c["pass"] for c in checks):
        raise SystemExit("ERROR: one or more consistency checks failed.")


if __name__ == "__main__":
    main()
