#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=====================================================================
 Space Debris Origin Attribution and Area-to-Mass Ratio Estimation
 Full, reproducible analysis pipeline for the ESA Kelvins
 "Space Debris: the Origin" dataset.
---------------------------------------------------------------------
 Reproduces the findings reported in the paper:
   * Area-to-mass (A/m) regression with cross-validation
   * Staged origin attribution: A (naive), B (physics-vector),
     C (hybrid ML), C+ (enriched hybrid)
   * Statistical tests (Wilcoxon, paired t): hybrid vs enriched,
     and random forest vs gradient boosting
   * Rank metrics: MRR, median rank, macro precision/recall/F1
   * Model-family comparison (RF, XGBoost, LightGBM, CatBoost, HistGB)
   * Figures and test-set predictions written to OUTPUT_DIR

 DATA
   ESA Kelvins "Space Debris: the Origin"
     Challenge : https://kelvins.esa.int/space-debris-the-origin/
     Dataset   : Zenodo record 4986292
   The data folder must contain: sat/, deb_train/, deb_test/,
   and labels_train.dat

 HOW TO RUN
   Google Colab:
     1) Upload "space-debris-the-origin.zip" (or the extracted folder)
        anywhere under /content.
     2) Run this file or paste it into a cell and execute.
        The dataset folder is located automatically.
   Command line:
     python space_debris_analysis.py --data path/to/data --seeds 8 --model_compare

 REQUIREMENTS
   numpy, scikit-learn, matplotlib, scipy
   optional: xgboost, lightgbm, catboost  (for model comparison)
=====================================================================
"""
import os, glob, zipfile, numpy as np

# --------------------------------------------------------------- CONFIG
# Edit these directly in Colab, or override them from the command line.
CONFIG = {
    "data": "",             # data folder path; "" => locate automatically
    "seeds": 8,             # number of cross-validation seeds
    "model_compare": True,  # compare RF vs XGBoost/LightGBM/CatBoost/HistGB
    "save_figures": True,   # write figures + test predictions
    "out": "paper_outputs", # output directory for figures and predictions
}

DEG = np.pi / 180.0
AM_CLIP = (-0.5, 1.8)   # valid range of log10(A/m)

# ----------------------------------------------------------- data setup
def _has_data(d):
    return bool(d) and os.path.isdir(os.path.join(d, "sat")) \
        and os.path.exists(os.path.join(d, "labels_train.dat"))

def locate_data(given=""):
    """Return a folder containing sat/ and labels_train.dat, searching common roots."""
    # unzip a local archive if present and not yet extracted
    for root in [".", "/content"]:
        z = os.path.join(root, "space-debris-the-origin.zip")
        if os.path.exists(z) and not _has_data(os.path.join(root, "space-debris-the-origin")):
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(root)
            except Exception:
                pass
    cands = ([given] if given else []) + \
            [".", "space-debris-the-origin", "/content",
             "/content/space-debris-the-origin", "data", "/content/data"]
    for c in cands:
        if _has_data(c):
            return c
    for base in [".", "/content"]:          # deep search as a fallback
        if not os.path.isdir(base):
            continue
        for dp, dirs, files in os.walk(base):
            if "sat" in dirs and "labels_train.dat" in files:
                return dp
    raise FileNotFoundError(
        "Dataset not found. Set CONFIG['data'] or upload "
        "'space-debris-the-origin.zip'. Source: Zenodo record 4986292.")

def read_file(path):
    return np.atleast_2d(np.loadtxt(path))

def read_folder(data_dir, name):
    return [read_file(f) for f in sorted(glob.glob(os.path.join(data_dir, name, "*.dat")))]

def load_data(data_dir):
    sat = read_folder(data_dir, "sat")
    tr  = read_folder(data_dir, "deb_train")
    te  = read_folder(data_dir, "deb_test")
    lab = np.loadtxt(os.path.join(data_dir, "labels_train.dat"))
    return sat, tr, te, lab[:, 0].astype(int), lab[:, 1]

# --------------------------------------------------------- orbital utils
def unwrap_deg(a):
    return np.unwrap(a * DEG) / DEG

def orbital_vectors(arr):
    """Non-singular vectorial elements [a, e_x, e_y, i_x, i_y]."""
    a = arr[:, 1]; e = arr[:, 2]; i = arr[:, 3] * DEG
    argp = arr[:, 5] * DEG; raan = arr[:, 6] * DEG
    return np.column_stack([a, e*np.cos(argp+raan), e*np.sin(argp+raan),
                            np.sin(i)*np.cos(raan), np.sin(i)*np.sin(raan)])

def drift_rates(arr):
    t = arr[:, 0]
    if len(t) > 1 and (t.max() - t.min()) > 0:
        dt = t.max() - t.min()
        return ((unwrap_deg(arr[:, 6])[-1] - unwrap_deg(arr[:, 6])[0]) / dt,
                (unwrap_deg(arr[:, 5])[-1] - unwrap_deg(arr[:, 5])[0]) / dt)
    return (0.0, 0.0)

def am_features(arr):
    a, e, i = arr[:, 1], arr[:, 2], arr[:, 3]
    dr, dg = drift_rates(arr)
    return np.array([a.mean(), e.mean(), i.mean(), e.std(), i.std(),
                     e.max()-e.min(), i.max()-i.min(), dr, dg, len(arr)])

# --------------------------------------------------- attribution context
class OriginContext:
    def __init__(self, satellites):
        self.satV = [orbital_vectors(s) for s in satellites]
        self.SC = np.vstack(self.satV).std(0); self.SC[self.SC == 0] = 1
        self.amp_e = [np.mean(np.hypot(v[:, 1], v[:, 2])) for v in self.satV]
        self.amp_i = [np.mean(np.hypot(v[:, 3], v[:, 4])) for v in self.satV]
        self.a_lo  = [s[:, 1].min() for s in satellites]
        self.a_hi  = [s[:, 1].max() for s in satellites]
        self.drift = [drift_rates(s) for s in satellites]
    def N(self): return len(self.satV)

def _min_dist(dv, sv, cols, SC):
    d = dv[:, cols] / SC[cols]; s = sv[:, cols] / SC[cols]
    return np.sqrt(((d[:, None, :] - s[None, :, :]) ** 2).sum(2)).min(1).mean()

def stage_A(dV, ctx):
    return np.array([int(np.argmin([_min_dist(dV[di], ctx.satV[sj], [0, 1, 3], ctx.SC)
                    for sj in range(ctx.N())])) + 1 for di in range(len(dV))])

def stage_B_rank(dV, ctx):
    out = []
    for di in range(len(dV)):
        m = np.array([_min_dist(dV[di], ctx.satV[sj], [0, 1, 2, 3, 4], ctx.SC) for sj in range(ctx.N())])
        out.append(np.argsort(m) + 1)
    return out

def pair_features(dv_raw, dv_vec, sj, ctx, enriched=True):
    sv = ctx.satV[sj]; d = dv_vec / ctx.SC; s = sv / ctx.SC
    D = np.sqrt(((d[:, None, :] - s[None, :, :]) ** 2).sum(2)); nn = D.min(1); arg = D.argmin(1)
    def dm(c): return np.sqrt(((d[:, None, c] - s[None, :, c]) ** 2).sum(2)).min(1).mean()
    base = [nn.mean(), nn.min(), nn.max(), dm([0]), dm([1, 2]), dm([3, 4]),
            abs(d[:, 0].mean() - s[:, 0].mean())]
    if not enriched:
        return base
    resid = np.abs(d - s[arg]).mean(0)
    am = dv_vec[:, 0].mean(); inr = 1.0 if ctx.a_lo[sj] <= am <= ctx.a_hi[sj] else 0.0
    rng = 0.0 if inr else min(abs(am - ctx.a_lo[sj]), abs(am - ctx.a_hi[sj])) / ctx.SC[0]
    de = np.mean(np.hypot(dv_vec[:, 1], dv_vec[:, 2])); di_ = np.mean(np.hypot(dv_vec[:, 3], dv_vec[:, 4]))
    dr, dg = drift_rates(dv_raw)
    return base + [inr, rng, abs(de-ctx.amp_e[sj])/ctx.SC[1], abs(di_-ctx.amp_i[sj])/ctx.SC[3],
                   abs(dr-ctx.drift[sj][0]), abs(dg-ctx.drift[sj][1]),
                   resid[0], resid[1], resid[2], resid[3], resid[4]]

def pair_matrix(raw_list, vec_list, ctx, enriched=True):
    nf = len(pair_features(raw_list[0], vec_list[0], 0, ctx, enriched))
    F = np.zeros((len(vec_list), ctx.N(), nf))
    for di in range(len(vec_list)):
        for sj in range(ctx.N()):
            F[di, sj] = pair_features(raw_list[di], vec_list[di], sj, ctx, enriched)
    return F

# ----------------------------------------------------------- estimators
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.model_selection import KFold
from sklearn.metrics import precision_score, recall_score, f1_score

def _rf_clf(): return RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight="balanced")

def hybrid_cv(F, y, ctx, seed, make=_rf_clf):
    """5-fold CV; returns top1, top5, out-of-fold predictions and ranks."""
    n = len(F); t1 = t5 = 0; pred = np.zeros(n, int); ranks = np.zeros(n, int)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(np.arange(n)):
        X, Y = [], []
        for d in tr:
            for sj in range(ctx.N()):
                X.append(F[d, sj]); Y.append(1 if sj + 1 == y[d] else 0)
        clf = make(); clf.fit(np.array(X), np.array(Y))
        for d in te:
            order = np.argsort(clf.predict_proba(F[d])[:, 1])[::-1] + 1
            pred[d] = order[0]; ranks[d] = int(np.where(order == y[d])[0][0]) + 1
            t1 += order[0] == y[d]; t5 += y[d] in order[:5]
    return t1 / n * 100, t5 / n * 100, pred, ranks

def train_full_origin(F, y, ctx, make=_rf_clf):
    X, Y = [], []
    for d in range(len(F)):
        for sj in range(ctx.N()):
            X.append(F[d, sj]); Y.append(1 if sj + 1 == y[d] else 0)
    clf = make(); clf.fit(np.array(X), np.array(Y)); return clf

# --------------------------------------------------------------- figures
def make_figures(out, sat, tr, te, y, yam, ctx, X_am, ylog, Fz, am_model):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25})
    os.makedirs(out, exist_ok=True)

    plt.figure(figsize=(6.4, 4))
    plt.scatter([s[:,1].mean() for s in sat], [s[:,3].mean() for s in sat], s=30, alpha=.8, label="Satellites", edgecolor="k", linewidth=.3)
    plt.scatter([d[:,1].mean() for d in tr], [d[:,3].mean() for d in tr], s=18, marker="^", alpha=.6, label="Debris (train)")
    plt.xlabel("Mean inclination (deg)"); plt.ylabel("Mean semi-major axis (km)")
    plt.title("Population in orbital-element space"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_element_space.png"), dpi=150); plt.close()

    oof = np.zeros(len(X_am))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X_am):
        m = RandomForestRegressor(300, random_state=0, n_jobs=-1); m.fit(X_am[a], ylog[a])
        oof[b] = np.clip(m.predict(X_am[b]), *AM_CLIP)
    plt.figure(figsize=(5, 5)); plt.scatter(ylog, oof, s=20, alpha=.6, edgecolor="k", linewidth=.3)
    plt.plot([-.6, 1.9], [-.6, 1.9], "r--", lw=1)
    plt.xlabel("True log10(A/m)"); plt.ylabel("Predicted log10(A/m)")
    plt.title("Area-to-mass: predicted vs. true (CV)"); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_am_pred_vs_true.png"), dpi=150); plt.close()

    clf = train_full_origin(Fz, y, ctx)
    names = ["nn_mean","nn_min","nn_max","d_a","d_evec","d_ivec","da_mean","in_range","range_dist",
             "amp_e_diff","amp_i_diff","drift_raan","drift_argp","res_a","res_ex","res_ey","res_ix","res_iy"]
    imp = clf.feature_importances_; order = np.argsort(imp)[::-1][:10]
    plt.figure(figsize=(6.6, 4.2)); plt.barh([names[i] for i in order][::-1], [imp[i] for i in order][::-1])
    plt.xlabel("Relative importance"); plt.title("Feature importance (enriched hybrid)"); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_feature_importance.png"), dpi=150); plt.close()

    _, _, pred, _ = hybrid_cv(Fz, y, ctx, 0)
    B = 10; M = np.zeros((B, B))
    for d in range(len(y)): M[min(B-1, (y[d]-1)//10), min(B-1, (pred[d]-1)//10)] += 1
    plt.figure(figsize=(5.4, 4.8)); im = plt.imshow(M, cmap="Blues", origin="lower")
    plt.colorbar(im, label="Number of debris"); plt.xlabel("Predicted satellite group"); plt.ylabel("True satellite group")
    plt.title("Confusion matrix (satellites grouped in 10s)"); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_confusion_matrix.png"), dpi=150); plt.close()

    dV_te = [orbital_vectors(d) for d in te]
    Fz_te = pair_matrix(te, dV_te, ctx, enriched=True)
    origin_pred = [int(np.argmax(clf.predict_proba(Fz_te[di])[:, 1])) + 1 for di in range(len(te))]
    X_te = np.array([am_features(d) for d in te])
    am_te = 10 ** np.clip(am_model.predict(X_te), *AM_CLIP)
    np.savetxt(os.path.join(out, "predictions_deb_test.dat"),
               np.column_stack([origin_pred, am_te]), fmt=["%d", "%.6f"],
               header="origin_satellite_id  effective_area_to_mass_ratio")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(am_te, bins=20, edgecolor="white"); ax[0].set_xlabel("Predicted A/m (m^2/kg)"); ax[0].set_ylabel("Number of debris"); ax[0].set_title("Predicted A/m distribution (test)")
    ax[1].hist(origin_pred, bins=20, edgecolor="white"); ax[1].set_xlabel("Predicted source satellite ID"); ax[1].set_ylabel("Number of debris"); ax[1].set_title("Predicted origin distribution (test)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_test_distributions.png"), dpi=150); plt.close()
    print(f"  [figures and predictions_deb_test.dat written to '{out}/']")

# --------------------------------------------------------------- run all
def run_all(cfg):
    data_dir = locate_data(cfg["data"])
    print(f"Dataset folder: {data_dir}")
    sat, tr, te, y, yam = load_data(data_dir)
    ctx = OriginContext(sat); dV_tr = [orbital_vectors(d) for d in tr]
    print(f"Loaded: {len(sat)} satellites, {len(tr)} training debris, {len(te)} test debris\n")

    # ---- Area-to-mass regression ----
    X_am = np.array([am_features(d) for d in tr]); ylog = np.log10(yam)
    maes = []
    for s in range(5):
        for a, b in KFold(5, shuffle=True, random_state=s).split(X_am):
            m = RandomForestRegressor(300, random_state=0, n_jobs=-1); m.fit(X_am[a], ylog[a])
            maes.append(np.mean(np.abs(np.clip(m.predict(X_am[b]), *AM_CLIP) - ylog[b])))
    print(f"[A/m] 5x5-fold CV  log10 MAE = {np.mean(maes):.3f}  ({min(maes):.3f}-{max(maes):.3f})")
    am_model = RandomForestRegressor(300, random_state=0, n_jobs=-1); am_model.fit(X_am, ylog)

    # ---- Staged attribution ----
    pA = stage_A(dV_tr, ctx); accA = (pA == y).mean() * 100
    rankB = stage_B_rank(dV_tr, ctx)
    b1 = np.mean([rankB[i][0] == y[i] for i in range(len(tr))]) * 100
    b5 = np.mean([y[i] in rankB[i][:5] for i in range(len(tr))]) * 100
    print(f"[Origin] A naive    top-1 = {accA:.1f}")
    print(f"[Origin] B physics  top-1 = {b1:.1f}  top-5 = {b5:.1f}")
    Fh = pair_matrix(tr, dV_tr, ctx, enriched=False)
    Fz = pair_matrix(tr, dV_tr, ctx, enriched=True)
    seeds = range(cfg["seeds"])
    Hc = np.array([hybrid_cv(Fh, y, ctx, s)[:2] for s in seeds])
    Ez = np.array([hybrid_cv(Fz, y, ctx, s)[:2] for s in seeds])
    print(f"[Origin] C hybrid    top-1 = {Hc[:,0].mean():.1f}  top-5 = {Hc[:,1].mean():.1f}")
    print(f"[Origin] C+ enriched top-1 = {Ez[:,0].mean():.1f}  top-5 = {Ez[:,1].mean():.1f}")

    # ---- Statistical test: hybrid vs enriched ----
    try:
        from scipy.stats import wilcoxon, ttest_rel
        def safe_w(a, b): return 1.0 if np.allclose(a, b) else wilcoxon(a, b).pvalue
        print(f"[Test] hybrid vs enriched: top-1 Wilcoxon p = {safe_w(Ez[:,0], Hc[:,0]):.3f} ; "
              f"paired t p = {ttest_rel(Ez[:,0], Hc[:,0]).pvalue:.3f} ; "
              f"top-5 Wilcoxon p = {safe_w(Ez[:,1], Hc[:,1]):.3f}")
    except Exception as e:
        print("[Test] scipy not available:", e)

    # ---- Rank metrics (enriched, seed 0) ----
    _, _, pred, ranks = hybrid_cv(Fz, y, ctx, 0)
    print(f"[Metric] MRR = {np.mean(1/ranks):.3f}  median rank = {np.median(ranks):.0f}  mean rank = {ranks.mean():.1f}")
    print(f"[Metric] macro P/R/F1 = "
          f"{precision_score(y,pred,average='macro',zero_division=0):.3f}/"
          f"{recall_score(y,pred,average='macro',zero_division=0):.3f}/"
          f"{f1_score(y,pred,average='macro',zero_division=0):.3f}")

    # ---- Model-family comparison ----
    if cfg["model_compare"]:
        print("\n[Model comparison] A/m log10 MAE (3x5 CV):")
        regs = {"RandomForest": lambda: RandomForestRegressor(300, random_state=0, n_jobs=-1),
                "HistGB": lambda: HistGradientBoostingRegressor(random_state=0)}
        clf_makers = {"RandomForest": _rf_clf,
                      "HistGB": lambda: HistGradientBoostingClassifier(random_state=0, class_weight="balanced")}
        try:
            import xgboost as xgb, lightgbm as lgb
            from catboost import CatBoostRegressor, CatBoostClassifier
            regs["XGBoost"]  = lambda: xgb.XGBRegressor(n_estimators=200, max_depth=4, verbosity=0, n_jobs=-1)
            regs["LightGBM"] = lambda: lgb.LGBMRegressor(n_estimators=200, max_depth=4, verbose=-1, n_jobs=-1)
            regs["CatBoost"] = lambda: CatBoostRegressor(iterations=200, depth=4, verbose=0)
            clf_makers["XGBoost"]  = lambda: xgb.XGBClassifier(n_estimators=150, max_depth=4, scale_pos_weight=99, verbosity=0, n_jobs=-1)
            clf_makers["LightGBM"] = lambda: lgb.LGBMClassifier(n_estimators=150, max_depth=4, class_weight="balanced", verbose=-1, n_jobs=-1)
            clf_makers["CatBoost"] = lambda: CatBoostClassifier(iterations=150, depth=4, auto_class_weights="Balanced", verbose=0)
        except Exception:
            print("   (xgboost/lightgbm/catboost not installed; RF/HistGB only)")
        for name, mk in regs.items():
            mm = []
            for s in range(3):
                for a, b in KFold(5, shuffle=True, random_state=s).split(X_am):
                    m = mk(); m.fit(X_am[a], ylog[a]); mm.append(np.mean(np.abs(np.clip(m.predict(X_am[b]), *AM_CLIP) - ylog[b])))
            print(f"   {name:14s} {np.mean(mm):.3f}")
        print("[Model comparison] Origin top-1/top-5 (2-seed CV):")
        store = {}
        for name, mk in clf_makers.items():
            arr = np.array([hybrid_cv(Fz, y, ctx, s, make=mk)[:2] for s in range(2)])
            store[name] = arr
            print(f"   {name:14s} top-1 {arr[:,0].mean():.1f}  top-5 {arr[:,1].mean():.1f}")
        try:
            from scipy.stats import wilcoxon
            a, b = store["HistGB"][:, 0], store["RandomForest"][:, 0]
            if not np.allclose(a, b):
                print(f"   note: RF vs HistGB top-1 Wilcoxon p = {wilcoxon(a, b).pvalue:.3f} "
                      f"(increase seeds for a stable estimate)")
        except Exception:
            pass

    # ---- Figures + predictions ----
    if cfg["save_figures"]:
        try:
            make_figures(cfg["out"], sat, tr, te, y, yam, ctx, X_am, ylog, Fz, am_model)
        except Exception as e:
            print("  [figures skipped]:", e)
    print("\nDone.")

# ----------------------------------------------------------------- entry
def _read_cli(cfg):
    """Parse CLI args if any; ignore the '-f kernel.json' that Colab/Jupyter injects."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=cfg["data"])
    p.add_argument("--seeds", type=int, default=cfg["seeds"])
    p.add_argument("--model_compare", action="store_true", default=cfg["model_compare"])
    p.add_argument("--no_figures", action="store_true")
    p.add_argument("--out", default=cfg["out"])
    args, _ = p.parse_known_args()   # parse_known_args ignores Colab's "-f kernel.json"
    cfg.update(data=args.data, seeds=args.seeds, model_compare=args.model_compare, out=args.out)
    if args.no_figures:
        cfg["save_figures"] = False
    return cfg

if __name__ == "__main__":
    cfg = dict(CONFIG)
    try:
        cfg = _read_cli(cfg)
    except SystemExit:
        pass   # never crash on argument parsing (Colab safety)
    run_all(cfg)
