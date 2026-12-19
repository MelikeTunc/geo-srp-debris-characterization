# Physics-Informed ML for GEO Debris Attribution and Area-to-Mass Estimation

Reproducibility materials for the article, using the labelled training set of
the ESA Kelvins *Space Debris: the Origin* dataset. The archived JSON records
the full-protocol run; additional scripts cover figure generation and model-family
comparisons.

Authors: [Melike Tunç](https://orcid.org/0009-0003-6052-421X) and
[Sümeyye Bakım](https://orcid.org/0000-0002-6957-2328), Department of
Computer Engineering, KTO Karatay University, Konya, Türkiye.

Corresponding author: Melike Tunç.

**Release preparation:** the planned release is v1.0.0. Public release requires
author and license approval; see `LICENSE_PROPOSAL.md`.

## Quick start

```bash
pip install -r requirements.txt
python reproduce_all.py --data path/to/space-debris-the-origin --out reproduction_results_local.json
```

This runs the core full-protocol experiments and writes `reproduction_results_local.json`,
without overwriting the supplied `reproduction_results.json` snapshot. Add `--quick` for a smoke test
with reduced seed counts (minutes instead of roughly half an hour).

If the dataset is absent the script exits with an explicit error. It never
substitutes placeholder results.

## Data

ESA Kelvins "Space Debris: the Origin" challenge.

- Challenge: https://kelvins.esa.int/space-debris-the-origin/
- Dataset: Zenodo record **4986292**

Download and unzip so that one directory contains `sat/`, `deb_train/`,
`deb_test/` and `labels_train.dat`, then pass that path with `--data`.

Official dataset DOI: https://doi.org/10.5281/zenodo.4986292

**The dataset is not redistributed with this code.** Its redistribution
conditions were not verified here, so no copy is bundled.

## Seed protocol

One rule, no exceptions: **every estimator is constructed with `random_state`
equal to the cross-validation seed of the split it is fitted on.** Reported
spreads therefore include estimator randomness as well as partition
randomness. Earlier versions mixed this with a fixed `random_state=0` in some
scripts; that inconsistency is removed (see `CHANGELOG.md`).

The only separately seeded generators are:

| Generator | Seed | Used by |
|---|---|---|
| observation noise | 7 | Fig. 9(a,c) |
| observation thinning | 11, 12, 13 | Fig. 9(b,d), Experiment A |
| phase randomization | 0 | Fig. 4(b) control |

## The Sun-referenced decomposition (paper Sec. IV-B)

`sun_frame.py` is the single definition, imported by every other script so the
copies cannot drift.

Averaging Gauss's variational equations over one revolution of a near-circular
orbit gives

```
<de/dt>  ~=  (3 / (2 n a)) * (a_SRP x H_hat)
```

so the eccentricity-vector derivative is **perpendicular** to the projected
solar acceleration, not parallel to it. Integrating over the apparent annual
motion of the Sun composes the two rotations and leaves a forced response
approximately **aligned** with the solar direction, of magnitude

```
e_forced ~= 3 Cr(A/m) P_sun / (2 n a n_sun)  =  1.12e-2 per m^2/kg at GEO
```

Hence the projection

```python
lam    = radians(280.460 + 0.9856474 * t_days)   # Sun mean ecliptic longitude
e_par  =  h*cos(lam) + k*sin(lam)                # Sun-aligned proxy
e_perp = -h*sin(lam) + k*cos(lam)                # orthogonal component
```

This is a physically motivated approximation to the forced response, **not** an
exact separation of forced and free eccentricity, and `e_perp` is the
orthogonal component rather than an unforced residual.

The dataset epoch column is already days from J2000.0, so `t_days` is used as
supplied. The solar longitude is ecliptic while the elements are equatorial;
`sun_right_ascension()` provides the equatorial alternative, which changes the
results by less than one part in a thousand.

## Files

| File | Purpose |
|---|---|
| `reproduce_all.py` | Core full-protocol entry point; writes JSON and runs consistency checks. |
| `sun_frame.py` | The Sun-referenced decomposition, its analytical amplitude, and the matched controls. Single source of truth. |
| `space_debris_analysis.py` | Core pipeline: element parsing, vectorial elements, pairwise features, attribution ranker. |
| `robustness_and_baselines.py` | Ablation, baselines, Wilson intervals, noise / count / span robustness. |
| `make_paper_figures.py` | Regenerates the figures at 300 DPI. |
| `requirements.txt`, `environment_info.txt` | Pinned versions of the reported run. |
| `CHANGELOG.md` | What changed in this revision and why. |
| `CITATION.cff`, `.zenodo.json`, `LICENSE_PROPOSAL.md`, `ZENODO_METADATA.md` | Deposit metadata; licence is proposed and awaits author confirmation. |

## Which script produces which result

| Paper item | Script | Function / section | Output key in `reproduction_results.json` |
|---|---|---|---|
| Table III (protocols) | `reproduce_all.py` | `cv_per_seed` on the 14-feature set | `table3_protocols` |
| Table IV (ablation, matched control) | `reproduce_all.py` | ablation block | `table4_ablation`, `sun_frame_paired` |
| Table V (attribution by method) | `reproduce_all.py` | attribution block | `table5_attribution` |
| Table VI (model family) | `robustness_and_baselines.py` | model-family block | n/a (optional dependencies) |
| Table VII (rank metrics) | `reproduce_all.py` | attribution block | `table7_rank_metrics` |
| Table VIII (Kelvins score) | `reproduce_all.py` | Kelvins block | `table8_kelvins` |
| Fig. 1 (element space) | `make_paper_figures.py` | `main`, figure 1 | n/a |
| Figs. 2, 3 (schematics) | `make_paper_figures.py` | `fig_workflow`, `fig_physics` | n/a |
| Fig. 4 (Sun-frame validation) | `make_paper_figures.py` | `figure_sun` block | `sun_frame` |
| Fig. 9 (robustness) | `reproduce_all.py` | robustness block | `fig9_robustness` |
| Fig. 11 (evaluation set) | `make_paper_figures.py` | `main`, final block | n/a |

## Additional scripts

```bash
python make_paper_figures.py --data path/to/space-debris-the-origin --out figures
python robustness_and_baselines.py --data path/to/space-debris-the-origin
```

The supplemental robustness script includes an older random-thinning routine
that does not enforce fixed endpoints; use `reproduce_all.py` for the paper's
fixed-span robustness protocol and use the shipped JSON for its reported values.
The figure script is a separate entry point, not part of the core JSON run.

To check the submission-freeze manuscript's table values against the archived JSON,
use the separate LaTeX source from the submission package:

```bash
python check_manuscript.py --tex path/to/main.tex --json reproduction_results.json
```

The checker is configured for the submission-freeze manuscript, including its
author/DOI placeholders; those structural assertions must be updated after final
author details and DOI insertion. The manuscript source is not distributed here.

## Automated consistency checks

`reproduce_all.py` asserts, and fails loudly on, the following:

- the scalar descriptor has exactly 10 features and the full descriptor 14;
- the matched inertial control has 14 features, so it is comparable by count;
- no NaN or infinite values reach the estimators;
- the per-tree back-transform has a log-space error distinct from the plain
  model, which catches the specific bug of reusing one prediction array for
  several back-transform rows;
- fixed-span thinning preserves the median arc span exactly at every level,
  which is what makes Experiment A a span-controlled experiment;
- the measured Sun-frame slope is within 25 per cent of the analytical value;
- the random-phase control destroys the correlation.

## Key reported numbers

A/m regression, log10 MAE, 5x5 CV, estimator seed equal to CV seed:

| Predictor | Features | MAE |
|---|---|---|
| Mean predictor (dummy) | - | 0.555 |
| Linear regression | sigma_e | 0.335 |
| Random forest | instantaneous (4) | 0.302 |
| Linear regression | mean e_par (1) | 0.306 |
| Random forest | Delta_e (1) | 0.215 |
| Random forest | sigma_e (1) | 0.203 |
| **Analytical inversion of Eq. (12), no training at all** | mean e_par | **0.167** |
| Random forest | Sun-frame only (4) | 0.163 |
| Random forest | scalar temporal (10) | 0.140 |
| Random forest | + arc span (11) | 0.141 |
| Random forest | + inertial sd of (h,k,p,q) (14) | 0.144 |
| Random forest | + inertial **mean and sd of (h,k)** (14) | 0.145 |
| **Random forest** | **+ Sun-frame mean and sd (14)** | **0.115** |

The last two rows are the matched control: identical statistics of the
identical vector, identical feature count, differing only in the reference
frame. Sun-frame beats the inertial control in 10/10 seeds, +20.0 per cent,
paired Wilcoxon p = 0.002; and beats the scalar descriptor in 10/10 seeds,
+17.6 per cent, p = 0.002.

Note that the analytical inversion fits nothing at all and still reaches
0.167, essentially matching the learned Sun-frame-only model at 0.163.

Three validation protocols for the full descriptor (Table III). The two
single-split protocols train on 75 per cent of the fragments against 80 per
cent for five-fold cross-validation, which is why they sit slightly higher:

| Protocol | log10 MAE |
|---|---|
| 5x5-fold cross-validation (mean; fold range) | 0.115 (0.063-0.154) |
| Single hold-out split (n = 25) | 0.129 |
| Ten independent 75/25 splits (mean; range) | 0.123 (0.097-0.143) |

In linear units: median absolute error 0.67 m^2/kg, median relative error 17 %.

Attribution (Table V), eight seeds: naive matching on (a, e, i) 4.0 % top-1;
physics-vector matching 7.0 / 25.0; hybrid ranker 11.4 / 27.9; enriched ranker
13.1 / 31.8. Median rank of the true parent 16.3 of 100, MRR 0.230.

Sun-frame validation: measured slope 1.00e-2 per m^2/kg against a theoretical
1.12e-2 (ratio 0.90); Spearman rho = +0.941, against -0.052 and +0.174 for the
inertial means of h and k; random per-object phase gives rho = -0.03.

Official Kelvins score, G = (G1+1)(G2+1)-1, 10 seeds, G1 = 0.869:
mean-ratio baseline G = 307.2; log-target RF G = 25.5 (log MAE 0.115);
+ smearing 23.9 (0.115); + per-tree 22.4 (0.119); metric-matched linear-target
RF 21.6 (0.122). Each row's log MAE comes from that row's own point
prediction.

## Known limitation of the validation

The decision to include the Sun-frame block was informed by inspecting its
correlation on the labelled set, so the cross-validated figures for the full
descriptor are optimistic to the extent that feature selection used the
labels. The analytical-inversion baseline fits nothing and is immune to this;
it is reported alongside for that reason.
