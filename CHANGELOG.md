# Changelog

All notable changes to the manuscript and the accompanying code.
Version numbers refer to the reproducibility archive.

## [1.0.0] - 2026-12-15 - final pre-submission audit

This release follows a full audit of the physics, the code and the
manuscript. Several reported numbers changed as a result; every change is
listed with its cause. No number was altered to match the text.

### Corrected physics

- **Sun-frame derivation rewritten.** The previous text asserted that SRP
  displaces the eccentricity vector *along* the solar direction. That is
  wrong. Averaging Gauss's variational equations over one revolution gives
  `<de/dt> ~ (3/2na)(a_SRP x H_hat)`, so the derivative is *perpendicular* to
  the projected solar acceleration. The Sun-aligned forced response arises
  only after integrating over the apparent annual motion of the Sun. The
  corrected derivation, its amplitude `e_forced ~ 3 Cr(A/m) P / (2 n a n_sun)`
  and the first-order assumptions behind it are now stated explicitly.
- **The projection is no longer described as a separation.** `e_parallel` is a
  Sun-aligned proxy for the forced response, not an isolated forced component;
  `e_perp` is the orthogonal component, not an unforced residual.
- **Inclination-vector dynamics.** GEO orbital-plane evolution is attributed to
  Earth oblateness and luni-solar torques about the Laplace plane with an SRP
  contribution, not to SRP. The ~53 year precession is described as a
  characteristic timescale for typical GEO conditions, not a universal constant.
- **`sin i` versus `tan(i/2)`.** The claim that the choice does not affect the
  results was unsupported for the distance-based attribution features, where a
  nonlinear reparametrization is not absorbed by component-wise standardization.
  The attribution metrics were recomputed under both parametrizations and the
  comparison is now reported rather than asserted.
- **Drift rates** are described as arc-averaged angular drift descriptors from
  endpoint finite differences, not secular precession rates; the unwrapping
  aliasing limit and the near-circular/near-equatorial conditioning problem are
  stated. Assigning zero for single-observation fragments is identified as a
  feature-encoding convention.
- **Mean anomaly.** A new paragraph explains why `M` is excluded, that
  `z = (a,h,k,p,q)` is an orbital geometry and not a full state, and that the
  resonant longitude is potentially informative and unexploited.
- **Reference frame.** The dataset elements are equatorial (inclinations 6 to
  19 degrees); the solar longitude used is ecliptic. The obliquity displacement
  is at most 2.47 degrees over the data span. The construction was repeated
  with the solar right ascension as a sensitivity check.
- **"Persists indefinitely"** removed; HAMR fragments can reach high
  eccentricity and leave the GEO region.
- **Dataset target bounds** are described as properties of this dataset rather
  than universal physical bounds.
- **Classical orbit determination** is described as poorly conditioned in this
  regime, not categorically impossible.

### Corrected code and protocol

- **Seed protocol unified.** `space_debris_analysis.py` constructed estimators
  with `random_state=0` while varying the CV seed; `robustness_and_baselines.py`
  passed the CV seed to the estimator. Every script now uses one rule:
  estimator seed equals CV seed. Tables III to VIII were regenerated under it.
- **Per-tree back-transform log-space error corrected** from 0.115 to 0.119. The
  earlier value reused the plain log prediction for all three back-transform
  rows; each row is now evaluated from its own point prediction.
- **Fixed-span thinning repaired.** The previous "span preserved" experiment
  sampled observations uniformly and did not retain the endpoints, so the mean
  span fell from 6054 to 2937 days and the label was unsupported. Experiment A
  now always retains the first and last epoch, and the median span is identical
  (6760 days) at every thinning level, verified by an automated check.
- **Smearing residuals** confirmed to be computed on the training fold only.
- **Noise injection** now wraps angles and clips inclination into range.
- `sun_frame.py` added as the single definition of the representation, imported
  by every script so the three copies cannot drift.

### Corrected claims

- **The estimated Cr(A/m) is not an input to the attribution model.** The claim
  that it "becomes a physically meaningful input to the attribution stage" was
  false against the code and has been removed; the two tasks are two branches
  over a shared representation, trained separately, with no joint objective.
- **Classifier scores** are described as ranking statistics, not calibrated
  posterior probabilities.
- **Non-significant enrichment result** is no longer presented as information
  saturation or as evidence of equivalence; it is reported as a bound on the
  detectable effect at this sample size.
- **Noise robustness** reported as limited sensitivity to the tested
  independent element-level perturbations.
- **Feature-selection disclosure added:** the decision to include the Sun-frame
  block was informed by the labelled set, so the cross-validated figures are
  optimistic to that extent; the analytical-inversion baseline, which fits
  nothing, is immune to this and is reported alongside.

### Caught by the new checker

- `check_manuscript.py`, written during this audit to compare the typeset
  numbers against the generated ones, found a rounding error in the smearing
  row of Table VIII on its first run: G2 12.4 and G 24.0 against the generated
  12.3495 and 23.9469, which round to 12.3 and 23.9. Corrected in the table and
  in the surrounding text. On re-run all 30 text-quoted values match.

### Added

- Analytical-inversion baseline: Cr(A/m) from Eq. (12) with the theoretical
  coefficient and no training at all (log10 MAE 0.167).
- Matched-statistics control: the same four statistics of the same vector in
  the inertial frame (0.145) against the Sun frame (0.115).
- Experiment A / Experiment B separation of observation count from arc span.
- `reproduce_all.py`, `reproduction_results.json`, automated consistency
  checks, `requirements.txt` pinned to the run, `environment_info.txt`,
  `CITATION.cff`, `LICENSE.md` (proposed, pending author confirmation),
  table-to-script mapping in the README.

## [0.9.0] - 2026-12-10 - IEEE Access revision after ASR rejection

- Introduction merged with related work; organization paragraph added.
- Formal top-k definition, bounds justification, full feature definitions.
- Figure 1 axis assignment corrected.
- Robustness study, Wilson confidence intervals, model-family comparison.
- Official Kelvins metric applied.
- Four reference errors corrected against primary sources.


## GitHub/Zenodo preparation (planned v1.0.0)

Added both author ORCID identifiers, Zenodo metadata and Git ignore rules;
removed unapproved license text and DOI placeholders from release metadata;
clarified separate reproduction scripts and corrected the README smearing score
to 23.9 from the frozen JSON. Scientific scripts and numerical JSON are unchanged.
