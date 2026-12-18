# BEACON class-description study v4: seven exploratory improvements (18 Dec 2026)

Branch: `experiment/class-descriptions-v4`, based on
`experiment/class-descriptions` at `309f979`. This is an **exploratory
development study on internal validation only**. It preserves all previous
negative and partial results, including the frozen v3 official-TEST result
(`task5_adaptation_gate_met=false`). **Official TEST arrays are never loaded.**
The same four datasets and the same internal 70/30 split (`seed=20261220`) as
v1–v3 are used, so results are development evidence only, not confirmatory.

## Motivation and substantive changes

v3 produced a small, statistically uncertain macro advantage on the burned
official TEST (+1.66 pp, 95% CI [−0.16; +3.59], p=0.085) and failed the
robustness gate. To test whether the weaknesses are addressable with changes
to representation and description construction rather than tuning penalties,
v4 implements seven changes proposed after the v3 TEST result:

1. **Multi-scale/local dependency representation**
   (`dependency_multiscale`): global and diff correlations, max absolute
   channel cross-correlation over lags −5…+5, log standard-deviation and
   energy ratios, four-band log-power profile correlations, 3 equal-time-segment
   correlations and ratios, plus channel-graph eigenvalues and summaries.
2. **Supervised temporal fragments** (`temporal_fragment_supervised`):
   candidates are scored by mutual information between quantile-binned
   minimum z-normalized distance and class on a stratified subsample
   (≤120 windows), and the top 8 fragments are kept; the same fragment
   position/distance/order relations as v1–v3 are used.
3. **Stability selection for threshold descriptions**
   (`stability_selection`): 5 stratified training subsamples per class select
   candidate characteristics; only characteristics with inclusion frequency
   ≥0.6 form the stable pool for the final per-class description, and the
   selection Jaccard is recorded against the subsample selections.
4. **Transformation-augmented invariant description training**
   (`invariant_training`): the description is fitted on clean training data
   plus all five label-preserving training views (noise, amplitude,
   time-shift, channel dropout, dependency change; channel transforms skipped
   for univariate data), with the continuous selected-feature readout.
5. **Quantile-binned class descriptions** (`binned_onehot` and
   `binned_continuous`): per-feature 5-quantile bins, per-class greedy
   selection maximising mutual information with BIC complexity and mean
   distribution-stability (TV) penalty; two readouts use either one-hot bin
   indicators or continuous values of the selected features.
6. **Power planning without TEST access**: from the validation paired bootstrap
   standard error of the v3 description vs full dependency features, compute
   the normal-approximation power for a +2 pp effect and the approximate
   sample multiplier needed for 80% power.
7. **Paired uncertainty reporting**: 200 paired bootstrap replicates per
   dataset and permutation p-values for each new method against the matched
   representation's `full_features` and `v3_baseline`; macro clean and macro
   robustness summaries are reported.

The five representations (`statistical`, `dependency`,
`dependency_multiscale`, `temporal_fragment`,
`temporal_fragment_supervised`) are each combined with baseline
`full_features` and with the v3 baseline description and the five new
description variants where applicable. Labels are used only from the internal
training split for fitting and from validation for metrics; validation is
never used for selection or fitting.

## Fixed settings

- Seed: `20261220`; internal split: 70% fit / 30% validation stratified.
- v3 description kwargs: quantiles `(0.25, 0.5, 0.75)`, max 10
  characteristics/class, `lambda_cost=0.0`, `stability_weight=0.05`,
  `min_support_count=3`, pool 80, `alpha=1.0`, 5 stability splits at 0.8,
  3 selection-stability splits, no tree conjunctions, BIC penalty multiplier
  1.0.
- Stability selection: 5 splits, threshold 0.6.
- Binned description: 5 bins, max 10 features/class, BIC multiplier 1.0,
  stability weight 0.05, pool 80, `alpha=1.0`, min bin count 2, 5 stability
  splits, 3 selection-stability splits.
- Multi-scale dependency: `n_segments=3`, lags `(1, 2, 3, 5)`, max lag 5.
- Supervised fragments: 8 fragments, ≤160 candidates, ≤120 score windows.
- Robustness transforms: noise (0.1 training std), amplitude ×1.2, 10% cyclic
  time shift, fixed channel dropout, pairwise channel rotation
  (`dependency_change`), all label-preserving.
- Metrics: balanced accuracy (primary), accuracy, macro-F1, Fisher ratio,
  description Jaccard under transforms, mean robustness retention
  `balanced_accuracy_transformed / balanced_accuracy_clean`.

## Exploratory decision rule

This study is for development only. A new method is considered a **candidate
for a fresh-data predeclared confirmatory protocol** only if, on internal
validation, it shows macro balanced accuracy at least +2.0 pp above the matched
representation's full features and v3 description, with lower 95% paired
bootstrap CI >0, wins on at least 3 of 4 datasets, and robustness retention at
least +2.0 pp above the best simple alternative. Otherwise the negative/partial
result is preserved and no confirmatory TEST or adaptation mechanism is
started. Because the official TEST of these four datasets is already burned
for this line, even a promising v4 result requires entirely fresh datasets
(option 6) before any confirmatory run.

## Reproducibility

Implementation: `beaconxai/class_descriptions_v4.py`,
`beaconxai/power.py`, `scripts/run_class_descriptions_v4_study.py`.
Output: `artifacts/class_description_study_v4_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_descriptions_v4_study.py \
  --out artifacts/class_description_study_v4_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache \
  --bootstrap-replicates 200
```
