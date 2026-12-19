# Confirmatory one-shot protocol: ElectricDevices official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official TEST**. Official ElectricDevices TEST
arrays have not been loaded in any earlier experiment in this repository
(checks in all prior reports: `official_test_arrays_read: false`). This
protocol is written after development on official TRAIN only, including
model-agnostic donor-isolated development where flattened MLP/LogReg met the
development gates. It will be executed once; after execution the official
ElectricDevices TEST counts as burned for exploratory tuning.

## Data and frozen splits (official TRAIN only)

- Official ElectricDevices TRAIN loaded via `aeon.datasets.load_classification(
  name="ElectricDevices", split="train")`.
- Stratified 70/30 official-TRAIN split, seed 20261219 -> `tr`, `va`
  (`va` used only for model diagnostics, not for card selection).
- Stratified 70/30 of `tr`, seed 20261220 -> `fit_idx` (model fit only) and
  `donor_idx` (donor bank / calibration for BeaconExplainer, never seen by
  model during fitting). This is the donor-isolated split of development seed
  20261219.
- Classes are mapped from sorted unique official-TRAIN string labels to
  indices 0..6; official TEST labels are mapped with the same mapping (any
  unseen label aborts the run).

## Frozen models

- **Primary model `mlp_flat`:** `SklearnWindowAdapter(MLPClassifier(
  hidden_layer_sizes=(64,), max_iter=80, early_stopping=True,
  random_state=0), scale=True)` fitted on flattened `[T*C]` windows of
  `fit_idx` only.
- **Secondary models (exploratory only):**
  - `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
    max_iter=500, random_state=0), scale=True)`;
  - `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)` on 12
    generic window features.
  All fitted on the same `fit_idx`, donor bank `donor_idx`, same config.

## Frozen BeaconExplainer config

`lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `selector="ranked_cal"`,
`max_intervals=1`, `delay_fraction=0.10`, `noise_repeats=5`. Per-case seed
`20261219 + case_index` (case_index 0..139); method `explain_best_target`
(all alternative target classes; ranked by L0–L5, W, target probability).

## Frozen official TEST case selection (single opening)

1. Load official ElectricDevices TEST once (`split="test"`).
2. For each true class c in 0..6, take all TEST indices with that class and
   draw exactly 20 without replacement using
   `np.random.default_rng(20261219 + c).choice(indices, size=20,
   replace=False)`; sort within class and concatenate classes 0..6 in order
   -> 140 cases, case_index 0..139.
3. True labels are used only for stratified case selection and diagnostic
   reporting/accuracy; the explainer and card search receive only the window,
   never the true label.

## Primary endpoints (co-primary success criteria, primary model = mlp_flat)

1. **Valid portable card rate (L3+):** fraction of the 140 cases whose
   `explain_best_target` card is issued and passes `transport_pass` (on two
   held-out donors from donor_idx unseen by model) and
   `specificity_calibrated` (no wrong-class donor groups flip to target and
   random-interval flip rate <= 0.10 over N=100 controls).
   Success: point estimate >= 0.30 and one-sided exact binomial test against
   H0 p=0.20 (scipy `binomtest(k, n, 0.20, alternative="greater")`) p < 0.05.
2. **Selective precision at coverage >= 25% for L3+:** select cards with
   `issued=True` and `working_confidence >= 1.0` (W=1). Coverage = selected /
   140; precision = fraction of selected cards satisfying L3+.
   Success: coverage >= 0.25 and precision >= 0.80 (Wilson 95% CI reported).
   (For transparency, the same metrics are also reported for L4+ and L5+;
   these are secondary, not substitutes for primary endpoints.)

## Secondary endpoints (exploratory, no multiplicity-adjusted claims)

- L4+ `strong_except_delay` rate and L5+ `strong_with_delay` rate with Wilson
  95% CIs; level L0–L5 distribution; failure reasons; issued rate; refusals.
- Selective precision/coverage/recall/AP at W thresholds {0.5,0.75,1.0} for
  L3+, L4+, L5+, plus top-25% coverage (k=35 by W descending).
- TEST accuracy and per-class L3+/L4+ rates; calibration diagnostics on
  internal TRAIN `va`/donor set; mean model calls and wall time per card.
- Same evaluation for secondary models `logreg_flat` and
  `extra_trees_current12` on the same 140 frozen TEST windows (exploratory;
  no tuning of primary decision after seeing them).

## Honest reporting

- Report all outcomes including refusals, failures, `strong_with_delay`,
  per-class heterogeneity, and whether any criteria fail; no suppression.
- Record official TEST index list, protocol hash, and a burn notice; do not
  reuse official TEST for development after this run.
- Output: `artifacts/confirmatory_electric_devices_test_2026_12_19/report.json`.
