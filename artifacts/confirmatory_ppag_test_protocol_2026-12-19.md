# Confirmatory one-shot protocol: ProximalPhalanxOutlineAgeGroup official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official TEST**. No prior report in this
repository loaded ProximalPhalanxOutlineAgeGroup official TEST
(`official_test_arrays_read: false` in earlier reports). Development used
official TRAIN only (seeds 20261301..20261305, donor-isolated model-agnostic
benchmark: ET current12 L3+ 37/60, L4+ 35/60, L5+ 11/60, W=1 precision 97.2%
@ coverage 60.0%). After execution this TEST counts as burned for exploratory
tuning. One split seed (20261301) was probed while generalizing the benchmark
script; full TEST use is still a single frozen one-shot run.

## Data and frozen splits (official TRAIN only)

- Official ProximalPhalanxOutlineAgeGroup TRAIN via
  `aeon.datasets.load_classification(name="ProximalPhalanxOutlineAgeGroup",
  split="train")` (3 classes, 400 windows, T=80, C=1).
- Stratified 70/30 official-TRAIN split seed 20261301 -> `tr`/`va`.
- Stratified 70/30 of `tr` seed 20261302 -> `fit_idx` (model) and
  `donor_idx` (BeaconExplainer donor bank/calibration, never seen by model).

## Frozen models

- **Primary `extra_trees_current12`:** `FeatureExtraTrees(300,
  seed=20261219)` on the 12 generic window features from
  `scripts/build_counterfactual_card.py`, fitted on `fit_idx` only.
- **Secondary (exploratory only):**
  - `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
    max_iter=500, random_state=0), scale=True)`;
  - `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
    max_iter=80, early_stopping=True, random_state=0), scale=True)`.
  Same `fit_idx`, donor bank, config.

## Frozen BeaconExplainer config

`lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
`delay_fraction=0.10`, `noise_repeats=5`; per-case seed
`20261301 + case_index` (case_index 0..59); `explain_best_target`.

## Frozen official TEST case selection (single opening)

1. Load official ProximalPhalanxOutlineAgeGroup TEST once (`split="test"`).
2. For each true class c in 0..2, draw exactly 20 indices without replacement
   using `np.random.default_rng(20261301 + c).choice(indices, size=20,
   replace=False)`, sort within class, concatenate classes 0,1,2 in order
   -> 60 cases (case_index 0..59). If any class has fewer than 20 TEST
   windows, abort and report (protocol does not substitute a different n).
3. True labels are used only for stratified selection and diagnostic
   reporting; explainer/cards receive only the window.

## Primary endpoints (co-primary, primary model = extra_trees_current12)

1. **L3+ valid portable card rate >= 30%** and one-sided exact binomial test
   against H0 p=0.20 (p<0.05):
   L3+ = issued + `transport_pass` (two held-out unseen donors) +
   `specificity_calibrated` (wrong-class donors absent and random-interval
   flip rate <= 0.10 over N=100).
2. **Selective precision L3+ >= 80% at coverage >= 25%** for W=1 policy
   (`issued` and `working_confidence >= 1.0`), coverage = selected / 60.

## Secondary endpoints (exploratory, no multiplicity-adjusted claims)

- L4+ `strong_except_delay`, L5+ `strong_with_delay` rates with Wilson 95%
  CIs and binomial p vs p=0.20; L0–L5; per-class L3+/L4+/L5+; failure reasons;
  accuracy (TRAIN val/donor and selected TEST).
- Selective metrics at W thresholds {0.5,0.75,1.0} and top-25% coverage
  (k=15) for L3+/L4+/L5+, average precision, mean model calls/time.
- Secondary models `logreg_flat`, `mlp_flat` on the same 60 frozen TEST
  windows.

## Honest reporting

Report all results/refusals/heterogeneity without suppression; burn notice
added to `artifacts/burned_tests.md`; output
`artifacts/confirmatory_ppag_test_2026_12_19/report.json`.
