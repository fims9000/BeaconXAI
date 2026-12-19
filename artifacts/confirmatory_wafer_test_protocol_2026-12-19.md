# Confirmatory one-shot protocol: Wafer official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official Wafer TEST arrays**. Official Wafer
TRAIN was used for development only (donor-isolated model-agnostic benchmark,
seeds 20261321..20261325: LogReg flat L3+ 35/60=58.3%, L4+ 35/60=58.3%,
L5+ 20/60=33.3%, top-25% selective L3+ precision 93.3%; ET L3+ 21/60,
L4+ 19/60; MLP L3+ 10/60, L4+ 10/60). One split seed 20261321 was probed
during dataset screening; disclosed. After execution this TEST counts as
burned. ProximalPhalanxOutlineAgeGroup TEST was previously burned by an
aborted protocol due to class-0 size; Wafer is a separate unburned TEST.

## Frozen data and splits (official TRAIN only)

- Official Wafer TRAIN via `aeon.datasets.load_classification(name="Wafer",
  split="train")` (2 classes; 1000 windows; T=152; C=1; train class counts
  {-1: 97, 1: 903}).
- Stratified 70/30 TRAIN split seed 20261321 -> `tr`/`va`.
- Stratified 70/30 of `tr` seed 20261322 -> `fit_idx` (model) and
  `donor_idx` (donor bank/calibration for BeaconExplainer, never seen by model).

## Frozen models

- **Primary `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
  C=1.0, max_iter=500, random_state=0), scale=True)` on flattened `[T*C]`
  windows fitted on `fit_idx` only.
- **Secondary (exploratory only):** `extra_trees_current12`
  (`FeatureExtraTrees(300, seed=20261219)` on 12 window features) and
  `mlp_flat` (`SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
  max_iter=80, early_stopping=True, random_state=0), scale=True)`).
  Same `fit_idx`, donor bank, config.

## Frozen BeaconExplainer config

`lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `selector="ranked_cal"`, `max_intervals=1`,
`taper=2`, `max_changed_fraction=0.35`, `noise_std_fraction=0.10`,
`noise_repeats=5`, `delay_fraction=0.10`, `beam_width=15`; per-case seed
`20261321 + case_index`; `explain_best_target`.

## Frozen official TEST case selection (single opening)

1. Load official Wafer TEST once (`split="test"`).
2. For each true class c in 0..1, draw `min(20, available)` indices without
   replacement using `np.random.default_rng(20261321 + c).choice(..., size=n_c,
   replace=False)`, sort within class, concatenate classes in order. This
   adaptive cap avoids a second class-size abort if the minority TEST class is
   smaller than 20; selection uses only labels/counts, never model outputs.
   If a class has zero TEST windows or total cases < 20, abort and report.
   Record per-class counts and total n; coverage denominator is actual n.
3. True labels are used only for stratified selection and diagnostic
   reporting; explainer/cards receive only windows.

## Primary endpoints (co-primary, primary model = logreg_flat)

1. **L3+ valid portable card rate >= 30%** and one-sided exact binomial test
   against H0 p=0.20 (p<0.05): L3+ = issued + `transport_pass` (two unseen
   held-out donors) + `specificity_calibrated` (wrong-class donors absent and
   random-interval flip rate <= 0.10 over N=100).
2. **Selective precision L3+ >= 80% at coverage >= 25%** using the
   predetermined policy: rank all cases by `working_confidence` W descending
   (unissued W=-1), select the top `k = ceil(0.25*n)` cases; coverage =
   k/n >= 25%; precision = fraction of selected with L3+. (Development
   motivating policy chosen before TEST: top-25% precision 93.3% on Wafer
   TRAIN; W=1 threshold 79.5% @ 73.3% reported as secondary.)

## Secondary endpoints (exploratory)

- L4+ `strong_except_delay`, L5+ `strong_with_delay` rates with Wilson 95%
  CIs and binomial p vs p=0.20; L0–L5; per-class L3+/L4+/L5+; failure reasons;
  TEST accuracy and TRAIN val/donor accuracy.
- Selective thresholds W {0.5,0.75,1.0} and top-25% for L3+/L4+/L5+, AP,
  model calls/time; secondary models ET current12 and MLP flat on same cases.

## Honest reporting

Report all outcomes/refusals/class heterogeneity without suppression; burn
notice added to `artifacts/burned_tests.md`; output
`artifacts/confirmatory_wafer_test_2026_12_19/report.json`.
