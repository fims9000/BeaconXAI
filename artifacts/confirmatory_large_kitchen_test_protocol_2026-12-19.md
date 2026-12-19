# Confirmatory one-shot protocol: LargeKitchenAppliances official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official LargeKitchenAppliances TEST arrays**.
Official LargeKitchenAppliances TRAIN was used for donor-isolated development
only (60 pairs/model, 5 seeds 20261274..20261278; primary config:
`logreg_flat` L3+ 29/60=48.3%, L4+ 23/60=38.3%, L5+ 7/60=11.7%, top-25% L3+
precision 93.3%; `extra_trees_current12` adaptive lengths L4+ 21/60=35.0%,
W=1 L4+ precision 87.0% @ coverage 38.3%). Official TEST never loaded in
those reports (`official_test_arrays_read: false`). After execution TEST is
burned.

## Frozen data and splits (official TRAIN only)

- Official `LargeKitchenAppliances` TRAIN via
  `aeon.datasets.load_classification(name="LargeKitchenAppliances",
  split="train")` (3 classes; 375 windows; T=720; C=1; 125/class).
- Stratified 70/30 TRAIN split seed 20261274 -> `tr`/`va`.
- Stratified 70/30 of `tr` seed 20261275 -> `fit_idx` (model) and `donor_idx`
  (BeaconExplainer donor bank/calibration, never seen by model).

## Frozen models

- **Primary `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
  C=1.0, max_iter=500, random_state=0), scale=True)` on flattened `[720]`
  windows, primary lengths `(5,7,9,12,16,20,24)`.
- **Secondary (exploratory only):**
  - `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)` on 12
    window features, primary lengths;
  - `extra_trees_adaptive`: same model, prespecified scale-adaptive lengths
    `(36,58,79,115,158,216)` (fractions 0.05/0.08/0.11/0.16/0.22/0.30 of
    T=720, cap 252; secondary config from development);
  - `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
    max_iter=80, early_stopping=True, random_state=0), scale=True)`,
    primary lengths.
  Same `fit_idx`, donor bank; models trained once.

## Frozen BeaconExplainer config (primary and secondary)

`budget=25`, `n_random=100`, `specificity_threshold=0.10`,
`selector="ranked_cal"`, `max_intervals=1`, `taper=2`,
`max_changed_fraction=0.35`, `noise_std_fraction=0.10`, `noise_repeats=5`,
`delay_fraction=0.10`, `beam_width=15`; per-case seed
`20261274 + case_index`; `explain_best_target`.

## Frozen official TEST case selection (single opening)

1. Load official LargeKitchenAppliances TEST once (`split="test"`).
2. For each true class c in 0..2, draw `min(20, available)` indices without
   replacement using `np.random.default_rng(20261274 + c).choice(...)`,
   sort within class, concatenate classes in order; record actual per-class
   counts and total n. If any class has zero TEST windows or total n < 20,
   abort and report without substitution. True labels used only for
   stratified selection and diagnostics; cards receive windows only.

## Primary endpoints (co-primary, primary model = logreg_flat)

1. **L3+ valid portable card rate >= 30%** and one-sided exact binomial test
   against H0 p=0.20 (p<0.05): L3+ = issued + `transport_pass` (two held-out
   unseen donors) + `specificity_calibrated` (wrong-class donors absent and
   random-interval flip rate <= 0.10 over N=100).
2. **Selective precision L3+ >= 80% at coverage >= 25%** using the
   predetermined policy: rank all cases by `working_confidence` W descending
   (unissued W=-1), select top `k = ceil(0.25*n)` cases; coverage = k/n >= 25%;
   precision = fraction selected with L3+. (Development motivation: top-25%
   precision 93.3%; W=1 L3+ precision 80.0% @ coverage 50% reported as
   secondary.)

## Secondary endpoints (exploratory)

- L4+ `strong_except_delay`, L5+ `strong_with_delay` rates with Wilson 95%
  CIs and binomial p vs p=0.20; L0–L5; per-class L3+/L4+/L5+; failure reasons;
  TEST accuracy on selected subset and TRAIN val/donor accuracy.
- Selective W {0.5,0.75,1.0} and top-25% for L3+/L4+/L5+, AP, model calls/time.
- Secondary models/configs above on same frozen TEST cases; no tuning or
  substitution of primary decision.

## Honest reporting

Report all outcomes/refusals/heterogeneity without suppression; burn notice
added to `artifacts/burned_tests.md`; output
`artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json`.
