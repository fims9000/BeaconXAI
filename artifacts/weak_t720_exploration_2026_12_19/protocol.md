# Weak T=720 multiclass TRAIN exploration protocol (19 Dec 2026)

Goal: find a principled BEACON configuration/model that yields verified cards
on weak T=720 multiclass datasets using official TRAIN only. Exploratory, not
confirmatory. Official TEST arrays are never requested or loaded.

## Datasets and seeds (official TRAIN only)

- RefrigerationDevices (3 classes, 375 TRAIN, T=720), seeds 20261259..63.
- ScreenType (3 classes, 375 TRAIN, T=720), seeds 20261284..88.
- LargeKitchenAppliances (3 classes, 375 TRAIN, T=720), optional,
  seeds 20261274..78.

Each seed uses the exact donor-isolated split protocol of
`scripts/run_donor_isolated_benchmark.py`:
stratified 70/30 official TRAIN -> `tr`/`va` (random_state=seed);
stratified 70/30 of `tr` -> `fit_idx` (model only) / `donor_idx`
(BeaconExplainer donor bank only, random_state=seed+1);
12 validation cases via `audit._select_cases`; per-case explainer seed
`split_seed + validation_position`; evaluate `explain_best_target`.

## Models (frozen)

1. `extra_trees_current12`: `FeatureExtraTrees(300, base.SEED)`.
2. `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
   max_iter=500, random_state=0), scale=True)`.
3. `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
   max_iter=80, early_stopping=True, random_state=0), scale=True)`.

## Length helper and candidate configurations (frozen before screening)

`adaptive_lengths(T, fractions, include_short, short, max_changed_fraction)`:
for each fraction `f`, `L = clamp(round(f*T), 2, int(max_changed_fraction*T))`;
optionally union with the existing short lengths `(5,7,9,12,16,20,24)`;
return sorted unique lengths. For T=720 and fractions
`(0.05, 0.08, 0.11, 0.16, 0.22, 0.30)` this gives
`(36, 58, 79, 115, 158, 216)` (all <= 0.35*T = 252).

Fixed config candidates (all keep `n_random=100`,
`specificity_threshold=0.10`, `selector=ranked_cal`, defaults otherwise):

- `short7_b25`: lengths (5,7,9,12,16,20,24), budget 25,
  max_intervals=1.
- `adaptive6_b25`: lengths (36,58,79,115,158,216), budget 25,
  max_intervals=1.
- `mixed_b25`: short7 union adaptive6, budget 25, max_intervals=1.
- `grid_mixed_b25`: `range(5,25,2)` union adaptive6, budget 25,
  max_intervals=1.
- Optional follow-ups only if a config/model is promising on the 1-seed
  screen: `mixed_mi2_b25` (same lengths as mixed, max_intervals=2,
  beam_width=15, budget 25), `mixed_b50` (mixed, budget 50),
  `adaptive6_b50` (adaptive6, budget 50).

## Screening and promotion rule (pre-specified)

1. One-seed screen (first seed of each dataset) for each model on
   RefrigerationDevices and ScreenType with the four primary configs
   `short7_b25`, `adaptive6_b25`, `mixed_b25`, `grid_mixed_b25`;
   LargeKitchenAppliances is run only if time permits or if primary results
   motivate it.
2. A (dataset, model, config) run is promoted to 5 seeds if on the 1-seed
   screen it reaches at least one of: L3+ >= 3/12; L4+ >= 2/12; or
   issued >= 4/12 with L3+ >= 2/12. In addition, the single best primary
   config per (dataset, model) by 1-seed ranking (L4+, then L3+, then issued,
   then W=1 L3+ coverage) is promoted to 5 seeds so every model/dataset has a
   5-seed best-config estimate even if the absolute threshold is missed.
3. Optional multi-interval / budget-50 follow-ups are screened on 1 seed for
   the best model/config per dataset and promoted to 5 seeds only under the
   same rule.
4. Thresholds/gates/specificity calibration are never modified.

## Endpoints reported

Per (dataset, config, model, seed set): model val/donor accuracy, issued
count/rate, L0-L5 distribution, L3+ = issued + transport_pass +
specificity_calibrated, L4+ strong_except_delay, L5+ strong_with_delay,
selective metrics using working-only W thresholds {0.5,0.75,1.0} and
top-25% coverage (k=ceil(0.25*n)) for L3+/L4+/L5+, AP, failure-reason counts
(including no_working_interval), model calls, seconds per card and wall time.
