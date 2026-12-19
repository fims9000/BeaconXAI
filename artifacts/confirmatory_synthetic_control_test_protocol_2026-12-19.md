# Confirmatory one-shot protocol: SyntheticControl official TEST (frozen 19 Dec 2026)

Status: **frozen before opening official SyntheticControl TEST arrays**.
Official SyntheticControl TRAIN was used for leak-free development (15+
datasets screened; full report
`artifacts/fresh_dataset_search_2026_12_19/report.json`). Public metadata:
TRAIN 300, TEST 300, T=60, 6 classes, C=1. Official TEST has zero prior repo
mentions and is absent from `artifacts/burned_tests.md`. After this single
opening, SyntheticControl official TEST is burned for exploratory tuning.

## Development disclosure (leak-free target selection)

- 5 seeds `20262101..20262105`, donor-isolated 12 cases/split = 60 pairs;
  `logreg_flat` + `mixed_b25` + explicit
  `explain_best_target(selection="working")` (held-out transport never used
  to choose target).
- Development: issued 53/60; L3+ 39/60 = 65.0% (Wilson 52.4–75.8%, exact
  binomial p vs p=0.20 < 0.0001); L4+ 39/60 = 65.0%; L5+ 5/60 = 8.3%;
  W=1 selective L3+/L4+ 39/46 = 84.8% at coverage 46/60 = 76.7%;
  pooled top-25% L3+ 12/15 = 80.0% (seed-stratified 13/15 = 86.7%);
  validation accuracy 0.847; ~6078 calls/card.
- Seed 20262101 was the 1-seed screen and is included in the 5-seed block
  (disclosed); all development is official TRAIN only.
- The development config pinned the historical candidate pre-audit policy
  `candidate_selection="margin_top"` (top-25 by working margin; implemented in
  the codebase before the later `length_balanced` default). The final protocol
  explicitly pins `candidate_selection="margin_top"` for reproducibility.
  (A separate TRAIN check of the new `length_balanced` default gave L3+
  41/60, L4+ 40/60, W=1 81.6% @ 81.7%, top-25% 73.3%; it is NOT the primary
  config and is not substituted after TEST.)

## Frozen TRAIN split and models (official TRAIN only)

1. Load official TRAIN via
   `aeon.datasets.load_classification(name="SyntheticControl",
   split="train")`; map sorted unique TRAIN labels to 0..5.
2. Stratified 70/30 TRAIN split seed `20262101` -> `tr`/`va`.
3. Stratified 70/30 of `tr` seed `20262102` -> `fit_idx` (model only) and
   `donor_idx` (BeaconExplainer donor bank/calibration, unseen by model).
4. **Primary model `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
   C=1.0, max_iter=500, random_state=0), scale=True)` on flattened `[60]`
   windows, fitted on `fit_idx` only.
5. Secondary models (exploratory only): `mlp_flat` (`SklearnWindowAdapter(
   MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, early_stopping=True,
   random_state=0), scale=True)`) and `extra_trees_current12`
   (`FeatureExtraTrees(300, seed=20261219)`), same `fit_idx` and `donor_idx`.

## Frozen BeaconExplainer config

Primary `mixed_b25`:
`lengths=(3,5,7,9,10,12,13,16,18,20,24)`,
`budget=25`, `n_random=100`, `specificity_threshold=0.10`,
`selector="ranked_cal"`, `max_intervals=1`, `beam_width=15`,
`max_changed_fraction=0.35`, `taper=2`, `noise_std_fraction=0.10`,
`noise_repeats=5`, `delay_fraction=0.10`,
`candidate_selection="margin_top"`; per-case seed
`20262101 + case_index`; explicit
`explain_best_target(window, source_id=case_index, selection="working")`
(held-out transport/seam/final gates never used to choose target).
Secondary sensitivity configs (same model where applicable):
- `logreg_short7`: logreg_flat with lengths `(5,7,9,12,16,20,24)` and same
  other fields;
- `mlp_mixed`: mlp_flat with `mixed_b25`;
- `et12_mixed`: extra_trees_current12 with `mixed_b25`.

## Frozen TEST sample rule (single opening)

1. Load official SyntheticControl TEST once (`split="test"`); map labels with
   frozen TRAIN mapping (unseen label aborts).
2. For each true class c in 0..5 draw `n_c = min(20, available_c)` indices
   without replacement using `np.random.default_rng(20262101 + c).choice(...,
   size=n_c, replace=False)`, sort within class, concatenate classes 0..5 in
   order. Public metadata suggests 50/class -> expected n=120.
3. **Abort rule (no substitution):** if any class has zero TEST windows, any
   `n_c < 20`, or total n < 116, abort without evaluating any card and record
   an aborted burned report. 116 is the minimum n for >=80% exact one-sided
   binomial power at alpha=0.05 to detect true L3+ rate 0.30 vs H0 0.20.
4. True labels are used only for stratified selection and diagnostics;
   explainer/cards receive only windows.

## Co-primary endpoints (primary model `logreg_flat`, config `mixed_b25`)

1. **L3+ valid portable card rate >= 30%** and one-sided exact binomial test
   against H0 p=0.20 (p<0.05): L3+ = issued + `transport_pass` (two held-out
   unseen donors) + `specificity_calibrated` (no wrong-class donor flips and
   N=100 random-interval flip rate <=0.10).
2. **Selective precision L3+ >= 80% at coverage >= 25%** using frozen
   working-only policy `W >= 1.0` among issued cards; coverage = selected/n;
   precision = fraction selected meeting L3+. Success requires point estimates
   coverage >=0.25 and precision >=0.80 (Wilson 95% CIs reported).

Both co-primary endpoints must succeed for a positive confirmatory claim; all
outcomes/refusals are reported without suppression.

## Secondary endpoints (exploratory, no multiplicity-adjusted claims)

- L4+ `strong_except_delay`, L5+ `strong_with_delay` rates with Wilson 95% CIs
  and exact binomial p vs p=0.20; L0–L5; issued rate; failure reasons;
  per-class L3+/L4+/L5+; TEST accuracy; TRAIN val/donor accuracy.
- Selective W thresholds {0.5,0.75,1.0} and pooled top-25% k=30 for L3+/L4+/L5+,
  AP, model calls/time; secondary configs/models above on same 120 cases.

## Output and governance

Output `artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json`,
protocol SHA-256 recorded, UTC run timestamps, `official_test_arrays_read:
true`, burn row added to `artifacts/burned_tests.md`.
