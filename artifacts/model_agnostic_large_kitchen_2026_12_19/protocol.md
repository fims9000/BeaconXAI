# Model-agnostic donor-isolated protocol: LargeKitchenAppliances TRAIN (19 Dec 2026)

Pre-specified before running the benchmark. Mirrors
`scripts/run_model_agnostic_benchmark.py` (ElectricDevices) and the
donor-isolated split protocol, restricted to official TRAIN of
LargeKitchenAppliances. Official TEST is never loaded (`split="train"` only).
Exploratory, not confirmatory.

## Dataset

- `LargeKitchenAppliances` official TRAIN only: 375 windows, 3 classes
  (labels `1`, `2`, `3`; 125 windows each), univariate, length `T=720`.
- 5 split seeds: `20261274, 20261275, 20261276, 20261277, 20261278`.
- For each seed: stratified 70/30 split of official TRAIN gives `tr`/`va`;
  stratified 70/30 split of `tr` with `random_state=seed+1` gives disjoint
  `fit_idx` (model fitting) and `donor_idx` (BeaconExplainer donor bank);
  12 validation positions per seed are selected by `audit._select_cases`
  (one per true class, then fill in validation order), giving 60 pairs per
  model/config.

## Models (three classes, same as ElectricDevices protocol)

1. `extra_trees_current12`: `FeatureExtraTrees(300, seed=base.SEED)` on the 12
   generic window features.
2. `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
   max_iter=500, random_state=0), scale=True)` on flattened `[T*C]` windows.
3. `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
   max_iter=80, early_stopping=True, random_state=0), scale=True)` on
   flattened `[T*C]` windows.

No model hyperparameter tuning on validation labels; model seeds are fixed.

## Explainer configuration and endpoints

Primary config: `BeaconConfig(lengths=(5,7,9,12,16,20,24), budget=25,
n_random=100, specificity_threshold=0.10, selector="ranked_cal",
max_intervals=1)`; per-pair seed `split_seed + validation_position`;
`explain_best_target`.

Endpoints:
- Validation and donor-set accuracy of each model; model fit time.
- Issued rate, L0–L5 distribution, mean level, failure-reason tallies.
- **L3+ valid portable**: issued + `transport_pass` (two held-out donors unseen
  by the model) + `specificity_calibrated` (wrong-class donors absent,
  random-interval flip rate <= 0.10 across N=100).
- **L4+ strong**: `strong_except_delay` (adds minimal, seam, noise gates);
  **L5+ delay**: `strong_with_delay` (adds delay unchanged).
- Selective metrics for L3+ and L4+ using working-only confidence W and issued
  mask: W=1.0 (and reported 0.5/0.75) precision/coverage/recall with 95%
  Wilson CI on precision; prespecified top-25% coverage by W descending
  (unissued W=-1), k=ceil(0.25*60)=15, precision/coverage/recall with Wilson
  CI; average precision (AP) among issued cards.
- Model calls and wall-clock seconds per card/model.

## Secondary configuration (pre-specified, scale-adaptive length grid)

Because `T=720` is much longer than ElectricDevices, the primary absolute
length grid spans only <=3.3% of the window. A secondary config uses a
scale-adaptive length grid derived from prespecified fractions of `T`:

fractions `(0.05, 0.08, 0.11, 0.16, 0.22, 0.30)` of `T=720`, each rounded
with Python `round()` to an integer and capped at `floor(0.35*T)=252`:

`lengths = (36, 58, 79, 115, 158, 216)`.

All other model, split, explainer (`budget=25, n_random=100,
specificity_threshold=0.10, selector="ranked_cal", max_intervals=1`) and
endpoint settings are unchanged. This secondary config is evaluated only if
the primary stage completes without error within 1800 s wall time; it is
reported separately and labelled secondary/exploratory (no multiplicity
adjustment, no tuning).

## Checks and limitations

- Checks: donor bank disjoint from model-fit indices; only official TRAIN
  requested; official TEST arrays never read.
- `extra_trees_current12` on LargeKitchenAppliances was already reported in
  `artifacts/donor_isolated_benchmark_2026_12_19/large_kitchen_appliances/`
  (L4+ 19/60, L3+ 34/60); the rerun is for identical bookkeeping/consistency,
  not a fresh dataset result. New primary value is `logreg_flat` and
  `mlp_flat`, plus the secondary adaptive grid if feasible.
- 5 split seeds resample the same 375-window TRAIN pool; pairs are correlated
  across seeds/cases and Wilson CIs are marginal, not confirmatory. No
  confirmatory significance claim.
- Flattened linear/MLP models have very different accuracy and decision
  smoothness from ExtraTrees; BEACON validity is conditional on the model and
  not a pure model-agnostic guarantee.
- Wall times depend on hardware/single-thread env settings; required env
  `PYTHONWARNINGS=ignore OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  MKL_NUM_THREADS=1`.

Output: `artifacts/model_agnostic_large_kitchen_2026_12_19/`.
