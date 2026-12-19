# Donor-isolated model-agnostic protocol: Wafer (19 Dec 2026)

Exploratory development on official TRAIN only; official TEST never loaded.
Second fresh-dataset candidate after PPAG TEST aborted due to class-size
protocol (see burned_tests.md). Wafer: 2 classes (train counts 903/97),
1000 official TRAIN windows, T=152, C=1. One split seed (20261321) was
probed during dataset screening (ET L4+ 3/12, LogReg L4+ 9/12, MLP 1/12);
the full 5-seed run is post-hoc exploratory and disclosed.

- Seeds: 20261321..20261325.
- Splits per seed: stratified 70/30 official TRAIN -> tr/va; stratified
  70/30 tr seed+1 -> fit_idx (model) / donor_idx (BeaconExplainer donor
  bank unseen by model); 12 validation cases via `audit._select_cases`.
  Note minority class has ~21 donor windows per split; donor requirement
  is 4 target donors (2 working + 2 held-out).
- Models: `extra_trees_current12` (FeatureExtraTrees(300, base.SEED) on 12
  window features), `logreg_flat` (SklearnWindowAdapter(LogisticRegression(
  C=1.0,max_iter=500,random_state=0), scale=True)), `mlp_flat`
  (SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
  max_iter=80,early_stopping=True,random_state=0), scale=True)).
- BeaconConfig: lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100,
  specificity threshold 0.10, selector ranked_cal, max_intervals 1,
  per-pair seed `split_seed + validation_position`; `explain_best_target`.
- Endpoints: issued, L0-L5, L3+ valid portable, L4+ strong_except_delay,
  L5+ strong_with_delay, selective W thresholds/top-25% for L3+/L4+/L5+,
  AP, model calls/time, accuracy. Output:
  `artifacts/model_agnostic_wafer_2026_12_19/`.
