# Donor-isolated model-agnostic protocol: ProximalPhalanxOutlineAgeGroup (19 Dec 2026)

Exploratory development on official TRAIN only; official TEST never loaded.
After the ElectricDevices confirmatory TEST, this explores a second UCR
dataset (ProximalPhalanxOutlineAgeGroup, 3 classes, 400 TRAIN windows,
T=80, 1 channel) with the identical donor-isolated model-agnostic protocol
and frozen config. One split seed (20261301) was probed during script
generalization (ET/logreg/MLP: L4+ 7/4/2 of 12); the full 5-seed run is
disclosed as post-hoc exploratory and must be confirmed on official TEST
only with a separately frozen one-shot protocol.

- Seeds: 20261301..20261305.
- Splits per seed: stratified 70/30 official TRAIN -> tr/va; stratified
  70/30 tr seed+1 -> fit_idx (model) / donor_idx (BeaconExplainer donor
  bank unseen by model); 12 validation cases via `audit._select_cases`.
- Models: `extra_trees_current12` (FeatureExtraTrees(300, base.SEED) on 12
  window features), `logreg_flat` (SklearnWindowAdapter(LogisticRegression(
  C=1.0,max_iter=500,random_state=0), scale=True)), `mlp_flat`
  (SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
  max_iter=80,early_stopping=True,random_state=0), scale=True)).
- BeaconConfig: lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100,
  specificity threshold 0.10, selector ranked_cal, max_intervals 1,
  per-pair seed `split_seed + validation_position`; `explain_best_target`.
- Endpoints: issued, L0-L5, L3+ valid portable, L4+ strong_except_delay,
  L5+ strong_with_delay, selective W thresholds and top-25% coverage for
  L3+/L4+/L5+, AP, model calls/time, accuracy. Output:
  `artifacts/model_agnostic_ppag_2026_12_19/`.
