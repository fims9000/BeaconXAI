# Model-agnostic donor-isolated protocol (19 Dec 2026)

Goal: test whether BEACON verified cards survive a change of model class, as
required by the Phase-3 gate. Official TRAIN ElectricDevices only; official
TEST never loaded. Exploratory, not confirmatory. One split seed
(20261219) was probed during adapter development with raw flattened
LogisticRegression/MLP; the full 5-seed run is disclosed as post-hoc
exploratory.

## Split and common explainer config (identical to donor-isolated protocol)

For each seed `20261219..20261223`: stratified 70/30 official-TRAIN split
gives `tr`/`va`; stratified 70/30 of `tr` (seed+1) gives disjoint
`fit_idx` (model) and `donor_idx` (BeaconExplainer donor bank, unseen by the
model); 12 validation cases via `audit._select_cases`. BeaconConfig:
lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100, specificity
threshold 0.10, selector ranked_cal, max_intervals 1; per-pair seed
`split_seed + validation_position`; `explain_best_target`.

## Models (three classes)

1. `extra_trees_current12`: `FeatureExtraTrees(300, seed=20261219)` on the
   12 generic window features (already reported in donor-isolated benchmark;
   rerun here for identical bookkeeping).
2. `logreg_flat`: `SklearnWindowAdapter(LogisticRegression(C=1.0,
   max_iter=500, random_state=0), scale=True)` on flattened `[T*C]` windows.
3. `mlp_flat`: `SklearnWindowAdapter(MLPClassifier(hidden_layer_sizes=(64,),
   max_iter=80, early_stopping=True, random_state=0), scale=True)` on
   flattened windows.

Model seeds are fixed as above; no model hyperparameter tuning on validation
labels beyond these prespecified settings.

## Endpoints and selection

- Validation and donor-set accuracy of each model.
- Issued rate, L0–L5 distribution, mean level, model calls/time.
- Primary validity endpoint: **valid portable card (L3+)** = issued card with
  `transport_pass` (two held-out donors unseen by model) and
  `specificity_calibrated` (wrong-class donors absent, random-interval flip
  rate <= 0.10 across N=100).
- Strict endpoint: **strong_except_delay (L4+)** adds minimal + seam + noise
  gates; **strong_with_delay (L5+)** adds delay unchanged.
- Selective risk/coverage using working-only score W (and issued mask):
  threshold W>=1.0; and prespecified top-25% coverage by ranking W descending
  (unissued W=-1), k=ceil(0.25*60)=15, reporting precision/recall for L3+ and
  L4+ separately. AP of W for L3+ and L4+ among issued cards.
- Paired per-seed summaries and pooled 60-pair rates; no claim of
  confirmatory significance (seeds reuse the same official TRAIN pool).

Output: `artifacts/model_agnostic_benchmark_2026_12_19/`.
