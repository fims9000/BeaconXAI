# Executable counterfactual intervention card prototype protocol (18 Dec 2026)

This is a **product-prototype demonstration**, not a confirmatory method
evaluation. It uses only the official TRAIN array of UEA Epilepsy (which was
used in an earlier historical counterfactual track, so it is not a fresh
holdout); official TEST is never loaded. The goal is to produce an
expert-facing executable card: a verified counterfactual edit with transport,
minimality, specificity, robustness and admissibility evidence.

- Fixed split: official TRAIN 70/30 stratified, `seed=20261219`.
- Black-box model: ExtraTrees (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`) on the existing 12
  statistical window features per channel; predictions via `predict_proba`.
- Intervention operator: 10 equal time bins, all channels, 2-sample taper,
  masks of 1–3 bins (175 candidates), changed-sample cap 0.35; donor
  replacement is applied to the raw window and features are recomputed.
- Donors: for target class B, choose training examples of class B predicted B
  by the model, take up to 100 nearest to x by mean squared distance; first
  two are working donors (used for search/audit), next two are held-out
  verification donors. No validation labels enter donor selection.
- Deterministic card selection: scan validation cases in index order and
  candidate targets in descending predicted probability (excluding predicted
  A); take the first pair for which a 1–3-bin mask flips A→B on both working
  donors. If none exists, emit a refusal card.
- Card checks: working/held-out donor outcomes; local minimality by deleting
  each interval and checking certification on working donors; negative
  controls (donor from another class, 10 random same-size masks); seam jumps
  against TRAIN q99 adjacent differences; noise perturbations
  (0.1*train_std, 5 seeds); 10% time shift with edge filling (unchanged mask);
  exact channel deltas in original units; total model-window evaluations.
- Output: `artifacts/counterfactual_card_prototype_2026_12_18/` with
  `card.json`, `card.md`, `card_overview.png`; replay script
  `scripts/replay_counterfactual_card.py` verifies PASS/FAIL.

Reproduce:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/build_counterfactual_card.py \
  --out artifacts/counterfactual_card_prototype_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
python scripts/replay_counterfactual_card.py \
  artifacts/counterfactual_card_prototype_2026_12_18/card.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
