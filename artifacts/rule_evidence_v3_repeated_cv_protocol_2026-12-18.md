# BEACON-R v3 repeated-split stability check protocol (18 Dec 2026)

Branch: `experiment/beacon-r-v3`. Exploratory follow-up to the fixed-split v3
study. **Official TEST arrays are never loaded**; only official TRAIN arrays
of `Libras`, `HandMovementDirection`, `Heartbeat` and
`EthanolConcentration` are used.

## Purpose

The fixed internal split of v3 produced a promising `local_segment` hybrid
result (macro balanced accuracy 0.5945 vs 0.6201 MiniRocket ceiling and 0.529
local-segment logistic baseline), but the split is small and was already
used in earlier diagnostics. This check estimates split-to-split stability
with five fixed stratified 70/30 splits of official TRAIN
(`seed ∈ {20261219, 20261220, 20261221, 20261222, 20261223}`). It is still
exploratory: no hyperparameter selection is performed and the validation
folds are internal only.

## Fixed methods (all hyperparameters identical to v3)

- ceiling: `MiniRocketClassifier(n_kernels=2000, class_weight="balanced")`
  on raw windows `[N, C, T]`;
- fixed baselines: `current12:extra_trees`,
  `catch24:logistic_regression`, `local_segment:extra_trees`,
  `local_segment:logistic_regression`;
- rule variants: `local_segment:v2_bank`,
  `local_segment:hybrid_bank`, `local_segment:hybrid_stable`,
  `catch24:hybrid_stable`.

Reported per dataset and seed: accuracy, balanced accuracy, macro-F1,
worst-class recall, own-class rule coverage, accuracy on accepted, exact
decomposition error. Aggregates: macro balanced accuracy mean±std over five
splits; per-dataset mean±std; paired differences of hybrid variants against
matched linear baseline and rules-only v2 across the 20 dataset×seed cells,
with exact decomposition required for all fits. No TEST, no adaptation, no
confirmatory claim.

## Reproducibility

Script: `scripts/run_rule_evidence_v3_repeated_cv.py`. Output:
`artifacts/rule_evidence_v3_repeated_cv_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_rule_evidence_v3_repeated_cv.py \
  --out artifacts/rule_evidence_v3_repeated_cv_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
