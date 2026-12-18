# BEACON-R v4 exploratory study protocol (18 Dec 2026)

Branch: `experiment/beacon-r-v4`, based on `experiment/beacon-r-v3`. This is
an **exploratory development study on internal validation only**. Official
TEST arrays are NEVER loaded. Only official TRAIN arrays of `Libras`,
`HandMovementDirection`, `Heartbeat`, `EthanolConcentration` are used on the
same five stratified 70/30 splits as the v3 repeated-split check
(`seed ∈ {20261219, 20261220, 20261221, 20261222, 20261223}`).

## Purpose

v3 showed a robust gain from local/cross-channel features for ExtraTrees over
current12 (+3.1 pp, 16/20 wins vs catch24 LR), while the hybrid additive model
looked strong on one split but not on repeated splits and remained large
(about 24–36 rules + 32 base terms). This iteration tests three focused
changes:

1. **Multi-scale local features** (`local_multiscale`): concatenate the v3
   local/cross-channel descriptors at segment counts 2, 4 and 8, keeping only
   scales with segment length >= 8 samples (plus the adaptive fallback).
2. **Supervised shapelet features** (`shapelet`): fit
   `aeon.transformations.collection.shapelet_based.RandomShapeletTransform`
   on each training split only (`n_shapelet_samples=300`, `max_shapelets=30`,
   shapelet length min `max(3, min(10, T//8))`, max `max(min_len, min(50,
   T//4))`, `random_state=seed`, `n_jobs=1`), and obtain distances for
   training and validation windows. Combine with local segment features as
   `local_shapelet` (concatenation).
3. **Compact and sparse hybrid additive models**:
   - `compact_hybrid`: same explicit rule mining as v3 but reduced capacity
     (`n_estimators=20`, `max_candidates_per_class=30`,
     `max_rules_per_class=4`, `base_top_k=12`, stability 5 splits with
     `min_stability=0.6`, L2 readout `C=0.5`, `class_weight=balanced`);
   - `sparse_hybrid`: the same compact configuration with an elastic-net
     readout (`solver="saga"`, `l1_ratio=0.5`, `C=0.5`), intended to shrink
     unused base terms and rules while preserving the exact additive
     decomposition;
   - `hybrid_v3_stable` is the v3 reference (`base_top_k=32`, max 8
     rules/class, L2) evaluated on `local_segment` for same-split comparison.

Fixed baselines (ExtraTrees and standardized logistic regression) are
evaluated on every representation with the same settings as v2/v3. MiniRocket
is included as a diagnostic ceiling. All methods preserve exact additive
decomposition when applicable (`max_abs_error < 1e-10`).

## Exploratory decision rule

No confirmatory claim is made. A direction is considered promising for a
subsequent predeclared protocol on fresh datasets only if it shows, over the
20 dataset×seed cells, either:

- a new representation improves macro balanced accuracy over its matched
  `local_segment` baseline by at least +2.0 pp with at least 15/20 wins; or
- `compact_hybrid` or `sparse_hybrid` improves mean macro balanced accuracy
  over `local_segment:hybrid_v3_stable` and over the matched fixed baseline by
  at least +2.0 pp with at least 15/20 wins, keeps exact decomposition, and
  retains mean own-class rule coverage >= 0.5.

All negative/partial results are preserved. No adaptation mechanism is built;
no official TEST is read or reused.

## Reproducibility

Implementation: `beaconxai/rule_evidence_v4.py`,
`scripts/run_rule_evidence_v4_exploratory.py`; output:
`artifacts/rule_evidence_v4_exploratory_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v4_exploratory.py \
  --out artifacts/rule_evidence_v4_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
