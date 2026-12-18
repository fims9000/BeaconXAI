# Raw-timepoint ExtraTrees card protocol (19 Dec 2026)

Motivation: global window statistics (current12) may blur temporal position and
cause low specificity of segment edits. A tree model on raw time samples can
split at exact time indices, potentially yielding position-specific cards.
Only official TRAIN ElectricDevices; official TEST never loaded. Exploratory,
not confirmatory.

Model: ExtraTreesClassifier(300 trees, max_features="sqrt",
min_samples_leaf=1, class_weight="balanced", random_state=20261219) on raw
flattened [T*C] windows (96 values for ElectricDevices). A quick single-split
check gave accuracy ~0.76–0.78 / BA ~0.68–0.71 (lower than current12 ET
~0.77–0.83 BA, but acceptable baseline).

Protocol: same 5 stratified 70/30 TRAIN splits (`seeds=20261219…23`), 12
validation cases/split, target second-highest alternative, 2 working + 2
held-out donors, 10 bins, 175 masks, full audit with 100 geometry-matched
interval random controls for final and ranking specificity, calibrated
specificity (wrong-class clear and random flip rate <=0.10), selectors
`first_fit`, `ranked_cal`, oracle; endpoints strong_except_delay and
strong_with_delay. Primary comparison: raw ET `ranked_cal` calibrated
strong_except_delay vs current12 ET reference (2/60; oracle 3/60). Report
accuracy/BA, issued/strong counts, statuses, candidate tiers, delay modes and
paired bootstrap CI (2000 pair resamples, seed 20261219). Replicate only if
positive.

Output: `artifacts/card_raw_et_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --model-kind raw_et \
  --dataset electric_devices_main --aeon-name ElectricDevices \
  --protocol artifacts/card_raw_et_protocol_2026-12-19.md \
  --seeds 20261219 20261220 20261221 20261222 20261223 \
  --out artifacts/card_raw_et_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
