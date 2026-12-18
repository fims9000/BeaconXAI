# Local-multiscale model counterfactual card protocol (19 Dec 2026)

Motivation: global-window features can make model responses to segment edits
largely insensitive to position (specificity bottleneck). `local_multiscale`
features encode local sub-window statistics and previously matched
`current12:ExtraTrees` balanced accuracy on ElectricDevices (0.764 vs 0.768).
This tests whether such a locally aware tree model yields more strong
counterfactual cards under the frozen calibrated-specificity protocol.

Only official TRAIN ElectricDevices; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

Protocol:
- model: `local_multiscale:ExtraTrees` — features from
  `extract_multiscale_local_features(windows, segment_counts=(2,4,8),
  min_segment_length=8)`; ExtraTreesClassifier(300, max_features="sqrt",
  min_samples_leaf=1, class_weight="balanced",
  random_state=20261219); matches feature-check model;
- same 5 splits/12 validation cases/target `B`/donor rules/175 masks as
  calibrated-specificity protocol; full audit N=100 geometry-matched interval
  controls, calibrated specificity wrong-class clear and random flip rate
  <=10%; selectors `first_fit`, `ranked_cal`, oracle; endpoints
  `strong_except_delay` and `strong_with_delay`;
- primary comparison: calibrated strong_except_delay of local_multiscale
  `first_fit`/`ranked_cal` vs current12 reference main results (first_fit
  1/60, ranked_cal 2/60, oracle 3/60), using paired bootstrap vs reference
  constant rate; report validation accuracy/BA, issued, status funnel,
  candidate tiers, delay modes and per-pair strong masks. Validate on
  replication/other datasets only if positive here.

Output: `artifacts/card_local_multiscale_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --model-kind local_multiscale_et \
  --dataset electric_devices_main --aeon-name ElectricDevices \
  --protocol artifacts/card_local_multiscale_protocol_2026-12-19.md \
  --seeds 20261219 20261220 20261221 20261222 20261223 \
  --out artifacts/card_local_multiscale_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
