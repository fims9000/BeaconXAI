# RUN_LOG — PTB-XL beat-level fold-9 diagnostic (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 never read/downloaded/listed. Exploratory
fold-9 diagnostic (selection on fold 9), NOT confirmatory. No edits to frozen
artifacts or `.research`; no commit; no `aeon`; `beaconxai/explainer.py`
untouched. Only new repo write: `artifacts/ptbxl_beat_diag_2026_12_26/`.

## Code / data versions

- Script: `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  SHA-256 `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`
- Frozen arms (read-only): `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  SHA-256 `00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`
  (fit 6000 records 3000/class, donor 1000 500/class, val 200 100/class fold 9;
  patient overlap across arms 0).
- Download manifest (read-only): `download_manifest.json`
  SHA-256 `66f562cd00474c45e11376c68424f76dc7507c5170a3c06b6d97d362ea895caf`;
  all 7200 cached `records100` records hash-verified before use.
- Data: Lead II, 100 Hz, 10 s cached records in `/tmp/opencode/ptbxl`; E3
  load exclusions 0.
- Model: `ptbxl_models.make_model("extra_trees_current12")` fitted on beat
  windows (not the frozen record-level pickle).
- Explainer: standard `beaconxai.explainer.BeaconExplainer`.

## Beat extraction / config

- R-peaks: full-record Lead II z-scored (population std);
  `scipy.signal.find_peaks(distance=30, prominence=0.8)`; interior peaks only.
- Beat window: T=80 samples (0.8 s), `[p-40, p+40)`, per-beat z-score
  `(x-mean)/max(std,1e-8)` (population std). Label = record-level NORM vs
  abnormal (y).
- Beat pools (all valid interior beats): fit 78,075 beats; donor 12,962;
  val 2,646.
- Deterministic per-class sampling from frozen arms, caps per class
  3000/500/100 (seeds 2026122601/02/03 + class): sampled fit 6000
  (3000/3000; 3842 records, 3672 patients), donor 1000 (500/500; 636 records,
  625 patients), val 200 (100/100; 125 records, 124 patients). All sampled val
  beats fold 9; sampled patient overlap across arms 0.
- Config: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, n_random 100,
  specificity_threshold 0.10, taper 2, noise_std_fraction 0.10, noise_repeats 5,
  delay_fraction 0.10, max_changed_fraction 0.35, max_intervals 1,
  beam_width 15, min_mask_fraction 0.0, selector `ranked_cal`,
  candidate_selection `length_balanced`; target `1-pred`; case seed
  `2026122606+ci`.

## Exact commands

```
# smoke test (2 cases, /tmp only)
.venv/bin/python artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py \
  --max-cases 2 --workers 2 --out-dir /tmp/opencode/ptbxl_beat_smoke

# full run
.venv/bin/python artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py \
  --workers 4 --out-dir artifacts/ptbxl_beat_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_beat_diag_2026_12_26/run_stdout.log
```

Wall time total 37.43 s (extraction fit 2.56 s, donor 0.45 s, val 0.09 s;
model fit 0.26 s; cards 34.0 s with 4 workers; per-case mean 0.676 s,
median 0.806, max 1.213). All 200 cases completed (no time cap, no partial).

## Results

- Model val accuracy: **0.750** (threshold 0.70 -> card run executed);
  confusion rows=true cols=pred `[[86,14],[36,64]]`; per-class 0.86 / 0.64.
- Issued: 151/200 = **0.755**.
- L3+: 57/200 = **0.285**.
- L4+: 44 (0.22); L5+: 5 (0.025).
- Transport among issued: 67/151 = **0.444**.
- Specificity among issued: 140/151 = **0.927**.
- Failure reasons (all): `no_working_interval` 49, `transport_failed` 84,
  `delay_failed` 39, `noise_failed` 11, `non_specific` 10, `full_verified` 5,
  `seam_failed` 2. Levels 0..5: 49, 84, 10, 13, 39, 5.
- Mask lengths (issued): `{4:10, 5:6, 6:9, 7:8, 9:28, 12:12, 13:12, 16:10,
  18:12, 20:17, 24:27}`; mean 13.88, median 13.
- Gates on issued: transport 67, specificity 140, minimal 151, seam 146,
  noise 114, delay 31.

## Verdict (exploratory only)

Beat-level T=80 raises transport among issued from 0.269 (record-level T=1000
standard diagnostic) to 0.444, L3+ from 0.15 to 0.285, L4+ 24 -> 44, L5+ 6 -> 5
(with higher issued 0.725 -> 0.755 and specificity 0.869 -> 0.927; val acc
0.71 -> 0.75 although different model input/table). This supports the
short-series hypothesis directionally, but transport remains below the 0.65
no-burn threshold and this is a single exploratory fold-9 config; any choice
informed by fold 9 needs a NEW protocol freeze before a one-shot fold-10 test.
