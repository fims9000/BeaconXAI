# RUN_LOG — PTB-XL standard BeaconExplainer fold-9 diagnostic (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 never read/downloaded/listed. Exploratory
fold-9 diagnostic (selection/interpretation on fold 9), NOT confirmatory.
No edits to frozen artifacts or `.research`; no commit; no `aeon`.
This new directory is the only repo write (`git status --short` shows only
`?? artifacts/ptbxl_standard_diag_2026_12_26/`).

## Code / data versions

- Script: `artifacts/ptbxl_standard_diag_2026_12_26/run_standard_diag.py`
  SHA-256 `fe04ffc4a1bf8b0e60ba0b6b6283fd4ab7152df7171e4dd02aa1430ceaded502`
- Explainer: standard `beaconxai.explainer.BeaconExplainer` (not
  `ProposalBeaconExplainer`).
- Frozen selected model: `/tmp/opencode/ptbxl/frozen_artifacts/model_extra_trees_current12.pkl`,
  SHA-256 `b44cf1fcf5fb3ac9be0f5e7f3bd28ba8e1a42851e2ee01aa1c04cc4489a2b847`
  (verified equal to `LOCK_MANIFEST.json` expected SHA; val accuracy 0.7100).
- Data: cached folds-1–9 `/tmp/opencode/ptbxl` via read-only
  `frozen_arms.json` (SHA-256 `00321510...`), `download_manifest.json`,
  `load_prepared_arrays`; val arm verified fold-9 only, 200 cases
  (100 NORM / 100 abnormal), donor 1000 (500/500), E3 exclusions 0.
- Seed: `2026122606 + case_index`; target = `1 - pred` (binary).
- Lengths: `(5,7,9,12,16,20,24,50,80,110,160,220,300)`; budget 25;
  n_random 100; specificity_threshold 0.10; taper 2;
  noise_std_fraction 0.10; noise_repeats 5; delay_fraction 0.10;
  max_changed_fraction 0.35; max_intervals 1; beam_width 15;
  min_mask_fraction 0.0.
- Config A: `selector="ranked_cal"`, `candidate_selection="length_balanced"`.
- Config B: `selector="first_fit"`, `candidate_selection="gate_blind_length"`.

## Exact commands

```
.venv/bin/python artifacts/ptbxl_standard_diag_2026_12_26/run_standard_diag.py --workers 4
```
(Smoke test only, 2 cases into `/tmp/opencode/ptbxl_standard_diag_smoke`:
`--max-cases 2 --workers 2 --configs standard_ranked_cal`.)

Wall time total 114.27 s (load/model/aggregate included; 4 workers):
Config A 58.21 s (mean 1.15 s/case, median 1.09, max 2.92);
Config B 52.43 s (mean 1.04 s/case, median 1.04, max 2.01).
All 200 cases completed for both configs (no cap hit, no partial run).

## Results (200 fold-9 val cases)

| metric | preflight proposal (CC-CARD) | A: ranked_cal/length_balanced | B: first_fit/gate_blind_length |
|---|---|---|---|
| issued | 54/200 = 0.27 | 145/200 = 0.725 | 145/200 = 0.725 |
| L3+ | 4/200 = 0.02 | 30/200 = 0.15 | 21/200 = 0.105 |
| L4+ | 1 | 24 | 6 |
| L5+ | 0 | 6 | 2 |
| transport among issued | 20/54 = 0.370 | 39/145 = 0.269 | 22/145 = 0.152 |
| specificity among issued | 22/54 = 0.407 | 126/145 = 0.869 | 136/145 = 0.938 |
| accuracy | 0.71 | 0.71 | 0.71 |

Config A failure reasons: `no_working_interval` 55,
`transport_failed` 106, `delay_failed` 18, `non_specific` 9,
`noise_failed` 5, `full_verified` 6, `seam_failed` 1.
Levels 0..5: 55, 106, 9, 6, 18, 6.
Mask lengths issued: `{5:5, 7:4, 9:4, 12:3, 16:3, 20:2, 24:8, 50:11, 80:8,
110:24, 160:19, 220:17, 300:37}`; mean 152.5, median 160.
Confusion (rows true, cols pred): `[[81,19],[39,61]]`; per-class acc 0.81/0.61.
L3+ by true class: NORM 17/100, abnormal 13/100; correct-pred 21/142,
wrong-pred 9/58.

Config B failure reasons: `no_working_interval` 55, `transport_failed` 123,
`noise_failed` 15, `delay_failed` 4, `non_specific` 1, `full_verified` 2.
Mask lengths issued: `{5:43, 7:10, 9:3, 12:3, 16:4, 20:3, 24:2, 50:16,
80:10, 110:19, 160:8, 220:12, 300:12}`; mean 80.9, median 50.
Confusion identical `[[81,19],[39,61]]` (same model/preds).

No-burn thresholds (acc>=0.75, L3+>=0.35, transport>=0.65,
issued count>=20, issued frac>=0.50): Config A passes only issued count
(145>=20) and issued fraction (0.725>=0.50); fails accuracy 0.71, L3+ 0.15,
transport 0.269. Config B fails accuracy, L3+, transport too.

## Verdict (exploratory only)

Standard config A substantially improves issued/L3+/L4+/L5+/specificity vs
proposal preflight (L3+ 4 -> 30; L4+ 1 -> 24; L5+ 0 -> 6), but does NOT
improve transport (0.370 -> 0.269) and leaves accuracy unchanged at 0.71.
It still fails 3 of 5 no-burn thresholds; first_fit config B is worse on
L3+ and transport. Recommendation: do NOT freeze/open fold 10 from this
fold-9 diagnostic; any new configuration would need a new protocol frozen
using non-fold-9 selection and addresses the transport/accuracy failures.

Artifacts: `report_standard_diag.json`, `REPORT_STANDARD_DIAG.md`,
`cases_standard_diag.json.gz`, `RUN_META.json`, `run_stdout.log`.
