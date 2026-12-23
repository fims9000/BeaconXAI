# RUN_LOG — PTB-XL beat-level variant diagnostic, fold 9 (EXPLORATORY)

**Scope:** folds 1–9 ONLY; fold 10 never read/downloaded/listed. Exploratory
fold-9 diagnostic (selection/evaluation on fold 9), NOT confirmatory. No edits
to frozen artifacts or `.research`; no commit; no `aeon`;
`beaconxai/explainer.py` untouched. Only new repo writes:
`artifacts/ptbxl_beat_variants_diag_2026_12_26/` (smoke test in
`/tmp/opencode/ptbxl_beat_variants_smoke`).

## Pre-specification

`PROTOCOL.md` in this directory (written before the full run): A) logreg_flat
on T=80; B) ET on current12+anfis features on T=80; C) T=120 with the better
of A/B by T=80 fold-9 val accuracy (tie -> B). Cards only if val acc >= 0.70;
beat-diagnostic BeaconExplainer config unchanged; 600 s cap per variant.
Stage gate: val acc >= 0.75, L3+ >= 0.35, transport >= 0.50, specificity
>= 0.85, issued fraction >= 0.50.

## Code / data versions

- Script: `artifacts/ptbxl_beat_variants_diag_2026_12_26/run_beat_variants.py`
  SHA-256 `8e8805f5e6c57d11c4e2d40e4e78a536b319609dad207f152152bfc7640a13e0`
  (imports read-only `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py`
  SHA-256 `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`
  for extraction/sampling/cards/metrics).
- Frozen arms (read-only): `artifacts/external_ptbxl_2026_12_26/frozen_arms.json`
  SHA-256 `00321510b8e3d6624e4a5348e2f678ad0233b6c1e583f6309c4fe608b6eab262`.
- Data: cached `records100` `/tmp/opencode/ptbxl`, SHA-256 verified against
  `download_manifest.json` before use; Lead II, 100 Hz; E3 exclusions 0.
- Feature code for B/C: `beaconxai.concept_adapters.time_series_window_features`
  (n_fft_bands=4) + `beaconxai.models._anfis_features`, exact concatenation
  from `artifacts/ptbxl_mlp_diag_2026_12_26/run_rich_et_cards.py`
  SHA-256 `71743a1ef6ae8495d54a37dca45d99e100a25d9d36b04f656d549fef05d08421`.
- Model A: `ptbxl_models.make_model("logreg_flat")`; model B/C:
  `ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
  min_samples_leaf=1, random_state=20261219)` on the rich features.

## Exact commands

```
# smoke test (2 cases, /tmp only)
.venv/bin/python artifacts/ptbxl_beat_variants_diag_2026_12_26/run_beat_variants.py \
  --max-cases 2 --workers 2 --out-dir /tmp/opencode/ptbxl_beat_variants_smoke

# full run
.venv/bin/python artifacts/ptbxl_beat_variants_diag_2026_12_26/run_beat_variants.py \
  --workers 4 --out-dir artifacts/ptbxl_beat_variants_diag_2026_12_26 \
  2>&1 | tee artifacts/ptbxl_beat_variants_diag_2026_12_26/run_stdout.log
```

Wall time full run 43.81 s (T=80 extraction 3.15 s, T=120 extraction 2.96 s;
cards A 3.09 s, B 16.66 s, C 15.17 s; all 200/200 cases, no partial, no cap).

## Data extraction

- T=80 (identical to beat diag): fit pool 78,075 -> 6,000 beats (3000/3000;
  3,672 patients, 3,842 records), donor 12,962 -> 1,000 (625 patients,
  636 records), val 2,646 -> 200 (100/100; 124 patients, 125 records, fold 9).
- T=120 (`[p-60, p+60)`, same detector/arms/caps/seeds; interior pool excludes
  more edge peaks): fit 74,751 -> 6,000 (3,605 patients, 3,795 records),
  donor 12,391 -> 1,000 (635 patients, 648 records), val 2,547 -> 200
  (100/100; 123 patients, 124 records, fold 9). Sampled patients overlap
  across arms = 0 in both windows.
- Config: lengths `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, n_random 100,
  specificity_threshold 0.10, taper 2, noise_std_fraction 0.10,
  noise_repeats 5, delay_fraction 0.10, max_changed_fraction 0.35,
  max_intervals 1, beam_width 15, min_mask_fraction 0.0, selector `ranked_cal`,
  candidate_selection `length_balanced`; target `1-pred`; seed `2026122606+ci`.

## Results (all fold-9, 200 val beats, 100/class)

Baseline reference (T=80 `extra_trees_current12`, previous diagnostic):
val 0.750, issued 151/200=0.755, L3+ 57/200=0.285, transport 67/151=0.444,
specificity 140/151=0.927.

### A) `t80_logreg_flat` — feat_dim 80, fit 1.91 s
- val acc **0.730** (per-class 0.73/0.73; confusion `[[73,27],[27,73]]`);
  donor acc 0.749. Cards run (val >= 0.70).
- issued **87/200 = 0.435**; L3+ **41/200 = 0.205**; L4+ 28, L5+ 6.
- transport **47/87 = 0.540**; specificity **81/87 = 0.931**.
- failure reasons (all): no_working_interval 113, transport_failed 40,
  delay_failed 22, noise_failed 13, non_specific 6, full_verified 6.
- mask lengths issued: `{4:3, 5:2, 6:3, 7:3, 9:16, 12:6, 13:7, 16:8, 18:10,
  20:11, 24:18}` (mean 15.26, median 16).

### B) `t80_et_current12_plus_anfis` — feat_dim 26, fit 0.31 s
- val acc **0.790** (per-class 0.85/0.73; confusion `[[85,15],[27,73]]`);
  donor acc 0.755. Cards run.
- issued **139/200 = 0.695**; L3+ **35/200 = 0.175**; L4+ 26, L5+ 2.
- transport **61/139 = 0.439**; specificity **105/139 = 0.755**.
- failure reasons (all): transport_failed 78, no_working_interval 61,
  non_specific 26, delay_failed 24, noise_failed 8, full_verified 2,
  seam_failed 1.
- mask lengths issued: `{4:7, 5:10, 6:9, 7:8, 9:13, 12:14, 13:16, 16:9,
  18:13, 20:18, 24:22}` (mean 14.01, median 13).

### C) `t120_et_current12_plus_anfis` (T=120; chosen best of A/B) — feat_dim 26, fit 0.30 s
- val acc **0.805** (per-class 0.83/0.78; confusion `[[83,17],[22,78]]`);
  donor acc 0.764. Cards run.
- issued **107/200 = 0.535**; L3+ **31/200 = 0.155**; L4+ 23, L5+ 4.
- transport **48/107 = 0.449**; specificity **88/107 = 0.822**.
- failure reasons (all): no_working_interval 93, transport_failed 59,
  delay_failed 19, non_specific 17, noise_failed 7, full_verified 4,
  seam_failed 1.
- mask lengths issued: `{4:8, 5:7, 6:5, 7:9, 9:8, 12:9, 13:9, 16:9, 18:8,
  20:12, 24:23}` (mean 14.36, median 13).

## Stage-gate verdict (fold 9 only)

All variants FAIL the pre-registered stage gate (honest negative):
- A: val 0.73 < 0.75, L3+ 0.205 < 0.35, issued 0.435 < 0.50 (transport 0.540
  and specificity 0.931 pass).
- B: L3+ 0.175 < 0.35, transport 0.439 < 0.50, specificity 0.755 < 0.85
  (val 0.790 and issued 0.695 pass).
- C: L3+ 0.155 < 0.35, transport 0.449 < 0.50, specificity 0.822 < 0.85
  (val 0.805 and issued 0.535 pass).

No variant reaches L3+ 0.35 or transport 0.50. Best transport is A (0.540)
but with 43.5% issued fraction, low val acc and L3+; the richer-feature/T=120
models improve accuracy (0.79–0.805) but lose specificity and do not improve
transport. Beat-level T=80 current12 baseline remains the best L3+ (0.285).
No candidate for a new frozen protocol; fold 10 remains untouched and must not
be used for tuning.
