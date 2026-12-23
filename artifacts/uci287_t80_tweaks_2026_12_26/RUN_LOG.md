# RUN_LOG — UCI 287 T=80 tweak diagnostic (TRAIN/val-only, 2026-12-26)

## Scope / guards
- Goal: test 2 pre-specified T=80 tweaks on val to seek L3+ >= 0.35:
  A) max_changed_fraction 0.50 -> 0.65 and lengths extended to <=52;
  B) same config A with ET on richer features (current12 + ANFIS).
- Same split fit {1,2,4,8,10,12}, donor {3,5,6,9}, val {7,13}. TEST
  subjects {11,14,15} never opened/read (guarded by `uci287_io.
  read_member_guarded` via reused `run_window_diag._prepare_subjects`);
  `test_subjects_read=[]`, loaded_subjects=12 in results.
- Reused read-only: `artifacts/external_uci287_2026_12_26` (`uci287_io`,
  `uci287_models`) and `artifacts/uci287_window_diag_2026_12_26/
  run_window_diag.py` (T-parameterized windowing at T=80, cap sampling,
  per-case runner/aggregation). No frozen artifacts/.research edits; no
  `beaconxai/explainer.py` edits; no aeon; no commit. Writes confined to
  `artifacts/uci287_t80_tweaks_2026_12_26/`; worker payloads deleted.
- Model seed 20261219, 300 ET trees; caps fit 800/donor 300/val 100 per
  class (seeds 2026122701/02/03); case seed 2026122706+ci; target 1-pred.
- Config A: lengths=(4,5,6,7,9,12,13,16,20,24,30,40,52),
  max_changed_fraction=0.65 (effective max_len = int(0.65*80)=52),
  budget=40, n_random=100, specificity_threshold=0.10, taper=2,
  noise 0.10x5, delay 0.10, max_intervals=1, beam_width=15,
  selector=ranked_cal, candidate_selection=length_balanced,
  min_mask_fraction=0.0.
- Config B: same as A; model = `RichFeatureExtraTrees` (300 trees,
  max_features=sqrt, min_samples_leaf=1, seed 20261219) on 81 features =
  `time_series_window_features(n_fft_bands=4)` (36) + `_anfis_features`
  (45, copied from PTB-XL rich-ET exploratory check).

## Environment
- `.venv`; Python 3.11.15; numpy 2.3.5; scikit-learn 1.8.0.
- Zip SHA-256 verified = `0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed`.
- Arms at T=80: fit 1600 (800/800, pool 3271), donor 600 (300/300, pool
  1917), val 200 (100/100, pool 785); caps fully satisfied.

## Exact command
```
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  artifacts/uci287_t80_tweaks_2026_12_26/run_t80_tweaks.py \
  --workers 8 2>&1 | tee artifacts/uci287_t80_tweaks_2026_12_26/run_stdout.log
```
Total wall 19.10s (load 0.54s; A card time 8.18s, fit 0.21s; B card time
9.65s, fit 0.25s).

## Results (200 val cases; TEST unread)

| variant | val acc | donor acc | issued | L3+ | L4+ | L5+ | transport/issued | spec/issued | gate |
|---|---|---|---|---|---|---|---|---|---|
| ref T80 window_diag (frac 0.50, <=40) | 0.795 | 0.868 | 134 (0.670) | 56 (0.280) | 29 | 5 | 68/134 (0.507) | 121/134 (0.903) | FAIL (L3+) |
| A: frac 0.65, max 52, ET current12 | 0.795 | 0.868 | 148 (0.740) | 64 (0.320) | 35 | 5 | 78/148 (0.527) | 129/148 (0.872) | FAIL (L3+) |
| B: as A, ET current12+ANFIS (d=81) | 0.790 | 0.868 | 141 (0.705) | 46 (0.230) | 38 | 16 | 68/141 (0.482) | 108/141 (0.766) | FAIL (L3+, transport, spec) |

Per-class val acc: A 0.78/0.81; B 0.79/0.79.

Failure reasons (all 200):
- A: nwi 52, transport_failed 70, delay_failed 30, noise_failed 29,
  non_specific 14, full_verified 5.
- B: nwi 59, transport_failed 73, delay_failed 22, non_specific 22,
  full_verified 16, noise_failed 8.
(issued failure reasons equal all for A; for B issued = same set.)

Mask lengths (all issued intervals):
- A: 4:6, 5:2, 6:2, 7:12, 9:11, 12:4, 13:4, 16:10, 20:17, 24:15, 30:14,
  40:23, 52:28.
- B: 4:5, 5:2, 6:6, 7:5, 9:4, 12:6, 13:9, 16:11, 20:7, 24:9, 30:18,
  40:28, 52:31.

Specificity mean random flip rate (issued): A 0.107, B 0.170.
Subject breakdown (issued/L3+/transport/spec):
- A: s7 82/35/41/71 (n=109), s13 66/29/37/58 (n=91).
- B: s7 84/29/43/65 (n=109), s13 57/17/25/43 (n=91).

## Verdict
Honest negative. A improves T=80 over frac 0.50 (issued 0.670 -> 0.740,
L3+ 0.280 -> 0.320, transport 0.507 -> 0.527) and passes issued, transport
and spec gates, but L3+ 0.320 < 0.35 (and spec slipped 0.903 -> 0.872).
B (richer ET features) is worse on L3+ (0.230), transport (0.482) and spec
(0.766), despite higher L4+/L5+ (38/16). Neither clears the stage-gate;
no new frozen protocol candidate. TEST unread (burned=0).

## Artifacts
- `run_t80_tweaks.py` (sha256 `7675477f7a23...`), `tweaks_model.py`
  (sha256 `d0d4bb4026fe...`), `results.json` (sha256 `5c78cfbd86b5...`),
  `run_stdout.log`.
