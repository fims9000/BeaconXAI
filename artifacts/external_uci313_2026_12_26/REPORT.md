# UCI 313 DB1 TRAIN-only preflight report (draft, no TEST read)

Date: 2026-12-24. Protocol: `artifacts/external_uci313_protocol_2026_12_26/PROTOCOL_DRAFT.md`
(sha256 `dbac43da…c6bea`). Artifact dir:
`artifacts/external_uci313_2026_12_26/`. No edits to `frozen/` or `.research/`;
no commit; no `aeon`. **TEST subject `male_1.mat` was never opened.**

## 1. Dataset metadata / download / identity verification

- Source page: `https://archive.ics.uci.edu/dataset/313/semg+for+basic+hand+movements`;
  API `https://archive.ics.uci.edu/api/dataset?id=313` checked 2026-12-24.
  DOI `10.24432/C5TK53`, CC BY 4.0 (license string on page), 500 Hz,
  2 differential forearm EMG channels, 6 grasps, DB1 = 5 healthy subjects
  × 30 trials × 3000 samples (6 s).
- Static zip URL returned HTTP 200; downloaded to
  `/tmp/opencode/uci313/uci313.zip`, 28,202,916 bytes, SHA-256
  `b45bcb1a9c7e7300ce6937579726437432b37f582ed8081cd5b6a82bc6db3ff1`.
  No URL switch; zip has no README (metadata from API/page).
- Central-directory members (9): `Database 1/{female_1,female_2,female_3,male_1,male_2}.mat`,
  `Database 2/male_day_{1,2,3}.mat`, `grasps_en.PNG`. DB1 names match A1/F1
  and `male_1` identity; TEST and DB2 members were never read.
- Loaded fit/donor/val `.mat` files each have 12 matrices
  (`{cyl,hook,lat,palm,spher,tip}_{ch1,ch2}`), selected matrices
  `tip_ch1`, `hook_ch1` shape `(30, 3000)` float64, all finite; 0 windows
  excluded (no non-finite, no flatline; 420 windows per subject).

## 2. Split (fixed hash rule, verified)

HSL salt `2026122701` over basenames: `male_2.mat`=18, `female_1.mat`=62,
`female_3.mat`=65, `female_2.mat`=88, `male_1.mat`=99.
Arms: **fit** `{male_2.mat, female_1.mat}`; **donor** `{female_3.mat}`;
**val** `{female_2.mat}`; **TEST** `{male_1.mat}` (unread). Subject-disjoint
asserted on split and sampled rows. No re-split.

## 3. Windows / arms

Downsample 500→100 Hz `resample_poly(up=1, down=5)` → 600 samples; 7
non-overlapping T=80 windows/trial (tail 40 dropped); per-window z-score
(pop std floor 1e-8); `ch1`; class 0=Tip, 1=Hook. Sorted per class, sampled
without replacement `rng.choice(seed+class)` (documented in config.json):
- fit 300/class = 600 windows (420 available/class; seed 2026122702)
- donor 150/class = 300 windows (210 available/class; seed 2026122703)
- val 60/class = 120 windows (210 available/class; seed 2026122704)
- TEST 30/class expected (not sampled/read)

## 4. Model (fit arm only) and controls (val only)

`extra_trees_current12` = FeatureExtraTrees(300, seed=20261219) on
`time_series_window_features(x, n_fft_bands=4)` (12 features; 3 constant under
z-score).
- val accuracy **0.5083** (G1 >= 0.75 FAIL); per class: Tip 0.133, Hook 0.883;
  model predicts Hook on 105/120 val windows (strong class bias).
- `logreg_flat` val accuracy 0.5500 (descriptive baseline only).
- label-permutation val accuracy 0.4917 (leakage control ~0.50).
- donor-bank accuracy 0.7467; donor correct pool per class 113 (29 distinct
  trials) / 111 (30 distinct trials) — m=8/k=4 workable with >=2 records per
  card; no m=4/k=2 downgrade needed.
- donor bank 300 windows across 60 distinct `(grip,trial)` records.

## 5. Val cards (PooledTransportExplainer m=8, k=4; standard T=80 config)

Config = protocol F4 (lengths (4,5,6,7,9,12,13,16,18,20,24), budget 25,
n_random 100, specificity_threshold 0.10, taper 2, noise 0.10×5, delay 0.10,
max_changed_fraction 0.35, max_intervals 1, beam 15, selector ranked_cal,
candidate_selection length_balanced); per-case seed 2026122706+case_index;
`target=1-pred`; wrapper SHA `adf0d511…21f61` (locked copy matches PTB-XL).

- n=120, issued **92/120 (76.7%)**, no_working_interval 28.
- L3+^pool **50/120 = 41.7%** (issued & pooled transport & specificity);
  L4+^pool 39; L5+^pool 14.
- pooled transport among issued **57/92 = 62.0%** (brief >=0.50 PASS;
  protocol draft G3 >=0.65 FAIL); specificity among issued **83/92 = 90.2%**
  (both thresholds PASS).
- failure reasons: no_working_interval 28, transport_failed 35,
  non_specific 7, delay_failed 25, noise_failed 9, seam_failed 2,
  full_verified 14.
- per-class L3+^pool: Tip 28/60, Hook 22/60; issued Tip 48, Hook 44.
- donor-bank risk check: all 92 issued cards used m=8/k=4; distinct pooled
  donor trial records min 5, max 8, mean 6.95; 0 issued cards with <=2
  distinct records (transport is within donor subject across trials, as
  declared).

## 6. FIXED policy diagnostic on val (not a gate, must not change rule)

Score = pre-edit `margin_top1_top2_before` if issued, else `-inf` (never
`-1.0`); ties by case_index asc; K=ceil(0.25·120)=30. Selected 30/30 issued
(coverage 0.25), 16 L3+^pool hits → precision 0.5333 (criterion-2 style
diagnostic false). Random top-25% control (seed 2026122707, 10,000 draws):
mean 0.4176, 95th pct 0.5333, max 0.7000.

## 7. No-burn gate outcome

| gate | threshold (brief) | val | brief | draft threshold | draft |
|---|---:|---:|---|---:|---|
| G1 val acc | >=0.75 | 0.5083 | FAIL | >=0.75 | FAIL |
| G2 L3+^pool | >=0.35 | 0.4167 | PASS | >=0.35 | PASS |
| G3 transport/issued | >=0.50 | 0.6196 | PASS | >=0.65 | FAIL |
| G4 spec/issued | >=0.85 | 0.9022 | PASS | >=0.80 | PASS |
| G5 issued | >=20 and >=0.50 | 92, 0.767 | PASS | same | PASS |

**Gate FAIL under both the coordinator-brief thresholds and PROTOCOL_DRAFT §4
thresholds. STOP: TEST subject `male_1.mat` remains unread; no TEST burn.**

Note discrepancy: brief lists G3>=0.50, G4>=0.85; PROTOCOL_DRAFT.md §4 lists
G3>=0.65, G4>=0.80. Both reported; outcome FAIL either way (G1).

## 8. Files and reproduction

- `pool_transport_wrapper.py` (copy, SHA `adf0d511…21f61`)
- `run_protocol.py` (TRAIN-only runner; no test mode; guard rejects TEST/DB2)
- `test_uci313_guards.py` (synthetic guard/unit tests; all pass)
- `config.json`, `preflight_report.json`, `val_cards.json`,
  `LOCK_DRAFT.json`, `RUN_LOG.md`, this report.
- Commands (venv `/home/lebedeffson/Code/venv/bin/python`, `PYTHONPATH=.`):
  - guard tests run manually (pytest absent): import module, call each
    `test_*` function → 9 PASS.
  - `PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python artifacts/external_uci313_2026_12_26/run_protocol.py`
    (~60 s, 1 CPU, no GPU/aeon).
- Cache: `/tmp/opencode/uci313/{uci313.zip,metadata_api.json,preflight.log}`.
- Lock is **DRAFT only** (`LOCK_DRAFT.json`, `test_burn_authorized=false`);
  human sign-off/freeze/commit/burn row still required if anyone proposes to
  proceed. Given gate FAIL, protocol says STOP (no TEST, no retry).
