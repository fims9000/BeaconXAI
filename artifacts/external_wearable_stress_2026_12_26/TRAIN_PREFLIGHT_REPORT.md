# Wearable-device-dataset STRESS — TRAIN-only preflight report

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL (fit/donor/val only; TEST subjects never downloaded/read).

## Data / format / segments

- Source: PhysioNet `wearable-device-dataset` (1.0.0 URL; identical SHA256SUMS to 1.0.1), DOI 10.13026/he0v-tf17, STRESS session, EDA only.
- Downloaded only fit/donor/val: 29 subjects x {EDA.csv,tags.csv} = 58 files, 2,954,800 bytes; all 58 SHA-256 verified against published `SHA256SUMS.txt`. TEST files downloaded/read: **0**.
- Split hash reproduces protocol arms exactly: True; pairwise disjoint=True; union=35; f14 excluded.
- EDA: row1 UTC, row2 fs=4.0 Hz (all 29), finite all; per-record z-score. S02 truncation (keep lines 1–6194; drop 6195+) verified: kept 6192 samples, dropped head repeats record start = True.
- **Tags convention deviation:** actual tags are UTC datetime strings; V1 files have 13 lines, V2 have 9 lines (not §2.3 K+1 = 9/8 or 2K = 16/14). Official top-level `Wearable_Dataset.ipynb` documents V1 12 marks / V2 9 tags and exact task pairs; this mapping was used and every mapped segment had positive, non-overlapping duration inside the EDA record on all 29 TRAIN subjects. Requires pre-lock amendment.
- Segment durations verified: V1 Baseline ~163–210 s, Stroop ~92–152 s, TMCT ~127–170 s, tasks ~30 s; V2 Baseline ~77–164 s, TMCT ~218–452 s, tasks ~26–48 s; rests/transition gaps excluded.

## Pools (available -> sampled)

- **fit**: available class0/1 = 132/310, sampled = 132/150 (n=282, subjects=19)
- **donor**: available class0/1 = 41/99, sampled = 41/50 (n=91, subjects=6)
- **val**: available class0/1 = 27/63, sampled = 27/35 (n=62, subjects=4)

## Model / controls

- `extra_trees_current12` val accuracy: **0.5323** (by class: {'0': 0.7407407407407407, '1': 0.37142857142857144})
- donor-bank accuracy: 0.4945 (by class: {'0': 0.36585365853658536, '1': 0.6}); donor subjects: ['S05', 'S12', 'S18', 'f05', 'f09', 'f17'] codes [5, 12, 18, 105, 109, 117]
- label-permutation fit control (seed 2026122631) val accuracy: 0.3548

## Val card metrics (n=62)

- issued: 34/62 = 0.5484
- L3+^pool: 9/62 = 0.1452 (Wilson 95% CI [0.07829411405317008, 0.25343393711554596])
- transport among issued: 16/34 = 0.4706
- specificity among issued: 24/34 = 0.7059
- L4+^pool: 1; L5+^pool: 0 (secondary)
- failure reasons: {'delay_failed': 1, 'no_working_interval': 28, 'non_specific': 7, 'seam_failed': 8, 'transport_failed': 18}
- mask lengths issued: {'4': 6, '5': 3, '6': 2, '7': 4, '9': 2, '12': 1, '13': 2, '16': 1, '20': 3, '24': 10}
- distinct pooled donor subjects per issued card: {'2': 4, '3': 2, '4': 25, '5': 3} (min=2, all>=2=True)
- by true class: {'0': {'n': 27, 'L3plus': 1, 'issued': 14, 'accuracy': 0.7407407407407407}, '1': {'n': 35, 'L3plus': 8, 'issued': 20, 'accuracy': 0.37142857142857144}}
- pred==true strat: {'pred_eq_true': {'n': 33, 'L3plus': 2, 'issued': 17}, 'pred_ne_true': {'n': 29, 'L3plus': 7, 'issued': 17}}
- per subject: {'S08': {'version': 'V1', 'n': 17, 'y0': 8, 'y1': 9, 'issued': 15, 'L3plus': 2, 'transport': 5, 'specificity': 9, 'correct': 10}, 'S17': {'version': 'V1', 'n': 15, 'y0': 8, 'y1': 7, 'issued': 3, 'L3plus': 1, 'transport': 1, 'specificity': 3, 'correct': 9}, 'f03': {'version': 'V2', 'n': 17, 'y0': 8, 'y1': 9, 'issued': 10, 'L3plus': 4, 'transport': 6, 'specificity': 8, 'correct': 4}, 'f07': {'version': 'V2', 'n': 13, 'y0': 3, 'y1': 10, 'issued': 6, 'L3plus': 2, 'transport': 4, 'specificity': 4, 'correct': 10}}
- per version: {'V1': {'n': 32, 'issued': 18, 'L3plus': 3, 'transport_issued': 6, 'spec_issued': 12, 'correct': 19}, 'V2': {'n': 30, 'issued': 16, 'L3plus': 6, 'transport_issued': 10, 'spec_issued': 12, 'correct': 14}}

## Fixed gate-blind margin policy (val, descriptive only)

- n=62, K=ceil(0.25 n)=16, selected issued=16, hits=4, precision=0.2500, coverage=0.2581, all_K_issued=True, criterion2_pass=False
- random top-25% control (10000 draws, seed 2026122627): {'n': 62, 'K': 16, 'n_draws': 10000, 'mean_precision': 0.145425, 'q05': 0.0, 'median': 0.125, 'q95': 0.25, 'p_ge_0.80': 0.0}

## No-burn gate conditions

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.532258 | 0.75 | False |
| G2_val_L3plus_ge_0.35 | 0.145161 | 0.35 | False |
| G3_transport_issued_ge_0.50 | 0.470588 | 0.5 | False |
| G4_specificity_issued_ge_0.85 | 0.705882 | 0.85 | False |
| G5_issued_count_and_fraction | 34 (fraction 0.548387) | >=20 and >=0.5 | True |

**Gate PASS = False.** TEST remains unread/unburned.

## Blockers / required human decisions before lock

- Tags format blocker resolved by amendment, not by frozen §2.3 parser: actual tags have 13 (V1) / 9 (V2) UTC datetime lines with extra transition/rating marks; official top-level notebook documents exact task pairs. Human must approve this parser in the protocol BEFORE lock; TEST remains unread.
- Tag encoding is UTC datetime strings, not numeric Unix timestamps; parse with '%Y-%m-%d %H:%M:%S' relative to EDA row-1 UTC.
- Baseline segment duration is ~3.1-3.5 min (V1, 8-10 windows) but ~1.3-2.7 min (V2, 3-8 windows), below A4's '~9 windows per subject' assumption; TEST baseline availability unverified and TEST remains unread.
- No-burn gate FAILED on val; TEST must remain unread/unburned.

## Timings / guard tests

- timings (s): {'load_window_s': 0.04, 'model_fit_s': 0.16, 'permutation_fit_s': 0.2, 'val_cards_s': 26.93, 'total_s': 27.54}
- guard tests: `ALL GUARD TESTS PASSED (7 tests; guard_tests.log)` (see test_wearable_guards.py)
- No aeon; `beaconxai/explainer.py` untouched; wrapper byte-identical to frozen `external_cinc2017_2026_12_26/pool_transport_wrapper.py` (SHA adf0d511...321f61).
