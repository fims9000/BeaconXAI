# UCI 245 Daphnet TRAIN-only preflight report — Amendment 1

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL / ABORT (fit/donor/val only; TEST S01/S09 never extracted, opened, parsed).

- Amendment 1: exclude S04/S10 (documented zero freeze) from all arms; fit {S02,S03} / donor {S05,S06} / val {S07,S08}; TEST {S01,S09} unchanged.
- Protocol draft SHA-256: `f58f4f5f029792418b70bbb441d9b05434ada3e4d21f86d9393c41fd441e4eee`
- Protocol amendment 1 SHA-256: `3238cc52b85007111e31c2d34e3660747f1c90dc4399a94cce2b27c08363e167`
- Zip SHA-256: `27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399` (21443961 bytes; 17-file set verified)
- Source: UCI 245, DOI 10.24432/C56K78, license CC BY 4.0; citation Baechlin et al. IEEE TITB 2010.
- TEST records opened: **0** (guard rejects S01R01, S01R02, S09R01).

## Layout / format / sampling rate
- 11 whitespace-separated numeric columns: time (ms), 9 accelerometer channels (mg), annotation {0,1,2}; no header.
- Channel used: 0-based column 2 = ankle vertical acceleration. Per-record z-score (ddof=0), T=128.
- 64 Hz verified from time column for all 12 Amendment 1 records: integer-ms stamps alternate 15/16 ms, mean 15.625 ms; median 16 ms within 0.5 ms tolerance; 0% |dt-median|>1 ms. PASS.
- Labels: code 0 excluded; code 1 no-freeze -> y=0; code 2 freeze -> y=1; keep iff zero code-0 and >=103/128 of one code; mixed discarded.

## Counts (available windows, sampled after caps)
| arm | records | avail y=0 | avail y=1 | sampled y=0 | sampled y=1 | sampled n |
|---|---:|---:|---:|---:|---:|---:|
| fit | 5 | 1432 | 191 | 300 | 191 | 491 |
| donor | 4 | 1648 | 258 | 60 | 60 | 120 |
| val | 3 | 1023 | 119 | 60 | 60 | 120 |

Window exclusions (derived): fit: full=3242, code0=1530, mixed=89, flat=0, pure_y0=1402, pure_y1=176, donor: full=3362, code0=1316, mixed=87, flat=53, pure_y0=1662, pure_y1=233, val: full=2393, code0=1201, mixed=45, flat=5, pure_y0=1008, pure_y1=109.

## Gate / blockers
- Amendment 1 excludes S04/S10 (zero freeze) from all arms; TEST {S01,S09} unchanged.
- Numeric no-burn gate fail: G1_val_acc_ge_0.75
- Numeric no-burn gate fail: G2_val_L3plus_ge_0.35
- Numeric no-burn gate fail: G4_specificity_issued_ge_0.85
- Numeric no-burn gate fail: G5_issued_count_and_fraction

Donor class availability: {"0": {"n_windows": 60, "n_available": 1648, "records": ["S05R01", "S05R02", "S06R01", "S06R02"], "n_distinct_records": 4}, "1": {"n_windows": 60, "n_available": 258, "records": ["S05R01", "S05R02", "S06R01"], "n_distinct_records": 3}}

## Model
- `extra_trees_current12`: 300 trees seed 20261219; fit windows 491 (y=0 300, y=1 191); fit accuracy 1.0000.

## Val metrics
- val accuracy: 0.6333 (76/120)
- issued: 52/120 = 0.4333
- L3+^pool: 31/120 = 0.2583
- transport among issued: 37/52 = 0.7115
- specificity among issued: 43/52 = 0.8269
- L4+^pool: 17; L5+^pool: 5 (secondary)
- failure reasons: {'no_working_interval': 68, 'transport_failed': 15, 'delay_failed': 12, 'non_specific': 6, 'noise_failed': 14, 'full_verified': 5}
- per-class: {'0': {'n': 60, 'issued': 29, 'L3plus': 21, 'accuracy_correct': 33, 'accuracy': 0.55}, '1': {'n': 60, 'issued': 23, 'L3plus': 10, 'accuracy_correct': 43, 'accuracy': 0.7166666666666667}}
- per-subject: {'S07': {'n': 55, 'issued': 33, 'L3plus': 24, 'accuracy_correct': 39, 'records': ['S07R01', 'S07R02'], 'accuracy': 0.7090909090909091}, 'S08': {'n': 65, 'issued': 19, 'L3plus': 7, 'accuracy_correct': 37, 'records': ['S08R01'], 'accuracy': 0.5692307692307692}}
- per-record: {'S07R01': {'n': 46, 'y_counts': {'0': 34, '1': 12}, 'subject_id': 'S07', 'issued': 27, 'L3plus': 19, 'transport': 23, 'specificity': 23}, 'S07R02': {'n': 9, 'y_counts': {'0': 8, '1': 1}, 'subject_id': 'S07', 'issued': 6, 'L3plus': 5, 'transport': 5, 'specificity': 6}, 'S08R01': {'n': 65, 'y_counts': {'0': 18, '1': 47}, 'subject_id': 'S08', 'issued': 19, 'L3plus': 7, 'transport': 9, 'specificity': 14}}
- pooled donor distinct records per issued card: {'3': 34, '2': 18}

## Gate conditions (pre-registered; G2 default 0.35)
| condition | value | threshold | pass |
|---|---:|---|---|
| G1 val accuracy | 0.6333 | >=0.75 | FAIL |
| G2 val L3+^pool | 0.2583 (31/120) | >=0.35 | FAIL |
| G3 transport among issued | 0.7115 (37/52) | >=0.50 | PASS |
| G4 specificity among issued | 0.8269 (43/52) | >=0.85 | FAIL |
| G5 issued count/fraction | 52 / 0.4333 | >=20 and >=0.50 | FAIL |
- G2 boundary 0.30 descriptive: False
- numeric_all_pass=False; precheck_abort=False; **gate_all_pass=False**

## Fixed gate-blind margin policy (val descriptive only)
- n=120, K=ceil(0.25n)=30, selected_issued=30, hits=16, precision=0.5333, coverage=0.2500, all_K_issued=True, descriptive_pass=False
- random top-25% control: {'mean': 0.25801, 'std': 0.07047186917092836, 'q025': 0.13333333333333333, 'q50': 0.26666666666666666, 'q975': 0.4, 'max': 0.5333333333333333}
- label-permutation fit control: val accuracy 0.4083

## Artifacts
- report.json, policy_daphnet_val.json, LOCK_MANIFEST_DRAFT.json, BLOCKERS.md, RUN_LOG.md, AMENDMENT_1_PREFLIGHT_REPORT.md
- model_extra_trees_current12_daphnet_amendment1.pkl, donor_windows_daphnet_amendment1.npz
- initial_split_ABORT_archive/ preserves the pre-amendment ABORT run.
- No TEST file extracted/read. No commit. Lock only if gate_all_pass.
