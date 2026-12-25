# UCI 245 Daphnet TRAIN-only preflight report

**Outcome:** `TRAIN_PREFLIGHT_ABORT_NO_BURN`
**No-burn gate:** FAIL / ABORT (fit/donor/val only; TEST S01/S09 never extracted, opened, parsed).

- Protocol draft SHA-256: `57e85701ca2d0a6a45a100f3ac5586d9ccc30c77be19393868b8f16e2d91ccc2`
- Zip SHA-256: `27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399` (21443961 bytes; 17-file set verified)
- Source: UCI 245, DOI 10.24432/C56K78, license CC BY 4.0; citation Baechlin et al. IEEE TITB 2010.
- TEST records opened: **0** (guard rejects S01R01, S01R02, S09R01).

## Layout / format / sampling rate
- 11 whitespace-separated numeric columns: time (ms), 9 accelerometer channels (mg), annotation {0,1,2}; no header.
- Channel used: 0-based column 2 = ankle vertical acceleration. Per-record z-score (ddof=0), T=128.
- 64 Hz verified from time column for all 14 records: integer-ms stamps alternate 15/16 ms, mean 15.625 ms; median 16 ms within 0.5 ms tolerance; 0% |dt-median|>1 ms. PASS.
- Labels: code 0 excluded; code 1 no-freeze -> y=0; code 2 freeze -> y=1; keep iff zero code-0 and >=103/128 of one code; mixed discarded.

## Counts (available windows, sampled after caps)
| arm | records | avail y=0 | avail y=1 | sampled y=0 | sampled y=1 | sampled n |
|---|---:|---:|---:|---:|---:|---:|
| fit | 8 | 2588 | 343 | 300 | 300 | 600 |
| donor | 2 | 2147 | 0 | 60 | 0 | 60 |
| val | 4 | 1515 | 225 | 60 | 60 | 120 |

Window exclusions (derived): fit: full=6026, code0=2931, mixed=114, flat=50, pure_y0=2588, pure_y1=324, donor: full=3039, code0=889, mixed=0, flat=3, pure_y0=2150, pure_y1=0, val: full=2971, code0=1116, mixed=107, flat=8, pure_y0=1484, pure_y1=194.

## PREFLIGHT ABORT / BLOCKERS
- arm donor class 1: available=0, sampled=0 (<5)
- donor bank class 1: 0 windows (<10)
- donor bank class 1: 0 distinct record(s) (<2)
- Donor subjects S04 and S10 have zero annotation-2 samples (documentation: 'Users 4 and 10 did not show any freeze'); donor freeze class y=1 unavailable, so pooled m=8/k=4 transport for target=freeze cannot be built and protocol donor bank rule (>=10/class, >=2 records) fails.
- Protocol requires ABORT (no model fit/gate as valid preflight, no TEST open, no re-split). Val numbers are diagnostic only and not a valid no-burn gate result.

Donor class availability: {"0": {"n_windows": 60, "n_available": 2147, "records": ["S04R01", "S10R01"], "n_distinct_records": 2}, "1": {"n_windows": 0, "n_available": 0, "records": [], "n_distinct_records": 0}}

## Model
- `extra_trees_current12`: 300 trees seed 20261219; fit windows 600 (y=0 300, y=1 300); fit accuracy 1.0000.

## Val metrics (DIAGNOSTIC ONLY because donor class 1 is absent; NOT a valid gate)
- val accuracy: 0.7167 (86/120)
- issued: 36/120 = 0.3000
- L3+^pool: 32/120 = 0.2667
- transport among issued: 36/36 = 1.0000
- specificity among issued: 32/36 = 0.8889
- L4+^pool: 20; L5+^pool: 3 (secondary)
- failure reasons: {'insufficient_target_donors': 58, 'no_working_interval': 26, 'delay_failed': 17, 'non_specific': 4, 'noise_failed': 10, 'seam_failed': 2, 'full_verified': 3}
- per-class: {'0': {'n': 60, 'issued': 15, 'L3plus': 11, 'accuracy_correct': 42, 'accuracy': 0.7}, '1': {'n': 60, 'issued': 21, 'L3plus': 21, 'accuracy_correct': 44, 'accuracy': 0.7333333333333333}}
- per-subject: {'S05': {'n': 87, 'issued': 24, 'L3plus': 23, 'accuracy_correct': 69, 'records': ['S05R01', 'S05R02'], 'accuracy': 0.7931034482758621}, 'S07': {'n': 33, 'issued': 12, 'L3plus': 9, 'accuracy_correct': 17, 'records': ['S07R01', 'S07R02'], 'accuracy': 0.5151515151515151}}
- per-record: {'S05R01': {'n': 52, 'y_counts': {'0': 21, '1': 31}, 'subject_id': 'S05', 'issued': 14, 'L3plus': 13, 'transport': 14, 'specificity': 13}, 'S05R02': {'n': 35, 'y_counts': {'0': 13, '1': 22}, 'subject_id': 'S05', 'issued': 10, 'L3plus': 10, 'transport': 10, 'specificity': 10}, 'S07R01': {'n': 22, 'y_counts': {'0': 15, '1': 7}, 'subject_id': 'S07', 'issued': 8, 'L3plus': 6, 'transport': 8, 'specificity': 6}, 'S07R02': {'n': 11, 'y_counts': {'0': 11, '1': 0}, 'subject_id': 'S07', 'issued': 4, 'L3plus': 3, 'transport': 4, 'specificity': 3}}
- pooled donor distinct records per issued card: {'2': 36}

## Gate conditions (numeric diagnostic; precheck ABORT overrides)
| condition | value | threshold | pass |
|---|---:|---|---|
| G1 val accuracy | 0.7167 | >=0.75 | FAIL |
| G2 val L3+^pool | 0.2667 (32/120) | >=0.35 | FAIL |
| G3 transport among issued | 1.0000 (36/36) | >=0.50 | PASS |
| G4 specificity among issued | 0.8889 (32/36) | >=0.85 | PASS |
| G5 issued count/fraction | 36 / 0.3000 | >=20 and >=0.50 | FAIL |
- G2 boundary 0.30 descriptive: False
- numeric_all_pass=False; precheck_abort=True; **gate_all_pass=False**

## Fixed gate-blind margin policy (val descriptive only)
- n=120, K=ceil(0.25n)=30, selected_issued=30, hits=28, precision=0.9333, coverage=0.2500, all_K_issued=True, descriptive_pass=True
- random top-25% control: {'mean': 0.26552, 'std': 0.06978074105526696, 'q025': 0.13333333333333333, 'q50': 0.26666666666666666, 'q975': 0.4, 'max': 0.5}
- label-permutation fit control: val accuracy 0.4583

## Artifacts
- report.json, policy_daphnet_val.json, LOCK_MANIFEST_DRAFT.json, BLOCKERS.md, RUN_LOG.md
- model_extra_trees_current12_daphnet_DIAGNOSTIC.pkl, donor_windows_daphnet_DIAGNOSTIC.npz
- No TEST file extracted/read. No lock authorized. No commit.
