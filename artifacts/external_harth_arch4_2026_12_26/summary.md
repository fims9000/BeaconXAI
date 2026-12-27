# HARTH TRAIN/val preflight: arch4 working-panel voting (+ fallback)

**Outcome:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN`
**No-burn gate:** FAIL (fit/donor/val only; TEST subjects S012,S024,S025,S026 and windows.npz never opened/read).

Exploratory TRAIN/val only; NOT confirmatory; no freeze; no commit.

## Architecture

- Working panel: 6 nearest target-class donors `pool[:6]`,
  working-success iff >= 3/6 flips; other gates use 6 working donors;
  seam/delay held-out `pool[6:8]`; pooled transport m=8,k=4 on
  `pool[6:14]` disjoint from working panel.
- Deterministic fallback to baseline (2 working 2/2, held-out
  `pool[2:4]`, pooled `pool[2:10]`) iff eligible target donor pool
  < 14 or distinct donor records < 2; per-card; no tuning.

## Same HARTH base verified against preflight

- model `extra_trees_current12`; gate `pooled_transport_m8_k4_v2`;
- val cases n=200; val_acc=0.9800;
- max |refit model pkl prob diff| = 0.00e+00;
- max |val prob diff vs baseline results| = 0.00e+00;
- donor bank npz exact match; TEST accessed: 0; windows.npz accessed: False.

## Val metrics: arch4 vs baseline

| metric | arch4 | baseline | delta |
|---|---:|---:|---:|
| val accuracy | 0.9800 | 0.9800 | 0.0000 |
| issued count / n | 67 | 38 | 29 |
| issued fraction | 0.3350 | 0.1900 | 0.1450 |
| L3+^pool count | 41 | 19 | 22 |
| L3+^pool rate | 0.2050 | 0.0950 | 0.1100 |
| L4+^pool count | 14 | 17 | -3 |
| L5+^pool count | 1 | 4 | -3 |
| transport among issued | 43 | 23 | 20 |
| transport rate (issued) | 0.6418 | 0.6053 | 0.0365 |
| specificity among issued | 65 | 33 | 32 |
| specificity rate (issued) | 0.9701 | 0.8684 | 0.1017 |
| policy top25 selected issued | 50 | 38 | 12 |
| policy top25 hits | 26 | 19 | 7 |
| policy top25 precision | 0.5200 | 0.3800 | 0.1400 |
| policy top25 coverage | 0.2500 | 0.1900 | 0.0600 |
| policy all_K_issued | True | False | changed |

- arch4 transport: 43/67; specificity: 65/67; L3+: 41/200; issued: 67/200.
- arch4 failure reasons: {'delay_failed': 13, 'full_verified': 1, 'no_working_interval': 133, 'noise_failed': 27, 'non_specific': 2, 'transport_failed': 24}
- baseline failure reasons: {'delay_failed': 13, 'full_verified': 4, 'no_working_interval': 162, 'noise_failed': 2, 'non_specific': 4, 'transport_failed': 15}
- arch4 mask lengths issued: {'5': 1, '7': 1, '9': 4, '12': 2, '16': 7, '20': 7, '24': 45}
- arch4 per-class: {'0': {'n': 100, 'L3plus': 11, 'issued': 14, 'accuracy': 0.96}, '1': {'n': 100, 'L3plus': 30, 'issued': 53, 'accuracy': 1.0}}
- arch4 pred==true strat: {'pred_eq_true': {'n': 196, 'L3plus': 38, 'issued': 64}, 'pred_ne_true': {'n': 4, 'L3plus': 3, 'issued': 3}}
- arch4 per-subject: {'S017': {'n': 85, 'issued': 30, 'L3plus': 21, 'transport': 23, 'specificity': 28, 'pred_eq_true': 82}, 'S022': {'n': 115, 'issued': 37, 'L3plus': 20, 'transport': 20, 'specificity': 37, 'pred_eq_true': 114}}
- arch4 pooled donor distinct subjects: {'2': 54, '3': 12, '4': 1}; min=2
- arch4 L3+ top-1-subject share: 0.5121951219512195

## Fixed gate-blind margin policy top25 (descriptive)

- K=50; selected issued=50; hits=26; precision=0.5200; coverage=0.2500; all_K_issued=True; criterion2>=0.80=False
- random top25 control: {'n': 200, 'K': 50, 'draws': 10000, 'seed': 2026122707, 'scope': 'random subset of all cases (not restricted to issued)', 'precision_mean': 0.20478600000000002, 'precision_p95': 0.28, 'precision_p99': 0.32, 'hits_mean': 10.2393, 'hits_max': 20, 'all_K_issued_fraction': 0.0}

## No-burn gate (pre-registered; no tuning)

| condition | value | threshold | pass |
|---|---|---|---|
| G1_val_acc_ge_0.75 | 0.98 | 0.75 | True |
| G2_val_L3plus_ge_0.35 | 0.205 | 0.35 | False |
| G3_transport_issued_ge_0.50 | 0.641791 | 0.5 | True |
| G4_specificity_issued_ge_0.85 | 0.970149 | 0.85 | True |
| G5_issued_count_and_fraction | 67 (0.335) | >=20 and >=0.5 | False |

## Fallback and determinism verification

- fallback cases: 0; issued among fallback: 0; shortage: 0; hybrid shortage total: 0
- pool eligible donors range: [195,197]; distinct records range: [4,4]
- fallback predicate violations: on_sufficient=[] no_fallback_on_insufficient=[]
- fallback vs baseline exact matches: 0/0; mismatches: []
- determinism: {'performed': True, 'case_indices': [0, 2], 'diffs': {'0': [], '2': []}, 'passed': True}

## Caveats / disclosure

- Exploratory TRAIN/val only, NOT confirmatory; no TEST read/open; TEST subjects S012,S024,S025,S026 and windows.npz never accessed; no burn-log row; no freeze; no commit.
- Same caveats as baseline preflight: val has only 2 subject clusters (S017,S022), case-level criteria ignore clustering and are anti-conservative; subject-clustered bootstrap is coarse (inherited helper reports duplicated upper quantile; descriptive only).
- Windows are non-overlapping 100-row blocks from continuous rows; not a reproduction of mirror windows.npz / 1 s HAR paper numbers.
- Source is third-party HF mirror conversion at pinned commit; SHA-256 verified against HF x-linked-etag and schema/rows checked for the 18 allowed files only.
- Fallback threshold and panel/vote/m/k are fixed from dev arch4 protocol; no HARTH tuning; fixed margin policy is descriptive (top25, no top-up, not tuned on val).
- Protocol remains DRAFT; independent Reviewer/Hookkeeper sign-off not recorded; TEST one-shot burn requires lock + human authorization after gate PASS.
