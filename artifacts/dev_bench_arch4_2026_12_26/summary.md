# Development architecture iteration 4: working-panel voting (A) with deterministic fallback

**Status:** exploratory development bench only, **NOT confirmatory**; TRAIN/validation only, no official TEST arrays requested or read.

## Pre-registered rules (see `protocol.md`)

- **Variant A + fallback:** working panel = 6 nearest target donors `pool[:6]`, working-success iff >=3/6 flips; other gates unchanged on the 6 working donors; seam/delay held-out `pool[6:8]`; pooled transport `m=8,k=4` on `pool[6:14]`. If eligible target donor pool `< 14` or `< 2` distinct donor records, that card falls back to the original baseline rule (2 working donors 2/2, held-out `pool[2:4]`, pooled `pool[2:10]`). No threshold tuning.
- Baseline = `dev_bench_2026_12_26/report.json` (same 13 datasets). Arch3 A = `dev_bench_arch3_2026_12_26/report_A.json` (6-dataset subset, no fallback).

## Per-dataset results (full 13-dataset bench)

| Dataset | n | issued new (base) | L3+^pool new (base) | transport new (base) | spec new (base) | policy top25 new (base) | pool short new (base) | fallback n/issued/short | ref gate / policy new |
|---|---:|---|---|---|---|---|---:|---|---|
| PhalangesOutlinesCorrect | 150 | 129 (102) | 109 (68) | 86.8% (77.5%) | 97.7% (89.2%) | 32/38 (26/38) | 0 (0) | 0/0/0 | PASS / PASS |
| DistalPhalanxOutlineCorrect | 150 | 115 (91) | 99 (63) | 89.6% (83.5%) | 96.5% (84.6%) | 35/38 (33/38) | 0 (0) | 0/0/0 | PASS / PASS |
| MiddlePhalanxOutlineCorrect | 150 | 137 (113) | 108 (55) | 84.7% (73.5%) | 94.2% (71.7%) | 32/38 (25/38) | 0 (0) | 0/0/0 | PASS / PASS |
| TwoPatterns | 150 | 150 (149) | 60 (35) | 44.7% (39.6%) | 94.0% (77.9%) | 13/38 (14/38) | 0 (0) | 47/47/0 | fail / fail |
| ChlorineConcentration | 117 | 36 (29) | 20 (17) | 61.1% (75.9%) | 94.4% (82.8%) | 15/30 (17/30) | 24 (24) | 56/0/24 | fail / fail |
| Strawberry | 150 | 76 (54) | 63 (32) | 86.8% (77.8%) | 96.1% (77.8%) | 30/38 (23/38) | 0 (0) | 0/0/0 | PASS / fail |
| FordA | 150 | 119 (119) | 65 (40) | 78.2% (68.1%) | 76.5% (61.3%) | 20/38 (14/38) | 0 (0) | 0/0/0 | fail / fail |
| ElectricDeviceDetection | 150 | 74 (39) | 20 (21) | 33.8% (84.6%) | 91.9% (61.5%) | 7/38 (21/38) | 0 (0) | 0/0/0 | fail / fail |
| SharePriceIncrease | 150 | 76 (76) | 32 (33) | 47.4% (48.7%) | 94.7% (94.7%) | 8/38 (8/38) | 0 (0) | 139/65/0 | fail / fail |
| Yoga | 75 | 71 (67) | 33 (16) | 70.4% (64.2%) | 76.1% (59.7%) | 14/19 (10/19) | 0 (0) | 0/0/0 | fail / fail |
| SyntheticControl | 75 | 33 (33) | 17 (17) | 69.7% (69.7%) | 78.8% (78.8%) | 11/19 (11/19) | 25 (25) | 75/33/25 | fail / fail |
| GunPointAgeSpan | 34 | 25 (23) | 11 (3) | 88.0% (69.6%) | 56.0% (39.1%) | 4/9 (0/9) | 0 (0) | 0/0/0 | fail / fail |
| PowerCons | 45 | 33 (29) | 28 (23) | 93.9% (100.0%) | 90.9% (79.3%) | 11/12 (9/12) | 0 (0) | 0/0/0 | PASS / PASS |

## Aggregate full 13-dataset bench

| Metric | arch4 macro mean/median | base macro mean/median | arch4 micro | base micro |
|---|---|---|---|---|
| issued | 69.3% / 73.5% | 60.4% / 64.4% | 1074/1546 (69.5%) | 924/1546 (59.8%) |
| L3+^pool | 42.2% / 42.0% | 26.9% / 22.7% | 665/1546 (43.0%) | 423/1546 (27.4%) |
| transport (issued) | 71.9% / 78.2% | 71.7% / 73.5% | 766/1074 (71.3%) | 623/924 (67.4%) |
| specificity (issued) | 87.5% / 94.0% | 73.7% / 77.9% | 969/1074 (90.2%) | 698/924 (75.5%) |
| policy top25 prec | 60.3% / 57.9% | 51.8% / 56.7% | 232/393 (59.0%) | 211/393 (53.7%) |

## 6-dataset subset vs arch3 variant A (no fallback) and baseline

| Dataset | n | issued arch4 (arch3A / base) | L3+ arch4 (arch3A / base) | transport arch4 (arch3A / base) | spec arch4 (arch3A / base) | fallback n |
|---|---:|---|---|---|---|---:|
| PhalangesOutlinesCorrect | 150 | 129 (129 / 102) | 109 (109 / 68) | 86.8% (86.8% / 77.5%) | 97.7% (97.7% / 89.2%) | 0 |
| DistalPhalanxOutlineCorrect | 150 | 115 (115 / 91) | 99 (99 / 63) | 89.6% (89.6% / 83.5%) | 96.5% (96.5% / 84.6%) | 0 |
| MiddlePhalanxOutlineCorrect | 150 | 137 (137 / 113) | 108 (108 / 55) | 84.7% (84.7% / 73.5%) | 94.2% (94.2% / 71.7%) | 0 |
| FordA | 150 | 119 (119 / 119) | 65 (65 / 40) | 78.2% (78.2% / 68.1%) | 76.5% (76.5% / 61.3%) | 0 |
| SyntheticControl | 75 | 33 (0 / 33) | 17 (0 / 17) | 69.7% (0.0% / 69.7%) | 78.8% (0.0% / 78.8%) | 75 |
| PowerCons | 45 | 33 (33 / 29) | 28 (28 / 23) | 93.9% (93.9% / 100.0%) | 90.9% (90.9% / 79.3%) | 0 |

| Metric (subset) | arch4 macro | arch3A macro | base macro | arch4 micro | arch3A micro | base micro |
|---|---|---|---|---|---|---|
| issued | 75.1% | 67.8% | 65.3% | 566/720 (78.6%) | 533/720 (74.0%) | 487/720 (67.6%) |
| L3+^pool | 56.5% | 52.7% | 37.4% | 426/720 (59.2%) | 409/720 (56.8%) | 266/720 (36.9%) |
| transport (issued) | 83.8% | 86.6% | 78.7% | 478/566 (84.5%) | 455/533 (85.4%) | 371/487 (76.2%) |
| specificity (issued) | 89.1% | 91.1% | 77.5% | 513/566 (90.6%) | 487/533 (91.4%) | 371/487 (76.2%) |
| policy top25 prec | 77.1% | 67.5% | 65.1% | 141/183 (77.0%) | 130/183 (71.0%) | 118/183 (64.5%) |

## Fallback logic verification

- Fallback predicate (`pool < 14` or `< 2` distinct donor records) triggered only on insufficient support:
  - TwoPatterns: fallback 47/150 cases; pool sizes [10, 15, 18, 31]; fallback targets [2]; fallback_on_sufficient=0; no_fallback_on_insufficient=0.
  - ChlorineConcentration: fallback 56/117 cases; pool sizes [8, 23, 57]; fallback targets [0]; fallback_on_sufficient=0; no_fallback_on_insufficient=0.
  - SharePriceIncrease: fallback 139/150 cases; pool sizes [11, 158]; fallback targets [1]; fallback_on_sufficient=0; no_fallback_on_insufficient=0.
  - SyntheticControl: fallback 75/75 cases; pool sizes [6, 8, 9, 12, 13]; fallback targets [1, 2, 3, 4, 5]; fallback_on_sufficient=0; no_fallback_on_insufficient=0.
- Fallback cases vs baseline report outcomes (issued/gates/failure/intervals/flip counts/pooled donor records): all exact matches ({'TwoPatterns': 47, 'ChlorineConcentration': 56, 'SharePriceIncrease': 139, 'SyntheticControl': 75}).
- Non-fallback subset cases vs arch3 variant A outcomes: all exact matches ({'PhalangesOutlinesCorrect': 150, 'DistalPhalanxOutlineCorrect': 150, 'MiddlePhalanxOutlineCorrect': 150, 'FordA': 150, 'PowerCons': 45}).
- Determinism: performed=True, passed=True ({'PowerCons': 0, 'SyntheticControl': 0} diffs).
- Runtime: 485.0s.

## Failure reasons per dataset (arch4)

- PhalangesOutlinesCorrect: {'noise_failed': 55, 'delay_failed': 13, 'transport_failed': 17, 'no_working_interval': 21, 'non_specific': 3, 'seam_failed': 2, 'full_verified': 39}
- DistalPhalanxOutlineCorrect: {'noise_failed': 26, 'delay_failed': 61, 'no_working_interval': 35, 'transport_failed': 12, 'full_verified': 12, 'non_specific': 4}
- MiddlePhalanxOutlineCorrect: {'noise_failed': 39, 'transport_failed': 21, 'delay_failed': 51, 'non_specific': 8, 'full_verified': 13, 'seam_failed': 5, 'no_working_interval': 13}
- TwoPatterns: {'noise_failed': 41, 'transport_failed': 83, 'delay_failed': 17, 'full_verified': 1, 'non_specific': 7, 'seam_failed': 1}
- ChlorineConcentration: {'noise_failed': 14, 'no_working_interval': 57, 'pooled_donor_shortage': 24, 'transport_failed': 14, 'full_verified': 6, 'non_specific': 2}
- Strawberry: {'no_working_interval': 74, 'noise_failed': 19, 'transport_failed': 10, 'full_verified': 44, 'non_specific': 3}
- FordA: {'transport_failed': 26, 'no_working_interval': 31, 'delay_failed': 18, 'non_specific': 28, 'seam_failed': 23, 'noise_failed': 22, 'full_verified': 2}
- ElectricDeviceDetection: {'delay_failed': 6, 'no_working_interval': 76, 'transport_failed': 49, 'noise_failed': 9, 'non_specific': 5, 'full_verified': 5}
- SharePriceIncrease: {'no_working_interval': 74, 'transport_failed': 40, 'noise_failed': 7, 'full_verified': 8, 'delay_failed': 16, 'non_specific': 4, 'seam_failed': 1}
- Yoga: {'transport_failed': 21, 'seam_failed': 32, 'non_specific': 17, 'no_working_interval': 4, 'noise_failed': 1}
- SyntheticControl: {'transport_failed': 10, 'no_working_interval': 17, 'pooled_donor_shortage': 25, 'non_specific': 6, 'noise_failed': 13, 'delay_failed': 4}
- GunPointAgeSpan: {'seam_failed': 11, 'no_working_interval': 9, 'transport_failed': 3, 'non_specific': 11}
- PowerCons: {'delay_failed': 18, 'noise_failed': 5, 'no_working_interval': 12, 'non_specific': 3, 'seam_failed': 1, 'full_verified': 4, 'transport_failed': 2}

## Notes and limitations

- Exploratory dev bench only; full 13-dataset TRAIN/val bench; no TEST read; no confirmatory claim; no threshold tuning.
- Window-level splits on aeon/UCR datasets without record IDs; windows may be correlated, so effective n is smaller than case count.
- Fallback is deterministic and based only on eligible target-donor support (pool < 14 or < 2 distinct donor records); it restores the baseline rule for insufficient-support cards (notably all SyntheticControl cards, plus low-support target classes in TwoPatterns/ChlorineConcentration/SharePriceIncrease).
- Fallback cases are exact baseline replicas; sufficient-support cases are exact arch3-A replicas (verified case-by-case).
