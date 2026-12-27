# Development architecture iteration 2: reserve-panel + fallback

**Status:** exploratory development bench only, **NOT confirmatory**;
TRAIN/validation only, no official TEST arrays requested or read.

- Datasets: full 13-dataset dev bench (`dev_bench_2026_12_26` list).
- Model/splits/card config: identical to `dev_bench_2026_12_26`
  (verified per dataset: same n, predictions, margins, accuracy, lengths).
- Mechanism: pooled transport gate (m=8,k=4) held-out donors from
  reserve target-donor pool positions 10..17 (`pool[10:18]`);
  deterministic fallback to the original nearest-8 eligible rule
  (`select_pooled_heldout`, effectively `pool[2:10]`) when the far
  panel has <8 eligible donors or <2 distinct donor records.
  No adaptive m/k; gates/specificity/card construction/model/splits
  unchanged.
- Gate version: `pooled_transport_m8_k4_v2_reserve_panel_10_17_fallback_nearest8`
- Total runtime: 66240.6s

## Determinism

- PowerCons: performed=True passed=True diffs=0 n_cases=45 seconds=19.3
- SyntheticControl: performed=True passed=True diffs=0 n_cases=75 seconds=37.317

## Per-dataset: arch2 (fallback) vs baseline pooled-v2

| Dataset | n | issued new (base) | L3+ new (base) | transport new (base) | spec new (base) | policy top25 new (base) | fallback | pool_short new (base) | ref gate | policy pass |
|---|---:|---|---|---|---|---|---:|---:|---|---|
| PhalangesOutlinesCorrect | 150 | 102 (102) | 77 (68) | 86.3% (77.5%) | 89.2% (89.2%) | 32/38 (26/38) | 0 | 0 (0) | PASS | PASS |
| DistalPhalanxOutlineCorrect | 150 | 91 (91) | 67 (63) | 89.0% (83.5%) | 84.6% (84.6%) | 36/38 (33/38) | 0 | 0 (0) | fail | PASS |
| MiddlePhalanxOutlineCorrect | 150 | 113 (113) | 59 (55) | 77.9% (73.5%) | 71.7% (71.7%) | 30/38 (25/38) | 0 | 0 (0) | fail | fail |
| TwoPatterns | 150 | 149 (149) | 30 (35) | 37.6% (39.6%) | 77.9% (77.9%) | 13/38 (14/38) | 82 | 0 (0) | fail | fail |
| ChlorineConcentration | 117 | 29 (29) | 14 (17) | 62.1% (75.9%) | 82.8% (82.8%) | 14/30 (17/30) | 0 | 24 (24) | fail | fail |
| Strawberry | 150 | 54 (54) | 34 (32) | 81.5% (77.8%) | 77.8% (77.8%) | 28/38 (23/38) | 0 | 0 (0) | fail | fail |
| FordA | 150 | 119 (119) | 41 (40) | 70.6% (68.1%) | 61.3% (61.3%) | 17/38 (14/38) | 0 | 0 (0) | fail | fail |
| ElectricDeviceDetection | 150 | 39 (39) | 8 (21) | 48.7% (84.6%) | 61.5% (61.5%) | 8/38 (21/38) | 0 | 0 (0) | fail | fail |
| SharePriceIncrease | 150 | 76 (76) | 32 (33) | 47.4% (48.7%) | 94.7% (94.7%) | 8/38 (8/38) | 65 | 0 (0) | fail | fail |
| Yoga | 75 | 67 (67) | 16 (16) | 59.7% (64.2%) | 59.7% (59.7%) | 10/19 (10/19) | 0 | 0 (0) | fail | fail |
| SyntheticControl | 75 | 33 (33) | 17 (17) | 69.7% (69.7%) | 78.8% (78.8%) | 11/19 (11/19) | 33 | 25 (25) | fail | fail |
| GunPointAgeSpan | 34 | 23 (23) | 3 (3) | 69.6% (69.6%) | 39.1% (39.1%) | 0/9 (0/9) | 23 | 0 (0) | fail | fail |
| PowerCons | 45 | 29 (29) | 23 (23) | 100.0% (100.0%) | 79.3% (79.3%) | 9/12 (9/12) | 0 | 0 (0) | fail | fail |

## Aggregate: arch2 (13 datasets) vs baseline

| Metric | Arch2 macro mean/median | Base macro mean/median | Arch2 micro | Base micro |
|---|---|---|---|---|
| val acc | 76.0% / 78.0% | 76.0% / 78.0% | 74.7% | 74.7% |
| issued | 60.4% / 64.4% | 60.4% / 64.4% | 924/1546 (59.8%) | 924/1546 (59.8%) |
| L3+^pool | 26.8% / 22.7% | 26.9% / 22.7% | 421/1546 (27.2%) | 423/1546 (27.4%) |
| transport (issued) | 69.2% / 69.7% | 71.7% / 73.5% | 622/924 (67.3%) | 623/924 (67.4%) |
| specificity (issued) | 73.7% / 77.9% | 73.7% / 77.9% | 698/924 (75.5%) | 698/924 (75.5%) |
| policy top25 prec | 52.7% / 52.6% | 51.8% / 56.7% | 216/393 (55.0%) | 211/393 (53.7%) |

## Aggregate: 6-dataset reserve-only subset (arch2 vs reserve-only vs baseline)

| Metric | Arch2 fallback macro | Reserve-only macro | Baseline macro | Arch2 micro | Reserve-only micro | Baseline micro |
|---|---|---|---|---|---|---|
| issued | 65.3% / 66.2% | 58.0% / 66.2% | 65.3% / 66.2% | 487/720 (67.6%) | 454/720 (63.1%) | 487/720 (67.6%) |
| L3+^pool | 39.4% / 42.0% | 35.6% / 42.0% | 37.4% / 39.3% | 284/720 (39.4%) | 267/720 (37.1%) | 266/720 (36.9%) |
| transport (issued) | 82.2% / 82.1% | 84.7% / 86.3% | 78.7% / 75.5% | 80.7% | 81.5% | 76.2% |
| specificity (issued) | 77.5% / 79.0% | 77.2% / 79.3% | 77.5% / 79.0% | 76.2% | 76.0% | 76.2% |
| policy top25 prec | 72.6% / 77.0% | 62.9% / 77.0% | 65.1% / 67.1% | 135/183 (73.8%) | 124/183 (67.8%) | 118/183 (64.5%) |

## Fallback audit

| Dataset | fallback cases | fallback == baseline outcome | reserve-only shortage set == fallback set | non-fallback == reserve-only |
|---|---:|---|---|---|
| PhalangesOutlinesCorrect | 0 | True | True | True |
| DistalPhalanxOutlineCorrect | 0 | True | True | True |
| MiddlePhalanxOutlineCorrect | 0 | True | True | True |
| TwoPatterns | 82 | True | n/a | n/a |
| ChlorineConcentration | 0 | True | n/a | n/a |
| Strawberry | 0 | True | n/a | n/a |
| FordA | 0 | True | True | True |
| ElectricDeviceDetection | 0 | True | n/a | n/a |
| SharePriceIncrease | 65 | True | n/a | n/a |
| Yoga | 0 | True | n/a | n/a |
| SyntheticControl | 33 | True | True | True |
| GunPointAgeSpan | 23 | True | n/a | n/a |
| PowerCons | 0 | True | True | True |

## Failure reasons (arch2, per dataset)

- PhalangesOutlinesCorrect: {'noise_failed': 36, 'delay_failed': 10, 'no_working_interval': 48, 'non_specific': 11, 'transport_failed': 14, 'full_verified': 31}
- DistalPhalanxOutlineCorrect: {'non_specific': 14, 'delay_failed': 40, 'no_working_interval': 59, 'noise_failed': 18, 'transport_failed': 10, 'full_verified': 9}
- MiddlePhalanxOutlineCorrect: {'noise_failed': 21, 'no_working_interval': 37, 'transport_failed': 25, 'delay_failed': 28, 'non_specific': 29, 'full_verified': 9, 'seam_failed': 1}
- TwoPatterns: {'transport_failed': 93, 'noise_failed': 16, 'non_specific': 26, 'full_verified': 5, 'delay_failed': 9, 'no_working_interval': 1}
- ChlorineConcentration: {'noise_failed': 7, 'no_working_interval': 64, 'pooled_donor_shortage': 24, 'transport_failed': 11, 'non_specific': 4, 'full_verified': 7}
- Strawberry: {'no_working_interval': 96, 'noise_failed': 9, 'full_verified': 24, 'non_specific': 10, 'transport_failed': 10, 'seam_failed': 1}
- FordA: {'seam_failed': 9, 'no_working_interval': 31, 'transport_failed': 35, 'delay_failed': 13, 'non_specific': 43, 'noise_failed': 18, 'full_verified': 1}
- ElectricDeviceDetection: {'no_working_interval': 111, 'non_specific': 11, 'transport_failed': 20, 'noise_failed': 4, 'full_verified': 2, 'delay_failed': 1, 'seam_failed': 1}
- SharePriceIncrease: {'no_working_interval': 74, 'transport_failed': 40, 'noise_failed': 7, 'full_verified': 8, 'delay_failed': 16, 'non_specific': 4, 'seam_failed': 1}
- Yoga: {'no_working_interval': 8, 'transport_failed': 27, 'non_specific': 24, 'noise_failed': 2, 'seam_failed': 14}
- SyntheticControl: {'transport_failed': 10, 'no_working_interval': 17, 'pooled_donor_shortage': 25, 'non_specific': 6, 'noise_failed': 13, 'delay_failed': 4}
- GunPointAgeSpan: {'no_working_interval': 11, 'delay_failed': 1, 'seam_failed': 2, 'non_specific': 13, 'transport_failed': 7}
- PowerCons: {'delay_failed': 14, 'no_working_interval': 16, 'noise_failed': 2, 'non_specific': 6, 'full_verified': 5, 'seam_failed': 2}

## Runtime and log notes

- `runtime_seconds=66240.6s` is wall-clock and includes two external suspend/
  stall spans inside single cases: ChlorineConcentration max case 1493.0s and
  FordA max case 63910.4s. Sum of all remaining per-case seconds is ~739s;
  determinism checks total ~57s; active compute is consistent with ~14 min
  (within the ~20-25 min cap).
- 1,833,478 redundant `sklearn.utils.parallel` UserWarnings were emitted
  during the run (no effect on results); the full log is preserved as
  `run_full_warnings.log.gz`, and `run.log` is the signal-only runner+verify log.
- Fallback cases inherit the baseline nearest-8 pooled panel, which includes
  the seam/delay held-out donor windows at pool positions 2..3 (unchanged
  baseline pooled-v2 behavior, not a new overlap). Reserve-panel cases remain
  disjoint from those held-out donors.

## Model/split verification vs baseline artifact

- PhalangesOutlinesCorrect: matched=True split=True acc=True lengths=True
- DistalPhalanxOutlineCorrect: matched=True split=True acc=True lengths=True
- MiddlePhalanxOutlineCorrect: matched=True split=True acc=True lengths=True
- TwoPatterns: matched=True split=True acc=True lengths=True
- ChlorineConcentration: matched=True split=True acc=True lengths=True
- Strawberry: matched=True split=True acc=True lengths=True
- FordA: matched=True split=True acc=True lengths=True
- ElectricDeviceDetection: matched=True split=True acc=True lengths=True
- SharePriceIncrease: matched=True split=True acc=True lengths=True
- Yoga: matched=True split=True acc=True lengths=True
- SyntheticControl: matched=True split=True acc=True lengths=True
- GunPointAgeSpan: matched=True split=True acc=True lengths=True
- PowerCons: matched=True split=True acc=True lengths=True

## Limitations

- Development only; 13-dataset dev bench; no confirmatory claim, no TEST.
- Donor records are window-level unique ids (no record IDs in aeon/UCR
  data), so the >=2-distinct-record condition is vacuous; the <2-record
  fallback trigger is implemented but cannot fire under this record rule.
- Fallback cases reproduce the baseline nearest-8 gate by construction;
  they are not reserve-panel passes and are labelled
  `pooled_heldout_panel_mode=nearest_fallback`.
- The mechanism changes only the verification transport gate; working
  search and card interval selection are unchanged, so intervals are
  identical to baseline for non-shortage cases.

## Artifact files

- `report.json` — per-case/per-dataset results, config, verification.
- `summary.md` — this report.
- `reserve_fallback_wrapper.py`, `run_reserve_fallback.py`,
  `verify_reserve_fallback.py`
- `run.log` — signal-only run+verifier log; `run_full_warnings.log.gz` —
  gzip of original log including repeated sklearn warnings.
