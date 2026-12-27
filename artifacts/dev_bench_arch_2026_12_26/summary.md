# Development architecture iteration: reserve-panel donor ladder

**Status:** exploratory development bench only, **NOT confirmatory**;
TRAIN/validation only, no official TEST arrays requested or read.

- Subset: PhalangesOutlinesCorrect, DistalPhalanxOutlineCorrect, MiddlePhalanxOutlineCorrect, FordA, SyntheticControl, PowerCons
- Model/splits/card config: identical to `dev_bench_2026_12_26`
  (verified per dataset: same n, predictions, margins, accuracy, lengths).
- Only change: pooled transport gate (m=8,k=4) held-out donors taken
  from reserve target-donor pool positions 10..17 (`pool[10:18]`)
  instead of nearest eligible positions 2..9; still disjoint from
  working donors (0..1) and >=2 distinct records (window-level record
  ids make the latter check vacuous, disclosed).
- Shortage rule (fixed): no fallback; cases whose target pool cannot
  fill positions 10..17 are non-issued with
  `reserve_panel_donor_shortage`.
- Gate version: `pooled_transport_m8_k4_v2_reserve_panel_10_17`
- Total runtime: 381.9s
- Determinism (PowerCons full rerun): passed=True, diffs=0

## Per-dataset: reserve panel vs baseline pooled-v2

| Dataset | n | issued res (base) | L3+ res (base) | transport res (base) | spec res (base) | policy top25 res (base) | res_shortage | pool_shortage | ref gate res | policy pass res |
|---|---:|---|---|---|---|---|---:|---:|---|---|
| PhalangesOutlinesCorrect | 150 | 102 (102) | 77 (68) | 86.3% (77.5%) | 89.2% (89.2%) | 32/38 (26/38) | 0 | 0 | PASS | PASS |
| DistalPhalanxOutlineCorrect | 150 | 91 (91) | 67 (63) | 89.0% (83.5%) | 84.6% (84.6%) | 36/38 (33/38) | 0 | 0 | fail | PASS |
| MiddlePhalanxOutlineCorrect | 150 | 113 (113) | 59 (55) | 77.9% (73.5%) | 71.7% (71.7%) | 30/38 (25/38) | 0 | 0 | fail | fail |
| FordA | 150 | 119 (119) | 41 (40) | 70.6% (68.1%) | 61.3% (61.3%) | 17/38 (14/38) | 0 | 0 | fail | fail |
| SyntheticControl | 75 | 0 (33) | 0 (17) | 0.0% (69.7%) | 0.0% (78.8%) | 0/19 (11/19) | 33 | 25 | fail | fail |
| PowerCons | 45 | 29 (29) | 23 (23) | 100.0% (100.0%) | 79.3% (79.3%) | 9/12 (9/12) | 0 | 0 | fail | fail |

## Aggregate (6-dataset subset)

| Metric | Reserve macro mean/median | Base macro mean/median | Reserve micro | Base micro |
|---|---|---|---|---|
| val acc | 76.3% / 78.0% | 76.3% / 78.0% | 76.8% | 76.8% |
| issued | 58.0% / 66.2% | 65.3% / 66.2% | 454/720 (63.1%) | 487/720 (67.6%) |
| L3+^pool | 35.6% / 42.0% | 37.4% / 39.3% | 267/720 (37.1%) | 266/720 (36.9%) |
| transport (issued) | 84.7% / 86.3% | 78.7% / 75.5% | 370/454 (81.5%) | 371/487 (76.2%) |
| specificity (issued) | 77.2% / 79.3% | 77.5% / 79.0% | 345/454 (76.0%) | 371/487 (76.2%) |
| policy top25 prec | 62.9% / 77.0% | 65.1% / 67.1% | 124/183 (67.8%) | 118/183 (64.5%) |

## Failure reasons (reserve, per dataset)

- PhalangesOutlinesCorrect: {'noise_failed': 36, 'delay_failed': 10, 'no_working_interval': 48, 'non_specific': 11, 'transport_failed': 14, 'full_verified': 31}
- DistalPhalanxOutlineCorrect: {'non_specific': 14, 'delay_failed': 40, 'no_working_interval': 59, 'noise_failed': 18, 'transport_failed': 10, 'full_verified': 9}
- MiddlePhalanxOutlineCorrect: {'noise_failed': 21, 'no_working_interval': 37, 'transport_failed': 25, 'delay_failed': 28, 'non_specific': 29, 'full_verified': 9, 'seam_failed': 1}
- FordA: {'seam_failed': 9, 'no_working_interval': 31, 'transport_failed': 35, 'delay_failed': 13, 'non_specific': 43, 'noise_failed': 18, 'full_verified': 1}
- SyntheticControl: {'reserve_panel_donor_shortage': 33, 'no_working_interval': 17, 'pooled_donor_shortage': 25}
- PowerCons: {'delay_failed': 14, 'no_working_interval': 16, 'noise_failed': 2, 'non_specific': 6, 'full_verified': 5, 'seam_failed': 2}

## Model/split verification vs baseline artifact

- PhalangesOutlinesCorrect: matched=True split=True acc=True lengths=True
- DistalPhalanxOutlineCorrect: matched=True split=True acc=True lengths=True
- MiddlePhalanxOutlineCorrect: matched=True split=True acc=True lengths=True
- FordA: matched=True split=True acc=True lengths=True
- SyntheticControl: matched=True split=True acc=True lengths=True
- PowerCons: matched=True split=True acc=True lengths=True

## Limitations

- Development only; 6-dataset subset; no confirmatory claim, no TEST.
- Reserve panel needs >=18 target-class donors; small-donor datasets
  (SyntheticControl) incur reserve-panel donor shortages by design
  (no fallback).
- Donor records are window-level unique ids (no record IDs in aeon/UCR
  data), so the >=2-distinct-record condition is vacuous.
- The mechanism changes only the verification transport gate; working
  search and card interval selection are unchanged, so intervals are
  identical to baseline for non-shortage cases.

## Artifact files

- `report.json` — per-case/per-dataset results, config, verification.
- `summary.md` — this report.
- `reserve_panel_wrapper.py`, `run_reserve_panel.py`, `verify_reserve.py`
- `run.log` — run log.
