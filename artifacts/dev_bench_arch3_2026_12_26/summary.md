# Development architecture iteration 3: working-panel voting (A) and NMS-margin ordering (B)

**Status:** exploratory development bench only, **NOT confirmatory**; TRAIN/validation only, no official TEST arrays requested or read.

## Pre-registered rules (see `protocol.md`)

- **A (working-panel voting):** working panel = 6 nearest target donors `pool[:6]`; working-success iff >=3/6 flips. Other gate formulas unchanged, applied to the 6 working donors; seam/delay held-out donors `pool[6:8]`; pooled transport still `m=8,k=4` on first 8 eligible donors disjoint from the working panel (`pool[6:14]`).
- **B (NMS-margin ordering):** after working-success/margins (same 2 nearest working donors and panels as baseline), greedy NMS with time-index Jaccard <= 0.5 ordered by descending min working margin, before `length_balanced`/top-25/audit/`ranked_cal`; budgets/pool/gates unchanged.
- Baseline columns are the same 6-dataset subset from `dev_bench_2026_12_26/report.json`.

## Variant A per-dataset vs baseline

| Dataset | n | issued new (base) | L3+ new (base) | transport new (base) | spec new (base) | policy top25 new (base) | pool short new (base) | ref gate / policy new |
|---|---:|---|---|---|---|---|---:|---|
| PhalangesOutlinesCorrect | 150 | 129 (102) | 109 (68) | 86.8% (77.5%) | 97.7% (89.2%) | 32/38 (26/38) | 0 (0) | PASS / PASS |
| DistalPhalanxOutlineCorrect | 150 | 115 (91) | 99 (63) | 89.6% (83.5%) | 96.5% (84.6%) | 35/38 (33/38) | 0 (0) | PASS / PASS |
| MiddlePhalanxOutlineCorrect | 150 | 137 (113) | 108 (55) | 84.7% (73.5%) | 94.2% (71.7%) | 32/38 (25/38) | 0 (0) | PASS / PASS |
| FordA | 150 | 119 (119) | 65 (40) | 78.2% (68.1%) | 76.5% (61.3%) | 20/38 (14/38) | 0 (0) | fail / fail |
| SyntheticControl | 75 | 0 (33) | 0 (17) | 0.0% (69.7%) | 0.0% (78.8%) | 0/19 (11/19) | 63 (25) | fail / fail |
| PowerCons | 45 | 33 (29) | 28 (23) | 93.9% (100.0%) | 90.9% (79.3%) | 11/12 (9/12) | 0 (0) | PASS / PASS |

### Variant A aggregate (6-dataset subset)

| Metric | A macro mean/median | Base macro mean/median | A micro | Base micro |
|---|---|---|---|---|
| issued | 67.8% / 78.0% | 65.3% / 66.2% | 533/720 (74.0%) | 487/720 (67.6%) |
| L3+^pool | 52.7% / 64.1% | 37.4% / 39.3% | 409/720 (56.8%) | 266/720 (36.9%) |
| transport (issued) | 86.6% / 86.8% | 78.7% / 75.5% | 455/533 (85.4%) | 371/487 (76.2%) |
| specificity (issued) | 91.1% / 94.2% | 77.5% / 79.0% | 487/533 (91.4%) | 371/487 (76.2%) |
| policy top25 prec | 67.5% / 84.2% | 65.1% / 67.1% | 130/183 (71.0%) | 118/183 (64.5%) |

### Variant A issued transitions vs baseline

| Dataset | base issued -> variant issued | base unissued -> variant issued | base issued -> variant unissued |
|---|---|---:|---:|
| PhalangesOutlinesCorrect | 101 | 28 | 1 |
| DistalPhalanxOutlineCorrect | 90 | 25 | 1 |
| MiddlePhalanxOutlineCorrect | 113 | 24 | 0 |
| FordA | 118 | 1 | 1 |
| SyntheticControl | 0 | 0 | 33 |
| PowerCons | 29 | 4 | 0 |
| **Subset total** | | **82** | **36** |

### Variant A failure reasons and shortages

- PhalangesOutlinesCorrect: {'noise_failed': 55, 'delay_failed': 13, 'transport_failed': 17, 'no_working_interval': 21, 'non_specific': 3, 'seam_failed': 2, 'full_verified': 39}
- DistalPhalanxOutlineCorrect: {'noise_failed': 26, 'delay_failed': 61, 'no_working_interval': 35, 'transport_failed': 12, 'full_verified': 12, 'non_specific': 4}
- MiddlePhalanxOutlineCorrect: {'noise_failed': 39, 'transport_failed': 21, 'delay_failed': 51, 'non_specific': 8, 'full_verified': 13, 'seam_failed': 5, 'no_working_interval': 13}
- FordA: {'transport_failed': 26, 'no_working_interval': 31, 'delay_failed': 18, 'non_specific': 28, 'seam_failed': 23, 'noise_failed': 22, 'full_verified': 2}
- SyntheticControl: {'pooled_donor_shortage': 63, 'insufficient_target_donors': 12}
- PowerCons: {'delay_failed': 18, 'noise_failed': 5, 'no_working_interval': 12, 'non_specific': 3, 'seam_failed': 1, 'full_verified': 4, 'transport_failed': 2}

### Variant A checks

- runtime: 755.9s
- determinism (PowerCons full rerun): performed=True passed=True diffs=0
- model/split/accuracy/length verification vs baseline: PhalangesOutlinesCorrect=True, DistalPhalanxOutlineCorrect=True, MiddlePhalanxOutlineCorrect=True, FordA=True, SyntheticControl=True, PowerCons=True

## Variant B per-dataset vs baseline

| Dataset | n | issued new (base) | L3+ new (base) | transport new (base) | spec new (base) | policy top25 new (base) | pool short new (base) | ref gate / policy new |
|---|---:|---|---|---|---|---|---:|---|
| PhalangesOutlinesCorrect | 150 | 102 (102) | 63 (68) | 79.4% (77.5%) | 82.4% (89.2%) | 23/38 (26/38) | 0 (0) | fail / fail |
| DistalPhalanxOutlineCorrect | 150 | 91 (91) | 60 (63) | 81.3% (83.5%) | 83.5% (84.6%) | 31/38 (33/38) | 0 (0) | fail / PASS |
| MiddlePhalanxOutlineCorrect | 150 | 113 (113) | 53 (55) | 75.2% (73.5%) | 68.1% (71.7%) | 26/38 (25/38) | 0 (0) | fail / fail |
| FordA | 150 | 119 (119) | 37 (40) | 66.4% (68.1%) | 61.3% (61.3%) | 13/38 (14/38) | 0 (0) | fail / fail |
| SyntheticControl | 75 | 33 (33) | 11 (17) | 63.6% (69.7%) | 63.6% (78.8%) | 7/19 (11/19) | 25 (25) | fail / fail |
| PowerCons | 45 | 29 (29) | 16 (23) | 93.1% (100.0%) | 62.1% (79.3%) | 7/12 (9/12) | 0 (0) | fail / fail |

### Variant B aggregate (6-dataset subset)

| Metric | B macro mean/median | Base macro mean/median | B micro | Base micro |
|---|---|---|---|---|
| issued | 65.3% / 66.2% | 65.3% / 66.2% | 487/720 (67.6%) | 487/720 (67.6%) |
| L3+^pool | 32.0% / 35.4% | 37.4% / 39.3% | 240/720 (33.3%) | 266/720 (36.9%) |
| transport (issued) | 76.5% / 77.3% | 78.7% / 75.5% | 367/487 (75.4%) | 371/487 (76.2%) |
| specificity (issued) | 70.2% / 65.9% | 77.5% / 79.0% | 349/487 (71.7%) | 371/487 (76.2%) |
| policy top25 prec | 56.7% / 59.4% | 65.1% / 67.1% | 107/183 (58.5%) | 118/183 (64.5%) |

### Variant B issued transitions vs baseline

| Dataset | base issued -> variant issued | base unissued -> variant issued | base issued -> variant unissued |
|---|---|---:|---:|
| PhalangesOutlinesCorrect | 102 | 0 | 0 |
| DistalPhalanxOutlineCorrect | 91 | 0 | 0 |
| MiddlePhalanxOutlineCorrect | 113 | 0 | 0 |
| FordA | 119 | 0 | 0 |
| SyntheticControl | 33 | 0 | 0 |
| PowerCons | 29 | 0 | 0 |
| **Subset total** | | **0** | **0** |

### Variant B failure reasons and shortages

- PhalangesOutlinesCorrect: {'noise_failed': 34, 'delay_failed': 7, 'no_working_interval': 48, 'non_specific': 18, 'transport_failed': 21, 'full_verified': 22}
- DistalPhalanxOutlineCorrect: {'non_specific': 14, 'delay_failed': 36, 'no_working_interval': 59, 'noise_failed': 16, 'transport_failed': 17, 'full_verified': 8}
- MiddlePhalanxOutlineCorrect: {'noise_failed': 22, 'no_working_interval': 37, 'non_specific': 32, 'seam_failed': 3, 'transport_failed': 28, 'full_verified': 7, 'delay_failed': 21}
- FordA: {'seam_failed': 9, 'no_working_interval': 31, 'transport_failed': 40, 'delay_failed': 13, 'non_specific': 42, 'noise_failed': 14, 'full_verified': 1}
- SyntheticControl: {'transport_failed': 12, 'no_working_interval': 17, 'pooled_donor_shortage': 25, 'non_specific': 10, 'noise_failed': 8, 'delay_failed': 3}
- PowerCons: {'delay_failed': 10, 'no_working_interval': 16, 'noise_failed': 5, 'non_specific': 11, 'transport_failed': 2, 'seam_failed': 1}

### Variant B NMS diagnostic (pre/post NMS working candidates)

- PhalangesOutlinesCorrect: pre_sum=8705 post_sum=728 post/pre=0.084 mean_pre=85.3 mean_post=7.1
- DistalPhalanxOutlineCorrect: pre_sum=6557 post_sum=640 post/pre=0.098 mean_pre=72.1 mean_post=7.0
- MiddlePhalanxOutlineCorrect: pre_sum=13061 post_sum=1240 post/pre=0.095 mean_pre=115.6 mean_post=11.0
- FordA: pre_sum=126641 post_sum=9043 post/pre=0.071 mean_pre=1064.2 mean_post=76.0
- SyntheticControl: pre_sum=1765 post_sum=303 post/pre=0.172 mean_pre=53.5 mean_post=9.2
- PowerCons: pre_sum=4848 post_sum=244 post/pre=0.050 mean_pre=167.2 mean_post=8.4

### Variant B checks

- runtime: 422.2s
- determinism (PowerCons full rerun): performed=True passed=True diffs=0
- model/split/accuracy/length verification vs baseline: PhalangesOutlinesCorrect=True, DistalPhalanxOutlineCorrect=True, MiddlePhalanxOutlineCorrect=True, FordA=True, SyntheticControl=True, PowerCons=True

## Baseline replica check

- `run_arch3.py --variant BASE` on PowerCons reproduced baseline case outcomes exactly (issued/transport/specificity/L3+/L4+/L5+/flips/failure_reason/intervals/pred/target/mask_length/level: 0 diffs).

## Notes and limitations

- Exploratory dev bench only; 6-dataset subset; no TEST read; no confirmatory claim; no threshold tuning.
- Window-level splits on aeon/UCR datasets without record IDs; windows may be correlated, so effective n is smaller than case count.
- Variant A changes the working-evidence donor set from 2 to 6; the inherited specificity_random/noise/delay gates are unchanged formulas now evaluated over 6 working donors (stricter all-flip controls) and seam/delay held-out and pooled transport donor panels shift to remain disjoint from the 6-donor working panel. Any A gain is therefore a bundle (working-panel voting + shifted disjoint verification panel), not an isolated working-success-only effect.
- Variant B removes most working candidates (5-17% remain), leaving lower-margin spatial diversity; observed broadly negative on this subset (kept as negative result).
- No fallback/adaptation for donor shortage; `pooled_donor_shortage` cases are non-issued and counted.

