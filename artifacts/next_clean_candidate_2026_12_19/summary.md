# Next clean leak-free confirmatory candidate — summary (19 Dec 2026)

Status: exploratory development on official **TRAIN only**; `official_test_arrays_read: false`.
The strict loader in `run_dev.py` rejects any split other than `"train"` before
calling aeon (self-test logged: `forbidden split 'test': only official TRAIN
may be loaded`). No existing files were modified, no commit/push; all new files
are under `artifacts/next_clean_candidate_2026_12_19/`.

Protocol: `protocol.md`. Feature extraction/development: `run_dev.py`.
Analysis: `analyze_selective.py` -> `report.json`; legacy comparison
`report_margin_top_sensitivity.json`; frozen-policy fit/eval:
`finalize_policy.py` -> `final_policy_report.json` + `selective_model_short7.json`;
draft protocol: `frozen_protocol_draft_middle_phalanx_age_group.md`.

## 1. Candidate datasets and unburned check

All five candidates from the fresh TRAIN-only search have public TEST/class
>=20 and no prior TEST reads: mentions occur only in the fresh TRAIN-only
search artifacts/docs index; none is in `artifacts/burned_tests.md` or in any
report with `official_test_arrays_read: true`.

| Dataset | Train | Public TEST | Test/class | T | K |
|---|---:|---:|---:|---:|---:|
| Computers | 250 | 250 | 125.0 | 720 | 2 |
| MiddlePhalanxOutlineAgeGroup (MPAG) | 400 | 154 | 51.3 | 80 | 3 |
| MiddlePhalanxOutlineCorrect | 600 | 291 | 145.5 | 80 | 2 |
| DistalPhalanxOutlineCorrect | 600 | 276 | 138.0 | 80 | 2 |
| ProximalPhalanxTW | 400 | 205 | 34.2 | 80 | 6 |

Disclosed caveat: the four phalanx datasets share the bone-age family with
previously used splits in the old line, though their own TEST splits are
unburned. All five x 3 models x 2 configs (short7_b25, mixed_b25) = 30 blocks
(1800 cards) were run under explicit `selection="working"` and explicit
`candidate_selection="length_balanced"`, seeds `20262101..20262105`,
donor-isolated 70/30 then 70/30 splits, 12 cases/seed.

## 2. Headline development results (official TRAIN, 60 cards/block)

| Block (length_balanced) | L3+ | L4+ | L5+ | W=1 cov/prec | top25% W | top25% SC-core (LOSO / window-grouped) | gate |
|---|---:|---:|---:|---|---:|---|---|
| **MPAG / extra_trees / short7** | **32/60 (53.3%)** | **19/60 (31.7%)** | 9/60 | 38.3%/82.6% (19/23) | 14/15 (93.3%) | 15/15 / 13/15 | PASS |
| MPAG / extra_trees / mixed | 33/60 (55.0%) | 20/60 (33.3%) | 9/60 | 40.0%/83.3% (20/24) | 13/15 (86.7%) | 13/15 / 13/15 | PASS |
| Computers / logreg / mixed | 32/60 (53.3%) | 31/60 (51.7%) | 11/60 | 80.0%/66.7% (32/48) | 10/15 (66.7%) | 7/15 / 7/15 | fail (selective) |
| Computers / mlp / mixed | 28/60 (46.7%) | 27/60 (45.0%) | 13/60 | 75.0%/60.0% (27/45) | 7/15 (46.7%) | 7/15 / 4/15 | fail (selective) |
| MPAG / logreg / mixed | 28/60 (46.7%) | 11/60 (18.3%) | 9/60 | 35.0%/57.1% (12/21) | 8/15 (53.3%) | 12/15 / 14/15 | W fails; weak L4 |
| MPAG / mlp / mixed | 27/60 (45.0%) | 12/60 (20.0%) | 4/60 | 23.3%/85.7% (12/14) | 11/15 (73.3%) | 9/15 / 10/15 | W coverage/prec fails |
| ProximalPhalanxTW / extra_trees / mixed | 25/60 (41.7%) | 13/60 (21.7%) | 3/60 | 30.0%/72.2% (13/18) | 11/15 (73.3%) | 13/15 / 13/15 | only SC-core pass; W/L4 weak |
| MiddlePhalanxOutlineCorrect / logreg / mixed | 22/60 (36.7%) | 6/60 (10.0%) | 4/60 | 28.3%/47.1% (8/17) | 7/15 (46.7%) | 8/15 / 7/15 | fail |
| DistalPhalanxOutlineCorrect / logreg / mixed | 19/60 (31.7%) | 12/60 (20.0%) | 6/60 | 38.3%/52.2% (12/23) | 7/15 (46.7%) | 10/15 / 10/15 | fail |

Full per-block, per-class, per-seed, Wilson-CI, threshold and nested-policy
results: `report.json`. Runtime: mean cards 0.04–1.14 s/card; chosen MPAG
extra_trees short7 ~0.82 s/card, 3210 calls/card (val acc 0.758, donor acc
0.767).

Key negative/mixed findings:
- **Computers logreg_flat/mixed_b25** has excellent L3+/L4+ validity (32/60,
  31/60) but no selective policy reaches >=80% precision at >=25% coverage
  (W>=1 66.7% @80%, top-25% W 66.7%, cross-fit SC-core 46.7%).
- **MiddlePhalanxOutlineCorrect and DistalPhalanxOutlineCorrect** fail both
  validity and selectivity gates (L3+ <=22/60; selective precision <=53%).
- **ProximalPhalanxTW extra_trees/mixed** passes SC-core cross-fit top-25%
  (13/15=86.7%) but W-based policies are weak (72.2% @30%), L4+ is low
  (21.7%), and overall L3+ is 41.7%; secondary only.
- **MPAG logreg_flat/mlp_flat** have moderate L3+ (45–47%) but fail W-based
  selection (W>=1 precision 55–57%) and have low L4+ (17–20%).
- Legacy `margin_top` sensitivity on MPAG (same TRAIN splits) confirms
  `length_balanced` is responsible: extra_trees short7 L3+ 19/60 vs 32/60
  (L4+ 10 vs 19); mixed L3+ 19/60 vs 33/60 (L4+ 12 vs 20). Logreg/mlp
  margin_top reproduced fresh-search counts (e.g. logreg short7 25/60, mlp
  short7 22/60), validating the harness.

## 3. Best candidate and frozen selective policy

**Primary candidate: MiddlePhalanxOutlineAgeGroup / extra_trees_current12 /
short7_b25 (lengths 5,7,9,12,16,20,24; budget 25) / length_balanced /
selection="working".** Secondary config mixed_b25 has slightly higher overall
L3+/L4+ (33/60, 20/60) but its SC-core selective policy was less stable
between LOSO and window-grouped cross-fitting; short7 is the canonical primary
config and has the strongest, most reproducible selectivity.

Primary development numbers (60 cards, 36 unique TRAIN windows):
- L3+ 32/60 = 53.3% (Wilson 40.9–65.4%), L4+ 19/60 = 31.7% (21.3–44.2%),
  L5+ 9/60 = 15.0%, issued 53/60.
- Per-class (n, L3+, L4+): class0 (9, 9, 6), class1 (27, 16, 11),
  class2 (24, 7, 2).
- Simple selective L3+: W>=1 19/23 = 82.6% @ coverage 38.3% (Wilson
  62.9–93.0%; 3/5 seeds >=80%; L4+ also 19/23); top-25% W 14/15 = 93.3% @25%
  (4/5 seeds >=80%; L4+ 12/15=80%); simple gate-free scores alone
  (`p_target_after`, `target_margin_after`, `gf_min_margin`) only 40–53% at
  top-25% and failed.
- **Chosen calibrated selective policy: SC-core 12 independent working-only
  features -> L2 logistic (C=0.03) -> isotonic calibration -> threshold 0.50**
  (with pre-specified top-up to ceil(0.25*n) if needed), fitted on the saved
  official TRAIN donor-isolated 60-card feature file (53 issued rows).
  - LOSO cross-fit: 27/31 selected = **87.1% precision at coverage 51.7%**
    (Wilson 71.1–94.9%); per-seed precision 5/6, 4/5, 8/8, 3/4, 7/8 (4/5
    seeds >=80%); hits by class 9/13/5 (all 3 classes).
  - Window-grouped cross-fit (same TRAIN window never in train and held-out
    folds): 28/32 = **87.5% at coverage 53.3%** (Wilson 71.9–95.0%);
    per-seed 4/5, 4/5, 9/9, 3/4, 8/9 (4/5 >=80%); hits 9/14/5.
  - Cross-fit SC-core top-25% score: LOSO 15/15 (Wilson 79.6–100%),
    window-grouped 13/15 (62.1–96.3%).
  - C sensitivity (TRAIN CV): C=0.03 is the only grid value with >=80%
    iso-threshold-0.50 precision under both LOSO and window-grouped CV
    (87.1%/87.5%); other C values 68–93% and often fail one scheme.
  - Apparent in-sample TRAIN diagnostic (optimistic, not dev estimate):
    27/29 = 93.1% at coverage 48.3%.

Frozen artifacts: `selective_model_short7.json` (SHA-256
`31c869f2c449d6f6970a361bfbdfbb16b4f3f518503e612bd05dd8c6f2c7dcdc`), training
feature file `features/middle_phalanx_outline_age_group__extra_trees_current12__short7_b25__length_balanced.json`
(SHA-256 `4915b25ac3e50a2175e3d3eed318d0b63cc9607f2bcbf64ecd11587ff2203bc3`).

## 4. Is a clean TEST protocol justified?

Yes, conditionally: MPAG / extra_trees / short7 under corrected leak-free
defaults meets both TRAIN gates (L3+ 53.3% >=30%; L3+ selective precision
>=80% at coverage >=25% under both LOSO and window-grouped cross-fitting,
4/5 seeds, all classes contributing) with L4+ 31.7%. Draft one-shot protocol
(not executed, not frozen):
`frozen_protocol_draft_middle_phalanx_age_group.md`. It freezes the TRAIN
split seeds 20262101/20262102, extra_trees factory, short7 config,
length_balanced, working target selection, the SC-core logistic+isotonic
model coefficients/knots/threshold 0.50 and top-up rule, TEST cap 20/class
(expected n=60; abort if total n<48 or any class<8), and co-primary endpoints
(L3+ rate >=30% with exact p<0.05 vs H0 p=0.20; selective L3+ precision >=80%
at coverage >=25%).

Honesty caveats: cross-fitted estimates remain optimistic because 60 cards
reuse 36 unique TRAIN windows across overlapping split seeds, C/config/policy
were chosen on the same TRAIN dev data, isotonic calibration uses only 53
issued cards, class0 has just 9 cases (all L3+), class2 has low L3+ (7/24) and
L4+ (2/24), L4+ overall is near 30%, and the selective claim is for L3+ (SC-core
L4+ selective precision is only ~27–33%). SyntheticControl previously passed
TRAIN selective dev at 84.8% and failed TEST at 67.4% precision, so transport
risk is real. No feature/C/threshold/top-up changes are allowed after TEST.
