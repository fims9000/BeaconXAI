# Dev architecture iteration 4 (TRAIN/val only, exploratory, NOT confirmatory)

Date: 2026-12-27. Artifact dir: `artifacts/dev_bench_arch4_2026_12_26/`.
No TEST split requested/read (guarded TRAIN-only loader); no commit; no edits
to `beaconxai/explainer.py`, `frozen/`, `.research/`.

## Fixed base (identical to `dev_bench_2026_12_26` full 13-dataset bench)

- Full 13-dataset dev bench: PhalangesOutlinesCorrect,
  DistalPhalanxOutlineCorrect, MiddlePhalanxOutlineCorrect, TwoPatterns,
  ChlorineConcentration, Strawberry, FordA, ElectricDeviceDetection,
  SharePriceIncrease, Yoga, SyntheticControl, GunPointAgeSpan, PowerCons.
- Model `extra_trees_current12`, splits/seeds/val sampling, `mixed_b25`
  lengths, card config, target rule (gate-blind second-most-probable),
  pooled transport `m=8,k=4`, specificity/minimal/seam/noise/delay formulas,
  fixed margin policy top25, summary metrics: reused unchanged from
  `dev_bench_2026_12_26/run_dev_bench.py`.
- Baseline numbers: `dev_bench_2026_12_26/report.json` (same 13 datasets).
- Arch3 variant A reference on the 6-dataset subset:
  `dev_bench_arch3_2026_12_26/report_A.json`.

## Variant A + deterministic fallback (single mechanism)

- Working-panel voting (unchanged from arch3 A): working panel =
  6 nearest target-class donors `pool[:6]`; working-success iff candidate
  mask flips >= 3/6 working donors; other gates (margins, specificity random
  controls, noise, delay, seam) use the same 6 working donors (seam working
  check remains first two panel donors).
- Disjoint held-out panels: seam/delay held-out donors `pool[6:8]`; pooled
  transport `m=8,k=4` on the first 8 eligible target donors disjoint from the
  working panel (`pool[6:14]`) via unchanged `select_pooled_heldout`.
- Deterministic fallback: before any candidate search, compute
  `pool = _donor_indices(target, x)` (correct donor rows for the target class,
  or all target-class rows if < 4 correct) and distinct donor records in
  `pool`. If `len(pool) < 6 + 8 = 14` OR distinct donor records in `pool` < 2,
  that card deterministically falls back to the original baseline rule:
  2 working donors `pool[:2]` with 2/2 required, held-out `pool[2:4]`, pooled
  transport `m=8,k=4` on `pool[2:10]`. No other change; no threshold tuning.
- Because the eligible pool is a function of the target class (not the query
  window), fallback is effectively per target class within a dataset; it is
  recorded per card (`fallback_used`, `pool_eligible_donors`,
  `pool_distinct_donor_records`, `insufficient_donor_support`).
- Shortage handling: fallback follows the baseline order, so
  `pooled_donor_shortage` occurs only when the baseline rule itself raises
  (eligible held-out donors < 8 after the 2 working donors). Any shortage on
  sufficient support (`pool >= 14`, distinct >= 2) is an error, not a fallback.

## Verification rules

- Fallback predicate check: every fallback case has pool < 14 or distinct
  records < 2; every non-fallback case has pool >= 14 and distinct >= 2.
- Fallback cases must reproduce the baseline `report.json` case outcomes
  exactly (issued/gates/L3+/L4+/L5+/level/failure_reason/intervals/flip
  counts/donor panels/mask length).
- On the 6-dataset arch3 subset, non-fallback cases must match arch3 variant A
  case outcomes exactly; SyntheticControl is expected to be entirely fallback
  (pool <= 13) and therefore match baseline, not arch3 A.
- Model/split/accuracy/lengths verified vs baseline for all 13 datasets;
  determinism rerun on PowerCons (non-fallback) and SyntheticControl
  (fallback); guard self-test rejects any non-TRAIN split.

## Reporting / rules

- Per dataset and macro/micro: issued, L3+^pool, transport among issued,
  specificity among issued, policy top25 hits/K, failure reasons, fallback
  counts, donor shortages. Compare full 13 bench vs baseline bench and arch3
  subset values.
- Runtime cap ~20 min (parallel dataset workers, `--jobs 4`). Exploratory dev
  only; failures and negative results kept. No TEST; no threshold tuning.
