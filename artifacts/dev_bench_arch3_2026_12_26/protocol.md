# Dev architecture iteration 3 (TRAIN/val only, exploratory, NOT confirmatory)

Date: 2026-12-27. Artifact dir: `artifacts/dev_bench_arch3_2026_12_26/`.
No TEST split requested/read (guarded TRAIN-only loader); no commit; no edits
to `beaconxai/explainer.py`, `frozen/`, `.research/`.

## Fixed base (identical to `dev_bench_2026_12_26`)

- 6-dataset subset: PhalangesOutlinesCorrect, DistalPhalanxOutlineCorrect,
  MiddlePhalanxOutlineCorrect, FordA, SyntheticControl, PowerCons.
- Model `extra_trees_current12`, splits/seeds/val sampling, `mixed_b25`
  lengths, card config, target rule (gate-blind second-most-probable),
  pooled transport `m=8,k=4`, specificity/minimal/seam/noise/delay formulas,
  fixed margin policy top25, summary metrics: all copied/imported unchanged.
- Baseline numbers are the same-dataset rows of
  `dev_bench_2026_12_26/report.json`.

## Variant A: working-panel voting issuance

- Working panel = 6 nearest target-class donors `pool[:6]` (was `pool[:2]`).
- Working-success rule: candidate mask passes iff it flips >= 3 of the 6
  working donors (majority; was both of the 2 nearest donors).
- All other gates keep their formulas/logic unchanged; their working donor
  set is the same working panel of 6 (margins, specificity random controls,
  noise, delay), seam working check still uses the first two panel donors.
- Seam/delay held-out donor windows shift to the next two nearest donors
  `pool[6:8]` (mirrors baseline `pool[2:4]` = next two after working donors),
  and pooled held-out transport remains `m=8,k=4` on the first 8 eligible
  donors disjoint from the working panel (`pool[6:14]`) via the unchanged
  `select_pooled_heldout`. This preserves disjointness between selection
  evidence and transport verification.
- Donor-support refusal: `insufficient_working_panel` if pool < 6; existing
  `pooled_donor_shortage` if <8 eligible held-out donors remain.
- Pre-registered reason for shifting held-out panels: keeping baseline
  `pool[2:10]` would overlap the 6-donor selection panel and leak selection
  evidence into transport verification.

## Variant B: NMS-margin candidate ordering

- After working-success filtering (same 2 nearest working donors, same
  `pool[:2]` working / `pool[2:4]` held-out / `pool[2:10]` pooled panels) and
  working margin computation, candidates are de-redundified by greedy NMS:
  sort by descending min working margin (ties by mask tuple), keep a mask iff
  its time-index Jaccard overlap with every already-kept mask is <= 0.5.
- NMS runs before `length_balanced` ordering, top-25 budget and
  `ranked_cal`/audit selection. Budget, pool, all gates and selector unchanged.
- Diagnostic: record pre/post-NMS working candidate counts.

## Reporting / rules

- Per dataset and macro: issued, L3+^pool, transport among issued, specificity
  among issued, policy top25 hits/K, failure reasons, donor shortages.
- Runtime cap ~15-20 min for the subset. Exploratory dev only; failures and
  negative results kept. No threshold tuning on held-out/val.
