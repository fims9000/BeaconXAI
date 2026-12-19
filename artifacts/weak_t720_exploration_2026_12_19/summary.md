# Weak T=720 TRAIN exploration: summary (19 Dec 2026)

Protocol: `artifacts/weak_t720_exploration_2026_12_19/protocol.md`.
Script: `artifacts/weak_t720_exploration_2026_12_19/run_weak_t720_exploration.py`.
Full machine-readable report (73 runs: 1-seed screens, follow-ups, 31 five-seed blocks):
`artifacts/weak_t720_exploration_2026_12_19/report.json`; full table:
`report.md`.

Official TRAIN only (`load_classification(..., split="train")`); official TEST
was never requested or loaded. Existing package/docs/scripts were not modified.
All numbers below are pooled over 5 split seeds (60 pairs per block) unless
marked 1-seed. Exploratory; seeds reuse the same 375 official TRAIN windows.

## Key result: best 5-seed config per dataset/model

L3+ = issued + transport_pass + specificity_calibrated; L4+ =
strong_except_delay; L5+ = strong_with_delay. W=1 selective is working-only
confidence >= 1.0; Top25% selects k=15/60 by W descending.

| Dataset | Model | Best 5-seed config | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ prec@cov | Top25% L3+ prec | W=1 L4+ prec@cov | Top25% L4+ prec | AP L4+ | no_working | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| RefrigerationDevices | extra_trees_current12 | adaptive6_b25 | 0.710 | 25/60 | 4/60 (6.7%) | 2/60 (3.3%) | 0/60 (0.0%) | 1.000 @ 0.033 | 0.133 | 1.000 @ 0.033 | 0.133 | 1.000 | 35/60 | 9984 | 0.60 |
| RefrigerationDevices | logreg_flat | adaptive6_b25 | 0.336 | 52/60 | 11/60 (18.3%) | 10/60 (16.7%) | 2/60 (3.3%) | 0.444 @ 0.300 | 0.533 | 0.444 @ 0.300 | 0.533 | 0.394 | 8/60 | 11035 | 0.18 |
| RefrigerationDevices | mlp_flat | mixed_b50 | 0.382 | 58/60 | 25/60 (41.7%) | 24/60 (40.0%) | 7/60 (11.7%) | 0.600 @ 0.667 | 0.533 | 0.600 @ 0.667 | 0.533 | 0.600 | 2/60 | 23599 | 0.41 |
| ScreenType | extra_trees_current12 | adaptive6_b25 | 0.573 | 52/60 | 7/60 (11.7%) | 4/60 (6.7%) | 1/60 (1.7%) | 0.250 @ 0.267 | 0.267 | 0.250 @ 0.267 | 0.267 | 0.250 | 8/60 | 10713 | 0.89 |
| ScreenType | logreg_flat | adaptive6_b25 | 0.414 | 57/60 | 29/60 (48.3%) | 28/60 (46.7%) | 11/60 (18.3%) | 0.718 @ 0.650 | 0.733 | 0.718 @ 0.650 | 0.733 | 0.718 | 3/60 | 11981 | 0.19 |
| ScreenType | mlp_flat | adaptive6_b25 | 0.414 | 57/60 | 20/60 (33.3%) | 18/60 (30.0%) | 8/60 (13.3%) | 0.514 @ 0.583 | 0.400 | 0.514 @ 0.583 | 0.400 | 0.514 | 3/60 | 11634 | 0.20 |
| LargeKitchenAppliances | extra_trees_current12 | adaptive6_b25 | 0.704 | 54/60 | 34/60 (56.7%) | 21/60 (35.0%) | 0/60 (0.0%) | 0.913 @ 0.383 | 0.933 | 0.870 @ 0.383 | 0.933 | 0.848 | 6/60 | 13533 | 1.10 |
| LargeKitchenAppliances | logreg_flat | short7_b25 | 0.460 | 50/60 | 29/60 (48.3%) | 23/60 (38.3%) | 7/60 (11.7%) | 0.800 @ 0.500 | 0.933 | 0.767 @ 0.500 | 0.933 | 0.767 | 10/60 | 13019 | 0.20 |
| LargeKitchenAppliances | mlp_flat | short7_b25 | 0.435 | 44/60 | 25/60 (41.7%) | 12/60 (20.0%) | 2/60 (3.3%) | 0.929 @ 0.233 | 0.867 | 0.857 @ 0.233 | 0.800 | 0.857 | 16/60 | 12823 | 0.22 |

Notes on "best" selections: LargeKitchen ET `mixed_b25`/`grid_mixed_b25` reach
L3+ 36/60 (60.0%) with L4+ 21/60 (35.0%), but `adaptive6_b25` has the best
selective precision and ~2x fewer calls. Refrigeration `mixed_b25` MLP has
L3+ 22/60, L4+ 21/60, L5+ 6/60 with W=1 0.618@0.567, top25 0.600; `mixed_b50`
adds 3 L4+ cards at nearly the same calls/card. ScreenType `mixed_b25` and
`grid_mixed_b25` logreg reproduce `adaptive6_b25` exactly (29/28/11,
0.718@0.650, top25 0.733) but cost 2x-2.3x calls.

## Main config comparisons (5 seeds, n=60)

- Refrigeration MLP: short7 baseline 1-seed had 1/12 L4+; 5-seed adaptive6 22
  L3+/21 L4+/6 L5+, mixed 22/21/6, grid 23/21/6, mixed_b50 25/24/7,
  adaptive6_b50 24/23/7. Adaptive lengths and budget 50 both help; budget 50
  adds +3 L3+, +3 L4+, +1 L5+ at ~0.02 s/card and +1k calls/card.
- ScreenType logreg: short7 5-seed 22 L3+/19 L4+/6 L5+ (W=1 0.655@0.483,
  top25 0.533); adaptive6/mixed/grid 29/28/11 (W=1 0.718@0.650, top25 0.733).
  Adaptive lengths add +7 L3+, +9 L4+, +5 L5+ and cut no_working_interval
  15/60 -> 3/60. Budget 50 reproduces 29/28/11 but lowers W=1 precision to
  0.700@0.667; no gain.
- ScreenType MLP: short7 12/12/4 (W=1 0.571@0.350, top25 0.600); adaptive6
  20/18/8 (W=1 0.514@0.583, top25 0.400). Adaptive raises L3+/L4+ counts and
  reduces no_working 25/60 -> 3/60, but lowers selective precision.
- LargeKitchen models: short7 is best for flat models (logreg 29/23/7, MLP
  25/12/2); adaptive/mixed helps ET L4+ slightly (19 -> 21/60) and L3+ up to
  36/60, but hurts logreg (adaptive 22/19/4) and MLP (adaptive 18/7/0) in
  strong counts/selectivity.
- Multi-interval `max_intervals=2, beam_width=15` did not improve strong cards:
  Refrigeration MLP 23 L3+/20 L4+/6 L5+ (vs 22/21/6 single); ScreenType logreg
  28/26/10 (vs 29/28/11). `not_minimal` failures appeared (2/60 and 1/60).
- ExtraTrees current12 on weak Refrigeration/ScreenType remains weak:
  Refrigeration adaptive6 4 L3+/2 L4+/0 L5+ with 35/60 no_working_interval
  (prior short7 5-seed baseline: 20 issued, 2/60 L4+); ScreenType adaptive6
  7 L3+/4 L4+/1 L5+ (prior short7 baseline: 5/60 L4+). Length scaling raises
  issued/no_working only modestly and does not fix ET strong cards.

## Failure reasons (5-seed counts, out of 60)

- Refrigeration MLP adaptive6: delay_failed 15, full_verified 6,
  no_working_interval 2, noise_failed 1, non_specific 19, transport_failed 17.
  mixed_b50: delay_failed 17, full_verified 7, no_working 2, noise 1,
  non_specific 17, transport 16.
- Refrigeration logreg adaptive6: delay_failed 8, full_verified 2,
  no_working 8, noise 1, non_specific 32, transport 9.
- Refrigeration ET adaptive6: no_working 35, transport 14, non_specific 7,
  delay_failed 2, noise 2.
- ScreenType logreg adaptive6: delay_failed 17, full_verified 11,
  no_working 3, noise 1, non_specific 19, transport 9.
- ScreenType MLP adaptive6: delay_failed 10, full_verified 8, no_working 3,
  noise 2, non_specific 15, transport 22.
- ScreenType ET adaptive6: no_working 8, transport 32, non_specific 13,
  noise 3, delay_failed 3, full_verified 1.
- LargeKitchen ET adaptive6: delay_failed 21, no_working 6, noise 10,
  non_specific 13, seam 3, transport 7.
- LargeKitchen logreg short7: delay_failed 16, full_verified 7, no_working 10,
  noise 2, non_specific 16, seam 4, transport 5.
- LargeKitchen MLP short7: delay_failed 10, full_verified 2, no_working 16,
  noise 7, non_specific 11, seam 6, transport 8.

Mean calls/card and s/card for the best configs are in the first table; all
5-seed blocks together took ~865 s measured block wall time in this run
(single-thread BLAS env; ET internally uses sklearn `n_jobs=-1`), plus ~1-seed
screen/follow-up runs. Full report has every row's calls/time.

## Threshold answers (5-seed confirmed numbers)

1. **>=30-50% L3+/L4+:** YES on all three TRAIN datasets with the right
   model/config:
   - RefrigerationDevices: MLP adaptive/mixed, L3+ 36.7-41.7%, L4+ 35.0-40.0%
     (best `mixed_b50`: 41.7%/40.0%, L5+ 11.7%).
   - ScreenType: logreg flat adaptive6, L3+ 48.3%, L4+ 46.7%, L5+ 18.3%.
   - LargeKitchenAppliances: ET adaptive/mixed L3+ 56.7-60.0%, L4+ 35.0%;
     logreg short7 L3+ 48.3%, L4+ 38.3%.
2. **Selective >=80% at coverage >=25%:** NO on RefrigerationDevices and
   ScreenType after 5 seeds; YES on LargeKitchenAppliances:
   - Refrigeration best 5-seed W=1 precision 0.618 @ coverage 0.567; top25
     0.600 (one-seed probe looked like 0.857@0.583 / 1.000 but did not hold).
   - ScreenType best 5-seed W=1 precision 0.718 @ coverage 0.650; top25 0.733
     (one-seed probe 0.900@0.833 / 1.000 regressed).
   - LargeKitchen ET adaptive6: W=1 L3+ 0.913@0.383, L4+ 0.870@0.383; top25
     L3+ 0.933, L4+ 0.933. LargeKitchen logreg short7 reaches W=1 L3+
     0.800@0.500 and top25 0.933 but W=1 L4+ is 0.767@0.500 (just below 80%);
     MLP short7 W=1 L4+ 0.857@0.233 misses coverage 25% (top25 0.800).

Caveats: exploratory 1-seed selection followed by 5-seed confirmation on the
same official TRAIN pool; flat models have low validation accuracy
(0.31-0.46) on these datasets, so verified cards reflect counterfactual
interval evidence, not high predictive accuracy; no confirmatory or TEST claim
is made.
