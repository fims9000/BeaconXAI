# Candidate-audit improvement summary (2026-12-20)

Protocol: `artifacts/candidate_audit_improvement_2026_12_20/protocol.md` (including Amendment A1). Exploratory, official **TRAIN only**, `official_test_arrays_read: false`; all new files are under `artifacts/candidate_audit_improvement_2026_12_20/`. No existing file was modified; no commit/push.

## Scope, controls, and screening disclosure

- Seeds `[20261219, 20261220, 20261221, 20261222, 20261223]`, 12 cases/split (12 pairs per dataset/model, 180 pairs total); ElectricDevices `logreg_flat`/`mlp_flat` and Wafer `logreg_flat`; identical splits, frozen models, donor banks, fixed second-best target, working/held-out donors, mask grid, two-stage working-donor search, shared audit gates/selector, and 5000-window hard cap as `artifacts/competitor_baselines_2026_12_19`.
- Control reproduction: `margin_top25` vs `beacon_fixed` 0 mismatches / 180 rows; `random_matched` vs `random_geometry_matched` 0 mismatches / 180 rows; `length_balanced` vs diverse-audit report 0 mismatches / 180 rows (screening check vs diverse screening report: 0 / 36).
- Candidate ordering for all new policies uses ONLY working-donor evidence (working-success masks, working margins/target probabilities, interval geometry, budget counters; stability policies additionally use target-class-correct donor-bank windows `pool[4:6]`, strictly disjoint from the working donors `pool[:2]` and held-out verification donors `pool[2:4]`). Held-out transport, specificity, seam/noise/delay gates and target-after fields are used only in the shared `_audit_selected` and evaluation, never to choose the candidate subset.
- Pre-specified final policies (protocol Amendment A1): controls `margin_top25`, `random_matched`, `length_balanced`, plus `short_weighted_invsqrt` (length-prioritized allocation weights `w(L)=(min_L/L)^0.5`) and `stable_short_invsqrt` (same allocation plus working-only extra-donor stability prefilter over top `K_L<=8` candidates/length, budget-capped).
- Screening disclosure: all 11 policies (3 controls + 8 new) were screened on seed `20261219` only (36 paired cases; `screening_report.json`). Screening pooled L3+/L4+/L5+: `margin_top25` 16/13/0; `random_matched` 20/17/1; `length_balanced` 19/17/2; `short_weighted_invsqrt` 20/18/2; `short_weighted_inv` 20/18/2; `margin_length_penalty_half` 17/14/0; `pos_diverse_balanced` 19/17/2; `targetprob_balanced` 19/17/2; `stable_balanced` 19/17/2; `stable_blend_balanced` 19/17/2; `stable_short_invsqrt` 20/18/2. Screened-only policies (`short_weighted_inv`, `margin_length_penalty_half`, `pos_diverse_balanced`, `targetprob_balanced`, `stable_balanced`, `stable_blend_balanced`) were not carried forward (identical/equivalent or no gain, or regression). Seed `20261219` is included in the final 5 seeds; per-seed results below make screening disclosure transparent.

## Pooled results (180 paired cases)

| Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean calls | max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 150/180 (83.3%) | 150/180 (83.3%) | 74/180 (41.1%) | 63/180 (35.0%) | 10/180 (5.6%) | 2654 | 4516 | 0.088 | 16 | 0.629 |
| random_matched | 150/180 (83.3%) | 150/180 (83.3%) | 82/180 (45.6%) | 65/180 (36.1%) | 12/180 (6.7%) | 2786 | 4504 | 0.684 | 16 | 0.616 |
| length_balanced | 150/180 (83.3%) | 150/180 (83.3%) | 90/180 (50.0%) | 76/180 (42.2%) | 15/180 (8.3%) | 2971 | 4926 | 0.733 | 12 | 0.615 |
| short_weighted_invsqrt | 150/180 (83.3%) | 150/180 (83.3%) | 90/180 (50.0%) | 77/180 (42.8%) | 15/180 (8.3%) | 2971 | 4926 | 0.732 | 12 | 0.613 |
| stable_short_invsqrt | 150/180 (83.3%) | 150/180 (83.3%) | 89/180 (49.4%) | 76/180 (42.2%) | 15/180 (8.3%) | 3024 | 4926 | 1.890 | 12 | 0.614 |

### Per dataset/model

| Combo | Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| electric_devices::logreg_flat | margin_top25 | 49/60 | 49/60 | 20/60 (33.3%) | 16/60 (26.7%) | 0/60 (0.0%) | 2639/4165 | 0.104 | 16 | 0.692 |
| electric_devices::logreg_flat | random_matched | 49/60 | 49/60 | 25/60 (41.7%) | 17/60 (28.3%) | 0/60 (0.0%) | 2721/3899 | 0.903 | 12 | 0.648 |
| electric_devices::logreg_flat | length_balanced | 49/60 | 49/60 | 28/60 (46.7%) | 21/60 (35.0%) | 2/60 (3.3%) | 2911/4301 | 0.973 | 12 | 0.649 |
| electric_devices::logreg_flat | short_weighted_invsqrt | 49/60 | 49/60 | 28/60 (46.7%) | 22/60 (36.7%) | 2/60 (3.3%) | 2911/4301 | 0.971 | 12 | 0.629 |
| electric_devices::logreg_flat | stable_short_invsqrt | 49/60 | 49/60 | 28/60 (46.7%) | 22/60 (36.7%) | 2/60 (3.3%) | 2968/4413 | 2.507 | 12 | 0.629 |
| electric_devices::mlp_flat | margin_top25 | 50/60 | 50/60 | 26/60 (43.3%) | 22/60 (36.7%) | 2/60 (3.3%) | 2605/4129 | 0.105 | 16 | 0.663 |
| electric_devices::mlp_flat | random_matched | 50/60 | 50/60 | 29/60 (48.3%) | 24/60 (40.0%) | 2/60 (3.3%) | 2741/3935 | 0.930 | 14 | 0.694 |
| electric_devices::mlp_flat | length_balanced | 50/60 | 50/60 | 28/60 (46.7%) | 24/60 (40.0%) | 2/60 (3.3%) | 2860/4375 | 0.995 | 12 | 0.663 |
| electric_devices::mlp_flat | short_weighted_invsqrt | 50/60 | 50/60 | 28/60 (46.7%) | 24/60 (40.0%) | 2/60 (3.3%) | 2860/4375 | 0.994 | 12 | 0.663 |
| electric_devices::mlp_flat | stable_short_invsqrt | 50/60 | 50/60 | 28/60 (46.7%) | 24/60 (40.0%) | 2/60 (3.3%) | 2915/4487 | 2.636 | 12 | 0.663 |
| wafer::logreg_flat | margin_top25 | 51/60 | 51/60 | 28/60 (46.7%) | 25/60 (41.7%) | 8/60 (13.3%) | 2719/4516 | 0.054 | 20 | 0.551 |
| wafer::logreg_flat | random_matched | 51/60 | 51/60 | 28/60 (46.7%) | 24/60 (40.0%) | 10/60 (16.7%) | 2896/4504 | 0.217 | 20 | 0.527 |
| wafer::logreg_flat | length_balanced | 51/60 | 51/60 | 34/60 (56.7%) | 31/60 (51.7%) | 11/60 (18.3%) | 3143/4926 | 0.230 | 16 | 0.526 |
| wafer::logreg_flat | short_weighted_invsqrt | 51/60 | 51/60 | 34/60 (56.7%) | 31/60 (51.7%) | 11/60 (18.3%) | 3143/4926 | 0.231 | 16 | 0.526 |
| wafer::logreg_flat | stable_short_invsqrt | 51/60 | 51/60 | 33/60 (55.0%) | 30/60 (50.0%) | 11/60 (18.3%) | 3188/4926 | 0.529 | 20 | 0.551 |

### Gate pass rates among issued cards (pooled)

| Method | issued | transport | specificity | minimal | seam | noise | delay unchanged | wrong-class any | mean random flip rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 150 | 79.3% | 65.3% | 100.0% | 99.3% | 89.3% | 24.7% | 19.3% | 0.099 |
| random_matched | 150 | 72.7% | 78.7% | 100.0% | 98.7% | 84.7% | 24.7% | 11.3% | 0.081 |
| length_balanced | 150 | 76.0% | 80.0% | 100.0% | 97.3% | 88.7% | 24.7% | 11.3% | 0.077 |
| short_weighted_invsqrt | 150 | 74.7% | 81.3% | 100.0% | 98.0% | 87.3% | 24.7% | 10.7% | 0.074 |
| stable_short_invsqrt | 150 | 76.0% | 80.0% | 100.0% | 98.0% | 87.3% | 24.7% | 11.3% | 0.076 |

### Sparsity and proximity (pooled medians)

| Method | samples issued | samples L4+ | rel-L2 issued | rel-L2 L4+ | L1 issued | L1 L4+ | Linf issued | Linf L4+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 16 | 16 | 0.629 | 0.674 | 17.28 | 18.76 | 3.52 | 3.59 |
| random_matched | 16 | 16 | 0.616 | 0.681 | 16.12 | 18.36 | 3.48 | 3.59 |
| length_balanced | 12 | 16 | 0.615 | 0.651 | 15.81 | 17.91 | 3.49 | 3.48 |
| short_weighted_invsqrt | 12 | 16 | 0.613 | 0.651 | 15.60 | 17.82 | 3.48 | 3.48 |
| stable_short_invsqrt | 12 | 14 | 0.614 | 0.651 | 15.60 | 17.43 | 3.48 | 3.48 |

### Selective W diagnostics (pooled)

| Method | AP(W,L3+) | AP(W,L4+) | AP(W,L5+) | W>=1 L4+ coverage/precision | Top25% L4+ precision |
|---|---:|---:|---:|---|---:|
| margin_top25 | 0.697 | 0.700 | 0.111 | 50.0% / 70.0% | 71.1% |
| random_matched | 0.635 | 0.625 | 0.115 | 57.8% / 62.5% | 66.7% |
| length_balanced | 0.696 | 0.691 | 0.136 | 61.1% / 69.1% | 71.1% |
| short_weighted_invsqrt | 0.699 | 0.694 | 0.135 | 61.7% / 69.4% | 71.1% |
| stable_short_invsqrt | 0.696 | 0.691 | 0.136 | 61.1% / 69.1% | 73.3% |

Note: `W>=1 coverage/precision` is computed over all 180 pairs against L4+; top-25% precision is over the top 45 cases by W within each policy. Full numbers and per-combo selective metrics are in `report.json`.

## Paired comparisons (same cases)

### vs `length_balanced` (current baseline; ref -> method)

| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |
|---|---|---|---|---:|
| margin_top25 | 90 -> 74 (16/0) | 76 -> 63 (13/0) | 15 -> 10 (5/0) | 2971/2654 |
| random_matched | 90 -> 82 (12/4) | 76 -> 65 (13/2) | 15 -> 12 (3/0) | 2971/2786 |
| short_weighted_invsqrt | 90 -> 90 (1/1) | 76 -> 77 (0/1) | 15 -> 15 (0/0) | 2971/2971 |
| stable_short_invsqrt | 90 -> 89 (2/1) | 76 -> 76 (1/1) | 15 -> 15 (0/0) | 2971/3024 |

### vs `margin_top25` (old BEACON baseline; ref -> method)

| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |
|---|---|---|---|---:|
| random_matched | 74 -> 82 (6/14) | 63 -> 65 (7/9) | 10 -> 12 (0/2) | 2654/2786 |
| length_balanced | 74 -> 90 (0/16) | 63 -> 76 (0/13) | 10 -> 15 (0/5) | 2654/2971 |
| short_weighted_invsqrt | 74 -> 90 (0/16) | 63 -> 77 (0/14) | 10 -> 15 (0/5) | 2654/2971 |
| stable_short_invsqrt | 74 -> 89 (1/16) | 63 -> 76 (1/14) | 10 -> 15 (0/5) | 2654/3024 |

### vs `random_matched` (random control; ref -> method)

| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |
|---|---|---|---|---:|
| margin_top25 | 82 -> 74 (14/6) | 65 -> 63 (9/7) | 12 -> 10 (2/0) | 2786/2654 |
| length_balanced | 82 -> 90 (4/12) | 65 -> 76 (2/13) | 12 -> 15 (0/3) | 2786/2971 |
| short_weighted_invsqrt | 82 -> 90 (3/11) | 65 -> 77 (1/13) | 12 -> 15 (0/3) | 2786/2971 |
| stable_short_invsqrt | 82 -> 89 (4/11) | 65 -> 76 (2/13) | 12 -> 15 (0/3) | 2786/3024 |

### Per-seed pooled L3+ / L4+ / L5+

| Seed | margin_top25 | random_matched | length_balanced | short_weighted_invsqrt | stable_short_invsqrt |
|---|---:|---:|---:|---:|---:|
| 20261219 | 16/13/0 | 20/17/1 | 19/17/2 | 20/18/2 | 20/18/2 |
| 20261220 | 12/11/1 | 16/11/2 | 18/15/3 | 17/15/3 | 16/14/3 |
| 20261221 | 18/17/6 | 18/17/6 | 21/19/6 | 21/19/6 | 21/19/6 |
| 20261222 | 9/8/1 | 11/8/1 | 12/10/2 | 12/10/2 | 12/10/2 |
| 20261223 | 19/14/2 | 17/12/2 | 20/15/2 | 20/15/2 | 20/15/2 |

### Per-new-policy vs length_balanced per-seed paired L3+/L4+ discordance

`short_weighted_invsqrt` vs `length_balanced`:

| Seed | L3+ ref -> method (disc) | L4+ ref -> method (disc) | L5+ ref -> method (disc) |
|---|---|---|---|
| 20261219 | 19->20 (0/1) | 17->18 (0/1) | 2->2 |
| 20261220 | 18->17 (1/0) | 15->15 (0/0) | 3->3 |
| 20261221 | 21->21 (0/0) | 19->19 (0/0) | 6->6 |
| 20261222 | 12->12 (0/0) | 10->10 (0/0) | 2->2 |
| 20261223 | 20->20 (0/0) | 15->15 (0/0) | 2->2 |

`stable_short_invsqrt` vs `length_balanced`:

| Seed | L3+ ref -> method (disc) | L4+ ref -> method (disc) | L5+ ref -> method (disc) |
|---|---|---|---|
| 20261219 | 19->20 (0/1) | 17->18 (0/1) | 2->2 |
| 20261220 | 18->16 (2/0) | 15->14 (1/0) | 3->3 |
| 20261221 | 21->21 (0/0) | 19->19 (0/0) | 6->6 |
| 20261222 | 12->12 (0/0) | 10->10 (0/0) | 2->2 |
| 20261223 | 20->20 (0/0) | 15->15 (0/0) | 2->2 |

### Informative cases with `n_working_success > 25`

113 of 180 cases had more than 25 working-success masks; on the others all working-success masks were audited (subject to budget). By combo: electric_devices::logreg_flat=37, electric_devices::mlp_flat=39, wafer::logreg_flat=37.

| Method | issued | L3+ | L4+ | L5+ | mean calls | max calls |
|---|---:|---:|---:|---:|---:|---:|
| margin_top25 | 113/113 | 50/113 | 48/113 | 5/113 | 3361 | 4516 |
| random_matched | 113/113 | 58/113 | 50/113 | 7/113 | 3578 | 4504 |
| length_balanced | 113/113 | 66/113 | 61/113 | 10/113 | 3866 | 4926 |
| short_weighted_invsqrt | 113/113 | 66/113 | 62/113 | 10/113 | 3866 | 4926 |
| stable_short_invsqrt | 113/113 | 65/113 | 61/113 | 10/113 | 3950 | 4926 |

Informative paired discordance (ref-only / method-only):

| Comparison | L3+ | L4+ | L5+ |
|---|---|---|---|
| random_matched_vs_margin_top25 | 6/14 (50->58) | 7/9 (48->50) | 0/2 (5->7) |
| length_balanced_vs_margin_top25 | 0/16 (50->66) | 0/13 (48->61) | 0/5 (5->10) |
| short_weighted_invsqrt_vs_margin_top25 | 0/16 (50->66) | 0/14 (48->62) | 0/5 (5->10) |
| stable_short_invsqrt_vs_margin_top25 | 1/16 (50->65) | 1/14 (48->61) | 0/5 (5->10) |
| margin_top25_vs_length_balanced | 16/0 (66->50) | 13/0 (61->48) | 5/0 (10->5) |
| random_matched_vs_length_balanced | 12/4 (66->58) | 13/2 (61->50) | 3/0 (10->7) |
| short_weighted_invsqrt_vs_length_balanced | 1/1 (66->66) | 0/1 (61->62) | 0/0 (10->10) |
| stable_short_invsqrt_vs_length_balanced | 2/1 (66->65) | 1/1 (61->61) | 0/0 (10->10) |

## Mechanism diagnostics

Selected single-interval lengths among all issued cards:

| Method | L=5 | L=7 | L=9 | L=12 | L=16 | L=20 | L=24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 3 | 8 | 17 | 27 | 24 | 26 | 45 |
| random_matched | 6 | 18 | 21 | 26 | 23 | 20 | 36 |
| length_balanced | 10 | 14 | 21 | 32 | 19 | 18 | 36 |
| short_weighted_invsqrt | 12 | 14 | 21 | 31 | 19 | 18 | 35 |
| stable_short_invsqrt | 12 | 14 | 21 | 31 | 17 | 20 | 35 |

Mean audited candidates per length (rows with notes; expected quotas):

| Method | L=5 | L=7 | L=9 | L=12 | L=16 | L=20 | L=24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| short_weighted_invsqrt | 1.85 | 2.87 | 2.97 | 3.06 | 3.28 | 3.81 | 3.81 |
| stable_short_invsqrt | 1.85 | 2.87 | 2.97 | 3.06 | 3.28 | 3.81 | 3.81 |

Audited geometry/budget summary:

| Method | median n audited | median lengths covered | median strata covered | total budget-skipped candidates |
|---|---:|---:|---:|---:|
| length_balanced | 25.0 | 7.0 | 7.0 | 0 |
| short_weighted_invsqrt | 25.0 | 7.0 | 7.0 | 0 |
| stable_short_invsqrt | 25.0 | 7.0 | 7.0 | 0 |

Working-donor stability prefilter diagnostics:

- `stable_short_invsqrt` statuses: `{'applied': 111, 'not_reached_or_refusal': 30, 'skipped_all_candidates_selected': 37, 'skipped_budget': 2}`; allocation modes: `{'full_desired': 110, 'budget_capped_round_robin': 1}`; extra donors per case: `{'2': 113}`; rows with extra calls: 111/180; extra prefilter calls mean(all rows)/mean(rows with extra)/max/sum: 52.3/84.9/112/9420; mean extra eval candidates: 42.4; mean pass-all/pass-any among evaluated: 28.76/36.03; new-minus-base audit cost counts: `{'0': 109, '2': 1, '-2': 1}`.

## Result and recommendation (honest interpretation)

**Negative result: no supported improvement beyond `length_balanced`.** Pooled 180 pairs: `length_balanced` L3+/L4+/L5+ = 90/76/15; `short_weighted_invsqrt` = 90/77/15 (vs length_balanced: L3+ 90->90 (disc 1/1), L4+ 76->77 (disc 0/1), L5+ 15->15 (disc 0/0)); `stable_short_invsqrt` = 89/76/15 (vs length_balanced: L3+ 90->89 (disc 2/1), L4+ 76->76 (disc 1/1), L5+ 15->15 (disc 0/0)).

The +1 L4+ for `short_weighted_invsqrt` occurs only on the screening seed 20261219 (where it was pre-specified) and has a paired L3+ loss/gain of 1/1 on 20261220 (L3 18->17); the other three seeds are tied. `stable_short_invsqrt` adds extra prefilter calls and wall-clock overhead and loses a paired L3+ case on 20261220 (2 losses vs 1 gain on screening seed). Thus neither policy shows a consistent paired gain over `length_balanced`.

Recommendation: **keep `length_balanced` as the default candidate audit policy**; do not adopt length-prioritized allocation or the extra-donor stability prefilter in the package based on this evidence. The prototype/module and algorithm spec are retained under this directory only for optional future work on independent official-TRAIN seeds. The earlier improvement of `length_balanced` over `margin_top25`/`random_matched` is reproduced and remains the supported change.

## Budget, controls, and honesty

- Hard cap 5000 model windows/case: all 900 rows within budget; overall max calls 4926. Mean calls: `margin_top25` 2654, `random_matched` 2786, `length_balanced` 2971, `short_weighted_invsqrt` 2971, `stable_short_invsqrt` 3024.
- All policies share the same fitted models, donor banks, splits, fixed second-best target, shared gates and `ranked_cal` selector. New policy candidate selection never reads held-out verification donor/gate outcomes; stability policies use extra target-class donor-bank windows `pool[4:6]` disjoint from verification `pool[2:4]` (still correlated with held-out transport because same target class/donor bank, so any gain is a working-only proxy improvement, not an unbiased transport estimate).
- Exploratory reused official-TRAIN splits; no confirmatory significance claim. Seed `20261219` informed pre-specification; per-seed results and paired discordances are shown so dependence on the screening seed is visible. Limitations: fixed second-best target, frozen config, univariate datasets, single-interval masks, CPU/sklearn models. If the new policies do not consistently beat `length_balanced`, this is recorded as a negative result; any recommended change must remain working-only and budget-checked.

