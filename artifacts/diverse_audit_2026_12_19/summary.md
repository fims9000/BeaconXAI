# Diversity-aware working-only candidate auditing summary (2026-12-19)

Protocol: `artifacts/diverse_audit_2026_12_19/protocol.md`. Exploratory, official **TRAIN only**, `official_test_arrays_read: false`; all new files are under `artifacts/diverse_audit_2026_12_19/`. No existing file was modified; no commit/push.

## Scope, controls, and screening disclosure

- Seeds `[20261219, 20261220, 20261221, 20261222, 20261223]`, 12 cases/split (60 pairs per dataset/model, 180 pairs total); ElectricDevices `logreg_flat`/`mlp_flat` and Wafer `logreg_flat`; identical splits, frozen models, donor banks, fixed second-best target, working/held-out donors, mask grid, two-stage working-donor search, and 5000-window hard cap as `artifacts/competitor_baselines_2026_12_19`.
- Controls reproduce the existing competitor report exactly: `margin_top25` vs `beacon_fixed` 0 mismatches across 180 rows; `random_matched` vs `random_geometry_matched` 0 mismatches across 180 rows.
- Candidate ordering for all diversity policies uses ONLY working-donor evidence (working-success masks, minimum working target margin, interval geometry; the screening-only seam proxy was also working-only). Held-out transport, specificity, noise and delay gates are used only in the shared `_audit_selected` audit and selector, never to choose the audit subset.
- Policies: `margin_top25` (BEACON top-25 by minimum working margin); `random_matched` (original uniform random subset); `length_balanced` (round-robin across interval lengths, best working margin within each length); `geometry_strata` (round-robin/priority over length x 4 temporal-midpoint strata, best working margin within stratum).
- Screening disclosure: all six candidate policies were screened on split seed 20261219 only (36 paired cases; see `screening_report.json`). Based on that single-seed screen plus parsimony, `length_balanced` and `geometry_strata` were pre-specified in protocol Amendment A1 before the final 5-seed run. Seed 20261219 is included in the final 5 seeds for consistency; per-seed results are shown below.

## Pooled results (180 paired cases, all 4 policies)

All four policies issued a working flip on the same 150/180 cases (raw flip = issued; the remaining 30 cases had no working-success mask).

| Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean calls | max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 150/180 (83.3%) | 150/180 (83.3%) | 74/180 (41.1%) | 63/180 (35.0%) | 10/180 (5.6%) | 2654 | 4516 | 0.085 | 16 | 0.629 |
| random_matched | 150/180 (83.3%) | 150/180 (83.3%) | 82/180 (45.6%) | 65/180 (36.1%) | 12/180 (6.7%) | 2786 | 4504 | 0.664 | 16 | 0.616 |
| length_balanced | 150/180 (83.3%) | 150/180 (83.3%) | 90/180 (50.0%) | 76/180 (42.2%) | 15/180 (8.3%) | 2971 | 4926 | 0.708 | 12 | 0.615 |
| geometry_strata | 150/180 (83.3%) | 150/180 (83.3%) | 88/180 (48.9%) | 74/180 (41.1%) | 15/180 (8.3%) | 2971 | 4922 | 0.713 | 12 | 0.614 |

### Per dataset/model

| Combo | Method | Raw flip | Issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| electric_devices::logreg_flat | margin_top25 | 49/60 | 49/60 | 20/60 (33.3%) | 16/60 (26.7%) | 0/60 (0.0%) | 2639/4165 | 0.106 | 16 | 0.692 |
| electric_devices::logreg_flat | random_matched | 49/60 | 49/60 | 25/60 (41.7%) | 17/60 (28.3%) | 0/60 (0.0%) | 2721/3899 | 0.916 | 12 | 0.648 |
| electric_devices::logreg_flat | length_balanced | 49/60 | 49/60 | 28/60 (46.7%) | 21/60 (35.0%) | 2/60 (3.3%) | 2911/4301 | 0.983 | 12 | 0.649 |
| electric_devices::logreg_flat | geometry_strata | 49/60 | 49/60 | 26/60 (43.3%) | 19/60 (31.7%) | 2/60 (3.3%) | 2911/4301 | 0.986 | 12 | 0.648 |
| electric_devices::mlp_flat | margin_top25 | 50/60 | 50/60 | 26/60 (43.3%) | 22/60 (36.7%) | 2/60 (3.3%) | 2605/4129 | 0.100 | 16 | 0.663 |
| electric_devices::mlp_flat | random_matched | 50/60 | 50/60 | 29/60 (48.3%) | 24/60 (40.0%) | 2/60 (3.3%) | 2741/3935 | 0.881 | 14 | 0.694 |
| electric_devices::mlp_flat | length_balanced | 50/60 | 50/60 | 28/60 (46.7%) | 24/60 (40.0%) | 2/60 (3.3%) | 2860/4375 | 0.942 | 12 | 0.663 |
| electric_devices::mlp_flat | geometry_strata | 50/60 | 50/60 | 28/60 (46.7%) | 24/60 (40.0%) | 2/60 (3.3%) | 2860/4375 | 0.950 | 12 | 0.663 |
| wafer::logreg_flat | margin_top25 | 51/60 | 51/60 | 28/60 (46.7%) | 25/60 (41.7%) | 8/60 (13.3%) | 2719/4516 | 0.048 | 20 | 0.551 |
| wafer::logreg_flat | random_matched | 51/60 | 51/60 | 28/60 (46.7%) | 24/60 (40.0%) | 10/60 (16.7%) | 2896/4504 | 0.196 | 20 | 0.527 |
| wafer::logreg_flat | length_balanced | 51/60 | 51/60 | 34/60 (56.7%) | 31/60 (51.7%) | 11/60 (18.3%) | 3143/4926 | 0.199 | 16 | 0.526 |
| wafer::logreg_flat | geometry_strata | 51/60 | 51/60 | 34/60 (56.7%) | 31/60 (51.7%) | 11/60 (18.3%) | 3143/4922 | 0.204 | 16 | 0.526 |

### Gate pass rates among issued cards (pooled 150 issued)

| Method | transport | specificity | minimal | seam | noise | delay unchanged | wrong-class any | mean random flip rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 79.3% | 65.3% | 100.0% | 99.3% | 89.3% | 24.7% | 19.3% | 0.099 |
| random_matched | 72.7% | 78.7% | 100.0% | 98.7% | 84.7% | 24.7% | 11.3% | 0.081 |
| length_balanced | 76.0% | 80.0% | 100.0% | 97.3% | 88.7% | 24.7% | 11.3% | 0.077 |
| geometry_strata | 75.3% | 79.3% | 100.0% | 98.0% | 86.7% | 24.7% | 12.7% | 0.075 |

`minimal` is 100% for every issued card because all candidates are single-interval masks; `delay_pass_unchanged` is ~25% for all policies and is the dominant bottleneck for L5+.

### Sparsity and proximity (pooled; medians)

| Method | samples issued | samples L4+ | rel-L2 issued | rel-L2 L4+ | L1 issued | L1 L4+ | Linf issued | Linf L4+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 16 | 16 | 0.629 | 0.674 | 17.28 | 18.76 | 3.52 | 3.59 |
| random_matched | 16 | 16 | 0.616 | 0.681 | 16.12 | 18.36 | 3.48 | 3.59 |
| length_balanced | 12 | 16 | 0.615 | 0.651 | 15.81 | 17.91 | 3.49 | 3.48 |
| geometry_strata | 12 | 16 | 0.614 | 0.651 | 16.01 | 18.17 | 3.48 | 3.48 |

### Selective W diagnostics (pooled)

W is derived from the identical shared-audit candidate fields for every policy; all four policies use W in the shared `ranked_cal` selector.

| Method | AP(W,L3+) | AP(W,L4+) | AP(W,L5+) | W>=1 L4+ coverage/precision | Top25% L4+ precision |
|---|---:|---:|---:|---|---:|
| margin_top25 | 0.697 | 0.700 | 0.111 | 50.0% / 70.0% | 71.1% |
| random_matched | 0.635 | 0.625 | 0.115 | 57.8% / 62.5% | 66.7% |
| length_balanced | 0.696 | 0.691 | 0.136 | 61.1% / 69.1% | 71.1% |
| geometry_strata | 0.693 | 0.698 | 0.142 | 58.9% / 69.8% | 73.3% |

Note: `W>=1 coverage/precision` is computed over all 180 pairs against L4+ (selected cases are those with W>=1); top-25% precision is computed over the top 45 issued cases by W within each policy. Full per-combo selective numbers are in `report.json`.

## Paired comparisons (same 180 cases)

### vs `margin_top25` (margins ref -> method)

| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |
|---|---|---|---|---:|
| random_matched | 74 -> 82 (6/14) | 63 -> 65 (7/9) | 10 -> 12 (0/2) | 2654/2786 |
| length_balanced | 74 -> 90 (0/16) | 63 -> 76 (0/13) | 10 -> 15 (0/5) | 2654/2971 |
| geometry_strata | 74 -> 88 (0/14) | 63 -> 74 (0/11) | 10 -> 15 (0/5) | 2654/2971 |

### vs `random_matched` (random ref -> method)

| Method | L3+ ref -> method (disc ref/method) | L4+ ref -> method (disc ref/method) | L5+ ref -> method (disc ref/method) | mean calls ref/method |
|---|---|---|---|---:|
| margin_top25 | 82 -> 74 (14/6) | 65 -> 63 (9/7) | 12 -> 10 (2/0) | 2786/2654 |
| length_balanced | 82 -> 90 (4/12) | 65 -> 76 (2/13) | 12 -> 15 (0/3) | 2786/2971 |
| geometry_strata | 82 -> 88 (5/11) | 65 -> 74 (4/13) | 12 -> 15 (0/3) | 2786/2971 |

Discordant counts are `reference-only / method-only`. `random_matched` vs `margin_top25` is mixed (L3+ 6/14 discordant, +8 net; L4+ 7/9, +2 net; L5+ 0/2, +2 net). Both diversity policies are one-directionally better than `margin_top25` on L3+/L4+/L5+: `length_balanced` has 0 reference-only losses and 16/13/5 method-only gains on L3+/L4+/L5+; `geometry_strata` has 0 reference-only losses and 14/11/5 gains. Against `random_matched`, `length_balanced` is still favorable on L3+/L4+ (4/12 and 2/13; L5+ 0/3).

### Per-seed pooled L3+ / L4+ (policies vs margin and vs random)

| Seed | margin L3/L4 | random L3/L4 | length L3/L4 | geom L3/L4 | length vs margin disc L3/L4 | length vs random disc L3/L4 |
|---|---:|---:|---:|---:|---|---|
| 20261219 | 16/13 | 20/17 | 19/17 | 19/16 | 0/3; 0/4 | 1/0; 1/1 |
| 20261220 | 12/11 | 16/11 | 18/15 | 18/15 | 0/6; 0/4 | 3/5; 1/5 |
| 20261221 | 18/17 | 18/17 | 21/19 | 20/19 | 0/3; 0/2 | 0/3; 0/2 |
| 20261222 | 9/8 | 11/8 | 12/10 | 11/9 | 0/3; 0/2 | 0/1; 0/2 |
| 20261223 | 19/14 | 17/12 | 20/15 | 20/15 | 0/1; 0/1 | 0/3; 0/3 |

### Informative cases with `n_working_success > 25`

113 of 180 cases had more than 25 working-success masks, so policies could actually choose different audit subsets; on the other cases all policies audited all working-success masks. By combo: electric_devices::logreg_flat=37, electric_devices::mlp_flat=39, wafer::logreg_flat=37.

| Method | issued | L3+ | L4+ | L5+ | mean calls |
|---|---:|---:|---:|---:|---:|
| margin_top25 | 113/113 | 50/113 | 48/113 | 5/113 | 3361 |
| random_matched | 113/113 | 58/113 | 50/113 | 7/113 | 3578 |
| length_balanced | 113/113 | 66/113 | 61/113 | 10/113 | 3866 |
| geometry_strata | 113/113 | 64/113 | 59/113 | 10/113 | 3866 |

Informative paired discordance (ref-only / method-only):

| Comparison | L3+ | L4+ | L5+ |
|---|---|---|---|
| random_matched_vs_margin_top25 | 6/14 (50->58) | 7/9 (48->50) | 0/2 (5->7) |
| length_balanced_vs_margin_top25 | 0/16 (50->66) | 0/13 (48->61) | 0/5 (5->10) |
| geometry_strata_vs_margin_top25 | 0/14 (50->64) | 0/11 (48->59) | 0/5 (5->10) |
| margin_top25_vs_random_matched | 14/6 (58->50) | 9/7 (50->48) | 2/0 (7->5) |
| length_balanced_vs_random_matched | 4/12 (58->66) | 2/13 (50->61) | 0/3 (7->10) |
| geometry_strata_vs_random_matched | 5/11 (58->64) | 4/13 (50->59) | 0/3 (7->10) |

## Why diversity helps: mechanism diagnostics

Selected single-interval lengths among all 150 issued cards:

| Method | L=5 | L=7 | L=9 | L=12 | L=16 | L=20 | L=24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| margin_top25 | 3 | 8 | 17 | 27 | 24 | 26 | 45 |
| random_matched | 6 | 18 | 21 | 26 | 23 | 20 | 36 |
| length_balanced | 10 | 14 | 21 | 32 | 19 | 18 | 36 |
| geometry_strata | 13 | 11 | 22 | 31 | 20 | 17 | 36 |

`margin_top25` concentrates audit/selection strongly on long intervals (L=24: 45/150; L=20: 26; L=16: 24; L=5: only 3) whose working margins are largest but whose specificity calibration is much weaker (specificity pass 65.3%, wrong-class any 19.3%, mean random flip rate 0.099) than diversity policies (specificity pass 79-80%, wrong-class any 11-13%, mean random flip rate 0.075-0.077). `length_balanced` audits roughly equal numbers per length (median 7/7 lengths covered; 25 candidates; no budget skips) and produces shorter selected intervals (median 12 vs 16 samples) with lower proximity error. The shared `ranked_cal` selector already prioritizes specificity calibration and working seam/noise/minimality before margin; a length-diverse audit subset gives that selector more non-redundant candidates that actually pass specificity, converting L2 cards into L3+/L4+ cards. The gains come from avoiding margin-induced long-interval concentration, not from using held-out gates for selection.

## Budget, controls, and honesty

- Hard cap 5000 model windows/case: all 720 rows within budget; max calls 4926 (`length_balanced`), 4504 (`random_matched`), 4516 (`margin_top25`). No candidate was skipped for budget in the final run; diversity policies spend extra calls on working-donor margins and on more distinct lengths (more unique random-interval controls), averaging 2971 vs 2654 calls/case.
- This is exploratory, shared reused official-TRAIN splits (5 seeds), not confirmatory; all four methods share the same fitted models and donor banks. Seed 20261219 informed pre-specification of the two diversity policies, so treat those exact numbers as development evidence; the non-screening seeds 20261220-23 also favor length_balanced over margin on L3+/L4+ in every seed (see per-seed table).
- Limitations: fixed second-best target, frozen BEACON config, univariate datasets, `taper=2` single-interval masks, CPU/sklearn models. The negative result for BEACON's margin-only top-25 ranking is confirmed and partially addressed: diversity-aware working-only auditing is a supported improvement over margin top-25 and random-matched on L3+/L4+ in this harness, with consistent discordance imbalance, but it is not a confirmatory claim and requires validation on independent official-TRAIN seeds, weak T=720 configs, and additional datasets.
- Recommended next step: adopt `length_balanced` (round-robin across interval lengths, best working margin within each length) as the default candidate-auditing policy in BeaconExplainer (with the existing budget check), and evaluate it prospectively on independent TRAIN splits and on weak-config/all-target settings. Optional follow-up: test whether auditing per-length top-k plus a small number of temporal strata adds anything beyond length balancing, and whether a working-only specificity/noise prefilter can recover the remaining transport gap.

