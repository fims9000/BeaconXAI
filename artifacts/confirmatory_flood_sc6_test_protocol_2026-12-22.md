# Frozen one-shot confirmatory protocol: FloodModeling1_disc clean TEST for SC6 selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened** (commit recorded in git
history; protocol hash recorded in the report). Written after TRAIN-only
development; not modified after TEST is opened.

## Selection and disclosure

- Dataset `FloodModeling1_disc` (aeon tsc_zenodo key, record 11218009;
  TrainSize=471, T=266, C=1, K=2, TRAIN class counts 344/127; discretized
  FloodModeling1 variant) has **zero prior repository/TEST use** per
  `artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` and
  `remaining_unburned.json`, and is absent from `burned_tests.md` and
  `test_usage_audit_2026_12_22.md`. Family disclosure: it is a discretized
  variant from the FloodModeling family; no FloodModeling dataset was used or
  burned previously in this repository.
- Dataset, model/config (`extra_trees_current12` / `mixed_b25`) and selective
  policy SC6 were chosen post-hoc on official TRAIN only. No TEST data
  informed any choice.
- TRAIN-only development (`artifacts/tsc_missing_metadata_screen_2026_12_22/`):
  1-seed screen (FloodModeling1_disc ET: 7/12 L3, 7/12 L4; logreg 6/12 L3,
  5/12 L4) triggered 5-seed dev. Across three independent 5-seed sets
  (20262101-05, 20262106-10, 20262111-15; 60 cards each = 180):
  issued 162/180 (90.0%); L3+ 82/180 = 45.6%; L4+ 76/180 = 42.2%;
  L5+ 12/180 = 6.7%; val accuracy ~0.90-0.95. Fixed SC6 top-25% L3+
  precision: 12/15, 15/15, 15/15 = **42/45 = 93.3%** in LOSO (seed-grouped)
  and 13/15, 15/15, 15/15 = **43/45 = 95.6%** in WG (window-grouped) splits;
  L4+ 37/45 = 82.2% / 38/45 = 84.4%. Comparators: H4 40/45, W 24/45, PV4
  33/45, shortest interval 34/45. This optimistic dev estimate and post-hoc
  selection are the object of the confirmatory test.
- **Circularity disclosure:** SC6 includes `p_target_after` and
  `margin_top1_top2_after` (computed on the gate-selected mask splice) and
  selected-mask geometry `interval_len_frac`; `ranked_cal` already maximizes
  the working audit-gate tuple when selecting candidates. W itself is not in
  SC6, but "leak-free" here means no held-out TEST-label leakage and no
  tuning on TEST, not prospective pre-verification selection. Criterion 2 is
  a post-verification/gate-conditioned composite selection; criterion 1
  (absolute L3+ rate) is not affected.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25` with lengths
  `(5,7,9,12,13,16,20,21,24,29,43,59,80)`, budget 25, `n_random` 100,
  specificity 0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- TRAIN split: seed 20262101 (70/30 stratified) -> 329 train / 142 val;
  donor split seed 20262102 on the 329 -> fit 230 / donor 99.
  Model fitted on `windows[fit_idx]`, explainer donor bank `windows[donor_idx]`.
- Per-case explainer seed `20262101 + case_index`.
- Metrics: issued; L3+ = issued and `transport_pass` and
  `specificity_calibrated`; L4+ = `strong_except_delay`; L5+ =
  `strong_with_delay`.

## Frozen SC6 selective policy

- Frozen reference artifact:
  `artifacts/confirmatory_flood_sc6_reference_2026-12-22.json`
  (SHA-256 `c85eb73c005bc85a1e637fc70a18c21983f100203facc4ecd6f44255f6a948e0`),
  built from the 162 issued rows pooled over three TRAIN-only dev feature
  files (primary SHA-256 `50db519e6a1ec0c5ed78c58eeae3e44e8f3ab527c10d815c4c81cd60a32e21a1`,
  additional `0121dbb7c9ffca2741c5c3a84ec2b288041c47f7f51f7c32171f58552d4bb83a`
  and `23fcbdb2795110c6a2b3e36b872ab7cd98e2257b8bd2ebe7bfde3dec7705d7cc`).
- Features/signs: `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
- Score per issued TEST card: for each feature compute
  `p = searchsorted(sorted_reference, value, side='right') / len(reference)`;
  use `p` for + sign and `1-p` for - sign; SC6 score = mean over six features.
  Unissued cards get score -1.
- Selection: among issued TEST cards, sort by SC6 score descending (ties by
  case index) and select `ceil(0.25*n)` cards; fixed 25% coverage of all n.

## Official TEST sampling and abort rules

- Official TEST opened **once** via a guarded loader after this protocol,
  script, reference, and source feature files are committed and working tree
  is clean.
- Per true class `c` in TRAIN order (2 classes), if present in TEST draw
  `min(40, count_c)` indices with `numpy.random.default_rng(20261222 + c)`
  without replacement; empty classes contribute 0; sort selected indices.
  Abort (report still burned) if fewer than 2 classes are present in TEST or
  total selected < 40. No min/class; no retry; no threshold adjustment.
- TEST windows are evaluated once.

## Co-primary criteria (both required)

1. **Absolute validity**: L3+ rate >= 30% of all TEST cases and one-sided
   exact binomial p < 0.05 against 0.20.
2. **Selective validity**: SC6 top-25% selected count >= `ceil(0.25*n)`
   (coverage >= 25%) and L3+ precision >= 80%.

Secondary (descriptive): L4+/L5+ rates; SC6 top-25% L4+/L5+ precision;
top-25% W baseline; per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_flood_sc6_test.py --mode train-preflight`:
12 validation rows of seed 20262101 replayed against the primary dev feature
file, **0 mismatches**, val accuracy 0.9507, donor accuracy 0.8687;
reference arrays match pooled issued rows from all three sources; guard log
contains only `train`. Script SHA-256:
`e78aaf4fc54dabcb2aa05e58894b9717de4cf91fb03f664ab13e8f68e85b781a`.

## Post-TEST handling

Report written under `artifacts/confirmatory_flood_sc6_test_2026_12_22/`;
`FloodModeling1_disc` appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result reported as negative;
no post-hoc tuning on this TEST.
