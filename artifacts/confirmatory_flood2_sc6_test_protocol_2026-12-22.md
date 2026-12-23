# Frozen one-shot confirmatory protocol: FloodModeling2_disc clean TEST for SC6 selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened**. Written after TRAIN-only
development; not modified after TEST is opened.

## Selection and disclosure

- Dataset `FloodModeling2_disc` (aeon tsc_zenodo record 11218011;
  TrainSize=466, T=266, C=1, K=2; TRAIN class counts 425/41; discretized
  FloodModeling2 variant) is unburned per
  `artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` /
  `remaining_unburned.json`, `burned_tests.md` and
  `test_usage_audit_2026_12_22.md`. **Family disclosure:** sibling variant of
  FloodModeling1_disc and FloodModeling3_disc (both already burned positive
  TESTs); this is a within-family replication, not independent-family
  evidence.
- **Exploratory deviation disclosure:** 1-seed unbalanced screen failed the
  pre-set strong rule (ET 2/12 L3, 1/12 L4; logreg 1/12 L3) because inherited
  selection picked 10 class-0 / 2 class-1 cases. A balanced 3-set
  `extra_trees_current12` dev was run as an exploratory sensitivity check;
  all choices are post-hoc on TRAIN only.
- TRAIN-only dev (`artifacts/tsc_missing_metadata_screen2_2026_12_22/`): three
  independent 5-seed sets (20262101-05, 20262106-10, 20262111-15; 60 balanced
  cards each, 180 total): issued 132/180 (73.3%); L3+ 70/180 = 38.9%; L4+
  59/180 = 32.8%; L5+ 4/180 = 2.2%; class0 L3+ 2/90 (2.2%) vs class1 L3+
  68/90 (75.6%). Fixed SC6 top-25% L3+ precision: 14/15, 15/15, 13/15 in
  both LOSO and WG = **42/45 = 93.3%**; L4+ 37/45 = 82.2%. Comparators:
  H4 43/45 LOSO (42/45 WG), shortest interval 44/45 (L3; L4 34/45), PV4
  32/45 LOSO (31/45 WG), W 19/45, H1/H5 ~19/17/45. SC6 was the fixed policy
  from the Flood family lineage (pre-specified by FloodModeling1/3
  protocols); dev is optimistic and post-hoc.
- **Circularity disclosure:** SC6 uses post-edit/gate-conditioned features
  (`p_target_after`, `margin_top1_top2_after`, selected-mask
  `interval_len_frac`, selected-mask geometry) and `ranked_cal` maximizes
  audit-gate tuple; "leak-free" = no TEST-label leakage/tuning, not
  prospective pre-verification selection. Criterion 2 is gate-conditioned
  composite selection partly by construction; criterion 1 unaffected.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25`, lengths
  `(5,7,9,12,13,16,20,21,24,29,43,59,80)`, budget 25, `n_random` 100,
  specificity 0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- TRAIN split: seed 20262101 (70/30 stratified) -> 326 train / 140 val;
  donor split seed 20262102 -> fit 228 / donor 98.
- Per-case explainer seed `20262101 + case_index`.
- L3+ = issued and `transport_pass` and `specificity_calibrated`; L4+ =
  `strong_except_delay`; L5+ = `strong_with_delay`.

## Frozen SC6 selective policy

- Reference artifact: `artifacts/confirmatory_flood2_sc6_reference_2026-12-22.json`
  (SHA-256 `c9c0000fa13d8a3a61697e5baca69cbb10021673617e1915335f701637263f79`),
  built from 132 issued rows pooled over three TRAIN dev files
  (primary SHA `13da343d50cb69efbb615329bc37a8b3af9936950b8696dea845bead9e216347`,
  extra `cd0d6584f1ac4e4751768d23df0d26668e2323d576a13abfe0f5464743f8aa78`
  and `727ec2190c0aacdda1d742a6f7e47e4703532c4c68f304d7ac9543a027091519`).
- Features/signs: `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
- Score per issued TEST card: `p = searchsorted(sorted_reference, value,
  side='right') / len(reference)`; + sign uses p, - uses 1-p; SC6 = mean;
  unissued = -1.
- Select top `ceil(0.25*n)` issued TEST cards by score descending (ties by
  case index); fixed 25% coverage of all n.

## Official TEST sampling and abort rules

- Official TEST opened **once** via guarded loader after protocol, script,
  reference, and source features are committed and tree clean.
- For each class c (2 classes) present in TEST, draw `min(40, count_c)`
  indices with `numpy.random.default_rng(20261222 + c)` without replacement;
  empty classes contribute 0; selected indices sorted per class then
  concatenated. Abort (report still burned) if fewer than 2 classes present
  or total selected < 40. No min/class; no retry; no threshold change.

## Co-primary criteria (both required)

1. Absolute validity: L3+ rate >= 30% and one-sided exact binomial p < 0.05
   against 0.20.
2. Selective validity: SC6 top-25% selected >= `ceil(0.25*n)` (coverage >=
   25%) and L3+ precision >= 80%.

Secondary descriptive: L4+/L5+ rates; SC6 top-25% L4+/L5+; W top-25%;
per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_flood2_sc6_test.py --mode train-preflight`:
12 saved validation positions of seed 20262101 replayed against primary dev
file, **0 mismatches**, val accuracy 0.9714, donor 0.9388; reference matches
all three sources (132 issued rows); guard only `train`. Script SHA-256:
`7258821d7fba8aa73dfdc57866e64318d410e072cd255afeb905b83b5b0475ee`.

## Post-TEST handling

Report in `artifacts/confirmatory_flood2_sc6_test_2026_12_22/`;
`FloodModeling2_disc` appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result reported as negative;
no post-hoc tuning.
