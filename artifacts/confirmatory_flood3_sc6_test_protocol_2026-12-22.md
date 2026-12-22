# Frozen one-shot confirmatory protocol: FloodModeling3_disc clean TEST for SC6 selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened**. Written after TRAIN-only
development; not modified after TEST is opened.

## Selection and disclosure

- Dataset `FloodModeling3_disc` (aeon tsc_zenodo key, record 11218013;
  TrainSize=429, T=266, C=1, K=2, TRAIN class counts 329/100; discretized
  FloodModeling3 variant) has **zero prior repository/TEST use** per
  `artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` /
  `remaining_unburned.json` and is absent from `burned_tests.md` /
  `test_usage_audit_2026_12_22.md`. **Family disclosure:** it is a sibling
  variant of `FloodModeling1_disc` (now burned positive TEST) and
  `FloodModeling2_disc` (TRAIN-only dev); this is a within-family replication,
  not independent-family evidence.
- **Exploratory path disclosure:** a 1-seed unbalanced screen failed the
  pre-set strong rule (ET 2/12 L3, 2/12 L4; logreg 3/12 L3) because inherited
  selection picked 9 class-0/3 class-1 cases; informed by this, a balanced
  3-set `extra_trees_current12` dev was run as an exploratory sensitivity
  check (deviation from the strong-rule trigger is disclosed). All choices
  are post-hoc on official TRAIN only; no TEST data informed them.
- TRAIN-only dev (`artifacts/tsc_missing_metadata_screen2_2026_12_22/`):
  three independent 5-seed sets (20262101-05, 20262106-10, 20262111-15), 60
  balanced cards each (180 total; 6/class/seed). Issued 168/180 (93.3%);
  L3+ 88/180 = 48.9%; L4+ 85/180 = 47.2%; L5+ 9/180 = 5.0%; val accuracy
  0.899-0.953. Fixed SC6 top-25% L3+ precision: 14/15, 15/15, 13/15 =
  **42/45 = 93.3%** in LOSO and **41/45 = 91.1%** in WG; L4+ 42/45 / 41/45.
  Comparators (L3+ top-25%): H4 39/45 LOSO (38/45 WG), W 21/45, PV4 34/45
  LOSO (31/45 WG), shortest interval 39/45. Class-conditional dev L3+:
  class1 71/90 (78.9%), class0 17/90 (18.9%).
- **Circularity disclosure:** SC6 uses post-edit/gate-conditioned features
  (`p_target_after`, `margin_top1_top2_after`, selected-mask
  `interval_len_frac`, selected-mask geometry) and `ranked_cal` maximizes the
  working audit-gate tuple; "leak-free" means no held-out TEST-label leakage
  and no tuning on TEST, not prospective pre-verification selection. Criterion
  2 is gate-conditioned composite selection, partly by construction; criterion
  1 (absolute L3+ rate) is unaffected.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25`, lengths
  `(5,7,9,12,13,16,20,21,24,29,43,59,80)`, budget 25, `n_random` 100,
  specificity 0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- TRAIN split: seed 20262101 (70/30 stratified) -> 300 train / 129 val;
  donor split seed 20262102 on 300 -> fit 210 / donor 90.
- Per-case explainer seed `20262101 + case_index`.
- L3+ = issued and `transport_pass` and `specificity_calibrated`; L4+ =
  `strong_except_delay`; L5+ = `strong_with_delay`.

## Frozen SC6 selective policy

- Reference artifact: `artifacts/confirmatory_flood3_sc6_reference_2026-12-22.json`
  (SHA-256 `b96f2253402a326cc80e6b4140a3fa0ee3b8dc3e7d31487a42d5e9dd683913ca`),
  built from the 168 issued rows pooled over three TRAIN-only dev files
  (primary SHA-256 `7fcedb1605054b779045f595a6085b8b1583d2cea013aa3a9f0942df1e394de9`,
  additional `45afcd23174ee648c0235b81fd5b17fdbc4b8380b7f59eb28bb26a70a8baed34`
  and `181c1e326314985774bb5668c428d89cc1aa560e82a99b95f4b5b4debdc185c3`).
- Features/signs: `p_target_after` (+), `margin_top1_top2_after` (+),
  `interval_len_frac` (-), `dist_work_ratio_bank` (+),
  `donor_p_target_work_mean` (+), `target_pool_frac_correct` (+).
- Score per issued TEST card: `p = searchsorted(sorted_reference, value,
  side='right') / len(reference)`; use `p` for + and `1-p` for -; SC6 score =
  mean over six. Unissued score -1.
- Select top `ceil(0.25*n)` issued TEST cards by score descending (ties by
  case index); fixed 25% coverage of all n.

## Official TEST sampling and abort rules

- Official TEST opened **once** via guarded loader after protocol, script,
  reference, and source features are committed and tree clean.
- For each class c (2 classes) present in TEST, draw `min(40, count_c)`
  indices with `numpy.random.default_rng(20261222 + c)` without replacement;
  empty classes contribute 0; sort selected indices (per-class blocks sorted,
  then concatenated). Abort (report still burned) if fewer than 2 classes
  present or total selected < 40. No min/class; no retry; no threshold change.

## Co-primary criteria (both required)

1. **Absolute validity**: L3+ rate >= 30% of all TEST cases and one-sided
   exact binomial p < 0.05 against 0.20.
2. **Selective validity**: SC6 top-25% selected count >= `ceil(0.25*n)`
   (coverage >= 25%) and L3+ precision >= 80%.

Secondary descriptive: L4+/L5+ rates; SC6 top-25% L4+/L5+ precision; W
top-25%; per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_flood3_sc6_test.py --mode train-preflight`:
12 saved validation positions of seed 20262101 replayed against primary dev
file, **0 mismatches**, val accuracy 0.8992, donor 0.9444; reference matches
all three sources (168 issued); guard log only `train`. Script SHA-256:
`b6d8a4fcefa40d34d29b4327d7ca9bf718d1d41cb97f2867a1adae9096b8db8b`.

## Post-TEST handling

Report in `artifacts/confirmatory_flood3_sc6_test_2026_12_22/`;
`FloodModeling3_disc` appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result reported as negative;
no post-hoc tuning.
