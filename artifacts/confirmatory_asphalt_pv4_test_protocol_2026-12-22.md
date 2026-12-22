# Frozen one-shot confirmatory protocol: AsphaltRegularityUni clean TEST for PV4 pre-verification selective policy (22 Dec 2026)

Status: **FROZEN before official TEST was opened**. Written after TRAIN-only
development; not modified after TEST is opened.

## Selection and disclosure

- Dataset `AsphaltRegularityUni` (aeon `tsc_zenodo` key; univariate,
  TrainSize=751, T unequal original min/median/max 95/335/4201, C=1, K=2;
  TRAIN class counts deteriorated 370 / regular 381) has **zero prior
  repository/TEST use** per
  `artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` /
  `remaining_unburned.json` and is absent from `burned_tests.md` /
  `test_usage_audit_2026_12_22.md`. No Asphalt dataset was previously used or
  burned in this repository.
- **Preprocessing disclosure:** source series have unequal lengths. As in the
  TRAIN screen/dev (`artifacts/tsc_missing_metadata_screen3_2026_12_22/`),
  every series (TRAIN and TEST) is right zero-padded and/or truncated to fixed
  `T_cap=1500` (zero is the natural baseline; signals are mean-zero). TRAIN
  original lengths: min 95, median 335, max 4201. This fixed rectifier is
  frozen in the runner.
- **Exploratory path disclosure:** 1-seed screen ET 6/12 L3 and 4/12 L4
  (logreg 6/12 L3, 6/12 L4) passed the a-priori strong rule, triggering dev.
  TRAIN-only dev: `extra_trees_current12` / `mixed_b25` across three
  independent 5-seed sets (20262101-05, 20262106-10, 20262111-15; 60 cards
  each, 180 total): base L3+ 89/180 = 49.4%; L4+ set totals 25+20+31 = 76/180 = 42.2%; pooled fixed policies (45 top-25% selections):
  H1/H5 42/45 = 93.3% L3+, H4 41/45 LOSO (40/45 WG), **PV4 40/45 = 88.9%
  LOSO / 38/45 = 84.4% WG** (L4+ 32/45 = 71.1%), SC6 36/45 = 80.0%, W
  31/45 = 68.9%, shortest interval 31/45 = 68.9%. H1/H4/H5 use W or
  post-edit/gate-conditioned features; **PV4 was chosen as the primary
  policy because its three features are strictly pre-verification at the
  feature level and contain no W/post-edit geometry**. All choices are
  post-hoc on TRAIN only; no TEST data informed them.
- **Residual conditioning disclosure:** `explain_best_target(selection=
  "working")` ranks target classes by a key containing W and pre-edit
  probabilities, so stored cards are still conditioned on working-gate target
  selection even though PV4's score excludes W/audit gates/post-edit features.
  Criterion 2 is a pre-verification-feature composite selection with residual
  target-choice conditioning, not an independent prospective study; criterion
  1 (absolute L3+ rate) is unaffected. "Leak-free" = no held-out TEST-label
  leakage and no tuning on TEST.

## Frozen primary pipeline

- Model `extra_trees_current12`, config `mixed_b25`, lengths
  `(5,7,9,12,16,20,24,75,120,165,240,330,450)`, budget 25, `n_random` 100,
  specificity 0.10, selector `ranked_cal`, max_intervals 1, beam_width 15,
  max_changed_fraction 0.35, taper 2, noise_std_fraction 0.10, noise_repeats
  5, delay_fraction 0.10, `candidate_selection="length_balanced"`,
  `selection="working"`.
- Fixed ragged rectifier `RAGGED_T_CAP = 1500` (right zero-pad/truncate).
- TRAIN split: seed 20262101 (70/30 stratified) -> 525 train / 226 val;
  donor split seed 20262102 -> fit 367 / donor 158.
- Per-case explainer seed `20262101 + case_index`.
- L3+ = issued and `transport_pass` and `specificity_calibrated`; L4+ =
  `strong_except_delay`; L5+ = `strong_with_delay`.

## Frozen PV4 selective policy

- Reference artifact: `artifacts/confirmatory_asphalt_pv4_reference_2026-12-22.json`
  (SHA-256 `97be9cac76b082f2c7e697c81c39e70f6db4962122dd7973a1d8eab8c19ace28`),
  built from the 148 issued rows pooled over three TRAIN-only dev files
  (primary SHA-256 `71cdcfe2356a8adf47aa351562c9525a732e07d456c8203bfa3b1900afaa775c`,
  extra `45fd78d701c444c2d895d9f7112ea5b9d5f2baf16fbf2d5aa1b52f76a05fe743`
  and `1a13bb2993da7edd50f4285b056fdbb1747a45e7917d3e5cd08865a53adf6855`).
- Features/signs (all +): `dist_work_ratio_target_pool`, `cand_margin_std`,
  `donor_p_target_work_mean`.
- Score per issued TEST card: `p = searchsorted(sorted_reference, value,
  side='right') / len(reference)`; PV4 = mean of the three p; unissued = -1.
- Select top `ceil(0.25*n)` issued TEST cards by score descending (ties by
  case index); fixed 25% coverage of all n.

## Official TEST sampling and abort rules

- Official TEST opened **once** via guarded loader (same `T_cap=1500`
  rectifier) after protocol, script, reference, and source features are
  committed and tree clean.
- For each class c (2 classes) present in TEST, draw `min(40, count_c)`
  indices with `numpy.random.default_rng(20261222 + c)` without replacement;
  empty classes contribute 0; selected indices sorted per class then
  concatenated. Abort (report still burned) if fewer than 2 classes present
  or total selected < 40. No min/class; no retry; no threshold change.

## Co-primary criteria (both required)

1. **Absolute validity**: L3+ rate >= 30% of all TEST cases and one-sided
   exact binomial p < 0.05 against 0.20.
2. **Selective validity**: PV4 top-25% selected count >= `ceil(0.25*n)`
   (coverage >= 25%) and L3+ precision >= 80%.

Secondary descriptive: L4+/L5+ rates; PV4 top-25% L4+/L5+ precision; W
top-25%; per-class rates; failure reasons.

## TRAIN-only preflight (already run)

`scripts/run_confirmatory_asphalt_pv4_test.py --mode train-preflight`:
12 saved validation positions of seed 20262101 replayed against primary dev
file, **0 mismatches**, val accuracy 0.9867, donor 0.9937; PV4 reference
matches all three sources (148 issued rows); guard only `train`; rectifier
T_cap=1500 matched dev. Script SHA-256:
`6a4654457ea2df0149b96e747aff10cb82af7c9154c1663a21e8576b1027486f`.

## Post-TEST handling

Report in `artifacts/confirmatory_asphalt_pv4_test_2026_12_22/`;
`AsphaltRegularityUni` appended to `artifacts/burned_tests.md` immediately
after opening regardless of outcome. Negative result reported as negative;
no post-hoc tuning.
