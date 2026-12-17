# Transition card protocol, frozen before auditing new card outcomes (17 Dec 2026)

Parent commit: d2f0d9e (`feature/beacon-next`). Task 4 of
`docs/beacon_2026/README.md`: build a transition card for every predicted
directed pair A→B in the primary UCI HAR ExtraTrees experiment, without
changing the classifier prediction or the frozen transition policy. This is a
descriptive audit of the existing fixed-panel transitions, not a new method,
not a causal explanation and not physical-realism validation.

## Frozen setup and non-interference

- Reproduce the transition-rules pipeline exactly: same official splits,
  seeds, model, donor bank, ten all-channel bins, taper 2, 35% support cap,
  175 masks, four donors, feature families, `one_se` and `guard` selection.
  Recompute the TRAIN rules and validation selection and assert equality with
  the archived `artifacts/transition_rules_2026_12_17/UCI_extratrees.json`
  (`data_sha`, `model_sha`, `selection`, `deployed`, `rules`, `rule_fit_inputs`,
  `positive_masks`, clean aggregates and `pair_test`).
- No TEST labels are read by the card builder; TEST is used only to apply the
  already frozen policy and inspect model predictions and raw-unit edits. No
  threshold, feature family, lag, rule, donor or queue is selected from TEST
  card outputs. No prediction is changed automatically: the script records
  `prediction_changed: false` and only writes audit artifacts.
- Primary dataset/model: UCI HAR, ExtraTrees, deployed clean TEST policy from
  the archived report (profile ranking with pair-rule prefix and guard; a
  288-window TEST set). Groups for UCI are official test subject IDs
  (independent participants). The audit code accepts other dataset/model
  arguments but the archived artifact and manuscript check target UCI
  ExtraTrees.

## Card content

For every directed predicted pair A→B appearing in the eligible TEST rows
(plus any TRAIN rule masks for that pair):

- **Intervals in samples.** Each mask is a tuple of zero-based bin indices
  from the frozen 175 masks. Convert each bin with the frozen ten-bin layout
  into a half-open sample interval `[t0, t1)` (0-based, `t0 < t1 <= T`), and
  also report `start_sample`/`end_sample_exclusive`, sample count and a
  one-based inclusive equivalent for readability. Taper remains 2 samples at
  each interval boundary. Pair and mask cards include both the TRAIN rule
  masks and every mask issued on TEST; if a TRAIN rule mask was never issued
  on TEST, its mask card records the intervals and TRAIN support with basis
  `not_issued` and does not invent TEST outcomes.
- **Direction and magnitude in original units.** Apply the frozen splice to
  standardized source and donor windows, then invert the TRAIN standardizer
  (`raw = z * sigma + mu`). For each selected interval union and each channel,
  compute the signed mean change `mean_delta = mean(raw_edited - raw_source)`
  over samples inside the selected intervals, in original input units. Report
  per-channel signed mean delta, direction (`+`/`-`/`0`), magnitude
  `abs(mean_delta)`, mean absolute delta, min/max instance means and the number
  of donor edits. Card/mask summaries are computed over verified four-donor
  success instances when available (all four donor edits per successful
  window); if a mask has no verified success, the card labels the basis as
  `issued_no_verified` and summarizes issued instances instead. Values are
  reported with channel names.
- **Groups and success share.** Report window counts, eligible counts, issued
  counts (passed both working donors), verified four-donor success counts,
  `success_fraction_all = verified / n_windows`,
  `success_fraction_issued = verified / issued`, and unique group counts for
  total, issued and verified windows. Also report TRAIN rule support
  (rule-record hits/total/new groups and distinct TRAIN groups with joint
  four-donor hits for that pair) and pair-level TRAIN hit support counts
  (hit windows, independent TRAIN groups, hit masks, donor edits and sign
  pattern count). Each mask card gives its success share among issued cases
  and among all pair windows. For UCR pseudo-groups are not independent
  participants.
- **Working and verification donor outcomes separately.** In the frozen Q16
  evaluation, working donors are donor indices 0 and 1 (first two selected
  from the target-class TRAIN bank); verification donors are indices 2 and 3.
  An explanation is issued only if both working donors predict B, and is a
  verified four-donor success only if both verification donors also predict
  B. Per-window records keep predictions and booleans per donor and the full
  8-mask × 2-working-donor panel; each card/pair reports working-panel donor
  evaluations and per-donor success counts, issued chosen-mask working donor
  outcomes, verification donor evaluations, per-donor success/failure counts
  and the number passing both, including verification failure patterns.
- **Failure reasons.** Classify every eligible window of pair A→B as:
  `success`, `missing_four_donors`, `no_working_mask` (no panel mask passes
  both working donors), or `verification_failed` (issued mask fails at least
  one verification donor; record which of indices 2/3 failed). Count each
  reason by pair and mask; per-window records include `failure_reason` and
  `failed_verification_donors`.
- **Fallback search cases.** For the deployed pair policy, classify each
  issued case by the chosen mask:
  `direct_rule` if the chosen mask index is in the pair-specific TRAIN rule
  list; `fallback_after_rule_miss` if the pair has rules but the chosen mask
  is not one of them; `fallback_no_pair_rule` if no pair rule exists. List all
  fallback cases (window index, test group, predicted pair, chosen mask and
  sample intervals, raw-unit channel summary, boundary-jump and
  channel-admissibility checks, donor predictions/outcomes, verification
  result, failure reason) and report counts separately. Existing base-family
  and pooled-policy counts are also recomputed on the same TEST rows to
  verify the published 2→1 and 3→4 comparisons; they are not used to choose
  anything.

## TRAIN-only checks

Both checks are fitted entirely on official TRAIN and applied unchanged to
card edits.

1. **Boundary jumps.** On all official TRAIN raw windows (`x_train`), compute
   per-channel absolute adjacent differences and their 99th percentile
   `q99[channel]` (NumPy default linear quantile, frozen). For each card
   edit (verified instances when available, else issued instances; a single
   fallback case uses its own issued edit), collect every unique boundary
   seam position produced by a selected interval: `t0` if `t0 > 0` and `t1`
   if `t1 < T`, measured on raw edited series as
   `|edited[s] - edited[s-1]|` per channel. Report max edited/source seam
   jump, max ratio `edited_jump / q99[channel]`, the count of channel-seam
   pairs exceeding `q99`, and whether any exceed. Exceeding the TRAIN q99 is
   a diagnostic flag, not an automatic rejection or prediction change.
   Cards also report the maximum changed-sample fraction of summarized edits
   and assert it does not exceed the frozen 0.35 cap.
2. **Channel-combination admissibility.** From the measured TRAIN rule-fit
   four-donor joint hits (all windows × masks × four donors, groups = TRAIN
   rule groups), compute the same raw-unit per-channel mean-delta vector for
   each hit edit. For each directed pair A→B build:
   - per-channel coordinate-wise min/max across all TRAIN hit donor-edit
     vectors;
   - the set of observed channel sign patterns (sign of each channel mean
     delta with tolerance 1e-12);
   - per pair+mask support counts (joint hit windows, unique TRAIN rule
     groups, total four-donor hit edits).
   A card donor-edit vector is admissible only if the pair has TRAIN hit
   support, every channel value lies within that pair's TRAIN min/max range
   (inclusive with tolerance 1e-12), and its channel sign pattern occurs in
   the TRAIN hit sign-pattern set. Report admissible/total instances and
   reason counts (`no_train_hit_support`, `channel_out_of_train_range`,
   `sign_pattern_unseen`). This is a necessary consistency check with TRAIN
   empirical ranges, not proof of physical validity or of channel causality.

## Required checks on the published additional-section examples

The audit must reproduce and explicitly verify the two UCI ExtraTrees cases
already stated in `docs/beacon_2026/transition_study_ru.md`:

- **2→1:** pair rule exists with mask 65 and bins `[0, 2, 5]`; TRAIN coverage
  `hits=8`, `total=17`, `new_groups=4`; on TEST `n=20` windows, selected/base
  profile policy 1 success, pair policy 2 successes, pooled policy 3
  successes, direct pair-rule successes 2.
- **3→4:** no pair rule is built; on TEST `n=44` windows, selected/base,
  pair and pooled policies each give 12 successes, direct pair-rule successes
  0, and every issued 3→4 case is marked fallback search (no pair rule).

The card artifact must include explicit boolean checks for both cases, sample
intervals for mask 65 and for every issued 3→4 mask, per-channel raw-unit
changes, separate working/verification donor outcomes, failure reasons and
fallback highlights. For 2→1 the observed mask-65 intervals must equal the
frozen bin-to-sample conversion of bins `[0, 2, 5]`, both on the mask card
and in the TRAIN rule record. For 3→4 every issued case must appear as a
no-pair-rule fallback with intervals, raw-unit channel summary, boundary-jump
and admissibility results. Model calls for the card audit are charged and
reconciled against the existing prediction ledger. The audit writes JSON
report and per-window outcomes plus environment metadata; it does not modify
the frozen prediction, rules or report artifacts.
