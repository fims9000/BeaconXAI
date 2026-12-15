# Frozen transfer-preserving pruning experiment (2026-12-15)

Status: protocol, no outcomes yet. Historical Wafer/TwoPatterns results remain unchanged.
Base research commit fc8475d4e67d1041ed03579fc0c45a5adb87776e. This branch is not a release.

## Question
Does a bounded reduction in a TRAIN-fitted four-donor mask ranking score during
pruning preserve more verified explanations on unseen D3/D4 than ordinary
greedy deletion, under the same maximum online Q=16? The score is a surrogate,
not a calibrated probability. A strict no-loss rule is nearly equivalent to
no pruning: under static ranking every strictly higher-ranked mask already
failed. We instead freeze a cumulative logit tolerance of 0.5 relative to
the initial verified D1/D2 mask. A permitted deletion still requires measured
target switches on both working donors. Skipped deletions do not prove local
minimality. No new classifier evaluations are required by the score itself.

## Frozen protocol
- Official archive FordA (3601 train, 1320 test, T=500, 2 classes), Strawberry
  (613 train, 370 test, T=235, 2 classes), one channel; chosen by metadata,
  not outcomes. Reader aeon 1.5.0. No previously reported TEST corpus is reused.
  Metadata: https://timeseriesclassification.com/description.php?Dataset=FordA
  and https://www.timeseriesclassification.com/dataset.php.
- Fixed stratified TRAIN 70/15/15 model-fit/rank-fit/rank-calibration, seed 57.
  Existing ExtraTrees 120 and feature extractor, model-fit standardization,
  donor bank seed 67 size 16/class, ten disjoint bins, taper 2, <=35% actually
  modified coordinates for each donor, original target runner-up.
- Existing TRAIN candidate label generation (20 sampled masks/window, seed
  7714, measured D1..D4 conjunction), balanced logistic prior. No new fit or
  threshold selection from TEST. Independent TRAIN rank calibration is reported.
- Fixed official TEST subset: sorted first 320 indices from seeded
  permutation (FordA 6215, Strawberry 6216). No label-based selection.
  Model adequacy gate: full TEST accuracy >=0.70 AND balanced accuracy >=0.65.
  Failure retains the results but makes superiority claims ineligible.
- Three matched arms use the **same frozen static learned candidate ranking**:
  ordinary greedy deletion, no deletion, bounded transfer-aware deletion.
  Same model, donor order, initial candidate and search budget. Every arm
  pays its own classifier input evaluations, including failed probes.
  Require equality of first confirmed mask, initial search Q and certificate
  coverage across arms. D3/D4 never participate in online selection.
- Primary endpoint: unchanged final mask passes both unseen D3/D4 and
  support cap, divided by all 320 selected TEST windows (including abstentions).
  Paired exact two-sided McNemar: guided vs ordinary on each corpus,
  familywise alpha .05 via Bonferroni .025 per corpus. Report paired counts,
  delta pp and 95% paired bootstrap CI (descriptive; seed 57, 10000 resamples).
  No pooling across corpora. Positive claim on a corpus requires adequacy,
  positive delta and p<.025; cross-corpus claim requires both.
- Secondary: no-prune comparison, mean/max Q, initial and pruning calls,
  size and actual edited fraction among issued masks, size among transferred
  masks, local-minimality fraction, search wall time, conditional transfer.
  No-prune is a necessary cost/sparsity control; if it matches/beats guided
  transfer and guided does not reduce edits, do not claim the new rule adds value.
  Comparisons to no-prune are descriptive, not proof of equivalence.
- Log every model-input evaluation: donor screen, TRAIN original predictions,
  TRAIN fit/calibration mask labels, full TEST original outputs, online searches,
  and posthoc D3/D4. No inference from mere surrogate scores. Export per-sample
  masks, counts, metrics, model/data hashes and library versions.
- Same archive window independence limitation as earlier work. This is
  finite-donor, operator-dependent model behavior, not causal interpretation
  or a population transfer guarantee. No external method superiority claim.

## Related methods
Donor/subsequence replacement is not novel by itself: Native Guide and DiscoX
(https://doi.org/10.1007/s10618-024-01028-9) are relevant comparators. The
2026 counterfactual bake-off (https://doi.org/10.1007/s10994-026-07056-4)
highlights tradeoffs among validity, sparsity, proximity and plausibility.
This experiment isolates one change inside BEACON's shared-budget
finite-donor search; it does not establish superiority over those methods.

## Release gate
No merge to main solely on unit tests or a single positive corpus. Preserve
negative outcomes. Full CI at the candidate revision and independent empirical
evidence are required before considering default changes. 
