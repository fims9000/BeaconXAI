# Transition rule experiment, frozen before outcome inspection (17 Dec 2026)

Parent: 68ae755 (PR #5). Question: does prioritizing a small set of complementary
A→B masks learned only on training examples increase four-donor transfer beyond
a simple configuration chosen without TEST? No change to prediction or labels.

Primary: UCI HAR ExtraTrees, official held-out people, clean signals. Compare
pair-specific queue plus selected order vs selected order alone, Q16. Unit is a
person: equal-weight mean paired difference in unconditional transfer across
the 9 held-out subjects. Require accuracy >= .70 and balanced accuracy >= .65,
positive difference and two-sided exact subject sign-flip p < .05 under symmetry.
All other results (including the guarded deployment policy) are descriptive.
Rows may overlap. No alternate primary if this fails. UCI has previously been
examined by this project for other endpoints. No formal new-site claim.

- ExtraTrees and raw MLP as in fit_predictor, seed 57 and 120 trees (internal
  tree seed 42). UCI official TRAIN subject IDs in seeded permutation (1217):
  first 11 for model and bank, 5 for rule fitting, remaining 5 for selection.
  Sample 48 fit windows per rule person, 32 per validation or TEST person.
- UCR FordB official typical-to-noisy split plus retrospective Wafer and
  FreezerRegularTrain. Existing stratified 70/15/remainder split, at most
  240 rule and 160 validation rows. Five deterministic random blocks for
  development only, not independent subjects. 320 TEST rows per dataset.
  No resampling until positive. Keep low-quality models as diagnostics.
- Same 10 all-channel bins, 2-sample taper, 35% cap and bank as the parent.
  Use all 175 masks of 1–3 bins. Label on four donors for TRAIN. Score
  families fixed: profile (0 fitted), 8 signal/support features, 13 geometry
  features, 21 joint features. Omit 4 row-constant predictors. Select the
  simplest family within one SE of the best mean validation transfer across
  groups. This is a parsimony heuristic, not a confidence guarantee.
- Learn up to 3 masks per directed predicted-class pair by greedy additional
  coverage of TRAIN successes, requiring >=2 new fit groups per step.
  Compare pooled and pair queues; prepend without duplicates to the selected
  order. Also test a guard using the pair queue only if mean validation gain
  exceeds one SE of paired group gains. Freeze before computing TEST predictions.
- Unlike earlier adaptive deletion experiments, each online policy tests a
  fixed panel of 8 distinct masks × 2 working donors, returns the first joint
  success without pruning, or abstains. Charge every input. Evaluate final masks
  on two additional donors after selection. Missing four donors count as failure.
  Log TRAIN labeling, selection, inference, audit and replay separately.
- Stress test: delay each source by round(0.10*T) samples, hold the first value
  at the left edge, leave bank fixed. Separate fresh search from replay of
  unchanged masks and original donors when source and target remain identical.
  Report prediction stability and both denominators. No claim of label
  preservation under synthetic stress, automatic drift correction, causal
  explanation or a gain in classification accuracy. No TEST outcomes used to
  choose a feature family or new threshold.
