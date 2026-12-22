# Erratum / clarification 1 for the frozen MiddlePhalanxTW H4 TEST protocol (22 Dec 2026)

This erratum is added **after** the one-shot TEST was opened and burned (TEST
report: `artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json`). The
frozen protocol (`artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md`,
SHA-256 `d3244ce79ba5ef56096fc1918b7a3cf1358fa5e9f2071b8ea56ccf80f339e213`),
frozen script, frozen model and report are intentionally left byte-identical
to preserve the pre-registered evidence and hashes. None of the corrections
below changes the executed sampling rule, criteria, model, or reported result.

## E1. Wrong TRAIN class counts in the frozen protocol (factual erratum)

The frozen protocol line 9-10 and the first version of
`docs/beacon_2026/confirmatory_mtw_h4_test_ru.md` stated MiddlePhalanxTW TRAIN
class counts in class order 3..8 as `16/109/58/20/17/180`. Those values sum
to 400 and were copied from ProximalPhalanxTW.

**Actual MiddlePhalanxTW TRAIN counts (sum 399): class order 3..8 =
`57/84/43/30/25/160`** (verified in the committed TRAIN-only feature files
under `artifacts/mtw_candidate_2026_12_22/features/` and in the
`expanded_fresh_search_2026_12_22` metadata). The script loaded the actual
TRAIN labels, verified `n=399, 6 classes`, and sampled TEST using only actual
TEST class counts with the frozen cap (30/class); the typo therefore had no
effect on sampling, model fitting, preflight comparison, or TEST metrics.

## E2. Clarification of "leak-free" and post-verification circularity

"Leak-free" in this protocol means **no held-out TEST-label leakage and no
tuning on TEST**: protocol, model, features and sampling rule were frozen and
committed before TEST was opened; H4 coefficients were fit only on TRAIN-dev
issued rows. It does **not** mean prospective pre-verification selection.

`W` in `beaconxai/explainer.py` is the mean of four audit-gate components
(`specificity_calibrated_ranking`, `seam_working_pass`, `minimal`,
`min(noise_ranking_both_flip/4, 1)`), i.e. it uses ranking versions of the L3
specificity gate and three of the four L4 gates; candidate selection with
`selector="ranked_cal"` already maximizes the same gate tuple. H4 scores
`average_rank01(P(transport_pass)) + average_rank01(W)`. Therefore criterion 2
(top-25% L3+ 32/32 = 100% and L4+ 32/32) is **post-verification gate-composite
selection**, partly by construction, not independent prospective triage.
Criterion 1 (absolute L3+ rate 64.8%) is unaffected by this circularity.

## E3. Process notes for future protocols (no effect on this result)

- The frozen script reads and checks `artifacts/burned_tests.md` but does not
  write the burn row; the MiddlePhalanxTW row was appended manually before
  committing the result. Future runners should append the burn row
  automatically in the guarded TEST-opening path.
- The frozen script checks the `"Status: **FROZEN"` marker but does not
  hard-code the protocol SHA-256; integrity here is established by git commit
  `3f53037` (clean tree before TEST), matching recorded protocol SHA, and
  independent review (`artifacts/review_mtw_positive_2026_12_22.md`). Future
  scripts should hard-code the expected protocol SHA as well.

Independent review: `artifacts/review_mtw_positive_2026_12_22.md` (verdict
CONDITIONAL PASS with corrections addressed here and in the documentation).
