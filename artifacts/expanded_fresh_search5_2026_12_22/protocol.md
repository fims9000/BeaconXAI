# Expanded fresh search 5: confirmed TRAIN-only unburned datasets, ET screen (22 Dec 2026)

Exploratory official TRAIN only; strict guard rejects any split != "train"
before the underlying loader. No official TEST arrays read. Per the audit
artifacts/test_usage_audit_2026_12_22.md these datasets had no prior official
TEST access in the repository (all previous reports official_test_arrays_read
false): PhalangesOutlinesCorrect, SemgHandMovementCh2, OSULeaf,
ProximalPhalanxOutlineCorrect, SmallKitchenAppliances.
1-seed x 12-case screen with extra_trees_current12 and logreg_flat
(mixed_b25 length rule via frozen run_dev, budget 25, n_random 100,
specificity 0.10, ranked_cal, length_balanced, working target selection).
