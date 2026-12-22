# Expanded fresh search 3: additional unburned TRAIN-only candidates (22 Dec 2026)

Exploratory TRAIN only; strict guard rejects any split != "train" before the
underlying loader. No official TEST arrays read. Existing files unmodified;
all new outputs under artifacts/expanded_fresh_search3_2026_12_22/.

Candidates (aeon metadata; unburned according to burned_tests.md and all
official_test_arrays_read=true reports): FordA, FordB, FreezerRegularTrain,
OSULeaf, PhalangesOutlinesCorrect, ProximalPhalanxOutlineCorrect,
SmallKitchenAppliances, Strawberry, TwoPatterns, WalkingSittingStanding.
Preliminary 1-seed x 12-case screen with logreg_flat and mlp_flat
(mixed_b25 length rule via frozen run_dev, budget 25, n_random 100,
specificity 0.10, ranked_cal, length_balanced, working target selection).
Promising datasets advance to 5-seed x 12-case dev and H4/selective evaluation.
