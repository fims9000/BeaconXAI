# Expanded fresh search 7: remaining TRAIN-only unburned datasets (22 Dec 2026)

Exploratory official TRAIN only; strict guard rejects any split != "train"
before the underlying loader. No official TEST arrays read. Per
`artifacts/test_usage_audit_2026_12_22.md` and `artifacts/burned_tests.md`,
all attempted datasets are confirmed unburned/TRAIN-only: PhalangesOutlinesCorrect,
SemgHandMovementCh2, Colposcopy, GunPointAgeSpan, GunPointOldVersusYoung,
MelbournePedestrian (loader check only; non-finite TRAIN values, no imputation).

1-seed x 12-case screen with `mixed_b25` via frozen run_dev (budget 25,
n_random 100, specificity 0.10, ranked_cal, length_balanced, working target
selection), seed 20262101. Models: `extra_trees_current12` for Phalanges,
SemgHandMovementCh2, Colposcopy, GunPointAgeSpan, GunPointOldVersusYoung;
`logreg_flat` for GunPointOldVersusYoung and GunPointAgeSpan (retry/confirmation).
If a screen shows strong signal (L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12),
run 5-seed x 12-case dev in `dev/` and evaluate fixed selective policies
(H1/H4/H5/SC6/W/shortest-interval) with `analyze_v3.py` helpers.
