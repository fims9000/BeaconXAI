# Expanded fresh search 8: remaining TRAIN-only unburned datasets (22 Dec 2026)

Exploratory official TRAIN only; strict guard rejects any split != "train"
before the underlying loader (reused unchanged from search5). No official
TEST arrays requested or read. Candidates from
`artifacts/candidate_expansion_audit_2026_12_22.md` sections 3-4:
CricketX, Ham, UWaveGestureLibraryAll, EOGHorizontalSignal (and optional
non-independent variants CricketY/Z, EOGVerticalSignal). All are unburned and
absent from burned_tests/audit TEST list.

1-seed x 12-case screen with `mixed_b25` via frozen run_dev (budget 25,
n_random 100, specificity 0.10, ranked_cal, length_balanced, working target
selection), seed 20262101. Models: `logreg_flat` first, then
`extra_trees_current12` for datasets whose logreg screen is not clearly weak.
Strong-signal criterion: L3+ >=5/12 AND L4+ >=3/12, or L3+ >=8/12. Eligible
datasets get 5-seed x 12-case dev in `dev/` and fixed selective policy
evaluation (H1/H4/H5/SC6/W/shortest-interval) using `analyze_v3.py` helpers.
