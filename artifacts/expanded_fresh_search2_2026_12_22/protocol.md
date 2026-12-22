# Expanded fresh search 2: additional unburned TRAIN-only candidates (22 Dec 2026)

Exploratory TRAIN only; strict guard rejects any split != "train" before the
underlying loader. No official TEST arrays read. Existing files unmodified;
all new outputs under artifacts/expanded_fresh_search2_2026_12_22/.

Candidates (aeon metadata; zero pre-existing burned/TEST-read status checked):
SemgHandGenderCh2, UWaveGestureLibraryX/Y/Z, MedicalImages,
WalkingSittingStanding, Fish. Preliminary 1-seed x 12-case screen with
logreg_flat and mlp_flat (mixed_b25 length rule, budget 25, n_random 100,
specificity 0.10, ranked_cal, length_balanced, working target selection);
promising datasets advance to 5-seed x 12-case dev and selective evaluation.
