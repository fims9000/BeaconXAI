# Expanded fresh search 6: large unburned datasets, TRAIN-subsample screen (22 Dec 2026)

Exploratory TRAIN only; strict guard rejects any split != "train" before the
underlying loader. No official TEST arrays read.

Candidates (zero pre-existing repository mentions): CardiacArrhythmia (43673
official TRAIN, 3 classes, T=1500) and InsectSound (25000 official TRAIN, 10
classes, T=600). Because the official TRAIN splits are very large, screening
uses a fixed stratified 1500-window TRAIN subsample (random_state 20262101);
1-seed x 12-case screen, logreg_flat first, mixed_b25 length rule via frozen
run_dev, budget 25, n_random 100, specificity 0.10, ranked_cal,
length_balanced, working target selection. If a candidate is promising, a
full-TRAIN development and separate frozen protocol would be required before
any TEST.
