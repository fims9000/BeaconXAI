# Expanded fresh search 4: remaining never-mentioned unburned TRAIN-only candidates (22 Dec 2026)

Exploratory TRAIN only; strict guard rejects any split != "train" before the
underlying loader. No official TEST arrays read. All outputs under
artifacts/expanded_fresh_search4_2026_12_22/.

Candidates (metadata-passing and zero pre-existing repository mentions):
ACSF1, Colposcopy, ECG200, Epilepsy2, GunPointAgeSpan,
GunPointMaleVersusFemale, GunPointOldVersusYoung, MelbournePedestrian,
MixedShapesSmallTrain, NerveDamage, Worms. Huge-training datasets
(CardiacArrhythmia 43k, InsectSound 25k) are deferred. 1-seed x 12-case
screen with logreg_flat first, then extra_trees_current12 for promising ones
(mixed_b25 length rule via frozen run_dev, budget 25, n_random 100,
specificity 0.10, ranked_cal, length_balanced, working target selection).
