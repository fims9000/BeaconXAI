# SemgHandGenderCh2 TRAIN-only development (22 Dec 2026)

Exploratory official-TRAIN-only development; no TEST loaded (strict guard).
Dataset SemgHandGenderCh2 (UCR/UEA EMG, TrainSize=300, TestSize=600, T=1500,
C=1, K=2, balanced 150/150 TRAIN); zero prior repository mentions, absent from
burned_tests. Frozen `mixed_b25` lengths for T=1500:
(5,7,9,12,16,20,24,75,120,165,240,330,450). Same donor-isolated splits,
logreg_flat model, config and working target selection as frozen run_dev.
120-card dev: 5 seeds x up to 12 validation windows per true class (24/seed).
