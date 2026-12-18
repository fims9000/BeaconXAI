# Executable card audit benchmark protocol (18 Dec 2026)

Goal: turn the three-example card packs into an **audit distribution report**
on internal validation only. Official TEST is never loaded.

Datasets (official TRAIN only):
- UEA Cricket (108 windows, 6 channels, length 1197, 12 classes);
- JapaneseVowels_eq (270 windows, 12 LPC channels, length 25, 9 classes);
- UCR ElectricDevices (8926 windows, 1 channel, length 96, 7 classes).

Five stratified 70/30 splits per dataset (`seed=20261219…20261223`). For each
split, select up to 12 validation cases deterministically: first one validation
example per true class in class order, then additional validation examples in
increasing validation position until 12. For each case the requested target is
the second-highest predicted class (excluding predicted A). This yields 60
requested pairs per dataset (180 total).

Model per dataset/split: ExtraTrees (300 trees, `max_features="sqrt"`,
`min_samples_leaf=1`, `random_state=20261219`) on the existing 12 statistical
window features (`current12`). Intervention: 10 bins, all channels, taper 2,
masks 1–3 bins (175 candidates), cap 0.35, TRAIN-only donors; first two
nearest target-class training examples predicted as target are working
donors, next two are held-out. Search selects the first smallest/lexicographic
mask flipping both working donors; if none -> `refusal`. On an issued mask,
greedily remove redundant bins on working donors, then evaluate:

- `transport_pass`: both held-out donors flip to target;
- `specificity`: donor controls from **all** classes other than {A,B}
  (two working donors each) and 10 random same-size masks must not flip both
  working donors to target;
- `minimal`: removing any selected bin breaks both-working flip;
- `seam_pass`: no seam jump exceeds TRAIN per-channel q99 (all four donor
  edits); also record range violations;
- `noise_stable`: after adding 0.1*train_std Gaussian noise to source
  (5 seeds), at least 4/5 perturbations still flip both working donors;
- `delay_pass` (stress, reported separately): 10% length edge-fill shift of
  source and working donors, unchanged mask, both working donors flip;
- `strong_verified`: issued mask AND transport_pass AND minimal AND
  specificity (no wrong-class and no random flip) AND seam_pass AND
  noise_stable. Delay is not required for `strong_verified`.

Primary outcome hierarchy for reporting: `refusal`; `strong_verified`;
`transport_failed` (not transport); `non_specific` (transport but specificity
fails); `not_minimal`; `seam_inadmissible`; `noise_unstable`; otherwise
`other`. Also report raw rates: issued/coverage, transport, specificity,
minimality, seam, noise, delay, and cost. No heuristic DGP/expert evaluation;
no confirmatory claim; no adaptation. Output:
`artifacts/counterfactual_card_audit_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_counterfactual_card_audit.py \
  --out artifacts/counterfactual_card_audit_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
