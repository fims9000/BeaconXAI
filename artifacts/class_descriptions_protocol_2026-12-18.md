# BEACON class-description study protocol, internal validation (18 Dec 2026)

Branch: `experiment/class-descriptions`. This is a development study on internal
validation only. The official TEST arrays of all datasets are NOT loaded or
used. Previous BEACON-CD frozen protocols/results are unchanged and preserved.

## Objective

Check the informativeness and robustness of three independent formal data
representations and compact class descriptions built from them:

1. **Statistical representation:** the existing generic window adapter
   (per-channel mean, std, min, max, RMS, mean absolute successive difference,
   q25, q75 and log1p mean FFT power in four equal bands = 12*C features).
2. **Dependency representation:** inter-channel and inter-feature dependency
   characteristics: per-channel autocorrelations at lags 1, 2, 3, 5 and
   scale-invariant feature ratios; for each channel pair Pearson correlation,
   correlation of first differences, maximum absolute lagged cross-correlation
   over lags -3..3, approximate lag of that maximum, log std ratio and log FFT
   energy ratio. For univariate series only within-channel dependencies exist.
3. **Temporal-fragment representation:** `K=8` z-normalised reference fragments
   of length `L = max(6, min(24, T//4))` selected from training subsequences by
   KMeans on a seeded pool of up to 1000 candidates; per window the minimum
   normalised distance, best position, best channel and matched-segment log
   std ratio for every fragment, plus pairwise relations between fragments
   (position difference, absolute position distance, distance difference, log
   distance ratio, order indicator). This representation is separate from the
   shapelet-based classifier baseline.

All representations are computed from raw official TRAIN windows only; no
validation/test labels are used to fit representations or descriptions.

## Data and internal split

Official TRAIN arrays of four UEA datasets are used:

| key | aeon name | raw TRAIN | classes | channels x length |
|---|---|---:|---:|---:|
| `plane` | `Plane` | 105 | 7 | 1 x 144 |
| `lsst` | `LSST` | 2459 | 14 | 6 x 36 |
| `articulary_word_recognition` | `ArticularyWordRecognition` | 275 | 25 | 9 x 144 |
| `handwriting` | `Handwriting` | 150 | 26 | 3 x 152 |

Official TRAIN is split stratified 70/30 with `SEED=20261220` into internal
training and validation. Official TEST arrays are never loaded by this study.
Validation outcomes for `Plane`, `LSST` and `ArticularyWordRecognition` were
previously inspected only in the exploratory partial-view BEACON-CD check;
`Handwriting` was not used before. This is an internal development study, not
a confirmatory TEST result. All four validation sets are small (32, 738, 83,
45 rows respectively) and are reported with this limitation.

## Class descriptions (Task 2)

For each representation a `ClassDescriptionModel` builds candidate explicit
binary characteristics: for every representation feature, both
`feature > q` and `feature <= q` at training quantiles `(0.25, 0.5, 0.75)`,
filtered by minimum support 3. Per-class conditional firing probabilities use
Beta(1,1) smoothing; uncertainty and stability across 5 stratified 80%
training subsamples are stored. For each class, characteristics are selected
by greedy bias-corrected mutual information `I_bc(Y_c; R_S)` with complexity
penalty `lambda_cost=0.03` per characteristic and stability penalty
`stability_weight=0.05 * stability_std`, at most one characteristic per
underlying feature per class and at most 8 characteristics per class; selection
stops automatically when the penalized objective does not improve. Description
selection stability is measured by 3 stratified 80% subsamples and Jaccard
overlap of selected characteristic sets.

A class description classifier is trained only on the union of selected
binary characteristic indicators using regularised logistic regression
(`C=1.0`, `class_weight="balanced"`, `max_iter=5000`, `random_state=20261220`).

## Sufficiency comparison (Task 3)

For each representation, compare on internal validation:

- `full_features`: standardised all representation features + logistic
  regression;
- `random_selection`: random subset of `U` representation features (5 seeded
  draws, mean ± std), where `U` is the number of unique underlying features
  used by the description; standardised logistic regression;
- `mrmr`: greedy mRMR feature selection of `U` quantile-discretised features
  (5 bins) using bias-corrected mutual information; standardised logistic
  regression on selected continuous features;
- `class_specific_selection`: per-class relevance ranking on quantile-binned
  features, round-robin union of `U` features; standardised logistic
  regression;
- `class_description`: the description classifier above;
- `prototype_centroid`: nearest class centroid in standardised full
  representation space;
- `prototype_knn3`: 3-nearest-neighbour classifier in standardised full
  representation space;
- `shapelet_classifier`: aeon `ShapeletTransformClassifier` on raw windows
  with fixed modest parameters (`n_shapelet_samples=150`, `max_shapelets=12`,
  `max_shapelet_length=min(24, T//4)`, `transform_limit_in_minutes=0.2`,
  random_state=20261220).

Report accuracy, balanced accuracy, macro-F1; for descriptions also number of
selected characteristics, unique underlying features and description selection
stability. All classifiers are fitted on internal training and evaluated on
internal validation.

## Robustness transformations (Task 4)

Applied to validation raw windows only; representations/classifiers keep their
fits from original training data. Justified label-preserving transformations:

1. `noise`: additive independent Gaussian noise with per-channel scale
   `0.1 * train_std` (measurement noise below class-relevant scale; assumed
   label-preserving).
2. `amplitude`: multiply all channels by 1.2 (uniform positive calibration
   gain; preserves waveform shape and relative channel amplitudes; assumed
   label-preserving).
3. `time_shift`: circular shift by `round(0.1*T)` samples identically in all
   channels (cyclic origin shift preserves temporal patterns/fragments;
   assumed label-preserving for these pattern classes).
4. `channel_dropout`: only multi-channel datasets; zero out one fixed channel
   (`C//2`) for all times. Missing sensor channel does not alter the external
   true class label; only available information changes.
5. `dependency_change`: only multi-channel datasets; fixed orthogonal 45-degree
   mixing of channel pairs `(0,1), (2,3), ...` (`(x_a+x_b)/sqrt(2)`,
   `(x_a-x_b)/sqrt(2)`), leaving an odd last channel unchanged. Invertible
   sensor-space rotation changes inter-channel dependencies while preserving
   total pair energy and the object's true label.

For every representation and method measure on clean and transformed
validation: classification quality (accuracy, balanced accuracy, macro-F1);
description firing stability for description models (mean per-object Jaccard
of fired selected characteristics, clean vs transformed, and firing-rate
change); inter-class separability (Fisher between/within-class scatter ratio
on the method's feature space) and its retention ratio. For prototype/raw
methods separability is computed in the representation feature space.
Shapelet classifier quality is evaluated through its raw-window predictions.

## Predeclared continuation criterion (Task 5)

"Structural-relational descriptions" are the description models built on the
dependency representation and on the temporal-fragment representation. "Simple
alternatives" are all other methods: statistical description, full features,
random selection, mRMR, class-specific selection, prototype methods and
shapelet classifier across the representations.

Do not develop a knowledge-adaptation mechanism unless BOTH hold on macro
averages over the four validation sets:

1. **Sufficiency advantage:** at least one structural-relational description
   has macro validation balanced accuracy strictly greater than the best
   simple alternative by at least 2.0 percentage points, and is higher than
   that alternative on at least 3 of 4 datasets. "Best simple alternative" is
   defined as the simple-alternative method with the highest macro validation
   balanced accuracy.
2. **Robustness advantage:** the same structural-relational description has a
   higher mean balanced-accuracy retention across the predeclared
   label-preserving transformations than that best simple alternative by at
   least 2.0 percentage points. (The maximum retention among all simple
   alternatives is also reported descriptively.)

Otherwise stop and preserve the negative result; no official TEST is used and
no adaptation mechanism is built. Per-dataset/exact numbers are secondary and
cannot replace the macro criterion.

## Reproducibility

Code: `beaconxai/class_descriptions_study.py`, runner:
`scripts/run_class_description_study.py`, tests:
`tests/test_class_descriptions_study.py`. Output directory:
`artifacts/class_description_study_2026_12_18/`.
Command:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_description_study.py \
  --out artifacts/class_description_study_2026_12_18 \
  --aeon-cache data/aeon_cache
```
