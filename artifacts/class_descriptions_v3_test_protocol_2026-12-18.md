# BEACON class-description v3 confirmatory TEST protocol (18 Dec 2026)

Branch: `experiment/class-descriptions`. [v1 protocol](../../artifacts/class_descriptions_protocol_2026-12-18.md), [v2 protocol](../../artifacts/class_descriptions_v2_protocol_2026-12-18.md) and [v3 protocol](../../artifacts/class_descriptions_v3_protocol_2026-12-18.md) and all their negative/exploratory results are preserved. This protocol is committed BEFORE loading official TEST arrays for the class-description study. Official TEST of `Plane`, `LSST`, `ArticularyWordRecognition`, `Handwriting` was not read by v1-v3 (validation only).

## Frozen confirmatory method

Exact v3 configuration: threshold-only binary characteristics (quantiles 0.25/0.5/0.75, both directions, no tree conjunctions), BIC complexity penalty `0.5*log(n_train)/n_train*(n_literals+1)` with `bic_multiplier=1.0`, stability weight 0.05 on 5 stratified 80% subsamples, pool 80, max 10 characteristics per class, 3 selection-stability subsamples, and continuous selected-feature logistic readout (`C=1.0`, class_weight balanced, seed 20261220). Descriptions and all baselines are fitted on the FULL official TRAIN split (all official TRAIN rows); the internal 70/30 validation split is used only for the pre-test development history and is not used for fitting in this confirmation. The official TEST is evaluated once.

Datasets (official TRAIN -> official TEST):
- `plane` (`Plane`): 105 train / 105 test, 7 classes, 1x144;
- `lsst` (`LSST`): 2459 / 2466, 14 classes, 6x36;
- `articulary_word_recognition` (`ArticularyWordRecognition`): 275 / 300, 25 classes, 9x144;
- `handwriting` (`Handwriting`): 150 / 850, 26 classes, 3x152.

Representations, baselines (full features, random selection, mRMR, class-specific selection, prototypes, shapelet), metrics and the five label-preserving transformations are unchanged from v1/v3. `scripts/run_class_description_v3_test.py` invokes the shared runner in `mode="test"`; the runner writes `frozen_splits.json` with test hashes before fitting anything.

## Predeclared primary comparison and statistics

Primary structural method: `dependency:class_description` (v3 continuous readout). Primary simple comparator: `dependency:full_features` (best simple alternative on validation macro in v1-v3; chosen without TEST). All other simple alternatives are reported descriptively; the maximum retention among all simple alternatives is also reported.

- Paired stratified bootstrap (2000 replicates, resampling objects within each true class) of the difference in balanced accuracy structural minus comparator, per dataset and for the macro mean across the four datasets (hierarchical paired bootstrap: independent within-class resampling in each dataset, then equal-weight macro average). Report 95% percentile intervals.
- Paired permutation test (2000 random per-object swaps of method predictions) two-sided p-value for the same difference, per dataset and macro. Exact McNemar p-value for accuracy difference is descriptive.
- Robustness retention: same transformations (noise, amplitude, time shift, channel dropout/dependency change where applicable); retention = transformed balanced accuracy / clean balanced accuracy; report per dataset/transform and macro mean over applicable dataset-transform conditions.

## Predeclared decisions

1. **Confirmatory superiority (E1):** macro paired difference in balanced accuracy (structural minus primary comparator) > 0 and bootstrap 95% CI lower bound > 0.
2. **Task-5 adaptation gate (E2):** all of:
   - macro balanced accuracy difference >= +2.0 pp;
   - structural method wins strictly over comparator on >= 3 of 4 datasets;
   - structural mean balanced-accuracy retention minus comparator retention >= +2.0 pp across applicable dataset-transform conditions;
   - structural mean retention > maximum mean retention among all simple alternatives.
3. Move to developing an adaptation mechanism only if both E1 and E2 hold. Otherwise preserve the negative result and do not build adaptation. No test-set tuning or post-hoc criterion changes are permitted; the exact protocol hash is recorded in `report.json`.

## Reproducibility

Wrapper: `scripts/run_class_description_v3_test.py`; shared runner: `scripts/run_class_description_study.py`; core: `beaconxai/class_descriptions_study.py`. Output directory:
`artifacts/class_description_study_v3_test_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_description_v3_test.py \
  --out artifacts/class_description_study_v3_test_2026_12_18 \
  --aeon-cache data/aeon_cache
```
