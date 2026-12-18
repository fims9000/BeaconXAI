# BEACON-R v5 external exploratory check on fresh multivariate datasets (18 Dec 2026)

Branch: `experiment/beacon-r-v5`, based on `experiment/beacon-r-v4`.
This is an **exploratory external check on internal validation only**.
Official TEST arrays of all datasets are NEVER loaded. The four BEACON-R
datasets and their burned TEST splits are not used here. Two fresh
multivariate datasets not used in the BEACON-R/class-description series are
used through their official TRAIN arrays only:

* **Cricket** (UEA): official TRAIN 108 windows, 6 channels, length 1197,
  12 classes; only `Cricket_TRAIN.ts` from the official archive is extracted
  into the local cache.
* **JapaneseVowels_eq** (equal-length variant shipped with `aeon` 1.5.0,
  derived from UEA JapaneseVowels): official TRAIN 270 windows, 12 channels,
  length 25, 9 classes.

For each dataset we run five stratified 70/30 internal splits of official
TRAIN (`seed ∈ {20261219, 20261220, 20261221, 20261222, 20261223}`), with all
feature extraction and shapelet fitting performed strictly on the training
split. No hyperparameter selection is performed; all settings are inherited
unchanged from v3/v4:

* fixed baselines: ExtraTrees and standardized logistic regression on
  `current12`, `catch24`, `local_segment`, `local_multiscale`, `shapelet`,
  `local_shapelet`;
* diagnostic ceiling: `MiniRocketClassifier(n_kernels=2000,
  class_weight="balanced")`;
* explicit/hybrid methods: `local_segment:hybrid_v3_stable`,
  `local_segment:compact_hybrid`, `local_shapelet:compact_hybrid`
  (`RandomShapeletTransform` fitted per training split:
  `n_shapelet_samples=300`, `max_shapelets=30`, `n_jobs=1`, seed = split seed);
* metrics: balanced accuracy (primary), accuracy, macro-F1, worst-class
  recall, coverage, accuracy on accepted, exact decomposition error.

No confirmatory claim is made; this checks whether the v4 signal transfers to
unseen datasets. The exploratory criterion is descriptive: a direction is
externally supported if it improves macro balanced accuracy over the matched
fixed baseline on **both** fresh datasets by at least +2.0 pp and keeps exact
additive decomposition where applicable. Negative/partial results are
preserved; no adaptation mechanism is built.

## Reproducibility

Script: `scripts/run_rule_evidence_v5_external_exploratory.py`. Output:
`artifacts/rule_evidence_v5_external_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v5_external_exploratory.py \
  --out artifacts/rule_evidence_v5_external_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
