# BEACON class-description study v2: conjunction characteristics and BIC complexity (exploratory, 18 Dec 2026)

Branch: `experiment/class-descriptions`. Follow-up to the frozen internal
validation study `artifacts/class_descriptions_protocol_2026-12-18.md`.
Previous results and protocols are preserved. Official TEST arrays are NEVER
loaded. Because the same internal validation was used in the first study, this
is post-hoc exploratory development, not a confirmatory test.

## What is changed and why

The first study showed compact descriptions were too weak: univariate
threshold characteristics selected only ~1-2.5 characteristics per class and
were unstable (selection Jaccard 0.12-0.72); the best structural description
scored 0.577 macro balanced accuracy vs 0.678 for full dependency features.
Two substantive description-model changes are tested:

1. **Conjunctive characteristics from shallow class-vs-rest trees.** Candidate
   library now also includes positive root-to-leaf conjunction paths
   (`DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, seed=20261220)`)
   for every class, in addition to quantile threshold predicates. Each
   characteristic may contain multiple feature thresholds (a structural rule)
   and its complexity counts literals.
2. **BIC-scaled complexity penalty.** The fixed per-characteristic penalty
   `lambda_cost=0.03` is replaced for descriptions by
   `bic = 0.5 * log(n_train) / n_train * (n_literals + 1)` per selected
   characteristic (`bic_multiplier=1.0`), so description size adapts
   automatically to the training sample size and rule complexity rather than
   a constant tuned on small samples. `stability_weight=0.05` and subsample
   stability on 5 stratified 80% subsamples stay unchanged. Maximum
   characteristics per class is 10, pool size 80; selection still stops when
   the penalized objective stops improving and one characteristic cannot reuse
   a feature already used by an earlier selected characteristic in the class.

Everything else is unchanged from the frozen first study: the same four fresh
datasets (`Plane`, `LSST`, `ArticularyWordRecognition`, `Handwriting`),
official-TRAIN-only stratified 70/30 split (`seed=20261220`), three
representations, statistical/random/mRMR/class-specific/prototype/shapelet
baselines, five label-preserving transformations, metrics and the predeclared
Task-5 continuation criterion (structural description must have >= +2.0 pp
macro balanced accuracy over the best simple alternative and win at least 3/4
datasets, and >= +2.0 pp macro robustness retention advantage over that same
best simple alternative; best simple alternative is defined by macro clean
balanced accuracy). Official TEST is not used and no adaptation mechanism is
built unless both conditions hold.

## Reproducibility

Runner wrapper: `scripts/run_class_description_v2_study.py` (calls the shared
study runner with the v2 description configuration). Core:
`beaconxai/class_descriptions_study.py`. Output directory:
`artifacts/class_description_study_v2_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_description_v2_study.py \
  --out artifacts/class_description_study_v2_2026_12_18 \
  --aeon-cache data/aeon_cache
```
