# BEACON class-description study v3: selected-feature readout (exploratory, 18 Dec 2026)

Branch: `experiment/class-descriptions`. Post-hoc exploratory follow-up to v1
(`artifacts/class_descriptions_protocol_2026-12-18.md`) and v2
(`artifacts/class_descriptions_v2_protocol_2026-12-18.md`). Both earlier
protocols/results and all BEACON-CD negatives are preserved. Official TEST
arrays are NEVER loaded; same internal validation as v1/v2, so this is
development only, not confirmatory.

## Substantive changes

The v2 exploratory ablation showed that adding tree-conjunction candidates
hurt macro description accuracy (dependency description 0.561 vs 0.577 in v1
and 0.600 with BIC-only threshold characteristics), while the BIC-scaled
complexity penalty itself improved descriptions. In v3:

1. **Threshold-only characteristic library + BIC complexity penalty.** Tree
   conjunction candidates are removed; quantile threshold characteristics
   (`0.25/0.5/0.75`, both directions), stability weight 0.05, pool 80,
   maximum 10 characteristics per class, and automatic stopping with
   `bic = 0.5*log(n_train)/n_train*(n_literals+1)` are kept.
2. **Selected-feature readout for class descriptions.** In v1/v2 the
   description classifier saw only binary firing indicators of threshold
   characteristics, discarding continuous magnitudes of the reported features.
   In v3 the description card still lists selected threshold characteristics
   per class, but the description classifier is trained on the standardised
   continuous values of the union of features referenced by those
   characteristics (logistic regression, `C=1.0`, class_weight balanced).
   This tests whether compact selected-feature descriptions are sufficient
   when the classifier uses the described features' actual values rather than
   only threshold bits.

Everything else is unchanged: four datasets/split, three representations,
full/random/mRMR/class-specific/prototype/shapelet baselines, five
label-preserving transformations, metrics and Task-5 continuation criterion.
Official TEST is not read; no adaptation mechanism is built unless the
predeclared criterion (sufficiency >= +2.0 pp and wins >= 3/4 datasets, plus
robustness retention >= +2.0 pp over best simple alternative) holds.

## Reproducibility

Wrapper: `scripts/run_class_description_v3_study.py`. Output:
`artifacts/class_description_study_v3_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_description_v3_study.py \
  --out artifacts/class_description_study_v3_2026_12_18 \
  --aeon-cache data/aeon_cache
```
