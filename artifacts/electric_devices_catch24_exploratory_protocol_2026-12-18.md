# ElectricDevices catch24 exploratory check protocol (18 Dec 2026)

Post-hoc exploratory check on UCR ElectricDevices (official TRAIN only;
**official TEST never loaded**). The single 70/30 split of the card pack
(ExtraTrees on `current12`: accuracy 0.840, balanced accuracy 0.785) is not
saturated. During prototype development a quick single-split probe showed
that Catch24 features improved ExtraTrees; because that single split was
already observed, this file records a transparent **post-hoc exploratory**
repeated-split check, not a confirmatory test.

Methods on five stratified 70/30 splits of official TRAIN
(`seed=20261219…20261223`), fixed settings inherited from v2/v3:
ExtraTrees (300 trees, `max_features="sqrt"`, `min_samples_leaf=1`,
`class_weight="balanced"`) and standardized logistic regression (`C=1.0`,
`class_weight="balanced"`) on `current12`, `catch24`, and `local_multiscale`
features; shapelets and hybrid models are excluded for runtime on 8926 rows.
Metrics: accuracy, balanced accuracy, macro-F1, worst-class recall; report
mean±std over splits and paired differences vs `current12`.

Output: `artifacts/electric_devices_catch24_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_electric_devices_feature_check.py \
  --out artifacts/electric_devices_catch24_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
