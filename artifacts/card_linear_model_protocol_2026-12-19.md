# Linear-model counterfactual card audit protocol (19 Dec 2026)

Motivation: tree/convolutional models and prototype donors did not increase
strict card yield under stabilized 30-draw specificity controls. This tests a
smoother decision surface candidate: regularized logistic regression on the
same 12 window features (`current12`) and on Catch24 features, with the same
BEACON mask search (10 bins, 175 masks, taper 2) and stabilized 30-draw
specificity controls.

Only official TRAIN ElectricDevices; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

Setup:
- same 5 stratified 70/30 TRAIN splits (`seeds=20261219…20261223`), 12
  validation cases/split, 10 bins, 175 masks, 2 working + 2 held-out target
  donors from each model's own model-correct target pool, wrong-class donors
  from model-correct pools; target `B` = second-highest predicted alternative
  for the audited model (standard card-pair definition, so pairs share
  validation objects but targets may differ across models);
- models:
  - `current12_lr`: StandardScaler + LogisticRegression(C=1, max_iter=5000,
    class_weight="balanced", random_state=20261219) on the 12 window features;
  - `catch24_lr`: same logistic pipeline on Catch24 features (Catch22 +
    mean/std; matches the prior feature check, `data/...`);
  - reference for context: existing `current12:ExtraTrees` stabilized
    interval30 result on the same splits (`original_first_fit` 1/60,
    `original_ranked` 2/60, oracle 2/60), not re-run here;
- full audit of all working-success candidates: held-out transport, wrong-class
  donors, minimality, seam q99/range, noise (5 seeds), delay unchanged/
  equivariant, and stabilized 30-draw specificity controls for both bin-grid
  and matched interval-length families; endpoints `strong_bin30`,
  `strong_interval30`, `strong_dual30`; selectors `first_fit`, `ranked` per
  endpoint, local oracle; report issued/strong counts, candidate tiers,
  delay modes and paired bootstrap 95% CI vs reference ET counts (2000 pair
  resamples, seed 20261219). Also report model validation accuracy/BA on the
  five 70/30 splits.

Output: `artifacts/card_linear_model_ablation_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_linear_model_ablation.py \
  --out artifacts/card_linear_model_ablation_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
