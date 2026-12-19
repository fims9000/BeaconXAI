# Faithfulness protocol: BEACON interval attribution vs KernelSHAP and LIME (19 Dec 2026)

Status: exploratory development benchmark on official TRAIN only. Official TEST
arrays are never loaded. This protocol is frozen before the full 12-case run.
One validation window was used earlier only as an interface smoke test for
`shap`/`lime`; it is included in the benchmark, so results are disclosed as
post-hoc exploratory, not confirmatory.

## Data and model

- Dataset: ElectricDevices official TRAIN (shape 8926 x 96 x 1, 7 classes).
- Internal stratified 70/30 split, seed 20261219 (`train_idx` / `val_idx`).
- Model: `FeatureExtraTrees(300, seed=20261219)` from
  `scripts/build_counterfactual_card.py` (ExtraTrees on the existing 12
  window features); fitted on the 70% internal train split only.
- Cases: the 12 validation cases returned by
  `scripts.run_counterfactual_card_audit._select_cases(val_idx, y, 7, limit=12)`.

## Common feature space and masking operator

- K = 12 contiguous time segments of 8 samples each (edges 0, 8, ..., 96).
- Background window: per-position, per-channel mean of the internal TRAIN
  windows `train_idx`.
- A gate vector `g in [0,1]^12` blends each segment linearly between the
  background (0) and the query window (1):
  `window_g[t] = baseline[t] + g_k * (x[t] - baseline[t])` for t in segment k.
- Scalar model output: predicted-class margin
  `f = p_pred - max_{c != pred} p_c` of the original window's predicted class
  (for stability perturbation the predicted class is fixed to the original
  predicted class).
- Segment attribution methods all score this same gate function:
  1. **BEACON occlusion** (`beacon_occlusion`): `BeaconExplainer.explain_segments`
     with `n_segments=12`, background mean of its TRAIN donor bank
     (the same internal train split). Signed score for segment k is
     `f(original) - f(segment k replaced by background)`; all 14 windows are
     evaluated in one batched model call. Unique BEACON output: verified
     executable counterfactual cards are evaluated separately in the v1
     benchmark; faithfulness here tests the attribution map.
  2. **KernelSHAP** (`shap_kernel_512`, `shap 0.51.0`): `shap.KernelExplainer`
     on the 12 gate features with background matrix `zeros(1,12)` and instance
     `ones(1,12)`, `nsamples=512`. Attribution = SHAP values for the scalar
     margin; positive supports the predicted class.
  3. **LIME** (`lime_tabular_512`, `lime 0.2.0.1`): `LimeTabularExplainer`
     with 200 binary gate rows drawn by `numpy.random.default_rng(20261219)`
     (Bernoulli 0.5), `mode="regression"`, `discretize_continuous=False`,
     `num_samples=512`, `num_features=12`; explanation weights at the
     all-ones gate vector on the same scalar margin (LIME label-1 weights).
- Secondary high-budget controls: KernelSHAP and LIME with `nsamples=4096`
  (the extra budget is given only to baselines). Sampler seeds are fixed per
  case (`20261219 + validation_position` for original; same seed before and
  after noise for stability) and NumPy global RNG is seeded before each
  LIME/KernelSHAP call.

## Faithfulness metrics (evaluation calls are identical for every method and
not counted in explanation cost)

Ranking per method = segments sorted by signed attribution descending
(ties by segment index). For a ranking and m=0..12:

- **Deletion:** start from all-ones gates and set the first m ranked segments
  to 0. Curve normalized by `f(original) - f(background)` when this
  denominator is > 1e-9. `deletion_auc` = mean over m=0..12 (lower is better).
  `comprehensiveness@3` = normalized score drop after deleting the top 3
  segments (`1 - curve[3]`, higher is better).
- **Insertion:** start from all-zeros gates and set the first m ranked
  segments to 1. `insertion_auc` = mean over m=0..12 (higher is better).
  `sufficiency@3` = normalized score after inserting the top 3 segments
  (higher is better).
- **Stability:** add Gaussian noise with std `0.10 * train_std` per channel
  (seed `20261219 + 1000 + validation_position`), rerun each method with fixed
  target class, report Spearman correlation between original and noisy signed
  attribution vectors (higher is better; 0 for constant vectors if undefined
  is excluded).
- **Cost:** explanation model input windows evaluated and wall-clock seconds
  per attribution; BEACON's 14 windows vs 512/4096 for baselines.

## Primary comparisons and inference

- Primary: paired mean difference BEACON - KernelSHAP_512 and BEACON - LIME_512
  for deletion AUC (expected negative: BEACON deletes more faithfully),
  insertion AUC (expected positive), comprehensiveness@3 (positive),
  sufficiency@3 (positive), stability Spearman (positive).
- Report per-method means/std, paired bootstrap 2000-resample 95% CI of mean
  differences (seed 20261219), and two-sided Wilcoxon signed-rank p-values.
  With 12 cases these are exploratory and underpowered; no multiplicity
  adjustment, all secondary results labeled exploratory.
- Also report paired comparisons against high-budget SHAP/LIME 4096 to test
  whether extra baseline budget closes any gap.

## Output

`artifacts/faithfulness_benchmark_2026_12_19/report.json` and `report.md`.
"""
