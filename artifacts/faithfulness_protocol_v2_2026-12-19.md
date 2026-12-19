# Faithfulness protocol v2: BEACON interval Shapley attribution (19 Dec 2026)

Status: exploratory development benchmark on official TRAIN ElectricDevices
only; official TEST arrays are never loaded. Same cases/model/metrics as the
frozen v1 protocol (`faithfulness_protocol_2026-12-19.md`). v1 is archived as
a negative result: single-segment occlusion was significantly worse than
KernelSHAP/LIME on deletion AUC and stability. This v2 changes the *mechanism*
(not thresholds/metrics): BEACON's interval map becomes a coalition-replacement
Shapley estimator on the same 12-segment gate space, with the same 512-window
budget as the primary baselines. Because Shapley values are the same target
that KernelSHAP approximates, parity with SHAP is expected; BEACON's distinct
contribution is the verified executable card, calibrated specificity and
selective risk, not a new Shapley objective. Cases were reused from v1 and
the design was informed by v1 diagnostics, so all results are post-hoc
exploratory and require fresh-data validation.

## Fixed setup (inherited from v1)

- ElectricDevices official TRAIN, internal 70/30 split seed 20261219,
  `FeatureExtraTrees(300, seed=20261219)` on the 12 window features.
- 12 validation cases from `audit._select_cases(val_idx, y, 7, limit=12)`.
- K = 12 contiguous segments of 8 samples; background = per-position mean of
  the model's internal TRAIN windows; scalar score = predicted-class one-vs-rest
  margin; gates in `[0,1]^12` blend segment between background (0) and query
  window (1).
- Evaluation deletion/insertion/comprehensiveness@3/sufficiency@3 and
  stability (Gaussian noise std 0.10*train_std, fixed target class, same
  sampler seed before/after noise) exactly as v1. Evaluation gates are
  identical for all methods and excluded from explanation cost.

## Methods

1. `beacon_shapley_512` (primary BEACON): stratified weighted least-squares
   Shapley regression over the 12 segment gates, total 512 model input windows
   (2 endpoints + 510 interior coalitions); coalition sizes sampled in
   proportion to total Shapley kernel weight with per-size sampling weights
   `total_weight_size / n_size`, efficiency constraint enforced, RNG seed
   `20261219 + validation_position`. Implementation:
   `beaconxai.attribution.segment_shapley_attribution` via
   `BeaconExplainer.explain_segments(method="shapley", budget=512)`.
2. `beacon_occlusion` (cheap reference): single-segment occlusion, 14 windows.
3. `shap_kernel_512` / `shap_kernel_4096` (`shap 0.51.0`): KernelSHAP on the
   same gates, `np.random.seed(20261219 + validation_position)` before call.
4. `lime_tabular_512` / `lime_tabular_4096` (`lime 0.2.0.1`): LIME regression
   on the same gates, 200 Bernoulli(0.5) gate rows from
   `default_rng(20261219)`, same seed before call.

## Primary comparisons

Paired mean difference `beacon_shapley_512 - baseline` for deletion AUC
(lower better; difference ≤ 0 favors BEACON or parity), insertion AUC
(higher better; ≥ 0 favors BEACON or parity), comprehensiveness@3, sufficiency@3,
and stability Spearman, with paired bootstrap 2000-resample 95% CIs and
two-sided Wilcoxon p-values. Secondary comparisons versus 4096-budget baselines
and reference occlusion. 12 cases are underpowered; no multiplicity
adjustment; all secondary results exploratory.

Output: `artifacts/faithfulness_benchmark_v2_2026_12_19/`.
