# Donor-isolated BeaconExplainer protocol (19 Dec 2026)

Motivation (red-team finding): in the v1 benchmark, "held-out" transport donors
came from the same internal train split used to fit the model, so transport
tested recognition of memorized donor windows rather than generalization to
unseen subjects. This protocol separates model fitting from the donor bank.

Status: exploratory development on official TRAIN ElectricDevices only;
official TEST arrays are never loaded. This is a protocol/mechanism audit, not
confirmatory evidence; no thresholds are changed relative to the v1
all-target benchmark.

## Split

For each of the 5 frozen split seeds `20261219..20261223`:

1. Stratified 70/30 split of official TRAIN gives internal `tr` and `va`
   (same as v1; 12 validation cases chosen by
   `audit._select_cases(va, y, 7, limit=12)`).
2. Stratified 70/30 split of `tr` (seed `split_seed + 1`) gives:
   - `fit_idx` (70% of `tr`, ~49% of official TRAIN): model fit only;
   - `donor_idx` (30% of `tr`, ~21% of official TRAIN): donor bank and
     calibration statistics passed to `BeaconExplainer`, never seen by the
     model during fitting.
3. `va` remains unseen by the model and is used only for evaluation.

## Model and explainer

- Model: `FeatureExtraTrees(300, seed=20261219)` (12 window features) fitted
  on `fit_idx` only.
- `BeaconExplainer(model, windows[donor_idx], y[donor_idx], classes=classes,
  config=...)`; model training windows and donor bank are disjoint.
- Frozen primary config: lengths `(5, 7, 9, 12, 16, 20, 24)`, budget 25,
  `n_random=100`, specificity threshold 0.10, selector `ranked_cal`,
  `max_intervals=1`, per-pair seed `split_seed + validation_position`.
- `explain_best_target` (all alternative target classes, ranked by L0–L5 then
  working confidence W then target probability).
- Report issued rate, L0–L5 distribution, mean level, strong_except_delay,
  strong_with_delay, selective precision/coverage/recall at W thresholds
  {0.5, 0.75, 1.0}, AP of W for L4+ strength, model calls and wall time.
  Also report model accuracy on donor pool and validation set, number of
  correctly predicted target donors used, and full gate pass rates.

Secondary (same run if runtime allows): extended odd lengths
{3,5,...,31} as a prespecified secondary comparison, with the same
donor-isolated setup.

Output: `artifacts/donor_isolated_benchmark_2026_12_19/`.
