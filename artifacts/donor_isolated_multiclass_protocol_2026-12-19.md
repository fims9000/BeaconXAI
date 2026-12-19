# Donor-isolated development extension: LargeKitchenAppliances / RefrigerationDevices / ScreenType (19 Dec 2026)

Extension of `donor_isolated_protocol_2026-12-19.md` (same split, model,
explainer config, metrics; no thresholds changed) to three UCR TRAIN-only
datasets previously used only in the v1 non-isolated benchmark:

- LargeKitchenAppliances (3 classes, 375 official TRAIN windows; seeds
  20261274..20261278);
- RefrigerationDevices (3 classes, 375 windows; seeds 20261259..20261263);
- ScreenType (3 classes, 375 windows; seeds 20261284..20261288).

For each seed: stratified 70/30 internal split gives `tr`/`va`; stratified
70/30 of `tr` gives `fit_idx` (model) and `donor_idx` (BeaconExplainer donor
bank, disjoint from model fit); 12 validation cases via
`audit._select_cases`. Model `FeatureExtraTrees(300)` on the 12 window
features; BeaconConfig lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100,
specificity threshold 0.10, selector ranked_cal, max_intervals 1;
`explain_best_target`. Report L0–L5, issued, strong_except_delay,
strong_with_delay, selective precision/coverage/recall at W thresholds
{0.5,0.75,1.0} for L4+ and (post-hoc secondary) L3+ = transport+specificity,
AP, model calls, donor/validation accuracy, runtime. Official TEST never
loaded; exploratory, not confirmatory; datasets are not fresh (used in v1).

Output: `artifacts/donor_isolated_benchmark_2026_12_19/<dataset>/`.
