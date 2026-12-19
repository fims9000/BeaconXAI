# Competitor baseline comparison summary (2026-12-19)

Protocol: `artifacts/competitor_baselines_2026_12_19/protocol.md` (Amendment A1 corrects the existing Wafer reference seed metadata only). Literature review: `competitor_review.md`. Exploratory, official **TRAIN only**, `official_test_arrays_read: false`; all new files are under `artifacts/competitor_baselines_2026_12_19/`.

## Scope and fairness setup

- Seeds: `[20261219, 20261220, 20261221, 20261222, 20261223]`, 12 validation cases/split (60 pairs per dataset/model combination, 180 cases total), 5 methods = 900 rows.
- Datasets/models: ElectricDevices TRAIN (`T=96`, 7 classes) with `logreg_flat` and `mlp_flat`; Wafer TRAIN (`T=152`, 2 classes) with `logreg_flat`. Official TRAIN only, loader monkeypatched to reject any split other than `train`.
- Splits: stratified 70/30 TRAIN -> tr/va; 70/30 of tr -> disjoint fit_idx (model) and donor_idx (BeaconExplainer donor bank, unseen by the model). Model val/donor accuracies match the existing model-agnostic TRAIN benchmark exactly for ElectricDevices (logreg val=0.5276, mlp val=0.6786).
- Fixed target = second-highest predicted alternative (same as `BeaconExplainer.explain` default), identical for every method on a case; verified target mismatch count = 0 across 180 cases.
- Hard cap = 5000 model input windows per case for every method, counting initial prediction, search, BEACON gates, and final `probs_after`. All 900 rows are within budget; maximum actual calls = 4516.
- Shared verification: baselines are audited with the exact `BeaconExplainer._audit_selected` gates (2 working donors, 2 held-out target donors, wrong-class donors, N=100 calibrated random-interval controls, seam/range, 5 noise repeats, delay 10%) and the same level/failure/W derivation; all methods use BEACON's interval splice operator (`taper=2`).

## Key results by dataset/model

Columns: raw = method produced a working target flip (issued card); L3+ = issued + transport on held-out donors + calibrated specificity; L4+ = L3+ + minimal + seam/range + noise; L5+ = L4+ + delay. Calls are mean/max evaluated model windows per case; seconds are mean wall time per case.

### electric_devices::logreg_flat

| Method | Raw/issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 49/60 | 20/60 (33.3%) | 16/60 (26.7%) | 0/60 | 2639/4165 | 0.100 | 16.0 | 0.692 |
| random_geometry_matched | 49/60 | 25/60 (41.7%) | 17/60 (28.3%) | 0/60 | 2721/3899 | 0.853 | 12.0 | 0.648 |
| native_guide_occlusion | 60/60 | 16/60 (26.7%) | 3/60 (5.0%) | 1/60 | 456/593 | 0.003 | 7.5 | 0.568 |
| shap_interval_donor | 58/60 | 7/60 (11.7%) | 3/60 (5.0%) | 0/60 | 897/958 | 0.006 | 8.0 | 0.550 |
| lime_interval_donor | 53/60 | 5/60 (8.3%) | 0/60 (0.0%) | 0/60 | 616/705 | 0.005 | 6.0 | 0.429 |

Gate pass rates among issued cards (paired discordance vs `beacon_fixed` below):

| Method | transport | specificity | seam | noise | delay | wrong-class any | mean random flip rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 83.7% | 57.1% | 98.0% | 89.8% | 20.4% | 38.8% | 0.115 |
| random_geometry_matched | 75.5% | 75.5% | 95.9% | 81.6% | 22.4% | 22.4% | 0.084 |
| native_guide_occlusion | 60.0% | 48.3% | 78.3% | 43.3% | 18.3% | 38.3% | 0.065 |
| shap_interval_donor | 56.9% | 34.5% | 93.1% | 43.1% | 20.7% | 56.9% | 0.069 |
| lime_interval_donor | 45.3% | 28.3% | 79.2% | 26.4% | 20.8% | 67.9% | 0.040 |

Paired comparison versus `beacon_fixed` on the same 60 pairs (discordant counts `beacon_only/method_only`):

| Method | L3+ beacon/method | L3+ discordant | L4+ beacon/method | L4+ discordant | mean calls beacon/method |
|---|---:|---:|---:|---:|---:|
| random_geometry_matched | 20/25 | 1/6 | 16/17 | 2/3 | 2639/2721 |
| native_guide_occlusion | 20/16 | 13/9 | 16/3 | 15/2 | 2639/456 |
| shap_interval_donor | 20/7 | 15/2 | 16/3 | 13/0 | 2639/897 |
| lime_interval_donor | 20/5 | 16/1 | 16/0 | 16/0 | 2639/616 |

### electric_devices::mlp_flat

| Method | Raw/issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 50/60 | 26/60 (43.3%) | 22/60 (36.7%) | 2/60 | 2605/4129 | 0.104 | 16.0 | 0.663 |
| random_geometry_matched | 50/60 | 29/60 (48.3%) | 24/60 (40.0%) | 2/60 | 2741/3935 | 0.889 | 14.0 | 0.694 |
| native_guide_occlusion | 60/60 | 20/60 (33.3%) | 1/60 (1.7%) | 0/60 | 461/545 | 0.003 | 6.0 | 0.494 |
| shap_interval_donor | 58/60 | 9/60 (15.0%) | 6/60 (10.0%) | 0/60 | 901/991 | 0.007 | 9.0 | 0.528 |
| lime_interval_donor | 53/60 | 17/60 (28.3%) | 0/60 (0.0%) | 0/60 | 613/706 | 0.005 | 6.0 | 0.551 |

Gate pass rates among issued cards (paired discordance vs `beacon_fixed` below):

| Method | transport | specificity | seam | noise | delay | wrong-class any | mean random flip rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 72.0% | 72.0% | 100.0% | 84.0% | 20.0% | 20.0% | 0.089 |
| random_geometry_matched | 70.0% | 82.0% | 100.0% | 82.0% | 16.0% | 12.0% | 0.085 |
| native_guide_occlusion | 55.0% | 63.3% | 61.7% | 43.3% | 21.7% | 25.0% | 0.083 |
| shap_interval_donor | 36.2% | 51.7% | 86.2% | 31.0% | 19.0% | 36.2% | 0.070 |
| lime_interval_donor | 49.1% | 56.6% | 47.2% | 45.3% | 20.8% | 41.5% | 0.035 |

Paired comparison versus `beacon_fixed` on the same 60 pairs (discordant counts `beacon_only/method_only`):

| Method | L3+ beacon/method | L3+ discordant | L4+ beacon/method | L4+ discordant | mean calls beacon/method |
|---|---:|---:|---:|---:|---:|
| random_geometry_matched | 26/29 | 0/3 | 22/24 | 0/2 | 2605/2741 |
| native_guide_occlusion | 26/20 | 10/4 | 22/1 | 21/0 | 2605/461 |
| shap_interval_donor | 26/9 | 20/3 | 22/6 | 17/1 | 2605/901 |
| lime_interval_donor | 26/17 | 10/1 | 22/0 | 22/0 | 2605/613 |

### wafer::logreg_flat

| Method | Raw/issued | L3+ | L4+ | L5+ | mean/max calls | mean s | median samples (issued) | median rel-L2 (issued) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 51/60 | 28/60 (46.7%) | 25/60 (41.7%) | 8/60 | 2719/4516 | 0.059 | 20.0 | 0.551 |
| random_geometry_matched | 51/60 | 28/60 (46.7%) | 24/60 (40.0%) | 10/60 | 2896/4504 | 0.231 | 20.0 | 0.527 |
| native_guide_occlusion | 60/60 | 24/60 (40.0%) | 12/60 (20.0%) | 2/60 | 575/750 | 0.004 | 16.5 | 0.498 |
| shap_interval_donor | 60/60 | 28/60 (46.7%) | 9/60 (15.0%) | 4/60 | 946/1076 | 0.006 | 24.0 | 0.520 |
| lime_interval_donor | 42/60 | 12/60 (20.0%) | 1/60 (1.7%) | 0/60 | 568/702 | 0.006 | 20.0 | 0.478 |

Gate pass rates among issued cards (paired discordance vs `beacon_fixed` below):

| Method | transport | specificity | seam | noise | delay | wrong-class any | mean random flip rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| beacon_fixed | 82.4% | 66.7% | 100.0% | 94.1% | 33.3% | 0.0% | 0.093 |
| random_geometry_matched | 72.5% | 78.4% | 100.0% | 90.2% | 35.3% | 0.0% | 0.075 |
| native_guide_occlusion | 56.7% | 73.3% | 90.0% | 45.0% | 35.0% | 0.0% | 0.071 |
| shap_interval_donor | 70.0% | 70.0% | 98.3% | 35.0% | 43.3% | 0.0% | 0.080 |
| lime_interval_donor | 42.9% | 73.8% | 73.8% | 26.2% | 38.1% | 0.0% | 0.057 |

Paired comparison versus `beacon_fixed` on the same 60 pairs (discordant counts `beacon_only/method_only`):

| Method | L3+ beacon/method | L3+ discordant | L4+ beacon/method | L4+ discordant | mean calls beacon/method |
|---|---:|---:|---:|---:|---:|
| random_geometry_matched | 28/28 | 5/5 | 25/24 | 5/4 | 2719/2896 |
| native_guide_occlusion | 28/24 | 16/12 | 25/12 | 19/6 | 2719/575 |
| shap_interval_donor | 28/28 | 13/13 | 25/9 | 22/6 | 2719/946 |
| lime_interval_donor | 28/12 | 24/8 | 25/1 | 24/0 | 2719/568 |

## Pooled totals across all 180 pairs (3 dataset/model combinations)

| Method | Raw flip | L3+ | L4+ | L5+ | max calls |
|---|---:|---:|---:|---:|---:|
| beacon_fixed | 150/180 | 74/180 (41.1%) | 63/180 (35.0%) | 10/180 | 4516 |
| random_geometry_matched | 150/180 | 82/180 (45.6%) | 65/180 (36.1%) | 12/180 | 4504 |
| native_guide_occlusion | 180/180 | 60/180 (33.3%) | 16/180 (8.9%) | 3/180 | 750 |
| shap_interval_donor | 176/180 | 44/180 (24.4%) | 18/180 (10.0%) | 4/180 | 1076 |
| lime_interval_donor | 148/180 | 34/180 (18.9%) | 1/180 (0.6%) | 0/180 | 706 |

## Selective W diagnostics (post-hoc for baselines)

W is derived from the identical shared-audit candidate fields for every audited card; `beacon_fixed` and `random_geometry_matched` use W in selection, while NG/SHAP/LIME do not. W>=1 L4+ precision and coverage use the BEACON thresholds; Top25% selects k=15 of 60 by W (unissued W=-1). Full numbers are in `report.json`.

| Combination | Method | AP(W,L3+) | AP(W,L4+) | W>=1 L4+ prec@cov | Top25% L4+ prec |
|---|---|---:|---:|---|---:|
| electric_devices::logreg_flat | beacon_fixed | 0.711 | 0.727 | 0.727 @ 36.7% | 0.733 |
| electric_devices::logreg_flat | random_geometry_matched | 0.664 | 0.630 | 0.630 @ 45.0% | 0.667 |
| electric_devices::logreg_flat | native_guide_occlusion | 0.455 | 0.429 | 0.429 @ 11.7% | 0.200 |
| electric_devices::logreg_flat | shap_interval_donor | 0.487 | 0.600 | 0.600 @ 8.3% | 0.200 |
| electric_devices::logreg_flat | lime_interval_donor | 0.387 | n/a | n/a | 0.000 |
| electric_devices::mlp_flat | beacon_fixed | 0.755 | 0.759 | 0.759 @ 48.3% | 0.667 |
| electric_devices::mlp_flat | random_geometry_matched | 0.726 | 0.727 | 0.727 @ 55.0% | 0.667 |
| electric_devices::mlp_flat | native_guide_occlusion | 0.456 | 1.000 | 1.000 @ 1.7% | 0.067 |
| electric_devices::mlp_flat | shap_interval_donor | 0.632 | 0.750 | 0.750 @ 13.3% | 0.400 |
| electric_devices::mlp_flat | lime_interval_donor | 0.530 | n/a | 0.000 @ 1.7% | 0.000 |
| wafer::logreg_flat | beacon_fixed | 0.643 | 0.641 | 0.641 @ 65.0% | 0.733 |
| wafer::logreg_flat | random_geometry_matched | 0.548 | 0.545 | 0.545 @ 73.3% | 0.667 |
| wafer::logreg_flat | native_guide_occlusion | 0.775 | 0.857 | 0.857 @ 23.3% | 0.800 |
| wafer::logreg_flat | shap_interval_donor | 0.704 | 0.900 | 0.900 @ 16.7% | 0.600 |
| wafer::logreg_flat | lime_interval_donor | 0.342 | 0.333 | 0.333 @ 5.0% | 0.067 |

## Existing all-target BEACON reference (context, not primary comparison)

- `electric_devices::logreg_flat`: source `artifacts/model_agnostic_benchmark_2026_12_19/report.json`, source seeds `[20261219, 20261220, 20261221, 20261222, 20261223]`, same seeds as this run=`True`; issued 57/60, L3+ 35/60, L4+ 30/60, L5+ 2/60, mean calls 8432. same split seeds as primary run.
- `electric_devices::mlp_flat`: source `artifacts/model_agnostic_benchmark_2026_12_19/report.json`, source seeds `[20261219, 20261220, 20261221, 20261222, 20261223]`, same seeds as this run=`True`; issued 59/60, L3+ 46/60, L4+ 42/60, L5+ 14/60, mean calls 8258. same split seeds as primary run.
- `wafer::logreg_flat`: source `artifacts/model_agnostic_wafer_2026_12_19/report.json`, source seeds `[20261321, 20261322, 20261323, 20261324, 20261325]`, same seeds as this run=`False`; issued 53/60, L3+ 35/60, L4+ 35/60, L5+ 20/60, mean calls 2680. different split seeds from primary run; context only, not paired/comparable.

## Honest negative result: random geometry-matched selection

`random_geometry_matched` uses the identical BEACON mask grid, working donors, two-stage working-donor search, verification gates, and `ranked_cal` selector, but audits a uniformly random subset of up to 25 working-success masks (subject to the 5000 budget) instead of BEACON's top-25 by minimum working-donor margin. It performs at least as well as `beacon_fixed` on verified L3+/L4+ in ElectricDevices (logreg 25 vs 20 L3+, 17 vs 16 L4+; mlp 29 vs 26 L3+, 24 vs 22 L4+) and is comparable on Wafer (28 vs 28 L3+, 24 vs 25 L4+, 10 vs 8 L5+), using similar actual calls (~2.7k-2.9k vs ~2.6k-2.7k mean). Paired discordance is mixed. Under this fixed-target protocol, BEACON's margin-based top-25 pre-ranking is not shown to beat random candidate selection once the same gates/selector are applied; the verified-card gain comes from the gate/audit pipeline, not demonstrably from margin ranking. This is an exploratory result on reused TRAIN splits, but it is a direct fairness ablation that the paper should disclose or fix (e.g., diversity-aware candidate auditing).

## External baseline proxies: what raw validity hides

- Native-Guide-style occlusion and SHAP/LIME donor splices achieve high raw flip/issued rates (NG 180/180, SHAP 176/180, LIME 148/180) with shorter raw intervals on ElectricDevices (median 6-9 samples vs 16 for BEACON) and mixed intervals on Wafer (NG 16.5, SHAP 24, LIME 20 vs 20 for BEACON), and often lower proximity, but their cards are rarely portable: pooled L4+ is NG 16/180 (8.9%), SHAP 18/180 (10.0%), LIME 1/180 (0.6%), versus BEACON fixed 63/180 (35.0%) and random matched 65/180 (36.1%). Pooled L3+ is BEACON 74/180 (41.1%), random matched 82/180 (45.6%), NG 60/180 (33.3%), SHAP 44/180 (24.4%), LIME 34/180 (18.9%).
- The main gate failures for NG/SHAP/LIME are transport to held-out donors and noise stability (plus seam for LIME and wrong-class donors for SHAP on ElectricDevices). Raw validity alone would make these proxies look competitive; BEACON's L3+/L4+ gates expose fragility.
- These are proxies, not official Native Guide/DiscoX/CoMTE/FastPACE implementations. All use BEACON's taper-2 splice operator and fixed target; proximity/sparsity numbers are therefore internal comparisons, not published-protocol numbers.

## What is truly comparable / what remains hard to reproduce

- **Directly comparable in this harness:** all five methods on the same fitted model instance, same validation windows, same donor bank unseen by the model, same fixed target, same hard 5000-window cap, same verification gates and same interval operator. In particular the `random_geometry_matched` ablation is a clean matched comparison of BEACON's candidate ranking under identical gates.
- **Proxies only:** `native_guide_occlusion` (occlusion saliency instead of CAM/gradients; no DBA), `shap_interval_donor` (existing BEACON interval Shapley map with 512 calls), `lime_interval_donor` (raw tabular LIME with 256 samples, not LIMESegment segmentation).
- **Hard to reproduce here:** official Native Guide (CAM/DBA, deep model weights), DiscoX (matrix profile/stumpy over concatenated target-class corpus), CoMTE (multivariate channel subset search; univariate datasets collapse it to whole-series NUN replacement), FastPACE/Multi-SpaCE (torch/TF, trained autoencoder IOS, population/planner settings requiring thousands of classifier calls; repo notes and `native_fastpace_meter.py` show `cf_max_plan_calls` is not a model-query count and earlier pinned-upstream pilots were adapted settings, not publication SOTA).

## Limitations

- Official TRAIN only; 5 split seeds reuse the same TRAIN pool, so results are exploratory and not confirmatory. No TEST arrays touched.
- Primary target is fixed to the second-highest alternative; all-target BEACON (`explain_best_target`) is reported only as existing reference (ElectricDevices same seeds; Wafer reference has different seeds and is context-only).
- Single-candidate audit for NG/SHAP/LIME baselines; random matched audits up to 25 candidates like BEACON. BEACON fixed also refuses when no interval flips both working donors; this is why its raw issued rate is lower than NG/SHAP.
- Baselines use BEACON's taper-2 donor splice operator and fixed length/geometry conventions, not each competitor's native operator. LIME with 256 samples is budget-limited, not LIME's 5000-sample default; SHAP map has 12 segments and 512 calls.
- Wall times are for this CPU/sklearn setup and not directly comparable to GPU/deep-model competitor runtimes.

## Recommendation for the paper's main comparison

1. **Do not claim superiority of BEACON's margin-ranked search over random geometry-matched candidate selection.** The matched ablation shows equal or slightly better verified rates for random selection under identical gates and budget. Reframe the contribution around (i) the verified card gate hierarchy (transport, calibrated specificity, seam/noise, delay), (ii) selective W coverage/precision, and (iii) all-target verified coverage at higher cost; or upgrade candidate ranking/auditing (e.g., diversify audited candidates across lengths/positions and include gate-aware pre-ranking) and rerun.
2. **Use the equal-budget TRAIN harness as the main empirical table:** report raw validity separately from L3+/L4+/L5+, gate pass rates, sparsity/proximity, actual model calls and wall time for BEACON fixed, random geometry-matched, Native-Guide-style occlusion, SHAP interval, and LIME interval baselines. Highlight that raw-valid NG/SHAP/LIME cards mostly fail transport/noise specificity when audited, while explicitly labelling them as reproducible proxies rather than official implementations.
3. **Keep official FastPACE/Multi-SpaCE/DiscoX out of a claimed SOTA win unless actually run with metered classifier queries.** Cite their access/budget assumptions and the repo's earlier FastPACE/MultiSubSpaCE pilot caveats; if possible, run one official competitor on a small TRAIN subset with exact online query metering and report it as a separate budget-unmatched or adapted-setting result.
4. **Disclose the random-matched ablation and the fixed-target limitation in the paper**, and consider adding a diversity-preserving candidate audit or target-selection equal-budget comparison before confirmatory claims.

