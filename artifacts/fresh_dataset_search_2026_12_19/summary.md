# Fresh unburned dataset search: summary (19 Dec 2026)

Protocol: `artifacts/fresh_dataset_search_2026_12_19/protocol.md`.
Script: `artifacts/fresh_dataset_search_2026_12_19/run_fresh_screen.py`;
analysis: `artifacts/fresh_dataset_search_2026_12_19/analyze_fresh_search.py`.
Machine-readable report: `artifacts/fresh_dataset_search_2026_12_19/report.json`.

Official TRAIN only (`load_classification(..., split="train")`); the official
TEST split was never requested or loaded (`official_test_arrays_read: false`;
any TEST files in the aeon cache are unread download side effects).
Every card was produced by `explain_best_target(..., selection="working")`,
so target choice uses only working-donor evidence observable before held-out
verification. Existing repository files were not modified.

## Candidate list and unburned check

Public metadata from `aeon.datasets.get_dataset_meta_data()` (timeseriesclassification.com)
was filtered to TrainSize >= 200, 60 <= Length <= 1200, 2 <= NumberClasses <= 6,
and public TestSize/NumberClasses >= 20. Whole-name case-insensitive grep across
all repository text/code/JSON files (excluding `.venv`, `.git`) returned zero
mentions for every shortlisted dataset below; none appears in `artifacts/burned_tests.md`
or in any report with `official_test_arrays_read: true`.

| Dataset | Train | Public Test | Test/class | T | K | C | Tier | Rationale |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Computers | 250 | 250 | 125.0 | 720 | 2 | 1 | primary | UCR DEVICE family like ScreenType/LargeKitchen; fresh binary T=720. |
| ElectricDeviceDetection | 623 | 3767 | 1883.5 | 256 | 2 | 1 | primary | Device sensor binary T=256; ample public test; distinct from killed ElectricDevices. |
| StarLightCurves | 1000 | 8236 | 2745.3 | 1024 | 3 | 1 | primary | Large train/public test, 3-class T=1024 sensor. |
| Yoga | 300 | 3000 | 1500.0 | 426 | 2 | 1 | primary | Binary image outlines T=426, large public test. |
| Earthquakes | 322 | 139 | 69.5 | 512 | 2 | 1 | primary | Binary sensor T=512, public test >=20/class. |
| ChlorineConcentration | 467 | 3840 | 1280.0 | 166 | 3 | 1 | primary | 3-class simulated T=166, large public test. |
| SyntheticControl | 300 | 300 | 50.0 | 60 | 6 | 1 | primary | 6-class simulated T=60, 300/300 public train/test; 5 alternative targets. |
| SharePriceIncrease | 965 | 965 | 482.5 | 60 | 2 | 1 | primary | Binary financial T=60, large train/test. |
| Blink | 500 | 450 | 225.0 | 510 | 2 | 4 | secondary | 4-channel EEG binary T=510. |
| MixedShapes | 500 | 2425 | 485.0 | 1024 | 5 | 1 | secondary | 5-class image T=1024 (not available in aeon 1.5 download list). |
| MiddlePhalanxOutlineCorrect | 600 | 291 | 145.5 | 80 | 2 | 1 | secondary | Fresh bone-age task T=80 (related image family to used PPOC/PPAG, disclosed). |
| DistalPhalanxOutlineCorrect | 600 | 276 | 138.0 | 80 | 2 | 1 | secondary | Fresh bone-age task T=80 (related family, disclosed). |
| MiddlePhalanxOutlineAgeGroup | 400 | 154 | 51.3 | 80 | 3 | 1 | secondary | Fresh 3-class bone-age task T=80 (related family, disclosed). |
| ProximalPhalanxTW | 400 | 205 | 34.2 | 80 | 6 | 1 | secondary | Fresh 6-class bone-age task T=80 (related family, disclosed). |

Metadata-excluded examples: HandOutlines (T=2709), InlineSkate (train 100, 7 classes, T=1882),
ItalyPowerDemand (train 67, T=24), Sleep (train 478785), EMOPain (public test/class 16.7),
FaceDetection/MindReading (144/204 channels), Heartbeat/SelfRegulationSCP1/2 (used/burned).
MixedShapes metadata had no aeon 1.5 Zenodo download entry; not screened.

## 1-seed screens (donor-isolated TRAIN, 12 validation cases/block)

| Dataset | Model | Config | n | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ cov, prec | Top25% L3+ | Seed-strat top25 L3+ | AP L4+ | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| computers | extra_trees_current12 | short7_b25 | 12 | 0.760 | 8/12 (66.7%) | 4/12 (33.3%) | 3/12 (25.0%) | 0/12 (0.0%) | 7/12 (58.3%), 57.1% | 1/3 (33.3%) | 1/3 (33.3%) | 0.42857142857142855 | 6868 | 0.60 |
| computers | logreg_flat | short7_b25 | 12 | 0.467 | 7/12 (58.3%) | 5/12 (41.7%) | 5/12 (41.7%) | 1/12 (8.3%) | 7/12 (58.3%), 71.4% | 3/3 (100.0%) | 3/3 (100.0%) | 0.7142857142857143 | 6467 | 0.13 |
| computers | mlp_flat | short7_b25 | 12 | 0.440 | 8/12 (66.7%) | 5/12 (41.7%) | 4/12 (33.3%) | 3/12 (25.0%) | 7/12 (58.3%), 57.1% | 2/3 (66.7%) | 2/3 (66.7%) | 0.5714285714285714 | 6240 | 0.12 |
| computers | extra_trees_current12 | adaptive6_b25 | 12 | 0.760 | 11/12 (91.7%) | 3/12 (25.0%) | 3/12 (25.0%) | 0/12 (0.0%) | 6/12 (50.0%), 50.0% | 0/3 (0.0%) | 0/3 (0.0%) | 0.5 | 6566 | 0.61 |
| computers | extra_trees_current12 | mixed_b25 | 12 | 0.760 | 11/12 (91.7%) | 4/12 (33.3%) | 4/12 (33.3%) | 0/12 (0.0%) | 7/12 (58.3%), 57.1% | 1/3 (33.3%) | 1/3 (33.3%) | 0.5714285714285714 | 12293 | 0.76 |
| computers | logreg_flat | adaptive6_b25 | 12 | 0.467 | 9/12 (75.0%) | 2/12 (16.7%) | 2/12 (16.7%) | 1/12 (8.3%) | 5/12 (41.7%), 40.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.4 | 5870 | 0.10 |
| computers | logreg_flat | mixed_b25 | 12 | 0.467 | 9/12 (75.0%) | 3/12 (25.0%) | 2/12 (16.7%) | 0/12 (0.0%) | 4/12 (33.3%), 50.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.5 | 11461 | 0.18 |
| computers | mlp_flat | adaptive6_b25 | 12 | 0.440 | 11/12 (91.7%) | 5/12 (41.7%) | 5/12 (41.7%) | 4/12 (33.3%) | 7/12 (58.3%), 71.4% | 2/3 (66.7%) | 2/3 (66.7%) | 0.7142857142857143 | 6154 | 0.12 |
| computers | mlp_flat | mixed_b25 | 12 | 0.440 | 11/12 (91.7%) | 5/12 (41.7%) | 5/12 (41.7%) | 4/12 (33.3%) | 7/12 (58.3%), 71.4% | 2/3 (66.7%) | 2/3 (66.7%) | 0.7142857142857143 | 11500 | 0.20 |
| electric_device_detection | extra_trees_current12 | short7_b25 | 12 | 0.957 | 3/12 (25.0%) | 2/12 (16.7%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 2/3 (66.7%) | 2/3 (66.7%) | n/a | 2121 | 0.23 |
| electric_device_detection | logreg_flat | short7_b25 | 12 | 0.899 | 12/12 (100.0%) | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 2/12 (16.7%), 0.0% | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 3810 | 0.07 |
| electric_device_detection | mlp_flat | short7_b25 | 12 | 0.931 | 2/12 (16.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%), 100.0% | 1/3 (33.3%) | 1/3 (33.3%) | 1.0 | 1968 | 0.03 |
| star_light_curves | extra_trees_current12 | short7_b25 | 12 | 0.963 | 2/12 (16.7%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 14888 | 0.84 |
| star_light_curves | logreg_flat | short7_b25 | 12 | 0.900 | 2/12 (16.7%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 14463 | 0.27 |
| star_light_curves | mlp_flat | short7_b25 | 12 | 0.833 | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 14167 | 0.29 |
| yoga | extra_trees_current12 | short7_b25 | 12 | 0.856 | 11/12 (91.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 2/3 (66.7%) | 2/3 (66.7%) | n/a | 7105 | 0.64 |
| yoga | logreg_flat | short7_b25 | 12 | 0.656 | 8/12 (66.7%) | 2/12 (16.7%) | 0/12 (0.0%) | 0/12 (0.0%) | 1/12 (8.3%), 0.0% | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 4950 | 0.10 |
| yoga | mlp_flat | short7_b25 | 12 | 0.656 | 2/12 (16.7%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 3127 | 0.06 |
| earthquakes | extra_trees_current12 | short7_b25 | 12 | 0.814 | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 3500 | 0.18 |
| earthquakes | logreg_flat | short7_b25 | 12 | 0.804 | 2/12 (16.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 2/12 (16.7%), 50.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.5 | 4257 | 0.08 |
| earthquakes | mlp_flat | short7_b25 | 12 | 0.670 | 3/12 (25.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%), 100.0% | 1/3 (33.3%) | 1/3 (33.3%) | 1.0 | 4415 | 0.10 |
| chlorine_concentration | extra_trees_current12 | short7_b25 | 12 | 0.589 | 10/12 (83.3%) | 3/12 (25.0%) | 1/12 (8.3%) | 0/12 (0.0%) | 4/12 (33.3%), 25.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.25 | 4530 | 0.69 |
| chlorine_concentration | logreg_flat | short7_b25 | 12 | 0.730 | 10/12 (83.3%) | 4/12 (33.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 3/12 (25.0%), 0.0% | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 4972 | 0.09 |
| chlorine_concentration | mlp_flat | short7_b25 | 12 | 0.518 | 7/12 (58.3%) | 2/12 (16.7%) | 2/12 (16.7%) | 1/12 (8.3%) | 2/12 (16.7%), 100.0% | 2/3 (66.7%) | 2/3 (66.7%) | 1.0 | 3764 | 0.07 |
| synthetic_control | extra_trees_current12 | short7_b25 | 12 | 0.522 | 5/12 (41.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 1/12 (8.3%) | 4/12 (33.3%), 50.0% | 2/3 (66.7%) | 2/3 (66.7%) | 0.5 | 2865 | 0.97 |
| synthetic_control | logreg_flat | short7_b25 | 12 | 0.867 | 11/12 (91.7%) | 7/12 (58.3%) | 7/12 (58.3%) | 2/12 (16.7%) | 10/12 (83.3%), 70.0% | 3/3 (100.0%) | 3/3 (100.0%) | 0.7 | 4171 | 0.19 |
| synthetic_control | mlp_flat | short7_b25 | 12 | 0.533 | 11/12 (91.7%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 7/12 (58.3%), 14.3% | 0/3 (0.0%) | 0/3 (0.0%) | 0.14285714285714285 | 4248 | 0.20 |
| synthetic_control | logreg_flat | adaptive6_b25 | 12 | 0.867 | 11/12 (91.7%) | 8/12 (66.7%) | 8/12 (66.7%) | 1/12 (8.3%) | 11/12 (91.7%), 72.7% | 3/3 (100.0%) | 3/3 (100.0%) | 0.7272727272727273 | 3961 | 0.18 |
| synthetic_control | logreg_flat | mixed_b25 | 12 | 0.867 | 11/12 (91.7%) | 8/12 (66.7%) | 8/12 (66.7%) | 1/12 (8.3%) | 11/12 (91.7%), 72.7% | 3/3 (100.0%) | 3/3 (100.0%) | 0.7272727272727273 | 6282 | 0.24 |
| synthetic_control | logreg_flat | short7_b50 | 12 | 0.867 | 11/12 (91.7%) | 7/12 (58.3%) | 7/12 (58.3%) | 2/12 (16.7%) | 10/12 (83.3%), 70.0% | 3/3 (100.0%) | 3/3 (100.0%) | 0.7 | 4856 | 0.25 |
| share_price_increase | extra_trees_current12 | short7_b25 | 12 | 0.683 | 6/12 (50.0%) | 2/12 (16.7%) | 2/12 (16.7%) | 0/12 (0.0%) | 3/12 (25.0%), 66.7% | 2/3 (66.7%) | 2/3 (66.7%) | 0.6666666666666666 | 812 | 0.29 |
| share_price_increase | logreg_flat | short7_b25 | 12 | 0.638 | 5/12 (41.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 5/12 (41.7%), 40.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.4 | 772 | 0.04 |
| share_price_increase | mlp_flat | short7_b25 | 12 | 0.697 | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 299 | 0.00 |
| middle_phalanx_outline_correct | extra_trees_current12 | short7_b25 | 12 | 0.778 | 10/12 (83.3%) | 5/12 (41.7%) | 4/12 (33.3%) | 1/12 (8.3%) | 5/12 (41.7%), 80.0% | 2/3 (66.7%) | 2/3 (66.7%) | 0.8 | 2353 | 0.51 |
| middle_phalanx_outline_correct | logreg_flat | short7_b25 | 12 | 0.794 | 10/12 (83.3%) | 3/12 (25.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 4/12 (33.3%), 25.0% | 1/3 (33.3%) | 1/3 (33.3%) | 0.25 | 1569 | 0.06 |
| middle_phalanx_outline_correct | mlp_flat | short7_b25 | 12 | 0.772 | 7/12 (58.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 1/12 (8.3%), 0.0% | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 1092 | 0.04 |
| distal_phalanx_outline_correct | extra_trees_current12 | short7_b25 | 12 | 0.822 | 9/12 (75.0%) | 3/12 (25.0%) | 2/12 (16.7%) | 0/12 (0.0%) | 4/12 (33.3%), 50.0% | 2/3 (66.7%) | 2/3 (66.7%) | 0.5 | 1708 | 0.44 |
| distal_phalanx_outline_correct | logreg_flat | short7_b25 | 12 | 0.739 | 10/12 (83.3%) | 6/12 (50.0%) | 5/12 (41.7%) | 3/12 (25.0%) | 6/12 (50.0%), 83.3% | 3/3 (100.0%) | 3/3 (100.0%) | 0.8333333333333334 | 1879 | 0.06 |
| distal_phalanx_outline_correct | mlp_flat | short7_b25 | 12 | 0.761 | 5/12 (41.7%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 1198 | 0.05 |
| middle_phalanx_outline_age_group | extra_trees_current12 | short7_b25 | 12 | 0.758 | 12/12 (100.0%) | 3/12 (25.0%) | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%), 100.0% | 3/3 (100.0%) | 3/3 (100.0%) | 1.0 | 2924 | 0.80 |
| middle_phalanx_outline_age_group | logreg_flat | short7_b25 | 12 | 0.758 | 11/12 (91.7%) | 9/12 (75.0%) | 5/12 (41.7%) | 5/12 (41.7%) | 5/12 (41.7%), 100.0% | 3/3 (100.0%) | 3/3 (100.0%) | 1.0 | 3288 | 0.13 |
| middle_phalanx_outline_age_group | mlp_flat | short7_b25 | 12 | 0.775 | 9/12 (75.0%) | 7/12 (58.3%) | 2/12 (16.7%) | 1/12 (8.3%) | 2/12 (16.7%), 100.0% | 3/3 (100.0%) | 3/3 (100.0%) | 1.0 | 2233 | 0.07 |
| proximal_phalanx_tw | extra_trees_current12 | short7_b25 | 12 | 0.800 | 10/12 (83.3%) | 3/12 (25.0%) | 1/12 (8.3%) | 0/12 (0.0%) | 2/12 (16.7%), 50.0% | 2/3 (66.7%) | 2/3 (66.7%) | 0.5 | 3116 | 0.86 |
| proximal_phalanx_tw | logreg_flat | short7_b25 | 12 | 0.792 | 5/12 (41.7%) | 3/12 (25.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 3/3 (100.0%) | 3/3 (100.0%) | n/a | 3014 | 0.08 |
| proximal_phalanx_tw | mlp_flat | short7_b25 | 12 | 0.725 | 10/12 (83.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 1/3 (33.3%) | 1/3 (33.3%) | n/a | 3499 | 0.10 |
| blink | extra_trees_current12 | short7_b25 | 12 | 0.993 | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%) | 0/12 (0.0%) | 1/12 (8.3%), 0.0% | 0/3 (0.0%) | 0/3 (0.0%) | n/a | 3617 | 0.55 |
| blink | logreg_flat | short7_b25 | 12 | 0.987 | 1/12 (8.3%) | 1/12 (8.3%) | 1/12 (8.3%) | 0/12 (0.0%) | 0/12 (0.0%), n/a | 1/3 (33.3%) | 1/3 (33.3%) | 1.0 | 3656 | 0.08 |
| blink | mlp_flat | short7_b25 | 12 | 0.967 | 2/12 (16.7%) | 2/12 (16.7%) | 2/12 (16.7%) | 1/12 (8.3%) | 2/12 (16.7%), 100.0% | 2/3 (66.7%) | 2/3 (66.7%) | 1.0 | 3687 | 0.10 |

SyntheticControl T=60 follow-up: adaptive6_b25 and mixed_b25 were screened after the
strong short7 screen (Amendment A1 in protocol.md); Computers T=720 adaptive6/mixed
were screened per protocol after its promising short7 screen.

## 5-seed confirmations (60 pairs/block; seeds 20262101..20262105)

| Dataset | Model | Config | n | Val acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ cov, prec | Top25% L3+ | Seed-strat top25 L3+ | AP L4+ | calls/card | s/card |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| synthetic_control | logreg_flat | short7_b25 | 60 | 0.847 | 53/60 (88.3%) | 38/60 (63.3%) | 38/60 (63.3%) | 6/60 (10.0%) | 48/60 (80.0%), 79.2% | 11/15 (73.3%) | 12/15 (80.0%) | 0.7916666666666666 | 4039 | 0.17 |
| synthetic_control | logreg_flat | adaptive6_b25 | 60 | 0.847 | 51/60 (85.0%) | 35/60 (58.3%) | 35/60 (58.3%) | 5/60 (8.3%) | 45/60 (75.0%), 77.8% | 9/15 (60.0%) | 10/15 (66.7%) | 0.7777777777777778 | 3780 | 0.16 |
| synthetic_control | logreg_flat | mixed_b25 | 60 | 0.847 | 53/60 (88.3%) | 39/60 (65.0%) | 39/60 (65.0%) | 5/60 (8.3%) | 46/60 (76.7%), 84.8% | 12/15 (80.0%) | 13/15 (86.7%) | 0.8478260869565217 | 6078 | 0.22 |
| middle_phalanx_outline_age_group | logreg_flat | short7_b25 | 60 | 0.762 | 54/60 (90.0%) | 25/60 (41.7%) | 7/60 (11.7%) | 5/60 (8.3%) | 15/60 (25.0%), 53.3% | 8/15 (53.3%) | 9/15 (60.0%) | 0.4666666666666667 | 2864 | 0.11 |
| middle_phalanx_outline_age_group | mlp_flat | short7_b25 | 60 | 0.712 | 38/60 (63.3%) | 22/60 (36.7%) | 8/60 (13.3%) | 2/60 (3.3%) | 10/60 (16.7%), 80.0% | 13/15 (86.7%) | 11/15 (73.3%) | 0.8 | 2057 | 0.07 |
| distal_phalanx_outline_correct | logreg_flat | short7_b25 | 60 | 0.762 | 42/60 (70.0%) | 16/60 (26.7%) | 9/60 (15.0%) | 5/60 (8.3%) | 20/60 (33.3%), 45.0% | 8/15 (53.3%) | 7/15 (46.7%) | 0.45 | 1632 | 0.06 |
| computers | logreg_flat | short7_b25 | 60 | 0.461 | 38/60 (63.3%) | 22/60 (36.7%) | 19/60 (31.7%) | 8/60 (13.3%) | 34/60 (56.7%), 58.8% | 11/15 (73.3%) | 11/15 (73.3%) | 0.5588235294117647 | 6470 | 0.11 |
| computers | mlp_flat | short7_b25 | 60 | 0.485 | 34/60 (56.7%) | 17/60 (28.3%) | 15/60 (25.0%) | 11/60 (18.3%) | 28/60 (46.7%), 53.6% | 8/15 (53.3%) | 7/15 (46.7%) | 0.5357142857142857 | 6430 | 0.11 |
| computers | mlp_flat | adaptive6_b25 | 60 | 0.485 | 51/60 (85.0%) | 21/60 (35.0%) | 21/60 (35.0%) | 11/60 (18.3%) | 28/60 (46.7%), 75.0% | 10/15 (66.7%) | 10/15 (66.7%) | 0.75 | 6449 | 0.11 |
| middle_phalanx_outline_correct | extra_trees_current12 | short7_b25 | 60 | 0.744 | 50/60 (83.3%) | 16/60 (26.7%) | 7/60 (11.7%) | 2/60 (3.3%) | 13/60 (21.7%), 53.8% | 8/15 (53.3%) | 5/15 (33.3%) | 0.5384615384615384 | 2220 | 0.84 |

## Best confirmed development candidate: SyntheticControl / logreg_flat / mixed_b25

- Dataset: official UCR `SyntheticControl` TRAIN only (300 windows, 6 classes, T=60, C=1;
  public metadata TEST=300, 50/class expected, unburned).
- Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)`
  on flattened windows, donor-isolated split.
- Config: lengths `(3,5,7,9,10,12,13,16,18,20,24)` (union of adaptive fractions 0.05..0.30
  clipped to floor(0.35*60)=21 and short7), budget 25, n_random=100,
  specificity_threshold=0.10, selector `ranked_cal`, max_intervals=1, beam_width=15;
  explicit `explain_best_target(selection="working")`.
- 5-seed development (60 pairs): issued 53/60 (88.3%); L3+ 39/60 = 65.0%
  (Wilson 95% CI 52.4-75.8%, exact p vs H0 0.20 < 0.0001); L4+ 39/60 = 65.0%;
  L5+ 5/60 = 8.3%. Validation accuracy 0.847, donor accuracy 0.876.
  W=1 selective L3+/L4+ precision 39/46 = 84.8% at coverage 46/60 = 76.7%
  (Wilson 95% CI 71.8-92.4%). Pooled top-25% (k=15) L3+/L4+ precision 12/15 = 80.0%
  (Wilson 95% CI 54.8-93.0%); seed-stratified top-3/seed 13/15 = 86.7%.
  Mean 6078 model calls/card, 0.22 s/card; block wall 13.3 s. Failure reasons:
  delay_failed 34, transport_failed 10, no_working_interval 7, full_verified 5, non_specific 4.
- Per-class L3+/L4+ (n): class0 25/35, class1 5/5, class2 2/5, class3 0/5, class4 5/5,
  class5 2/5. Class0 dominates validation selections because `audit._select_cases` fills
  remaining slots in validation-index order; per-class heterogeneity is a frozen-TEST risk
  and motivates the 20/class equal-cap TEST protocol.
- Secondary config short7_b25: L3+/L4+ 38/60 = 63.3%, L5+ 6/60 = 10.0%, W=1 79.2%
  @ 80.0% coverage, top-25% 11/15 = 73.3%; adaptive6_b25: 35/60 = 58.3%,
  W=1 77.8% @ 75.0%, top-25% 9/15 = 60.0%.

## Other confirmed candidates

- MiddlePhalanxOutlineAgeGroup / mlp_flat / short7_b25: L3+ 22/60 = 36.7%
  (Wilson 25.7-49.3%), L4+ 8/60 = 13.3%, W=1 L3+ 8/10 = 80.0% @ 16.7%
  coverage, pooled top-25% L3+ 13/15 = 86.7% @ 25% (seed-stratified 11/15 = 73.3%).
  Meets L3+ >=30% and pooled top-25% >=80% @25%, but bone-age family is related to
  already-used PPAG/PPOC and L4+ rate is low; secondary fallback only.
- Computers / logreg_flat / short7_b25: L3+ 22/60 = 36.7%, L4+ 19/60 = 31.7%,
  L5+ 8/60 = 13.3%, W=1 58.8% @ 56.7%, top-25% 11/15 = 73.3%.
- MiddlePhalanxOutlineAgeGroup / logreg_flat / short7_b25: L3+ 25/60 = 41.7%,
  L4+ 7/60 = 11.7%, W=1 53.3% @ 25%, top-25% 53.3%.
- DistalPhalanxOutlineCorrect / logreg_flat / short7_b25: L3+ 16/60 = 26.7%,
  L4+ 9/60 = 15.0%, W=1 45.0% @ 33.3%, top-25% 53.3%.
- MiddlePhalanxOutlineCorrect / extra_trees_current12 / short7_b25: L3+ 16/60 = 26.7%,
  L4+ 7/60 = 11.7%, W=1 53.8% @ 21.7%, top-25% 53.3%.
- Computers / mlp_flat / adaptive6_b25: L3+ 21/60 = 35.0%, L4+ 21/60 = 35.0%,
  L5+ 11/60 = 18.3%, W=1 75.0% @ 46.7%, top-25% 66.7%.

Screens that did not advance: Computers did advance for logreg/MLP; ElectricDeviceDetection
(max L3+ 3/12, L4+ 1/12), StarLightCurves (max L3+ 1/12), Yoga (max L3+ 3/12, L4+ 0/12),
Earthquakes (max L3+ 1/12), ChlorineConcentration (max L3+ 4/12, L4+ 2/12, weak selective),
SharePriceIncrease (max L3+/L4+ 2/12), Blink (max L3+/L4+ 2/12), ProximalPhalanxTW (max L4+ 1/12).

## Confirmatory recommendation

A clean one-shot confirmatory TEST is warranted for SyntheticControl with frozen primary
model `logreg_flat`, config `mixed_b25` (lengths 3,5,7,9,10,12,13,16,18,20,24; budget 25;
leak-free `selection="working"`). Draft protocol (NOT executed):
`artifacts/fresh_dataset_search_2026_12_19/frozen_protocol_draft_synthetic_control.md`.
Key caveats: synthetic dataset; per-class heterogeneity (class3 0/5 dev);
classification accuracy 0.847; 5 seeds reuse the same 300 TRAIN windows;
development followed 1-seed exploration on the same TRAIN; no TEST evidence yet.

