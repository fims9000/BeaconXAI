# Burned official TEST splits

This file tracks official TEST splits that have been opened. Do not reuse a
burned TEST split for exploratory tuning; use fresh TRAIN splits or a new
unburned dataset and freeze the protocol before opening its TEST.

| Dataset | Date opened | Purpose | Protocol | Report | Status |
|---|---|---|---|---|---|
| ElectricDevices | 2026-12-19 | One-shot confirmatory test of frozen donor-isolated BEACON protocol (primary `mlp_flat`; secondary `logreg_flat`, `extra_trees_current12`); 140 stratified TEST cases (20/class) | [confirmatory_electric_devices_test_protocol_2026-12-19.md](confirmatory_electric_devices_test_protocol_2026-12-19.md) (SHA-256 `706d12707997db8f0675dedac96648146e8e54c15f4c1f11a5aad360a48ec112`) | `artifacts/confirmatory_electric_devices_test_2026_12_19/report.json` | **BURNED** — no further exploratory use |
| ProximalPhalanxOutlineAgeGroup | 2026-12-19 | Frozen one-shot protocol aborted during stratified case selection before any card/model evaluation: class 0 had fewer than 20 TEST windows; protocol did not substitute n | [confirmatory_ppag_test_protocol_2026-12-19.md](confirmatory_ppag_test_protocol_2026-12-19.md) (SHA-256 `feafac87aa3c1f115b4ae20be61a4ee5a4a6d6042b8b8808801391ad0d6d785a`) | `artifacts/confirmatory_ppag_test_2026_12_19/aborted_report.json` | **BURNED (aborted, no evaluation)** — do not rerun with different n |
| Wafer | 2026-12-19 | One-shot confirmatory test of frozen donor-isolated protocol (primary `logreg_flat`; secondary `extra_trees_current12`, `mlp_flat`); 40 stratified TEST cases (20/class cap), protocol committed `5563af9` before opening TEST | [confirmatory_wafer_test_protocol_2026-12-19.md](confirmatory_wafer_test_protocol_2026-12-19.md) (SHA-256 `23bd1943b6a82c4e8b96250790afb0e17101d190a72c03246f7a9bf1148daa4c`) | `artifacts/confirmatory_wafer_test_2026_12_19/report.json` | **BURNED** — no further exploratory use |
| LargeKitchenAppliances | 2026-12-19 | One-shot confirmatory test of frozen donor-isolated protocol (primary `logreg_flat`; secondary `extra_trees_current12`, `extra_trees_adaptive`, `mlp_flat`); 60 stratified TEST cases (20/class cap), protocol committed `dec25c5` before opening TEST | [confirmatory_large_kitchen_test_protocol_2026-12-19.md](confirmatory_large_kitchen_test_protocol_2026-12-19.md) (SHA-256 `9850b35c622cb76c5dde839466fe9b18522bcdc04b7543739f78beef338547fe`) | `artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json` | **BURNED** — no further exploratory use |
| SyntheticControl | 2026-12-19 | Clean leak-free one-shot TEST after target-selection leakage fix: primary `logreg_flat`/`mixed_b25`, explicit `selection="working"`, `candidate_selection="margin_top"`; 120 stratified TEST cases (20/class, 6 classes), protocol committed `1fcc7db` before opening TEST. Result: criterion 1 PASS (L3+ 50.0%), criterion 2 FAIL (W=1 precision 67.4% <80%) → no positive confirmatory claim | [confirmatory_synthetic_control_test_protocol_2026-12-19.md](confirmatory_synthetic_control_test_protocol_2026-12-19.md) (SHA-256 `e24e64a323395b0bb8c62d21221def698843c6e02b08533ab19c5f7bc2d17c00`) | `artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json` | **BURNED** — clean test failed co-primary criterion 2; no post-hoc policy change |
| MiddlePhalanxOutlineAgeGroup | 2026-12-19 | Clean leak-free one-shot TEST with frozen calibrated SC-core logistic+isotonic selective policy: primary `extra_trees_current12`/`short7_b25`, `length_balanced`, `selection="working"`; 60 stratified TEST cases (20/class, 3 classes), protocol committed `3d4ccb7` before TEST. Result: **both criteria PASS** — L3+ 48.3% (p=8.15e-7 vs 0.20), selective precision 90.5% @ coverage 35% (19/21). Two prior attempts crashed on script bugs (first before loading TEST; second after card computation but before writing/reporting any card outcomes); unchanged protocol/script logic fix only. Disclosed family overlap (bone-age); n=60; TEST burned | [confirmatory_mpag_test_protocol_2026-12-19.md](confirmatory_mpag_test_protocol_2026-12-19.md) (SHA-256 `304069b76b6d5bc0dc1b247f475c2ca319865a963cebab040280255362d9bb34`) | `artifacts/confirmatory_mpag_test_2026_12_19/report.json` | **BURNED** — first clean leak-free positive result under both frozen co-primary criteria; do not reuse for tuning |

Two earlier series in this repository also opened their own official TEST
splits and must not be reused for exploratory tuning: `beacon_cd_2026_12_18`
(ECG5000, SelfRegulationSCP1/2, FingerMovements) and
`class_description_study_v3_test_2026_12_18` (Plane, LSST,
ArticularyWordRecognition, Handwriting), as marked by
`official_test_arrays_read: true` in their reports. In the donor-isolated
BEACON card line, all other dataset reports (`RefrigerationDevices`,
`ScreenType`, `LargeKitchenAppliances`, `SmallKitchenAppliances`, `OSULeaf`,
`SemgHandMovementCh2`, `PhalangesOutlinesCorrect`,
`ProximalPhalanxOutlineCorrect`, `ProximalPhalanxOutlineAgeGroup` TRAIN,
`Wafer` TRAIN--development only) loaded official TRAIN arrays only; the
PPAG TEST was opened only for the aborted protocol above. Test files may
exist in the aeon cache directory as a download side effect, but they were
not read except where listed here. If any other official TEST is opened
later, add a row here before using it.
