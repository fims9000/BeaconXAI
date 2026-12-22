# TSC missing-metadata feasibility screen + dev summary (22 Dec 2026)

Exploratory official TRAIN only. Strict guard rejects any split != "train"
before the underlying aeon loader; no official TEST arrays requested/read
(`official_test_arrays_read: false` in every artifact; guard self-test passed
with zero underlying calls for forbidden splits). The run was interrupted by a
model-maintenance error after screen/dev; this summary and the additional
FloodModeling1_disc seed sets were completed manually from the saved
TRAIN-only artifacts. No existing files were modified; no TEST was opened.

## Audit and scope

Started from `artifacts/candidate_expansion_audit_2026_12_22.md`: the 108
`tsc_zenodo` keys without metadata rows were audited in `audit_108.json` and
`remaining_unburned.json` (excluded prior-used PAMAP2/WISDM; exact-name grep
and burned/audit checks). Zenodo TRAIN headers/sizes were inspected
(`zenodo_train_header_audit.json`; no TEST arrays) to skip huge/infeasible
sets. Ten feasible candidates were attempted: InsectWingbeatSound,
BoneIntensitiesAgeGroup, BoneProbAgeGroup, MixedShapesRegularTrain,
AconityMINIPrinterSmall, Covid3Month_disc, EpilepticSeizures,
FloodModeling1_disc, ButtonPress, LowCost.

## Screen (1 seed x 12 cases, mixed_b25)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Strong? |
|---|---|---:|---:|---:|---:|---:|---|
| AconityMINIPrinterSmall | ET | 9 | 3 | 3 | 1 | 0.90 | no |
| AconityMINIPrinterSmall | logreg | 10 | 2 | 2 | 1 | 0.85 | no |
| BoneIntensitiesAgeGroup | ET | 10 | 2 | 0 | 0 | 0.52 | no |
| BoneIntensitiesAgeGroup | logreg | 12 | 4 | 4 | 2 | 0.78 | no |
| BoneProbAgeGroup | ET | 12 | 2 | 1 | 0 | 0.48 | no |
| BoneProbAgeGroup | logreg | 11 | 5 | 5 | 2 | 0.41 | **yes** |
| ButtonPress | logreg | 9 | 3 | 0 | 0 | 0.69 | no |
| Covid3Month_disc | ET | 8 | 4 | 3 | 0 | 0.67 | no |
| Covid3Month_disc | logreg | 0 | 0 | 0 | 0 | 0.50 | no |
| EpilepticSeizures | ET | 5 | 1 | 0 | 0 | 0.88 | no |
| EpilepticSeizures | logreg | 8 | 4 | 4 | 3 | 0.58 | no |
| **FloodModeling1_disc** | **ET** | **12** | **7** | **7** | **0** | **0.95** | **yes** |
| **FloodModeling1_disc** | **logreg** | **10** | **6** | **5** | **3** | **0.64** | **yes** |
| InsectWingbeatSound | ET | 12 | 0 | 0 | 0 | 0.27 | no |
| InsectWingbeatSound | logreg | 12 | 2 | 1 | 0 | 0.48 | no |
| LowCost | ET | 11 | 3 | 1 | 1 | 0.51 | no |
| LowCost | logreg | 10 | 4 | 4 | 1 | 0.68 | no |
| MixedShapesRegularTrain | ET | 12 | 3 | 0 | 0 | 0.80 | no |
| MixedShapesRegularTrain | logreg | 11 | 6 | 0 | 0 | 0.77 | no |

Strong rule: L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12.

## Dev (5 seeds x 12 = 60 cards each, TRAIN only)

Original dev feature files in `dev/features/`; two additional
FloodModeling1_disc/ET seed sets (seeds 20262106-10 and 20262111-15) are in
`features/` (files tagged `_120_s20262106` / `_120_s20262111`; `n_pairs=60`
each). Policy numbers from `dev_policy_report.json` and
`flood_dev_policy_extra.json`.

| Dataset / model | Issued | L3 (rate) | L4 | L5 | SC6 top25 L3 LOSO/WG | H4 top25 L3 LOSO/WG | PV4 top25 L3 LOSO/WG |
|---|---:|---:|---:|---:|---|---|---|
| BoneProbAgeGroup / logreg | 59/60 | 22 (36.7%) | 17 | 5 | 4/15, 4/15 | 4/15, 4/15 | n/a |
| BoneProbAgeGroup / ET | 59/60 | 13 (21.7%) | 11 | 0 | low | low | n/a |
| FloodModeling1_disc / logreg | 47/60 | 20 (33.3%) | 16 | 11 | 6/15, 7/15 | 6/15, 8/15 | n/a |
| **FloodModeling1_disc / ET set1** | 53/60 | 25 (41.7%) | 23 | 4 | **12/15 (80%), 13/15 (86.7%)** | 12/15 (80%), 11/15 (73.3%) | 10/15, 9/15 |
| **FloodModeling1_disc / ET set2** | 53/60 | 26 (43.3%) | 24 | 3 | **15/15 (100%), 15/15 (100%)** | 13/15 (86.7%), 14/15 (93.3%) | 11/15, 10/15 |
| **FloodModeling1_disc / ET set3** | 56/60 | 31 (51.7%) | 29 | 5 | **15/15 (100%), 15/15 (100%)** | 15/15 (100%), 15/15 (100%) | 12/15, 12/15 |

For FloodModeling1_disc / ET pooled across the three sets (45 selected per
mode): **SC6 42/45 = 93.3% L3+ (LOSO) and 43/45 = 95.6% (WG); L4+ 37/45 =
82.2% / 38/45 = 84.4%**; H4 40/45 = 88.9% both modes; PV4 33/45 = 73.3%;
W 27/45 = 60.0%; shortest interval 34/45 = 75.6%. Overall L3+ base rate
82/180 = 45.6%, L4+ 76/180 = 42.2%, L5+ 12/180 = 6.7%. Val accuracy ~0.90-0.95
across seeds.

## Conclusion

- No candidate among the other screens merits dev/TEST.
- **FloodModeling1_disc / `extra_trees_current12` / `mixed_b25`** is a strong,
  previously untouched (exact name unburned per audit) candidate: L3+ ~45.6%
  and fixed SC6 selective policy consistently 80-100% per set across three
  independent seed sets. It merits a frozen one-shot TEST protocol; SC6 uses
  post-edit/gate-conditioned features (no W but selected-mask probabilities/
  geometry), so the same circularity caveat as MTW applies and must be
  disclosed. No TEST opened; no freeze yet.
