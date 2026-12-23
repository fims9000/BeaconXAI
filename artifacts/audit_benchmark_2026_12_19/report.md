# Consolidation audit benchmark: what is actually verified (updated 22 Dec 2026)

Read-only consolidation from saved JSON artifacts; no aeon data or TEST arrays were loaded. This report separates clean leak-free confirmatory tests, historical policy-level tests with erratum, clean development blocks, and negative results.

## Confirmatory TEST hierarchy

| Scope | Dataset | Model/config | n | Accuracy | L3+ | L4+ | L5+ | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---|
| clean | synthetic_control | logreg_flat/logreg_mixed | 120 | 0.892 | 0.500 | 0.475 | 0.042 | criterion1=True, criterion2=False |
| clean | synthetic_control | logreg_flat/logreg_short7 | 120 | 0.892 | 0.492 | 0.467 | 0.058 | secondary config (descriptive) |
| clean | synthetic_control | mlp_flat/mlp_mixed | 120 | 0.583 | 0.475 | 0.425 | 0.083 | secondary config (descriptive) |
| clean | synthetic_control | extra_trees_current12/et12_mixed | 120 | 0.617 | 0.225 | 0.167 | 0.042 | secondary config (descriptive) |
| clean | middle_phalanx_outline_age_group | extra_trees_current12/short7_b25 | 60 | 0.500 | 0.483 | 0.250 | 0.167 | BOTH CRITERIA PASS (clean positive) |
| clean | middle_phalanx_outline_age_group | extra_trees_current12/mixed_b25 | 60 | 0.500 | 0.500 | 0.250 | 0.167 | secondary config (descriptive) |
| clean | computers | logreg_flat/mixed_b25_consensus_k4 | 60 | 0.467 | 0.683 | 0.633 | 0.133 | criterion1=True, criterion2=False |
| clean | computers | logreg_flat/mixed_b25_consensus_k2 | 60 | 0.467 | 0.667 | 0.583 | 0.300 | baseline mechanism (descriptive) |
| clean | distal_phalanx_outline_age_group | logreg_flat/mixed_b25 | 55 | 0.636 | 0.455 | 0.218 | 0.091 | criterion1=True, criterion2=False |
| clean | power_cons | logreg_flat/mixed_b25 | 120 | 0.983 | 0.567 | 0.525 | 0.250 | criterion1=True, criterion2=False |
| clean | middle_phalanx_tw | extra_trees_current12/mixed_b25 | 128 | 0.500 | 0.648 | 0.438 | 0.156 | BOTH CRITERIA PASS (clean positive) |
| clean | flood_modeling1_disc | extra_trees_current12/mixed_b25 | 80 | 0.925 | 0.600 | 0.575 | 0.163 | BOTH CRITERIA PASS (clean positive) |
| clean | flood_modeling3_disc | extra_trees_current12/mixed_b25 | 80 | 0.912 | 0.475 | 0.425 | 0.025 | BOTH CRITERIA PASS (clean positive) |
| clean | asphalt_regularity_uni | extra_trees_current12/mixed_b25 | 80 | 0.988 | 0.338 | 0.300 | 0.087 | criterion1=True, criterion2=False |
| clean | flood_modeling2_disc | extra_trees_current12/mixed_b25 | 55 | 0.927 | 0.218 | 0.218 | 0.018 | criterion1=False, criterion2=False |

Historical policy-level TESTs (legacy all-target target selection included verification gates; see erratum):

| Dataset | Model | n | Accuracy | L3+ | L4+ | L5+ |
|---|---|---:|---:|---:|---:|---:|
| electric_devices | mlp_flat | 140 | 0.493 | 0.557 | 0.493 | 0.164 |
| electric_devices | logreg_flat | 140 | 0.364 | 0.500 | 0.471 | 0.100 |
| electric_devices | extra_trees_current12 | 140 | 0.550 | 0.136 | 0.021 | 0.014 |
| wafer | logreg_flat | 40 | 0.775 | 0.575 | 0.575 | 0.300 |
| wafer | extra_trees_current12 | 40 | 0.975 | 0.225 | 0.125 | 0.000 |
| wafer | mlp_flat | 40 | 1.000 | 0.325 | 0.325 | 0.175 |
| large_kitchen_appliances | logreg_flat | 60 | 0.533 | 0.433 | 0.367 | 0.083 |
| large_kitchen_appliances | extra_trees_current12 | 60 | 0.717 | 0.533 | 0.217 | 0.017 |
| large_kitchen_appliances | extra_trees_adaptive | 60 | 0.717 | 0.250 | 0.167 | 0.017 |
| large_kitchen_appliances | mlp_flat | 60 | 0.500 | 0.233 | 0.117 | 0.067 |

## Accuracy vs counterfactual validity (clean development blocks only)

Rows: 42 clean blocks (next_clean_candidate + replication_candidate, deduplicated by dataset/model/config/policy).

| Subset | Target | n | Spearman ρ | p | Pearson r | p |
|---|---|---:|---:|---:|---:|---:|
| clean_development_all | l3_rate | 42 | -0.039 | 0.805 | -0.180 | 0.255 |
| clean_development_all | l4_rate | 42 | -0.270 | 0.084 | -0.573 | 0.000 |
| clean_development_plus_primary_clean_tests | l3_rate | 52 | -0.041 | 0.771 | -0.172 | 0.222 |
| clean_development_plus_primary_clean_tests | l4_rate | 52 | -0.085 | 0.549 | -0.185 | 0.188 |
| clean_development_plus_clean_tests | l3_rate | 57 | -0.103 | 0.446 | -0.230 | 0.085 |
| clean_development_plus_clean_tests | l4_rate | 57 | -0.137 | 0.309 | -0.226 | 0.091 |

Note: clean_development_plus_clean_tests includes repeated test rows from 10 protocols (SyntheticControl x4, MPAG x2, Computers k4/k2 x2, DPAG x1, PowerCons x1, MTW x1, Flood1 x1, Flood3 x1, Asphalt x1, Flood2 x1) and development blocks sharing datasets/windows; p-values are descriptive and do not account for clustering. clean_development_plus_primary_clean_tests uses one primary row per clean TEST protocol (n=52).

Model-family summary (clean development blocks):

| Model | Blocks | Mean accuracy | Mean L3+ | Mean L4+ | Mean L5+ | Max L4+ |
|---|---:|---:|---:|---:|---:|---:|
| extra_trees_current12 | 14 | 0.777 | 0.317 | 0.164 | 0.049 | 0.333 |
| logreg_flat | 14 | 0.729 | 0.345 | 0.189 | 0.087 | 0.517 |
| mlp_flat | 14 | 0.690 | 0.269 | 0.155 | 0.063 | 0.450 |

## Gate passes in clean development

- next_clean_candidate: any sub-policy pass in 7 blocks (not a fixed-recipe gate; MPAG extra_trees short7 was later frozen/confirmed on TEST)
- replication_candidate fixed-recipe gate: 0/24 pass (negative replication of the MPAG recipe)

## Competitor proxy comparison (equal-budget TRAIN, 180 pairs)

| Method | n | Raw flip | L3+ | L4+ | L5+ |
|---|---:|---:|---:|---:|---:|
| beacon_fixed | 180 | 150 | 74 | 63 | 10 |
| random_geometry_matched | 180 | 150 | 82 | 65 | 12 |
| native_guide_occlusion | 180 | 180 | 60 | 16 | 3 |
| shap_interval_donor | 180 | 176 | 44 | 18 | 4 |
| lime_interval_donor | 180 | 148 | 34 | 1 | 0 |

## Diversity-aware candidate auditing (equal-budget TRAIN, 180 pairs)

| Policy | n | L3+ | L4+ | L5+ |
|---|---:|---:|---:|---:|
| margin_top25 | 180 | 74 | 63 | 10 |
| random_matched | 180 | 82 | 65 | 12 |
| length_balanced | 180 | 90 | 76 | 15 |
| geometry_strata | 180 | 88 | 74 | 15 |

## Headline

- One clean leak-free positive confirmatory TEST (MPAG, n=60, L3+ 48.3%, selective 90.5% @ 35%); two clean leak-free failed selective criteria (SyntheticControl, criterion 1 PASS, criterion 2 FAIL; Computers consensus-k4, criterion 1 PASS 68.3% L3+, criterion 2 FAIL 73.3% <80%, and baseline k=2 SC6 top-25% 86.7% > k=4); 0/24 external replication blocks pass the frozen recipe gate.
- Accuracy does not predict counterfactual validity: see correlations and model-family summary above (current12 ExtraTrees often has high accuracy but far lower verified L4+ than locally sensitive flat models).
- The defensible contribution is the verification/selective-risk protocol + honest multiverse of positive/negative evidence, not a universal SOTA explanation generator.
