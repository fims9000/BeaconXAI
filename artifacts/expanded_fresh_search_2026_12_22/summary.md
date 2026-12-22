# Expanded fresh unburned dataset search: summary (22 Dec 2026)

Protocol: `artifacts/expanded_fresh_search_2026_12_22/protocol.md`.
Scripts: `metadata_unburned.py`, `train_only_common.py`, `run_search.py`, `analyze_screen.py`, `analyze_dev.py`, `build_report.py`.
Machine-readable report: `artifacts/expanded_fresh_search_2026_12_22/report.json`.

Official **TRAIN only** (`load_classification(..., split="train")` through a guard that rejects any split != "train" before any underlying call; injected-loader and real-guard self-tests passed with zero underlying calls for forbidden splits). `official_test_arrays_read: false`; no TEST split was requested/loaded; no existing repository file was modified; no commit/push.

## Candidate funnel and unburned check

- aeon metadata rows: **190**; pass metadata filter (Test/class >=20, 2<=K<=6, C<=4, 40<=Length<=1200): **33** with TrainSize>=200, **37** with TrainSize>=150.
- zero mentions anywhere in the pre-existing repository (excluding `.venv`, `.git`, and this new directory) plus docx XML scan, burned_tests.md, and reports with `official_test_arrays_read: true`: **5** datasets.
- Only these five pass the exact requested filters; all five were screened. No mentioned/used dataset was substituted.

| Dataset | Train | Public Test | Test/class | T | K | C | Type | Repo mentions | Burned? |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| Haptics | 155 | 308 | 61.6 | 1092 | 5 | 1 | MOTION | 0 | no |
| PowerCons | 180 | 180 | 90.0 | 144 | 2 | 1 | DEVICE | 0 | no |
| WormsTwoClass | 181 | 77 | 38.5 | 900 | 2 | 1 | MOTION | 0 | no |
| MiddlePhalanxTW | 399 | 154 | 25.7 | 80 | 6 | 1 | IMAGE | 0 | no |
| DistalPhalanxTW | 400 | 139 | 23.2 | 80 | 6 | 1 | IMAGE | 0 | no |

All five are absent from `artifacts/burned_tests.md` and from all 11 JSON reports with `official_test_arrays_read: true` (candidate mentions in those reports: none). Bone-age family relation of MiddlePhalanxTW/DistalPhalanxTW to previously used phalanx tasks and Haptics/WormsTwoClass/Worms class imbalance are disclosed caveats.

## 1-seed x 12-case TRAIN screen (seed 20262101, logreg_flat / mlp_flat, mixed_b25)

| Dataset | Model | Issued | L3+ | L4+ | L5+ | Val acc | W=1 L3+ prec@cov | Top25 L3+ | Promising? | s/card |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| power_cons | logreg_flat | 12/12 | 9/12 | 9/12 | 3/12 | 0.870 | 0.818@0.917 | 3/3 (1.00) | YES | 0.098 |
| power_cons | mlp_flat | 9/12 | 6/12 | 6/12 | 3/12 | 0.759 | 0.750@0.667 | 3/3 (1.00) | YES | 0.126 |
| middle_phalanx_tw | logreg_flat | 7/12 | 4/12 | 0/12 | 0/12 | 0.592 | n/a | 0/3 (0.00) | no | 0.213 |
| worms_two_class | logreg_flat | 9/12 | 7/12 | 0/12 | 0/12 | 0.455 | n/a | 3/3 (1.00) | YES | 0.328 |
| middle_phalanx_tw | mlp_flat | 10/12 | 4/12 | 0/12 | 0/12 | 0.542 | n/a | 3/3 (1.00) | YES | 0.165 |
| worms_two_class | mlp_flat | 8/12 | 5/12 | 0/12 | 0/12 | 0.527 | 1.000@0.083 | 2/3 (0.67) | YES | 0.304 |
| haptics | logreg_flat | 11/12 | 2/12 | 2/12 | 0/12 | 0.468 | 0.250@0.667 | 2/3 (0.67) | no | 1.297 |
| haptics | mlp_flat | 11/12 | 2/12 | 1/12 | 0/12 | 0.426 | 0.250@0.333 | 1/3 (0.33) | no | 1.312 |
| distal_phalanx_tw | logreg_flat | 5/12 | 2/12 | 1/12 | 0/12 | 0.708 | 0.500@0.167 | 2/3 (0.67) | no | 0.081 |
| distal_phalanx_tw | mlp_flat | 7/12 | 2/12 | 0/12 | 0/12 | 0.725 | n/a | 2/3 (0.67) | no | 0.092 |

Promising datasets advanced to 5-seed 60-card dev: **PowerCons**, **WormsTwoClass**, **MiddlePhalanxTW** (both models rerun for completeness). **Haptics** and **DistalPhalanxTW** were not advanced.

## 5-seed x 12-case TRAIN development (seeds 20262101..20262105; 60 pairs/block)

| Rank | Dataset | Model | L3+ | L4+ | L5+ | Val acc | Donor acc | W=1 L3+ prec@cov | Top25 W L3+ | SC-core LOSO L3+ | SC-core WG L3+ | Gate pass | s/card | Wall s |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|
| 1 | power_cons | logreg_flat | 44/60 (73.3%) | 43/60 (71.7%) | 15/60 | 0.956 | 0.979 | 0.786@0.933 | 14/15 (0.933) | 12/15 (0.800) | 10/15 (0.667) | YES | 0.090 | 5.4 |
| 2 | power_cons | mlp_flat | 28/60 (46.7%) | 26/60 (43.3%) | 13/60 | 0.759 | 0.837 | 0.703@0.617 | 9/15 (0.600) | 13/15 (0.867) | 11/15 (0.733) | YES | 0.111 | 6.7 |
| 3 | middle_phalanx_tw | logreg_flat | 24/60 (40.0%) | 1/60 (1.7%) | 0/60 | 0.582 | 0.607 | 0.500@0.033 | 10/15 (0.667) | 13/15 (0.867) | 13/15 (0.867) | YES | 0.187 | 11.3 |
| 4 | worms_two_class | logreg_flat | 26/60 (43.3%) | 1/60 (1.7%) | 1/60 | 0.589 | 0.568 | 0.333@0.200 | 7/15 (0.467) | 11/15 (0.733) | 10/15 (0.667) | no | 0.360 | 21.9 |
| 5 | middle_phalanx_tw | mlp_flat | 17/60 (28.3%) | 4/60 (6.7%) | 1/60 | 0.552 | 0.555 | 1.000@0.067 | 10/15 (0.667) | 10/15 (0.667) | 10/15 (0.667) | no | 0.186 | 11.3 |
| 6 | worms_two_class | mlp_flat | 16/60 (26.7%) | 0/60 (0.0%) | 0/60 | 0.604 | 0.653 | 0.286@0.233 | 5/15 (0.333) | 6/15 (0.400) | 4/15 (0.267) | no | 0.357 | 21.7 |

SC-core/SC-full cross-fit detail and per-seed precision are in `report.json` and `dev_report.json`. `any_gate_pass` = frozen gate in `analyze_selective.py` (L3+ rate >=30%, top-25% precision >=80% @25% coverage, >=3/5 seeds >=80%, >=2 true classes with hits).

## Ranked candidates and clean TEST verdict

### 1. power_cons / logreg_flat — primary_clean_one_shot_TEST_candidate
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 58/60; L3+ 44/60 (73.3%, Wilson 61.0-82.9%); L4+ 43/60 (71.7%); L5+ 15/60; val acc 0.956, donor acc 0.979; 4489 calls/card, 0.090 s/card, wall 5.4 s.
- Selective: W=1 L3+ 44/56 (0.786 @ 0.933); top25 W L3+ 14/15 (0.933; 4/5 seeds >=80); SC-core LOSO L3+ 12/15 (0.800; 2/5 seeds >=80, 5/5 >=2/3); SC-full LOSO 11/15 (0.733); SC-core WG 10/15 (0.667); SC-full WG 10/15 (0.667).
- Verdict: **primary_clean_one_shot_TEST_candidate**; justifies clean one-shot TEST: **YES**.
- Strongest TRAIN development block: L3+ 44/60 (73.3%), L4+ 43/60 (71.7%), L5+ 15/60 (25.0%), high validation/donor accuracy, tiny runtime; pre-specified gate passes via top-25% W (14/15=93.3%, 4/5 seeds >=80%, both classes) and SC-core LOSO top-25% L3+ is 12/15=80.0% (5/5 seeds >=2/3, 2/5 >=80%). Caveats: 180 TRAIN windows reused across seeds (41 unique validation windows); SC-core window-grouped cross-fit drops to 10/15=66.7%; W includes working-gate proxies. Freeze selective policy before any clean TEST.

### 2. power_cons / mlp_flat — secondary_clean_TEST_model_candidate
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 45/60; L3+ 28/60 (46.7%, Wilson 34.6-59.1%); L4+ 26/60 (43.3%); L5+ 13/60; val acc 0.759, donor acc 0.837; 3989 calls/card, 0.111 s/card, wall 6.7 s.
- Selective: W=1 L3+ 26/37 (0.703 @ 0.617); top25 W L3+ 9/15 (0.600; 1/5 seeds >=80); SC-core LOSO L3+ 13/15 (0.867; 3/5 seeds >=80, 5/5 >=2/3); SC-full LOSO 13/15 (0.867); SC-core WG 11/15 (0.733); SC-full WG 13/15 (0.867).
- Verdict: **secondary_clean_TEST_model_candidate**; justifies clean one-shot TEST: **YES**.
- Same untouched PowerCons dataset, mlp_flat: L3+ 28/60 (46.7%), L4+ 26/60 (43.3%), L5+ 13/60 (21.7%); SC-core LOSO top-25% L3+ 13/15=86.7% (3/5 seeds >=80%, both classes) and SC-full LOSO and window-grouped 13/15=86.7%; passes pre-specified cross-fit gate. Val accuracy lower (0.759) and L3+ rate lower than logreg, so secondary/backup model in any clean PowerCons TEST.

### 3. middle_phalanx_tw / logreg_flat — conditional_backup_L3_only
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 49/60; L3+ 24/60 (40.0%, Wilson 28.6-52.6%); L4+ 1/60 (1.7%); L5+ 0/60; val acc 0.582, donor acc 0.607; 7029 calls/card, 0.187 s/card, wall 11.3 s.
- Selective: W=1 L3+ 1/2 (0.500 @ 0.033); top25 W L3+ 10/15 (0.667; 2/5 seeds >=80); SC-core LOSO L3+ 13/15 (0.867; 3/5 seeds >=80, 5/5 >=2/3); SC-full LOSO 14/15 (0.933); SC-core WG 13/15 (0.867); SC-full WG 15/15 (1.000).
- Verdict: **conditional_backup_L3_only**; justifies clean one-shot TEST: **no**.
- L3+ 24/60 (40.0%) and strong SC-core/SC-full cross-fit selective precision (LOSO 86.7%/93.3%, window-grouped 86.7%/100%), but L4+ only 1/60 (1.7%) and L5+ 0; screen logreg was NOT advanced (top-25% screen 0/3), so this is a post-screen surprise on a bone-age family related to burned positive MPAG, with 35/60 cards from the largest class. Not recommended as next clean TEST without a fresh targeted confirmation with an L4+/strong-card criterion.

### 4. worms_two_class / logreg_flat — fail_dev_gate_L3_only
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 51/60; L3+ 26/60 (43.3%, Wilson 31.6-55.9%); L4+ 1/60 (1.7%); L5+ 1/60; val acc 0.589, donor acc 0.568; 16296 calls/card, 0.360 s/card, wall 21.9 s.
- Selective: W=1 L3+ 4/12 (0.333 @ 0.200); top25 W L3+ 7/15 (0.467; 1/5 seeds >=80); SC-core LOSO L3+ 11/15 (0.733; 2/5 seeds >=80, 4/5 >=2/3); SC-full LOSO 10/15 (0.667); SC-core WG 10/15 (0.667); SC-full WG 9/15 (0.600).
- Verdict: **fail_dev_gate_L3_only**; justifies clean one-shot TEST: **no**.
- L3+ 26/60 (43.3%) but L4+ only 1/60 (1.7%) and L5+ 1; SC-core top-25% LOSO 11/15=73.3% (2/5 seeds >=80%), window-grouped 10/15=66.7%, W=1 33.3% @20%; gate fails. Class selection is extremely skewed (55/60 cards class 0) and low validation/donor accuracy; seam_failed dominates.

### 5. middle_phalanx_tw / mlp_flat — screen_hit_fail_dev
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 41/60; L3+ 17/60 (28.3%, Wilson 18.5-40.8%); L4+ 4/60 (6.7%); L5+ 1/60; val acc 0.552, donor acc 0.555; 6101 calls/card, 0.186 s/card, wall 11.3 s.
- Selective: W=1 L3+ 4/4 (1.000 @ 0.067); top25 W L3+ 10/15 (0.667; 2/5 seeds >=80); SC-core LOSO L3+ 10/15 (0.667; 2/5 seeds >=80, 3/5 >=2/3); SC-full LOSO 9/15 (0.600); SC-core WG 10/15 (0.667); SC-full WG 10/15 (0.667).
- Verdict: **screen_hit_fail_dev**; justifies clean one-shot TEST: **no**.
- Promising 1-seed screen (L3+ 4/12, top-25% 3/3) did not confirm: 5-seed L3+ 17/60 (28.3% <30% gate), L4+ 4/60 (6.7%), SC-core top-25% 10/15=66.7%; fails gate.

### 6. worms_two_class / mlp_flat — screen_hit_fail_dev
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 5-seed dev: issued 49/60; L3+ 16/60 (26.7%, Wilson 17.1-39.0%); L4+ 0/60 (0.0%); L5+ 0/60; val acc 0.604, donor acc 0.653; 16213 calls/card, 0.357 s/card, wall 21.7 s.
- Selective: W=1 L3+ 4/14 (0.286 @ 0.233); top25 W L3+ 5/15 (0.333; 0/5 seeds >=80); SC-core LOSO L3+ 6/15 (0.400; 1/5 seeds >=80, 1/5 >=2/3); SC-full LOSO 7/15 (0.467); SC-core WG 4/15 (0.267); SC-full WG 5/15 (0.333).
- Verdict: **screen_hit_fail_dev**; justifies clean one-shot TEST: **no**.
- Promising 1-seed screen did not confirm: 5-seed L3+ 16/60 (26.7% <30% gate), L4+ 0/60, SC-core top-25% 6/15=40.0%; fails gate.

### 7. haptics / logreg_flat — screen_only_not_advanced
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 1-seed screen only: issued 11/12, L3+ 2/12, L4+ 2/12, val acc 0.468, 1.297 s/card; not advanced.
- Verdict: **screen_only_not_advanced**; justifies clean one-shot TEST: **no**.
- Screen L3+/L4+ 2/12 each; low accuracy and selective precision; not advanced.

### 8. haptics / mlp_flat — screen_only_not_advanced
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 1-seed screen only: issued 11/12, L3+ 2/12, L4+ 1/12, val acc 0.426, 1.312 s/card; not advanced.
- Verdict: **screen_only_not_advanced**; justifies clean one-shot TEST: **no**.
- Screen L3+ 2/12, L4+ 1/12; not advanced.

### 9. distal_phalanx_tw / logreg_flat — screen_only_not_advanced
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 1-seed screen only: issued 5/12, L3+ 2/12, L4+ 1/12, val acc 0.708, 0.081 s/card; not advanced.
- Verdict: **screen_only_not_advanced**; justifies clean one-shot TEST: **no**.
- Screen L3+ 2/12, L4+ 1/12; not advanced.

### 10. distal_phalanx_tw / mlp_flat — screen_only_not_advanced
- Unburned: **YES** (pre-existing repo mentions: 0; burned_tests row: False).
- 1-seed screen only: issued 7/12, L3+ 2/12, L4+ 0/12, val acc 0.725, 0.092 s/card; not advanced.
- Verdict: **screen_only_not_advanced**; justifies clean one-shot TEST: **no**.
- Screen L3+ 2/12, L4+ 0/12; not advanced.

## Overall decision

- **Yes — PowerCons is the one new unburned dataset that justifies a clean one-shot TEST**, with frozen primary model `logreg_flat` / `mixed_b25` / `length_balanced` / working target selection (L3+ 44/60=73.3%, L4+ 43/60=71.7%, L5+ 15/60=25.0%, val acc 0.956, 0.09 s/card; top25 W 14/15=93.3%, SC-core LOSO 12/15=80.0%). `mlp_flat` is a strong secondary model on the same dataset (L3+ 28/60=46.7%, L4+ 26/60=43.3%, SC-core LOSO 13/15=86.7%). No other new dataset justifies a clean TEST now; MiddlePhalanxTW/logreg is only a conditional L3+-only backup (L4+ 1/60, post-screen model switch, bone-age family overlap).
- Caveats for PowerCons clean TEST: only 180 official TRAIN windows reused across 5 seeds (41 unique validation windows; 60 cards are not independent); SC-core window-grouped cross-fit is 10/15=66.7% while LOSO is 12/15=80.0%; top25_W=93.3% uses W (working-gate proxy), while SC-core excludes W/gate fields. Any clean TEST must be a separate committed frozen protocol (equal-cap per-class TEST cases, pre-specified primary model and selective policy) opened at most once, with `burned_tests.md` updated afterward. No TEST array was read here.

