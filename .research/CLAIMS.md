# CLAIMS (Librarian ledger, 24 Dec 2026)

Statuses: VERIFIED (clean frozen TEST), EXPLORATORY (TRAIN-only), NEGATIVE, BLOCKED. Authority for submission/authorship/external communication remains with the human Sponsor.

| id | status | statement | evidence |
|---|---|---|---|
| MPAG_positive | VERIFIED | MPAG clean TEST: L3+ 29/60=48.3%, selective 19/21=90.5% @35%; both criteria PASS | artifacts/confirmatory_mpag_test_2026_12_19/report.json; docs/beacon_2026/confirmatory_mpag_test_ru.md |
| MTW_H4_positive | VERIFIED | MiddlePhalanxTW/H4 clean TEST: L3+ 83/128=64.8%, top25 32/32=100% @25%; both PASS; gate-conditioned H4 caveat | artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json; .research/reviews/review_mtw_positive_2026_12_22.md |
| Flood1_SC6_positive | VERIFIED | FloodModeling1_disc/SC6 clean TEST: L3+ 48/80=60.0%, top25 19/20=95% @25%; both PASS; gate-conditioned SC6 caveat | artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json; .research/reviews/review_flood_positive_2026_12_22.md |
| Flood3_SC6_positive | VERIFIED | FloodModeling3_disc/SC6 clean TEST: L3+ 38/80=47.5%, top25 19/20=95% @25%; both PASS; sibling replication, 20/20 class-1 caveat | artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json; .research/reviews/review_flood3_positive_2026_12_22.md |
| SyntheticControl_negative | NEGATIVE | criterion 1 PASS (50.0%), criterion 2 FAIL (67.4% @71.7%) | artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json |
| Computers_k4_negative | NEGATIVE | criterion 1 PASS (68.3%), criterion 2 FAIL (73.3% @25%); k=4 not > k=2 | artifacts/confirmatory_computers_k4_test_2026_12_21/report.json |
| DPAG_H1_negative | NEGATIVE | criterion 1 PASS (45.5%), criterion 2 FAIL 11/14=78.6% | artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json |
| PowerCons_negative | NEGATIVE | criterion 1 PASS (56.7%), criterion 2 FAIL 22/30=73.3% | artifacts/confirmatory_powercons_test_2026_12_22/report.json |
| Asphalt_PV4_negative | NEGATIVE | criterion 1 PASS narrowly (33.75%), criterion 2 FAIL 12/20=60% (dev 88.9%/84.4%) | artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json |
| Flood2_SC6_negative | NEGATIVE | both FAIL: L3+ 12/55=21.8%, SC6 11/14=78.6%; public TEST 186/15 | artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json |
| Proximal_aborted | BLOCKED | TEST aborted after open (class0=2<5), 0 cards, burned | artifacts/confirmatory_proximal_h4_test_2026_12_22/aborted_report.json |
| PV4_exploratory | EXPLORATORY | PV4 12/42 blocks (12/21 eligible), MTW dev 84/90; failed Asphalt TEST | artifacts/preverification_selective_2026_12_22/report.json |
| preverification_v2 | EXPLORATORY | no pre-verification policy beat H4/SC6; V2_rankavg_mean dev pass 12/24 vs 9/24 | artifacts/preverification_policy_v2_2026_12_23/summary.md |
| empirical_negative_v2 | EXPLORATORY | accuracy not positive predictor of validity; 42 dev L4+ Pearson −0.57; clean n=57 −0.23 | artifacts/audit_benchmark_2026_12_19/report.json |
| gate_blind_audit | EXPLORATORY | TRAIN-only audit: H4−PV4 circularity Δ on 42 blocks LOSO −0.003 (CI crosses 0; L4+ Δ +0.089 positive); LODO no viable gate-blind (PV4 1/7 datasets, best V2_logistic_L4 3/7); split-CRC α=.20 violation rate 0.31–0.72 non-empty, empty folds 63–94% blocks; Mondrian vacuous/class deselection | artifacts/prospective_triage_audit_2026_12_24/report.json; artifacts/prospective_triage_audit_2026_12_24/summary.md |
| confidence_tier_audit | EXPLORATORY | TRAIN-only Clopper–Pearson (CP95) tier certification: realised precision 100% by deterministic label tautology; LODO L3+ delta 0.000, L4+ cp_level negative (-0.079 matched@25%, AP -0.210), cp_strength 0.000; heavy demotion/vacuity (dev L4+ 678->154, 15/24 zero tier4); verdict MEASUREMENT_CAUTION_NOT_A_METHOD | artifacts/confidence_tier_audit_2026_12_24/report.json; artifacts/confidence_tier_audit_2026_12_24/summary.md |
| presearch_triage_audit | EXPLORATORY | TRAIN-only pre-search G0 triage: all 6 scores fail Rank-2 rule; LODO 0/8 datasets (0/7 eligible) pass L3>=0.80@cov>=0.25; best dev mean L3 0.522/0.549 vs PV4 0.681/0.667; call cut vs PV4 0.9–18.0% (<40%) with 15.9–28.7 pp precision loss; class-conditional fails | artifacts/presearch_triage_audit_2026_12_24/report.json; artifacts/presearch_triage_audit_2026_12_24/summary.md |
| gt_beacon_bench | EXPLORATORY | GT-BEACON synthetic bench-validity only: BENCH_UNUSABLE (I1-I3 static guards fail F1/F3, F2 pass; H1/H2 not evaluated); 5/5 selector invariance tests pass; no real-data claim | artifacts/gt_bench_2026_12_25/report.json; artifacts/gt_bench_2026_12_25/summary.md |
| mitbih_external_negative | NEGATIVE | MIT-BIH external one-shot TEST (frozen gate-blind protocol, DS2 21 records, 202 excluded): FAIL — criterion 1 L3+ 9/80=11.25% (p=.987); criterion 2 selective 5/20=25%; issued 77; L4+ 0; L5+ 0; no tuning/retry | artifacts/external_mitbih_2026_12_25/test_report.json; docs/beacon_2026/manuscript_reliability_audit_en.md |
| apnea_external_negative | NEGATIVE | Apnea-ECG external one-shot TEST (frozen gate-blind protocol, 15 records, 30/class): FAIL — criterion 1 L3+ 7/60=11.67% (p=.969); criterion 2 selective 3/15=20.0%; issued 50; L4+ 3; L5+ 2; no tuning/retry | artifacts/external_apnea_2026_12_25/test_report.json; docs/beacon_2026/manuscript_reliability_audit_en.md |

All positives carry disclosed limitations: post-hoc TRAIN selection, small n, family overlap, gate-conditioned composite selection for H4/SC6. No SOTA, causal, physical or human-validity claim is supported.
