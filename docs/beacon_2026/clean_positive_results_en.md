# Clean positive confirmatory results (December 2026)

This note summarizes two one-shot, leak-free TEST results: MiddlePhalanxOutlineAgeGroup (MPAG, 19 December 2026) and MiddlePhalanxTW (22 December 2026). Both official TEST splits were opened once and are burned. Results below come from the saved JSON reports.

## 1. What was confirmed

Each run had two pre-registered co-primary criteria. Criterion 1 required an L3+ valid-portable rate of at least 30% of all TEST cases, with a one-sided exact binomial p<0.05 against p0=0.20. Criterion 2 required selective L3+ precision of at least 80% at coverage of at least 25%. L3+ is an issued card passing the transport and calibrated-specificity gates; L4+ is `strong_except_delay`; L5+ is `strong_with_delay`. Both criteria were required.

**MPAG.** Primary `extra_trees_current12` / `short7_b25`, 60 cases (20/class), 44/60 issued (73.3%), TEST accuracy 0.500 (validation 0.758, donor 0.762). Criterion 1 passed: L3+ 29/60 = 48.3% (Wilson 36.2–60.7; p=8.15e-7 against 0.20). Criterion 2 passed: the frozen SC-core logistic-plus-isotonic policy selected 21 cards (coverage 35.0%), with 19 L3+ hits, precision 90.5% (Wilson 71.1–97.3), recall 65.5%, and no top-up added. Overall L4+ was 15/60 (25.0%) and L5+ 10/60 (16.7%). The policy used threshold 0.50 and a pre-specified top-up to at least 25% coverage.

**MiddlePhalanxTW.** Primary `extra_trees_current12` / `mixed_b25`, 128 cases (selected class counts 25/30/23/11/9/30 from six classes), 115/128 issued (89.8%), accuracy 0.500 (validation 0.592, donor 0.631). Criterion 1 passed: L3+ 83/128 = 64.8% (Wilson 56.2–72.6; p=3.97e-28 against 0.20). Criterion 2 passed: H4 (`H4_decomp_T_W`) top-25% selected 32/128 cards (coverage 25.0%), with 32/32 L3+ (100%, Wilson 89.3–100), 32/32 L4+ and 14/32 L5+ (43.8%). Overall L4+ was 56/128 (43.8%) and L5+ 20/128 (15.6%). H4 is a five-feature logistic model for the training-fold `transport_pass` gate; it ranks issued cards by average rank of P(transport_pass) plus average rank of W. In a TRAIN-only cross-seed check, six directed transfers placed 29–30 of 30 top cards in L3+ and L4+; the frozen model scored 30/30, 29/30 and 30/30 across three independent-seed sets.

## 2. Protocol essentials

- **Frozen before TEST.** Each protocol was committed before the official TEST was read; reports record `official_test_arrays_read: true` and `official_test_burned: true`, and both datasets are marked BURNED in `artifacts/burned_tests.md`. Earlier MPAG script-level failures (one before loading TEST, one before writing card outcomes) left protocol, model, threshold, and policy unchanged.
- **Donor isolation.** Stratified 70/30 splits (seeds 20262101 then 20262102) produced train/validation then fit/donor. MPAG: 400 TRAIN to 280/120 to 196/84. MiddlePhalanxTW: 399 TRAIN to 279/120 to 195/84. Models were fitted only on `fit_idx`; the disjoint donor bank served explainer calibration and was unseen by the model.
- **Working-only target selection.** All runs used `selection="working"` and `candidate_selection="length_balanced"`: the target came from the working interval, and held-out transport, seam, and final gates never selected it.
- **Selective policy.** MPAG used the frozen TRAIN-calibrated working-only SC-core score with threshold 0.50 and a top-up floor of 25% coverage (realized 35.0%). MiddlePhalanxTW used the frozen H4 score to take the top `ceil(0.25*n)` issued cards at fixed coverage of all cases (32 of 128, realized 25.0%).
- **Sampling and abort rules.** MPAG drew 20/class, aborting if any class had <8 or n<48; MiddlePhalanxTW capped at 30/class, skipping empty classes and aborting if <4 classes or <40 cases; ProximalPhalanxTW required ≥5/class.
- **TRAIN preflight.** MiddlePhalanxTW replayed 24 TRAIN validation rows, 0 mismatches (validation 0.592, donor 0.631); DPAG (12), PowerCons (24), and Computers (24) also report 0 mismatches.

## 3. Negative and aborted clean TESTs in the same series

- **SyntheticControl** (n=120): criterion 1 passed (60/120 = 50.0%; p=2.26e-13 against 0.20); criterion 2 failed under the frozen W=1 rule, 58/86 = 67.4% precision (Wilson 57.0–76.4) at 71.7% coverage.
- **Computers k=4** (n=60): criterion 1 passed (41/60 = 68.3%; Wilson 55.8–78.7; p=1.05e-9 against 0.30; transport 49/55 = 89.1%); criterion 2 failed, SC6 top-25% 11/15 = 73.3% (Wilson 48.0–89.1). The k=2 baseline had L3+ 40/60 = 66.7%, SC6 top-25% 13/15 = 86.7%, and L5+ 18/60 versus 8/60 for k=4.
- **DistalPhalanxOutlineAgeGroup** (n=55): criterion 1 passed (25/55 = 45.5%; Wilson 33.0–58.5; p=1.78e-5); criterion 2 failed by one hit, H1 top-25% 11/14 = 78.6% (Wilson 52.4–92.4) at 25.5% coverage. L4+ was 12/55 (21.8%); L5+ 5/55 (9.1%).
- **PowerCons** (n=120): criterion 1 passed (68/120 = 56.7%; Wilson 47.7–65.2; p=1.11e-18); criterion 2 failed, short-mask top-25% 22/30 = 73.3% (Wilson 55.6–85.8) at 25.0% coverage. L4+ was 63/120 (52.5%); L5+ 30/120 (25.0%).
- **ProximalPhalanxTW:** aborted after TEST was opened because class 0 had only 2 TEST windows (<5); zero cards were evaluated and the TEST is burned.

Because both criteria were required, none of these completed negative runs supports a positive confirmatory claim.

## 4. Limitations and circularity

- **Post-hoc TRAIN selection.** Dataset, model, config, and selective policy were chosen on TRAIN: MiddlePhalanxTW by a TRAIN-only search, H4 on TRAIN development, and MPAG's model and policy likewise on TRAIN. TEST results are conditional on these choices.
- **Bone-age family overlap.** MPAG, MiddlePhalanxTW, and earlier phalanx tasks belong to one bone-age family: overlap with prior use, not independent domain replication.
- **Post-verification composite and circularity.** "Leak-free" here means no held-out TEST-label leakage and no tuning on TEST, not prospective pre-verification selection. `W` is the mean of four audit-gate components (`specificity_calibrated_ranking`, `seam_working_pass`, `minimal`, `min(noise_ranking_both_flip/4, 1)`), encoding ranking versions of the L3 specificity gate and three of four L4 gates; `ranked_cal` candidate selection already maximizes the same gate tuple. H4 scores with this `W` and trains on training-fold `transport_pass`. Thus MiddlePhalanxTW criterion 2 (32/32 L3+ and L4+) is partly post-verification gate-composite selection by construction, not independent prospective triage; criterion 1 (absolute L3+ 64.8%) is unaffected. MPAG's selective features also came from working-only gate quantities. Good TEST ranking does not establish an independent validity signal. The frozen MiddlePhalanxTW protocol also contains a copied TRAIN class-count typo (16/109/58/20/17/180 instead of actual 57/84/43/30/25/160 = 399); it did not affect sampling or metrics, and is documented in `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`.
- **Small n, imbalance, and interval width.** n=60 (MPAG) and n=128 (MiddlePhalanxTW, selected counts 9–30/class, one class 7/30 L3+). MPAG's selective Wilson lower bound is 71.1%, below 80%, though its 90.5% point estimate met the criterion; MiddlePhalanxTW's 32/32 gives 89.3%. MPAG L4+ was 25.0%.
- **Accuracy is not the claim.** Both positive runs had TEST accuracy 0.500; cards describe model sensitivity on selected windows, not class-prediction correctness. In the read-only audit benchmark, accuracy and L3+ rate showed no positive association across 42 clean development rows (Spearman −0.039, p=0.80).
- **Prior TEST use.** The older ElectricDevices, Wafer, and LargeKitchenAppliances tests remain policy-level due to a target-selection leakage erratum, and a repository audit found additional earlier TEST use outside the BEACON card line. Only the clean one-shot series counts as leak-free confirmatory evidence. No SOTA, causal, or human-interpretability claim is supported; external replication and human evaluation are absent.

## 5. Reproduction and reports

- MPAG: protocol `artifacts/confirmatory_mpag_test_protocol_2026-12-19.md`; script `scripts/run_confirmatory_mpag_test.py`; report `artifacts/confirmatory_mpag_test_2026_12_19/report.json`; frozen policy `artifacts/next_clean_candidate_2026_12_19/selective_model_short7.json`.
- MiddlePhalanxTW: protocol `artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md`; script `scripts/run_confirmatory_mtw_h4_test.py`; report `artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json`; frozen H4 model `artifacts/confirmatory_mtw_h4_model_2026-12-22.json`.
- Related: `artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json`, `artifacts/confirmatory_powercons_test_2026_12_22/report.json`, `artifacts/confirmatory_proximal_h4_test_2026_12_22/aborted_report.json`, `artifacts/mtw_h4_cross_seed_transfer_2026_12_22.json`, `artifacts/burned_tests.md`, `artifacts/test_usage_audit_2026_12_22.md`, and `artifacts/audit_benchmark_2026_12_19/report.json`.

Preflight without TEST access: `python scripts/run_confirmatory_mtw_h4_test.py --mode train-preflight`. The original TEST runs used `python scripts/run_confirmatory_mpag_test.py --out artifacts/confirmatory_mpag_test_2026_12_19` and `python scripts/run_confirmatory_mtw_h4_test.py --mode test --out artifacts/confirmatory_mtw_h4_test_2026_12_22 --confirm-burn-mtw-test` with a local aeon cache. Both tests are burned: reruns add no confirmatory evidence and must not be used for tuning.
