# Verifiable Counterfactual Cards for Time Series: A Verification Protocol, Selective Issuance, and an Honest Replication Experience

## Abstract

Counterfactual explanations for time-series classifiers are usually built as a minimal perturbation of a window that flips the model's prediction. For applied use a valid flip is not enough: one needs to know which real intervals were replaced and with which training fragments, whether the effect survives a different donor, noise or a shift, whether it is specific rather than an artifact of arbitrary intervals, whether it can be replayed, and whether the method may refuse. We treat counterfactual explanations as executable cards — intervals plus fragments of TRAIN donors of another class — and study reliability and selective issuance rather than flip generation. We propose a donor-isolated protocol (donor bank disjoint from the fitting data) with gates for held-out transport, calibrated specificity against random and wrong-class intervals, seam and range, noise stability and delay invariance, levels L0–L5, replay, and a selective policy built on working confidence W. Across ten frozen leak-free one-shot TEST protocols, four passed both pre-registered criteria: MiddlePhalanxOutlineAgeGroup (L3+ 48.3%, selective 90.5% at 35.0% coverage; Wilson lower bound 71.1%, accuracy 0.500), MiddlePhalanxTW (L3+ 64.8%, top-25% 32/32 = 100%, Wilson lower bound 89.3%, accuracy 0.500), FloodModeling1_disc (L3+ 60.0%, top-25% 19/20 = 95.0%, Wilson lower bound 76.4%, accuracy 0.925) and FloodModeling3_disc (L3+ 47.5%, top-25% 19/20 = 95.0%, accuracy 0.9125). Six were negative, mostly on the selective criterion; one aborted; a replication of the frozen selective recipe on four unburned datasets passed 0/24 blocks. On 42 clean development blocks, accuracy had no positive association with validity (vs L4+ Spearman ρ = −0.27, Pearson r = −0.57; with TEST rows, n = 57: −0.14 and −0.23). Three exploratory TRAIN-only audits found no viable gate-blind policy, rejected pre-search refusal, and reduced confidence-tier certification to a measurement caution. The contribution is an evaluation-protocol and audit benchmark — not a state-of-the-art explainer, a causal or human-usefulness claim, or a formal selective-risk guarantee.

**Keywords:** counterfactual explanations, time series, verification protocol, selective explanation, risk–coverage, replication, negative results

## 1. Introduction

Counterfactual explanations for time-series classifiers are normally constructed as a small perturbation of an input window that moves the model from a predicted class A to an alternative class B. Existing methods such as Native Guide, DiscoX, CoMTE and FastPACE optimise validity, sparsity, proximity and/or search speed (Ates et al., 2021; Bahri et al., 2024; Delaney et al., 2021; Refoyo et al., 2026). In an applied setting, finding *some* perturbation that flips the classifier is not enough. A practitioner wants to know what exactly was replaced and on what grounds, whether the effect persists if the donor is exchanged or the input is slightly noisy or shifted, whether the change is specific to the chosen interval, and whether the procedure can be reproduced by a colleague.

We started from three questions. Can a local counterfactual be built from **real TRAIN fragments** of another class and verified as an executable artifact? Is it **transportable** (the flip survives exchange of donors) and **specific** (random intervals or unrelated donors do not produce the same flip)? Can it be issued **selectively**, only when the evidence is sufficient, with an honest refusal otherwise?

These questions lead to a protocol rather than a new search algorithm. The practical output is a library and command-line tool, `BeaconExplainer`: a card records intervals, donor indices, probabilities before and after, gate outcomes, the level L0–L5, the working confidence W and the model-call count, and replay returns a PASS/FAIL verdict. The main scientific outcome is methodological: high classifier accuracy does not guarantee valid local counterfactual cards, and a frozen selective policy does not transfer automatically to new data.

The paper reports the clean one-shot TEST series in full, including negative and aborted arms; compares the pipeline with proxies for competitor methods; quantifies the relation between accuracy and validity; and adds three exploratory audits on saved TRAIN-only artifacts. The audits address a weakness any selective-explanation proposal inherits: the selection that produced the positives was made on TRAIN and, for some policies, used the same gate information that later certifies the card.

## 2. Related Work and Positioning

**Instance-based and discord-based counterfactuals.** Native Guide modifies the query series with fragments of a real example of the alternative class (Delaney et al., 2021), so building a counterfactual from alternative-class fragments is not new. BEACON adds donor isolation, an interval mask, a multi-stage verification cascade, selective issuance with a right to refuse, and a replayable card. DiscoX replaces anomalous subsequences with nearest subsequences of the target class (Bahri et al., 2024); the overlap is the donor substitution, the difference is the object of study — whether the intervention generalises under donor exchange, noise and shift. CoMTE constructs multivariate counterfactuals by component-wise perturbation (Ates et al., 2021); our data are univariate.

**Search efficiency and metering.** FastPACE and related heuristics aim at fast or locally constrained search (Refoyo et al., 2026). Their planners spend thousands of classifier calls, and a planning budget is not the number of actual queries to the model. We did not run official implementations with metering; our comparison uses proxies at a shared window cap and reports actual mean call counts, so it audits verification gates rather than equal budgets.

**Evaluation studies.** Li et al. (2026) compare 16 methods and variants on 20 datasets and find no dominant method; Kan et al. (2024) compare six methods on 20 univariate and 10 multivariate datasets with three classifiers, add consistency and generation time, and report that counterfactual quality depends on the classifier. Both evaluate a generated counterfactual on a single split; they do not test held-out transport, calibrated specificity against random intervals, seam, noise or delay gates, the right to refuse, or selective issuance.

**Attribution methods.** TimeSHAP, saliency methods, KernelSHAP and LIME produce importance scores but not an executable intervention with a transfer test (Bento et al., 2021; Lundberg and Lee, 2017; Ribeiro et al., 2016). Our Shapley segment map showed parity with KernelSHAP at 512 samples on 12 TRAIN cases and is not claimed as a new attribution method.

**Selective prediction and conformal risk control.** Selective classification supplies the language of refusal and coverage (Geifman and El-Yaniv, 2017), and its evaluation has been reviewed and benchmarked (Hendrickx et al., 2024; Pugnana et al., 2024; Traub et al., 2024). Conformal risk control and learn-then-test give formal guarantees under exchangeability and a suitable loss (Angelopoulos et al., 2024, 2025), but exchangeability is not given for time series (Barber et al., 2023). The policy in BEACON is empirically calibrated (logistic regression with isotonic calibration) and carries no conformal guarantee. The closest general idea to our triage audits is learning to reject low-quality explanations with a post-hoc rejector (Stradiotti et al., 2025); our audits ask whether an interval card can be refused before or immediately after search. No user study was run, and no human-usefulness claim is made.

## 3. Method

### 3.1. Setting and model-relative cards

Given a fitted classifier `f`, a window `x`, a predicted class A and an alternative class B, the explainer searches for single contiguous intervals from a length grid (default 5–24 steps, capped at 35% of the window length) such that replacing the interval with a fragment of a TRAIN donor of class B changes `f(x)` to B. The official TRAIN split is divided into `fit` (model training) and `donor` (search and policy calibration) parts by stratified 70/30 splits with fixed seeds; the model never sees the donor bank, and validation and query windows are hidden from it. For example, the 400 TRAIN windows of MiddlePhalanxOutlineAgeGroup became 280/120 and then 196/84, and the 399 windows of MiddlePhalanxTW became 279/120 and then 195/84.

A card is valid relative to a specific model `f` and replacement operator. It does not establish causality, physical realizability or the correctness of the model's prediction; in several protocols the primary model's TEST accuracy is about 0.50, so what is certified is the sensitivity of that model on a selected window.

### 3.2. Gates and levels

Candidates that flip the model on both working donors are issued and pass through these gates:

1. `transport_pass` — the flip persists on two held-out donors of class B not used in search and, in corrected protocols, not seen during fitting.
2. `specificity_calibrated` — no donor of a wrong class flips the model to B, and at most 0.10 of 100 random intervals of the same geometry flip it (separate seeds for ranking and final check).
3. `minimal` — required for multi-component masks.
4. Seam and range checks — boundary jumps do not exceed the TRAIN 99th percentile and values stay within TRAIN min/max.
5. `noise_stable` — the flip persists under at least 4 of 5 Gaussian-noise repeats at 0.10 of the TRAIN standard deviation.
6. `delay_pass_unchanged` — the mask remains successful after shifting window and donors by 10% of the length.

L0 is a refusal; L1 means the flip holds on working donors only; L2 adds transport; L3 adds specificity and is called *valid portable*; L4 (`strong_except_delay`) adds minimality, seam/range and noise; L5 (`strong_with_delay`) adds delay invariance. Working confidence W is the mean of four working-gate components — `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`, and `min(noise_ranking_both_flip/4, 1)` — used for ordering and selective issuance. W is not an independently calibrated probability.

### 3.3. Leak-free target selection

In the early all-target experiments, `explain_best_target` ranked alternative targets by `verification_level`, which includes the held-out transport gate; because the target was chosen partly by the outcome it was later evaluated on, those experiments carried a selection bias, which was identified and corrected. In the corrected default, `selection="working"`, targets are ranked only by working features: issued status, W, target probability before and after, and class label. All clean results use this mode; candidate selection inside a target used `length_balanced` except SyntheticControl, whose protocol recorded `margin_top`. The distinction that matters is between *target selection* and *selective policy*: several policies below are functions of gate outcomes or post-edit statistics and are marked as gate-conditioned composites, with selective performance partly by construction.

### 3.4. Selective policy

For MiddlePhalanxOutlineAgeGroup a policy was frozen before TEST: 12 independent working-only features (probabilities and margins before and after, working margin, candidate statistics, interval geometry, distances to donors) were median-imputed and z-scored, passed to an L2 logistic regression with C = 0.03, isotonic-calibrated, and thresholded at 0.50 with a pre-specified top-up to coverage of at least 25%. The features contain no gate outcome, W, random-flip rate, or transport, seam, noise or delay indicator. Hyperparameters were fixed on TRAIN and not changed after TEST; realised coverage was 35.0%. Other protocols pre-registered top-25% policies: H4 predicts training-fold `transport_pass` from five working features and adds rank(W); SC6 uses no W but includes post-edit, gate-conditioned features (`p_target_after`, `margin_top1_top2_after`, `interval_len_frac`, mask geometry); PV4 uses feature-level pre-verification features only; H1 ranks by working features.

### 3.5. Diversity-aware audit of candidates

In a budget-matched TRAIN comparison, selecting the top 25% of candidates by working margin did not outperform random selection with matched geometry (`random_geometry_matched`). We therefore introduced `length_balanced`: a round-robin over interval lengths, taking the best working margin within each length. On 180 TRAIN pairs it produced +16 L3+ and +13 L4+ cases without regressions relative to the margin rule (76 versus 63 L4+; 90 versus 74 L3+). Much of the apparent gain from candidate ranking is thus diversity of mask geometry; the margin ranker itself is not a strength of the method.

## 4. Evaluation Protocol and Evidence Array

We distinguish three levels of evidence. (1) **Clean leak-free one-shot TEST**: the protocol was frozen before the official TEST was read, target selection was working-only, TEST was used once and burned; reports record `official_test_arrays_read: true` and `official_test_burned: true`. (2) **Historical policy-level TEST** (ElectricDevices, Wafer, LargeKitchenAppliances): these used legacy target selection based on `verification_level`, so the numbers are policy-level, not unbiased confirmations of transport. (3) **Development TRAIN**: donor-isolated experiments, or the 42 clean development blocks; exploratory.

Each clean protocol pre-registered two co-primary criteria: criterion 1, L3+ validity of at least 30% of all TEST cases with one-sided exact binomial p < 0.05 against p0 = 0.20; criterion 2, selective L3+ precision of at least 80% at coverage of at least 25%. Both were required. Computers used a stricter criterion 1 (L3+ ≥ 50%, p < 0.05 against p0 = 0.30, transport among issued ≥ 75%). Abort rules were fixed in advance (a protocol aborts if a class yields fewer than five TEST windows). A read-only benchmark collects 82 rows: 15 clean TEST rows, 42 clean development blocks, 10 policy-level TEST rows and 15 historical all-target rows.

The 42 clean development blocks come from seven unique datasets (30 next-generation blocks plus 24 replication blocks, 12 duplicates removed), three model families and two configurations, with 60 cards per block. Adding clean TEST rows gives 57 rows, which are not independent: they share datasets, windows and model fits, and several TEST rows are secondary arms on the same TEST windows. P-values on this table are descriptive, without cluster correction.

## 5. Results

### 5.1. Clean leak-free one-shot TEST

Table 1 lists the ten completed protocols and the aborted one. All numbers come from the saved reports of the frozen runs.

| Dataset | Model / config / candidate selection | n | Acc. | L3+ | L4+ | L5+ | Selective policy (precision @ coverage) | Crit. 1 | Crit. 2 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| MiddlePhalanxOutlineAgeGroup | ET current12 / short7 / length_balanced | 60 | 0.500 | **48.3%** (29) | 25.0% (15) | 16.7% (10) | SC-core iso 19/21 = **90.5%** @ 35.0% | PASS | PASS |
| SyntheticControl | logreg_flat / mixed / margin_top | 120 | 0.892 | 50.0% (60) | 47.5% (57) | 4.2% (5) | W = 1, 58/86 = 67.4% @ 71.7% | PASS | FAIL |
| Computers | logreg_flat / mixed / consensus k = 4 | 60 | 0.467 | **68.3%** (41) | 63.3% (38) | 13.3% (8) | frozen SC6 top-25% 11/15 = 73.3% @ 25.0% | PASS | FAIL |
| DistalPhalanxOutlineAgeGroup | logreg_flat / mixed / H1 top-25% | 55 | 0.636 | **45.5%** (25) | 21.8% (12) | 9.1% (5) | H1 top-25% 11/14 = 78.6% @ 25.5% | PASS | FAIL |
| PowerCons | logreg_flat / mixed / short-mask top-25% | 120 | 0.983 | **56.7%** (68) | 52.5% (63) | 25.0% (30) | short-mask top-25% 22/30 = 73.3% @ 25.0% | PASS | FAIL |
| MiddlePhalanxTW | ET current12 / mixed / H4 top-25% | 128 | 0.500 | **64.8%** (83) | 43.8% (56) | 15.6% (20) | H4 top-25% 32/32 = **100%** @ 25.0% | PASS | PASS |
| FloodModeling1_disc | ET current12 / mixed / SC6 top-25% | 80 | 0.925 | **60.0%** (48) | 57.5% (46) | 16.3% (13) | SC6 top-25% 19/20 = **95.0%** @ 25.0% | PASS | PASS |
| FloodModeling3_disc | ET current12 / mixed / SC6 top-25% | 80 | 0.9125 | **47.5%** (38) | 42.5% (34) | 2.5% (2) | SC6 top-25% 19/20 = **95.0%** @ 25.0% | PASS | PASS |
| AsphaltRegularityUni | ET current12 / mixed / PV4 top-25% | 80 | 0.9875 | **33.8%** (27) | 30.0% (24) | 8.8% (7) | PV4 top-25% 12/20 = 60.0% @ 25.0% | PASS | FAIL |
| FloodModeling2_disc | ET current12 / mixed / SC6 top-25% | 55 | 0.9273 | **21.8%** (12) | 21.8% (12) | 1.8% (1) | SC6 top-25% 11/14 = 78.6% @ 25.5% | FAIL | FAIL |
| ProximalPhalanxTW | aborted (class 0 = 2 windows < 5) | — | — | — | — | — | — | — | — |

*Table 1. Clean one-shot TEST series. ET, extra-trees; Acc., TEST accuracy of the primary model; L3+ etc., share of all TEST cases at the level; Crit. 1–2, pre-registered criteria (Section 4). The aborted protocol evaluated zero cards and its TEST is burned.*

On MiddlePhalanxOutlineAgeGroup L3+ was 29/60 = 48.3% (Wilson [36.2%; 60.7%], p = 8.15 × 10⁻⁷ against 0.20) and selective precision 19/21 = 90.5% (Wilson [71.1%; 97.3%]) at 35.0% coverage; 44/60 cases were issued. MiddlePhalanxTW (115 issued) reached L3+ 83/128 = 64.8% (Wilson [56.2%; 72.6%], p = 3.97 × 10⁻²⁸) with H4 selecting 32/128 cards, all L3+ and L4+ (Wilson [89.3%; 100%]), 14 of them L5+. The Flood protocols reached L3+ 48/80 = 60.0% (Wilson [49.0%; 70.0%], p = 5.83 × 10⁻¹⁵) and 38/80 = 47.5% (Wilson [36.9%; 58.3%], p = 3.10 × 10⁻⁸); SC6 selected 20/80 in both with 19/20 = 95.0% L3+ (Wilson [76.4%; 99.1%]). Wilson lower bounds fall below 80% on three of the four positives, and all four selected dataset, model, configuration or policy on TRAIN, two of them bone-age and two Flood siblings.

SyntheticControl (L3+ 50.0%, L4+ 47.5%) failed at W = 1 with 67.4% at 71.7% coverage. Computers k = 4 passed its stricter criterion 1 (L3+ 68.3%, transport among issued 89.1%) but SC6 reached 73.3%; k = 2 had SC6 86.7%, more L5+ (30.0% against 13.3%), fewer calls (13,901 against 17,731) and better delay-unchanged (27 against 11, p = 0.00015). DistalPhalanxOutlineAgeGroup and FloodModeling2_disc failed criterion 2 at 78.6%, the latter also criterion 1 (L3+ 21.8%; class 0 0/40); PowerCons reached 73.3% and AsphaltRegularityUni/PV4 60.0% after 88.9%/84.4% in development. ProximalPhalanxTW aborted with zero cards because class 0 had two windows; its TEST is burned.

### 5.2. Accuracy is not counterfactual validity

Table 2 reports rank and linear correlations between TEST accuracy and the share of valid cards.

| Relation | n | Spearman ρ | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| accuracy vs L3+ | 42 | −0.039 | 0.805 | −0.180 | 0.255 |
| accuracy vs L4+ | 42 | −0.270 | 0.084 | **−0.573** | **7.4 × 10⁻⁵** |
| accuracy vs L4+ (plus 10 primary clean TEST rows) | 52 | −0.085 | 0.549 | −0.185 | 0.188 |
| accuracy vs L3+ (plus clean TEST rows) | 57 | −0.103 | 0.446 | −0.230 | 0.085 |
| accuracy vs L4+ (plus clean TEST rows) | 57 | −0.137 | 0.309 | −0.226 | 0.091 |

*Table 2. Association between classifier accuracy and counterfactual validity across 42 clean development blocks and with clean TEST rows added. P-values are descriptive and ignore the dependence between rows.*

The association is absent to weakly negative; it is not a law of negative correlation. Adding the TEST rows weakens it, and the ten primary clean TEST rows alone (n = 52) give ρ = −0.085 (p ≈ 0.549) and r = −0.185 (p ≈ 0.188). Family means show the same decoupling: extra-trees current12 had accuracy 0.777 and mean L4+ 0.164, logistic regression 0.729 and 0.189 (maximum 0.517), MLP 0.690 and 0.155. On Computers, logistic regression with accuracy 0.461 produced 51.7% L4+ against 21.7% for extra-trees with 0.771; in the historical policy-level ElectricDevices/Wafer experiments, extra-trees with accuracy 0.550 produced 2.1% L4+ against 49.3% for MLP with 0.493, and extra-trees with 0.975 produced 12.5% against 57.5% for logistic regression with 0.775 (these carry the target-selection erratum). The defensible claim is the absence of a positive proxy: the results give no support to the assumption that a more accurate model admits more locally valid cards.

### 5.3. External replication of the frozen selective recipe is negative

The frozen SC-core recipe (C = 0.03, 12 features, isotonic calibration, threshold 0.50 with top-up) was applied unchanged to four unburned datasets: ProximalPhalanxTW, Computers, DistalPhalanxOutlineAgeGroup and SemgHandSubjectCh2. Across 24 blocks of 60 cards, **0/24** passed the gate (L3+ ≥ 30% and selective precision ≥ 80% at coverage ≥ 25%, in both leave-one-seed-out and window-grouped cross-validation). The best window-grouped result was 78.1% (25/32) on DistalPhalanxOutlineAgeGroup with extra-trees and short masks, one hit short, and that block had 5% L4+. On Computers with logistic regression, validity was strong (L3+ 53.3%, L4+ 51.7%) but selective precision was 66.7%. No new TEST splits were opened, so this is a TRAIN-level transfer test.

### 5.4. Proxies for competitor methods and the diversity audit

On 180 TRAIN pairs with a shared cap of 5,000 windows evaluated per case — but not equal actual model calls (mean 497 for the Native-Guide occlusion proxy, 915 for SHAP intervals, 599 for LIME intervals, 2,654 for legacy BEACON) — the proxies produced high raw flip rates: 180/180, 176/180 and 148/180. Under the same gates, verified L4+ was reached by only 16 (8.9%), 18 (10.0%) and 1 (0.6%) pairs, against 63 (35.0%) for the legacy `beacon_fixed` policy with margin ranking; the dominant failures were transport and noise stability. Raw flip rate is almost uninformative about survival under donor exchange, and the point is visible because the same gates are applied to all arms. This is an audit of verification gates, not a state-of-the-art benchmark.

The same pairs show that the ranking component is weak: `random_geometry_matched` reached 65/180 L4+ against 63/180 for the margin policy, and `length_balanced` reached 76/180 L4+ and 90/180 L3+ against 63/180 and 74/180. The gain comes from the gate and audit pipeline together with geometry diversity, not from margin ordering. Official implementations with a metered call counter were not run, so the comparison cannot support a performance ranking against published methods.

### 5.5. Negative results

The negative record extends beyond the TEST table:

- **Multi-donor consensus.** k = 3 was negative on TRAIN; k = 4 gave a conditional gain in transport and selective metrics at the cost of coverage, donors and calls, and was not confirmed on TEST.
- **No universal selective policy.** On the 42 clean blocks the SC12 recipe passed 1/42 blocks and the best simple policy, SC6_rankavg, passed 8/42 (38.1% of eligible blocks); no candidate-audit improvement over `length_balanced` was found.
- **Substrate, selector and alternative models.** A local substrate (bin/FFT/Local features plus MiniRocket) did not improve accuracy and validity simultaneously; prototype donors, linear current12, local-multiscale and raw extra-trees produced 0–2 strong cards; a v1 occlusion variant was worse than SHAP and LIME; interpretable BEACON-C/R/CD models and class descriptions did not beat their baselines. On four saved candidate artifacts (240 pairs), `ranked_cal` already matched the oracle on L4+/L5+ in three ElectricDevices pools, and on Phalanges the best working-only variant added one L4+ pair under noisy controls, which does not support a redesign.
- **Weak and boundary experiments.** With T = 720 (Refrigeration, ScreenType), validity rose to 40–47% L4+ but selective precision stayed below 80%. Adaptive lengths gave 15/60 L3+ and 10/60 L4+ on LargeKitchen TEST against 34/60 and 21/60 on TRAIN. Boundary refinement was withdrawn after 30 controls (4 → 3/180). Fresh searches 4–8 found no new strong candidate (CricketX development L3+ 14/60 = 23.3%, best selective 8/15 = 53.3%; ECG200 borderline, logistic regression L3+ 28.3%, top-25% at most 12/15 = 80%); PPAG TEST was burned by an abort protocol with zero cards.
- **Exploratory pre-verification study.** PV4 passed 12/42 blocks (12/21 eligible, 57.1%) and reached 84/90 = 93.3% on MiddlePhalanxTW development, but L4+ precision was 63/90 against 89/90 for H4, with residual target-selection circularity; the study is exploratory.

### 5.6. TRAIN-only audits

The clean TEST series cannot tell whether a policy could refuse a card *before* verification, because the positives were selected on TRAIN and several policies use gate outcomes. We therefore ran three read-only audits on saved TRAIN-only artifacts: the 42 clean development blocks (2,520 cards) and 24 development files (1,680 cards, eight datasets, overlapping in origin with some block datasets). All three are exploratory, TRAIN-only, and post-hoc in that their endpoints and scores were informed by earlier TRAIN diagnostics; none opened a TEST or loaded data. In every saved row the target had been chosen by `explain_best_target(selection="working")`, which ranks targets by issued status, W, target probability after and before, and target class. "Gate-blind" and "pre-search" below therefore mean *feature-level* blindness to W and post-edit statistics, not independence from target selection.

#### 5.6.1. Gate-blind prospective triage and split conformal risk control

The primary endpoint tested whether the advantage of gate-conditioned policies is visible in L3+ selection on the 42 blocks. The pre-specified contrast `H4 − PV4` in top-25% L3+ precision under leave-one-seed-out cross-validation was Δ = −0.003 (unit-bootstrap 95% CI [−0.038; +0.033]; dataset-cluster [−0.059; +0.046]; 38% of blocks positive), window-grouped Δ = +0.011 [−0.059; +0.075]. The circularity hypothesis was **not confirmed** at this endpoint; a dev-only gap (+0.106, +0.112) did not replicate. The **secondary, post-hoc** endpoint at L4+ was positive: Δ = +0.089 [+0.041; +0.143] on blocks and +0.184 [+0.148; +0.229] on development, both intervals excluding zero — a localisation of the gate-conditioned signal in L4+ selectivity, not confirmation of a circularity gap in L3+.

Under leave-one-dataset-out transfer a gate-blind policy had to reach L3+ precision ≥ 80% at coverage ≥ 25% on at least 6 of 8 development datasets. Only seven datasets had eligible files (Sleep contributed none), so the denominator is 7 and the 6/8 threshold could still be met by 6/7, but it was not met (best 3/7). No gate-blind score met it: PV4 passed 8/24 files and 1/7 eligible datasets (mean LODO L3+ 0.672); `V2_rankavg_mean` 12/24 files and 1/7 (0.725); the best file-level score, `V2_logistic_L4`, 15/24 files (15/22 eligible) with mean 0.745 but only 3/7 eligible datasets. Gate-conditioned references failed as well (H4 13/24 files, 1/7 datasets, 0.719; SC6 14/24, 3/7, 0.732).

A split conformal risk-control stress test at α = 0.20 did not produce a usable bound and is reported as a measured failure of its assumptions. Rows share donors, seeds, windows and datasets, so exchangeability does not hold: the pre-specified ratio rule `(E + 1)/(S + 1) ≤ α` left 63–94% of block folds empty, satisfied risk ≤ α on 0.03–0.21 of block folds and 0.03–0.43 of development folds, and violated the bound in 0.31–0.72 of non-empty folds (pooled conditional risk 0.20–0.31 against nominal 0.20). A marginal reference `(E + 1)/(n + 1) ≤ α` buys coverage but violates conditional risk in 60–78% of non-empty folds. No conformal guarantee over card validity is claimed or obtained.

Class-conditional risk was far from uniform. On development files with PV4, within-dataset L3+ precision gaps between classes with at least ten selected cards were: FloodModeling1_disc 0.30 on class 0 against 0.82 on class 1, FloodModeling2_disc 0.18 against 0.88, FloodModeling3_disc 0.38 against 0.84, bone-age 0.00, 0.25 and 0.43. A Mondrian per-class variant did not equalise the gaps while retaining coverage: zero-selected class cells rose from 0.36–0.40 to 0.52–0.56, so minority classes were deselected rather than certified. At per-class sample sizes of roughly 2–15 selected cards, class-conditional guarantees are not feasible here.

#### 5.6.2. Confidence-qualified gate certification

The second audit asked whether finite-sample Clopper–Pearson (CP95) tiers derived from stored gate booleans add information beyond the official levels. Transport 2/2 held-out donors gave a lower bound of 0.1581 against τ_T = 0.15; conservative specificity 90/100 (at most 10 wrong flips per 100) gave 0.8238 and optimistic 100/100 gave 0.9638 against τ_S = 0.8; noise stability 4/5 gave 0.2836 and 5/5 gave 0.4782 against τ_N = 0.4; nominal joint bounds were 0.120, 0.048 and 0.048 for tiers 3–5. Raw donor and random-flip counts are not stored, only booleans, so transport assumes two held-out donors and specificity uses the conservative 90/100 contract; neither is an observed raw count. On 15 of 24 development files `working_gate_diagnostics` is empty, so noise counts are missing for 1,008 issued rows and were conservatively treated as 4/5.

Calibration appeared perfect — realised precision 100% on all non-vacuous files (24/24 at tier 3, 9/24 at tier 4, 8/24 at tier 5) — but this is **tautological**: official L3+/L4+/L5+ labels are deterministic functions of the same gate booleans from which the tiers are built, so certified sets are subsets of the labels they are scored against. Pooled certified coverage was 47.8%, 9.2% and 1.8% for tiers 3–5, and empty certified sets are vacuous, not passes. Under leave-one-dataset-out ranking L3+ precision did not change (Δ = 0.000); for L4+ the `cp_level` ranking lost 0.079 at matched 25% coverage (AP −0.210) and `cp_strength` was unchanged. The tiers demoted many cards: on development L4+ fell from 678 to 154 and L5+ from 133 to 31; on blocks L4+ from 427 to 274. A stricter specificity threshold (τ_S = 0.85) or a single held-out donor empties tiers 3–5 (only cp levels 0–2 remain), while τ_N = 0.28 raises development tier-4 coverage to 40.4%. The pre-specified verdict is **MEASUREMENT_CAUTION_NOT_A_METHOD**: the exercise prices a finite-sample argument in coverage and flags a risk of cosmetic relabelling, but it is not a certification method.

#### 5.6.3. Pre-search refusal from G0 features

The third audit asked whether a card can be refused *before* the donor search from pre-edit observables G0 (target probability before replacement, entropy, margin, rank). Six scores were fixed before scoring: four rank averages, a single-feature score on `p_target_before`, and a logistic model on the six G0 features. The pre-specified rule required either L3+ precision ≥ 80% at coverage ≥ 25% on at least six development datasets under LODO, or PV4 precision within 5 percentage points with a cut of at least 40% in mean model calls per selected card. **All six scores failed both parts, and pre-search triage is rejected on these artifacts.** Dataset-level LODO pass was 0/8 datasets (0/7 with eligible files) for every score. The best score, `PS_logistic_G0_L3`, reached development mean L3+ of 0.522 (leave-one-seed-out) and 0.549 (window-grouped) against 0.681 and 0.667 for PV4 (paired difference −0.159, 95% CI [−0.246; −0.080]; dataset-cluster [−0.277; −0.039]), and only 3/24 files passed; on the 42 blocks its mean L3+ was 0.400, below random (0.439). Selected-subset model calls fell by only 0.9–18.0% relative to PV4, with a 15.9–28.7 percentage point loss in precision; the apparent 71–79% saving of total calls is structural, since PV4 can only be computed after the full search. Class-conditional thresholds did not improve worst-class precision for any score. The choice of scores and signs was post-hoc, and residual target-selection provenance remains: "pre-search" is feature-level G0 observability only. Refusal before search is not supported on these artifacts; this is not a proof that no G0 feature set could work on prospectively generated cards.

## 6. Discussion and Limitations

**What the positives support.** Four clean one-shot protocols passed both criteria after post-hoc TRAIN selection of dataset, model, configuration and policy; two belong to the bone-age family and two are Flood siblings, and the pipeline can produce cards that pass a strict cascade on some frozen protocols, not reliably. Class imbalance was strong on MiddlePhalanxTW (class 5: 7/30 L3+, n = 128), and the Flood top-25% was heavily class 1 (18/20 with 34/40 L3+ against 14/40 in FloodModeling1_disc; 20/20 with 30/40 against 8/40 in FloodModeling3_disc).

**Gate-conditioned composite selection is partly circular.** W is the mean of four audit-gate components, `ranked_cal` already maximises the same gate tuple during mask selection, and H4 predicts training-fold `transport_pass` from five working features and adds rank(W). Criterion 2 on MiddlePhalanxTW (32/32) is therefore post-verification composite selection, partly true by construction, not prospective triage; SC6 on both Flood datasets contains post-edit, gate-conditioned features and is likewise partly by construction, with class-1 enrichment; the SC-core policy uses 12 working and post-edit features fitted on TRAIN L3 labels. Criterion 1 is unaffected. PV4, with feature-level pre-verification features only, reached 60.0% on a fresh TEST after 88.9%/84.4% in development, illustrating optimistic-development risk. The audits in Section 5.6 found the gate-conditioned advantage only at L4+ and no viable gate-blind policy.

**Historical leakage and burn discipline.** Target-selection leakage in early all-target protocols was corrected; ElectricDevices, Wafer and LargeKitchenAppliances TESTs are policy-level evidence only. All clean TESTs are burned, and remaining unburned univariate datasets were exhausted by screens 1–8.

**Low accuracy and reporting anomalies.** Several primary models have near-chance accuracy (MiddlePhalanxOutlineAgeGroup 0.500, LargeKitchenAppliances 0.533); a card certifies sensitivity of a model on a window, not the truth of its prediction. The frozen MiddlePhalanxTW protocol had a typo in TRAIN counts (16/109/58/20/17/180 instead of 57/84/43/30/25/160) with no effect on sampling or metrics. For Flood, an erratum records W at 24/45 on L4+ against 27/45 on L3+, and PV4 window-grouped at 31/45. Two technical retries occurred in the MiddlePhalanxOutlineAgeGroup run (one before TEST was loaded, one after cards were computed but before results were written or viewed); protocol, model and threshold were unchanged, and TEST is burned.

**Limitations.** (i) All four positives rest on post-hoc TRAIN choices. (ii) TEST sizes are 60, 128, 80 and 80, with wide intervals; selective Wilson lower bounds fall below 80% on three positives. (iii) Class imbalance and enrichment are strong on both Flood datasets and MiddlePhalanxTW. (iv) Bone-age datasets overlap across protocols and the Flood pair is a sibling replication; there is no independent domain replication. (v) Several policies are gate-conditioned composites. (vi) There is no human evaluation, no official counterfactual baseline with metered calls and no formal selective-risk guarantee. (vii) The three TRAIN-only audits are exploratory, share origins with development blocks and do not replace a prospective TEST; the confidence-tier arm is limited by missing raw counts and by the tautology between gate booleans and level labels. (viii) L4+ selectivity remains open.

## 7. Conclusion

The value of this work lies less in a new explanation method than in what it makes visible:

1. **How to test counterfactual interval explanations strictly**: donor isolation, held-out transport, calibrated specificity, seam/range, noise and delay gates, levels L0–L5, replay, and a burn registry for TEST splits.
2. **How selective issuance behaves**: calibrated working-only confidence works on some frozen protocols (MiddlePhalanxOutlineAgeGroup with SC-core isotonic; MiddlePhalanxTW with H4; both Flood datasets with SC6) and breaks on others (SyntheticControl, Computers k = 4, DistalPhalanxOutlineAgeGroup, PowerCons, AsphaltRegularityUni with PV4, 0/24 replications). In several positives the selective advantage is a gate-conditioned composite and partly by construction.
3. **That classifier accuracy is not a positive proxy** for local counterfactual validity in these data.
4. **Which negative results to keep**: gate-blind prospective triage is not viable on saved TRAIN artifacts, pre-search refusal is rejected, and confidence-tier certification reduces to a measurement caution.

Future work should address formal selective-risk guarantees under realistic dependence, official counterfactual baselines with a shared metered call counter, multivariate series, human evaluation of cards, and a genuinely new prospective TEST with protocols fixed before any access.

## 8. Reproducibility

Each clean TEST protocol was committed before the official TEST was read, and reports record that arrays were read and the split burned; a registry lists all burned splits. The read-only benchmark collecting the 82 evidence rows is rebuilt by a single script from the reports. The explainer is distributed as a library with a command-line entry point; cards include mask, donor indices, probabilities, gate outcomes, level, W and call count, and replay reproduces the PASS/FAIL verdict from stored inputs. The artifacts used in the audits are saved feature files; the audit runners are deterministic and read only those files, without loading data or opening TEST. Software versions, seeds and configuration hashes are recorded in the project ledger.

## References

1. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal Risk Control. ICLR. arXiv:2208.02814.
2. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., Lei, L. (2025). Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. Annals of Applied Statistics 19(2):1641–1662. DOI: 10.1214/24-AOAS1998.
3. Ates, E., Aksar, B., Leung, V. J., Coskun, A. K. (2021). Counterfactual Explanations for Multivariate Time Series. arXiv:2102.09486.
4. Bahri, O., Li, P., Filali Boubrahimi, S., Hamdi, S. M. (2024). Discord-based counterfactual explanations for time series classification. Data Mining and Knowledge Discovery 38:3347–3371. DOI: 10.1007/s10618-024-01028-9.
5. Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. Annals of Statistics 51(2). DOI: 10.1214/23-AOS2276.
6. Bento, J., Saleiro, P., Ribeiro, M. (2021). TimeSHAP: Explaining Recurrent Models through Sequence Perturbations. KDD. DOI: 10.1145/3447548.3467166.
7. Delaney, E., Greene, D., Keane, M. T. (2021). Instance-based Counterfactual Explanations for Time Series Classification. ICCBR. DOI: 10.1007/978-3-030-86957-1_3; arXiv:2009.13211.
8. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS. arXiv:1705.08500.
9. Hendrickx, K., Perini, L., Van der Plas, D., Meert, W., Davis, J. (2024). Machine learning with a reject option: a survey. Machine Learning 113:3073–3110. DOI: 10.1007/s10994-024-06534-x.
10. Kan, S., Rezaei, M., Liu, H. (2024). Benchmarking Counterfactual Interpretability in Deep Learning Models for Time Series Classification. arXiv:2408.12666.
11. Li, P., et al. (2026). Counterfactual Explanation Bake-Off: A Review and Experimental Evaluation for Time Series Classification. Machine Learning 115:114. DOI: 10.1007/s10994-026-07056-4.
12. Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
13. Pugnana, A., Perini, L., Davis, J., Ruggieri, S. (2024). Deep Neural Network Benchmarks for Selective Classification. DMLR 1(17):1–58. arXiv:2401.12708.
14. Refoyo, M., Boleas, Y., Luengo, D. (2026). FastPACE: Fast PlAnning of Counterfactual Explanations for time series classification. Data Mining and Knowledge Discovery. DOI: 10.1007/s10618-026-01242-7.
15. Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
16. Stradiotti, L., Pesenti, E., Teso, S., Davis, J. (2025). Knowing What You Cannot Explain: Learning to Reject Low-Quality Explanations. arXiv:2507.12900.
17. Traub, L., et al. (2024). Overcoming Common Flaws in the Evaluation of Selective Classification Systems. NeurIPS. arXiv:2407.01032.
