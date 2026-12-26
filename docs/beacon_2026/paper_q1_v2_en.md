# Pooled-Transport Verification of Counterfactual Interval Cards for Time-Series Classifiers: Two Burned One-Shot ECG Tests and an Unresolved Selective-Issuance Criterion

## Abstract

A counterfactual explanation for a time-series classifier often is an interval replacement that flips the predicted class. A flip alone is insufficient: one needs to know what was replaced, whether the effect survives donor exchange, noise and shift, is specific to the interval, and may be withheld. We treat such explanations as executable cards built from TRAIN donors of another class and study verification and selective issuance rather than flip generation. Verification protocol v1 combines donor isolation, gates for held-out transport, calibrated specificity, seam and range, noise and delay, levels L0–L5, replay, a burn registry and two co-primary criteria; its clean one-shot series comprises 4 positive, 9 negative and 1 aborted protocol. The positives rest on post-hoc TRAIN choices, three external-domain protocols failed both criteria, and a frozen selective recipe passed 0/24 unburned blocks. Three TRAIN-only audits show gate-conditioned circularity at L4+, no gate-blind policy meeting leave-one-dataset-out transfer, failure of split conformal risk control, a measurement caution for confidence tiers, and rejection of pre-search refusal. A new pooled-transport gate version v2 (m = 8 held-out target donors from at least two records, pass if at least 4 of 8 flip; selected on PTB-XL fold 9, not the original 2/2 L3+ definition) was tested one-shot on PTB-XL fold 10 (L3+^pool 105/200 = 52.5%, p = 2.29e-24; criterion 2 3/50 = 6.0% due to a policy scoring flaw) and CinC 2017 Normal-vs-AF (103/200 = 51.5%, p = 4.35e-23; criterion 2 33/50 = 66.0%); both are PARTIAL positives and burned. Selective issuance remains unresolved. This is an evaluation protocol and audit record, not a state-of-the-art explainer, causal claim, human study or selective-risk guarantee.

**Keywords:** counterfactual explanations, time series, verification protocol, selective explanation, external validation, negative results

## 1. Introduction

A counterfactual explanation for a time-series classifier answers a local question: what minimal change to this window makes the model predict another class? Common constructions replace a subsequence with fragments of a real example of the target class or perturb components directly (Ates et al., 2021; Bahri et al., 2024; Delaney et al., 2021; Refoyo et al., 2026). For applied use a single flip is not enough: the reader wants to see which interval was replaced and with which training fragment, whether the result survives a different donor, noise or shift, whether an arbitrary interval of the same shape produces the same flip, and whether the card can be replayed. A method that issues explanations only when evidence is adequate must also be able to refuse, and the value of refusal must be measured.

The gap is twofold. Single-split flip rates do not separate a robust card from an artefact of one donor or one window, and rarely compare against random intervals of matched geometry. A policy fitted to the gate outcomes that later label a card valid will also look accurate by construction; whether a policy can be computed independently of those outcomes requires its own audits. Benchmark studies find no dominant counterfactual method and report that quality depends on the classifier (Kan et al., 2024; Li et al., 2026), but they do not perform held-out transport, calibrated specificity, noise or delay checks, or selective-issuance analysis. Attribution methods produce importance scores, not an executable intervention with a transport test (Bento et al., 2021; Lundberg and Lee, 2017; Ribeiro et al., 2016). Selective prediction supplies the vocabulary of refusal and coverage (Geifman and El-Yaniv, 2017; Hendrickx et al., 2024; Pugnana et al., 2024; Traub et al., 2024); conformal risk control guarantees rest on exchangeability (Angelopoulos et al., 2024, 2025), which time-series rows sharing donors, seeds and datasets do not satisfy (Barber et al., 2023). A recent line learns to reject low-quality explanations post hoc (Stradiotti et al., 2025).

We define **verification protocol v1** — cards are intervals plus TRAIN donor fragments, the donor bank is isolated from the fitting data, and each card passes a gate cascade and receives a level L0–L5 — and report its clean one-shot series in full. We then summarise three TRAIN-only audits testing whether the selection producing the positives can be reproduced without looking at the gate outcome it certifies. Finally, we introduce **gate version v2**, a pooled-transport criterion adopted when the original 2/2 gate limited validity on beat-level ECG data: transport is evaluated on m = 8 held-out donors from at least two records and passes if at least 4 of 8 flip, with endpoint L3+^pool kept distinct from original L3+. The gate was selected on PTB-XL fold 9 and tested one-shot on fold 10 and CinC 2017; both tests meet criterion 1 and fail criterion 2.

## 2. Protocol v1: cards, gates, and rules of evidence

### 2.1 Cards and donor isolation

Given a fitted classifier f, a window x, predicted class A and alternative B, the explainer searches single contiguous intervals from a length grid (default 5–24 steps, capped at 35% of the window length) so that replacing the interval with a fragment of a TRAIN donor of class B changes f(x) to B. The official TRAIN split is divided into fit (model training) and donor (search and policy calibration) parts; the model never sees the donor bank. A card stores the mask, donor indices, probabilities before and after, gate outcomes, level, working confidence W and model-call count; replay from stored inputs must reproduce the verdict. Validity is relative to a model and replacement operator: a card certifies the sensitivity of that classifier on a window, not causality, physical realizability or prediction correctness. Several primary models have near-chance TEST accuracy (0.500).

### 2.2 Gates and levels

Issued candidates (flip on both working donors) pass six gates: held-out transport on two donors not used in search and, in corrected protocols, not seen in fitting; calibrated specificity (no wrong-class donor flips the model, at most 0.10 of 100 random same-geometry intervals flip it); minimality for multi-component masks; seam and range (boundary jumps within the TRAIN 99th percentile, values within the TRAIN range); noise stability (flip persists in at least 4 of 5 Gaussian repeats at 0.10 of the TRAIN standard deviation); and delay invariance (success after shifting window and donors by 10% of the length). L0 is refusal, L1 working donors only, L2 adds transport, L3 adds specificity (*valid portable*), L4 adds minimality, seam/range and noise, L5 adds delay. W is the mean of four working-gate components, used for ordering and selective policies; it is not a calibrated probability. Early target ranking used the verification level, which includes transport; that bias was corrected, and clean results rank targets by working features only. Policies using gate outcomes or post-edit statistics are gate-conditioned composites, partly by construction.

### 2.3 Rules of evidence

Clean one-shot TEST means the protocol was frozen before the official TEST was read, target selection was working-only, and the TEST was used once and burned. Two co-primary criteria were pre-registered and both required: criterion 1, L3+ of at least 30% of TEST cases with one-sided exact binomial p < 0.05 against p0 = 0.20; criterion 2, selective L3+ precision of at least 80% at coverage of at least 25%. A class with fewer than five TEST windows aborts the protocol, with zero cards evaluated and the TEST still burned. The 42 clean development blocks (seven datasets, 60 cards each) and the 24 saved development files (eight datasets, 1,680 cards) are TRAIN-only, share donors, seeds, windows and models, and overlap in origin; they are not exchangeable.

## 3. Evidence from protocol v1

### 3.1 The one-shot series

Sixteen clean protocols were opened and burned: 15 completed and one aborted. Thirteen completed protocols form the v1 series (four positives, nine negatives); the other two are gate v2 tests (Section 5). Table 1 lists them.

| Dataset | n | Acc. | L3+ | Selective policy (precision @ coverage) | Crit. 1 | Crit. 2 |
|---|---:|---:|---:|---|---|---|
| MiddlePhalanxOutlineAgeGroup | 60 | 0.500 | 29/60 = 48.3% | 19/21 = 90.5% @ 35.0% | PASS | PASS |
| MiddlePhalanxTW | 128 | 0.500 | 83/128 = 64.8% | 32/32 = 100% @ 25.0% | PASS | PASS |
| FloodModeling1_disc | 80 | 0.925 | 48/80 = 60.0% | 19/20 = 95.0% @ 25.0% | PASS | PASS |
| FloodModeling3_disc | 80 | 0.9125 | 38/80 = 47.5% | 19/20 = 95.0% @ 25.0% | PASS | PASS |
| SyntheticControl | 120 | 0.892 | 60/120 = 50.0% | 58/86 = 67.4% @ 71.7% | PASS | FAIL |
| Computers (k = 4) | 60 | 0.467 | 41/60 = 68.3% | 11/15 = 73.3% @ 25.0% | PASS | FAIL |
| DistalPhalanxOutlineAgeGroup | 55 | 0.636 | 25/55 = 45.5% | 11/14 = 78.6% @ 25.5% | PASS | FAIL |
| PowerCons | 120 | 0.983 | 68/120 = 56.7% | 22/30 = 73.3% @ 25.0% | PASS | FAIL |
| AsphaltRegularityUni | 80 | 0.9875 | 27/80 = 33.8% | 12/20 = 60.0% @ 25.0% | PASS | FAIL |
| FloodModeling2_disc | 55 | 0.9273 | 12/55 = 21.8% | 11/14 = 78.6% @ 25.5% | FAIL | FAIL |
| MIT-BIH Arrhythmia (external) | 80 | — | 9/80 = 11.25% | 5/20 = 25.0% @ 25.0% | FAIL | FAIL |
| Apnea-ECG (external) | 60 | — | 7/60 = 11.67% | 3/15 = 20.0% @ 25.0% | FAIL | FAIL |
| UCI 287 (external) | 200 | — | 42/200 = 21.0% | 20/50 = 40.0% @ 25.0% | FAIL | FAIL |
| ProximalPhalanxTW | aborted | — | — | — | — | — |

*Table 1. Protocol v1 clean one-shot series. The first ten rows are the original benchmark; the external rows and the aborted row were added later. L3+ is the original 2/2-transport definition.*

The four positives passed both criteria. MiddlePhalanxOutlineAgeGroup: n = 60, accuracy 0.500, L3+ 29/60 = 48.3% (p = 8.15 × 10^-7), selective 19/21 = 90.5% at 35.0% coverage. MiddlePhalanxTW: n = 128, accuracy 0.500, L3+ 83/128 = 64.8% (p = 3.97 × 10^-28), policy 32/32 = 100%. FloodModeling1_disc and FloodModeling3_disc: n = 80 each, L3+ 48/80 = 60.0% and 38/80 = 47.5%, policy 19/20 = 95.0%. Wilson lower bounds were 71.1%, 89.3% and 76.4% in both Flood datasets, so three of four fall below 80%, and every positive selected dataset, model, configuration or policy on TRAIN. Two positives are bone-age datasets and two Flood siblings; criterion 2 on MiddlePhalanxTW and both Flood datasets is post-verification gate-conditioned composite selection, partly by construction, which leaves criterion 1 unaffected; MiddlePhalanxOutlineAgeGroup (MPAG) is likewise partly gate-conditioned because its SC-core policy uses post-edit/selected features and is fitted on TRAIN L3+ labels.

Among the negatives, SyntheticControl passed criterion 1 (50.0%) but its policy reached 67.4% at 71.7% coverage; Computers with k = 4 passed the stricter criterion 1 (68.3%, transport among issued 89.1%) but its policy reached 73.3%; DistalPhalanxOutlineAgeGroup (45.5%) and FloodModeling2_disc (21.8%, class 0 at 0/40) missed criterion 2 at 78.6%; PowerCons reached 73.3% and AsphaltRegularityUni 60.0% after 88.9%/84.4% in development. The three external-domain protocols failed both criteria: MIT-BIH Arrhythmia 9/80 = 11.25% (p = 0.987; selective 5/20 = 25.0%), Apnea-ECG 7/60 = 11.67% (p = 0.969; selective 3/15 = 20.0%), UCI 287 42/200 = 21.0% (p = 0.389; selective 20/50 = 40.0%). ProximalPhalanxTW aborted with zero cards because class 0 had two TEST windows. The frozen selective recipe passed 0/24 unburned blocks; the best block reached 78.1%, one hit short, with 5% L4+.

![Clean one-shot protocol v1 results: L3+ validity (left) and selective L3+ precision (right), with Wilson 95% intervals. Dashed lines mark the 30% validity and 80% selective-precision criteria.](figures/q1_fig2_v1_protocols.png)

*Figure 1. Clean one-shot protocol v1 results: absolute validity (criterion 1) and selective precision (criterion 2).*

On a budget-matched TRAIN comparison, proxies for competitor methods produced high raw flip rates (180/180, 176/180, 148/180 pairs) but verified L4+ on only 16 (8.9%), 18 (10.0%) and 1 (0.6%) pairs against 63 (35.0%) for the legacy pipeline under the same gates (Delaney et al., 2021); call counts differed, so this audits gates.

### 3.2 Accuracy is not a proxy for validity

Across the 42 clean development blocks, accuracy had no positive association with validity: versus L4+, Spearman ρ = −0.270 (p = 0.084) and Pearson r = −0.573 (p = 7.4 × 10^-5); with clean TEST rows added (n = 57), ρ = −0.137 (p = 0.309) and r = −0.226 (p = 0.091). The defensible claim is the absence of a positive proxy.

![Accuracy vs L4+ card validity across 42 clean development blocks (n = 42, Pearson r = −0.57).](figures/q1_fig1_accuracy_validity.png)

*Figure 2. Classifier accuracy is not a positive proxy for local counterfactual validity across clean development blocks.*


## 4. TRAIN-only audits: where the selective signal comes from

All three audits are exploratory, post-hoc and use only saved TRAIN-only artifacts: the 42 clean blocks (2,520 cards) and 24 development files (1,680 cards); no TEST was opened. Every saved row came from the working-only target rule (issued status, W, target probabilities), so "gate-blind" and "pre-search" mean feature-level blindness to W and post-edit statistics, not independence from target selection.

### 4.1 Gate-conditioned circularity, and no gate-blind transfer

The pre-specified primary contrast H4 (adds rank(W)) against PV4 (pre-verification features only) in top-25% L3+ precision on the 42 blocks was Δ = −0.003 (unit-bootstrap 95% CI [−0.038; +0.033]; dataset-cluster [−0.059; +0.046]); 38% of blocks were positive. Window-grouped, Δ = +0.011 [−0.059; +0.075]. A development-only gap of about +0.11 did not replicate, so circularity was **not confirmed** at the primary endpoint. A secondary, post-hoc contrast at L4+ was positive: Δ = +0.089 [+0.041; +0.143] on blocks and +0.184 [+0.148; +0.229] on development; the gate-conditioned signal is localised in L4+ selectivity. Under leave-one-dataset-out transfer a gate-blind policy had to reach 80% L3+ precision at 25% coverage on at least 6 of 8 development datasets; only seven had eligible files and the bar was not met. The best gate-blind score passed 3/7 eligible datasets (15/24 files, mean L3+ 0.745); PV4 passed 1/7 (8/24 files, 0.672). Gate-conditioned references also failed (H4 1/7; SC6 3/7). **No viable gate-blind 2/2-transport policy was found**, so the audits cannot promise a pre-committed selective policy on a new dataset.

### 4.2 Split conformal risk control fails its assumptions

At α = 0.20 the stress test produced no usable bound. Rows share donors, seeds, windows and datasets, so exchangeability fails. Under the pre-specified ratio rule (E + 1)/(S + 1) ≤ α, 63–94% of block folds were empty, risk was at most α on 0.03–0.21 of block folds and 0.03–0.43 of development folds, the bound was violated in 0.31–0.72 of non-empty folds, and pooled conditional risk was 0.20–0.31 against nominal 0.20; a marginal reference rule violates conditional risk in 60–78% of non-empty folds. Class gaps were large (on development with PV4: 0.30 against 0.82 in FloodModeling1_disc, 0.18 against 0.88 in FloodModeling2_disc). A per-class variant raised zero-selected class cells from 0.36–0.40 to 0.52–0.56, deselecting minority classes rather than certifying them. At 2–15 selected cards per class, no class-conditional guarantee is feasible here; none is claimed.

### 4.3 Confidence-qualified gate certification

Finite-sample Clopper–Pearson tiers were derived from stored gate booleans. Transport 2/2 gave a lower bound of 0.1581 against 0.15; specificity 90/100 gave 0.8238 and 100/100 gave 0.9638 against 0.8; noise 4/5 gave 0.2836 and 5/5 gave 0.4782 against 0.4; nominal joint bounds for tiers 3–5 were 0.120, 0.048 and 0.048. Raw counts are not stored, only booleans, so transport and specificity use contract counts; on 15 of 24 development files gate diagnostics are empty, leaving noise counts missing for 1,008 issued rows. Calibration looked perfect — realised precision 100% on all non-vacuous files (24/24 at tier 3, 9/24 at tier 4, 8/24 at tier 5) — but is tautological: official levels are deterministic functions of the same gate booleans, so certified sets are subsets of the labels they are scored on. Pooled coverage was 47.8%, 9.2% and 1.8% for tiers 3–5. Under leave-one-dataset-out ranking L3+ precision did not change; for L4+ the tier ranking lost 0.079 at matched 25% coverage (AP −0.210), and development L4+ fell from 678 to 154. The verdict is **measurement caution, not a method**.

### 4.4 Pre-search refusal is rejected

Six scores were fixed to test refusal before the donor search from pre-edit observables. The pre-specified rule required either 80% L3+ precision at 25% coverage on at least six development datasets under leave-one-dataset-out transfer, or PV4 precision within 5 percentage points with a cut of at least 40% in mean model calls per selected card. **All six scores failed both parts**; dataset-level pass was 0/8 for every score. The best score reached development mean L3+ of 0.522 (leave-one-seed-out) and 0.549 (window-grouped) against 0.681 and 0.667 for PV4 (paired difference −0.159, 95% CI [−0.246; −0.080]); on the 42 blocks its mean L3+ was 0.400, below random (0.439). Selected-subset calls fell by only 0.9–18.0% relative to PV4, with a 15.9–28.7 percentage point precision loss; the apparent 71–79% saving of total calls is structural. Refusal before search is not supported on these artifacts; this does not prove no feature set could work prospectively.

## 5. Pooled-transport gate version v2

### 5.1 Why the gate was changed

Protocol v1 requires the flip to persist on both of two held-out donors. On external ECG data this gate, not specificity, was binding: in the PTB-XL beat-level diagnostic on fold 9, the original 2/2 gate reached L3+ 57/200 = 28.5% with transport among issued 67/151 = 44.4%, while specificity among issued was 140/151 = 92.7%. An earlier PTB-XL preflight on folds 1–9 had also failed a pre-registered no-burn gate (fold-9 accuracy 0.710, L3+ 4/200 = 2.0%, transport 20/54 = 37.0%). Pooling held-out donors and requiring a majority replaces an all-or-nothing condition on two donors with an estimate of the donor-population flip rate, while the pool remains disjoint from the model fit, the working donors and wrong-class controls; other gates are unchanged. The cost is a relaxed gate: L3+^pool is incomparable with original L3+, and a higher rate is expected in part by construction.

### 5.2 Definition and selection lineage

Gate `pooled_transport_m8_k4_v2` keeps the two working donors and the two base held-out donors used for seam and delay windows. For the selected interval it takes the first m = 8 target-class donors in the donor pool excluding the two working donors; the eight must span at least two distinct donor records, failing which the last is replaced by the nearest following eligible donor from another record. Each donor is spliced into the query; transport passes if at least k = 4 of the 8 donors flip to the target class. L3+^pool equals issued AND pooled transport pass AND specificity calibrated; L4+^pool and L5+^pool add the unchanged non-transport gates. The 4/8 majority was selected in an exploratory fold-9 diagnostic on 200 validation beats, where thresholds k = 2..8 were reported (L3+^pool 0.640, 0.625, 0.555, 0.470, 0.340, 0.205, 0.100); the 4/8 row gave L3+^pool 111/200 = 55.5%, transport 122/151 = 80.8% and specificity 140/151 = 92.7% on 151/200 issued cards. The gate was therefore selected on fold 9 and is not the original v1 definition. Fold 10 was unread until one-shot scoring; both TEST splits are burned; no tuning or retry followed.

### 5.3 PTB-XL fold 10

PTB-XL v1.0.3 (100 Hz, Lead II) was split by official folds: 1–8 fit and donor, 9 development and policy fitting, 10 TEST. Windows are beat-level, T = 80 samples; the model is extra-trees on the standard 12-feature representation (300 trees, fold-9 accuracy 0.750). The TEST sample is 200 beats, 100 per class, from 191 records of 189 patients. Criterion 1 was met: L3+^pool 105/200 = 52.5%, one-sided exact p = 2.29 × 10^-24 against p0 = 0.20. Of 153/200 issued cards (76.5%), 120 passed pooled transport (78.4%) and 138 passed specificity (90.2%); 62/100 normal and 43/100 abnormal beats were L3+^pool, spanning 103 distinct patients. Criterion 2 failed: 3/50 = 6.0%, a policy scoring flaw rather than evidence about card validity. The frozen logistic policy was fitted on fold-9 rows (151 finite rows) with seven pre-edit and frozen-geometry features; on TEST, unissued cases with missing features were imputed as −1.0 and passed through the fitted logistic model, producing a constant logit of +5.457 that outranked every issued case (maximum +0.836); the top-50 list therefore held 47 unissued and only 3 issued cards. Applying the intended unissued sentinel of −1.0 after scoring yields 42/50 = 84% on the burned split (exploratory, not confirmatory). Criterion 2 selects the top K = ceil(0.25 n) = 50 of all 200 TEST cards (not only issued cards) and requires all selected cards to be issued; 47 of the 50 selected were unissued. Fold 10 is burned; the decision is PARTIAL positive and no retry was made.

### 5.4 CinC 2017 Normal-vs-AF

The second test replicated gate v2 on a different dataset, not an independent gate specification. PhysioNet/CinC Challenge 2017 (300 Hz, single lead) was split by a label-blind hash of record identifiers; TEST records 80–99 comprise 1,107 eligible Normal/AF records. Signals were resampled to 100 Hz, cut into T = 80 beat windows; model, features and card configuration match PTB-XL. The TEST sample is 200 beats (100 Normal, 100 AF) from 158 records (90 Normal, 68 AF); descriptive accuracy is 0.635. Criterion 1 was met: L3+^pool 103/200 = 51.5%, one-sided p = 4.35 × 10^-23. Issued cards were 173/200 (86.5%); transport among issued 132/173 = 76.3%, specificity 144/173 = 83.2%; 67 cards reached L4+^pool and 9 reached L5+^pool. Record-cluster bootstrap (158 clusters, B = 2,000) gave a 95% interval of 44.7–58.3%. Criterion 2 failed without a scoring flaw. The protocol fixed a gate-blind policy with no fitted parameters: score the pre-edit top-1 minus top-2 margin for issued cards, assign −∞ to unissued cards, take the top K = ceil(0.25n) = 50. All 50 selected cards were issued; 33 were L3+^pool, precision 66.0% against the required 80% (bootstrap interval 51.8–77.6%; bootstrap probability that criterion 2 is met 0.009). Validation had shown the risk (35/50 = 70.0%), disclosed and not tuned. An amendment made after validation and before freezing removed validation accuracy (0.595) from the no-burn gate; it did not alter model, features, split, card gate v2 or policy. The decision is PARTIAL positive; the TEST is burned.

### 5.5 What the two tests establish

Both tests met criterion 1 with similar rates (52.5% and 51.5%) on beat-level ECG windows; they do not establish selective issuance and share one gate selected on PTB-XL fold 9.

![External one-shot TESTs under pooled-transport gate v2: L3+^pool with Wilson intervals and selective precision.](figures/q1_fig3_external_v2.png)

*Figure 3. External one-shot TESTs under the pooled-transport gate v2. Both met criterion 1; neither met criterion 2 (PTB-XL fold 10 had a policy scoring flaw; CinC used the fixed margin policy).*


## 6. Limitations

**Gate v2 was selected during development, not pre-specified as v1.** The 4/8 majority, m = 8 and the two-record rule were chosen on PTB-XL fold 9 after the 2/2 gate failed there; fold 10 was the first sight of that selection, and CinC repeated it. The two PARTIAL positives do not carry the status of a pre-registered confirmatory test of protocol v1.

**Criterion 2 was not met on either external test.** The PTB-XL failure is a scoring implementation flaw in which unissued cases with missing features were imputed as −1.0 before the logistic model, producing a finite high score; corrected post-hoc sentinel scoring on the burned split gives 42/50 = 84% and the fixed margin rule gives 40/50 = 80% (both exploratory, not confirmatory). The CinC failure is a genuine precision shortfall (66.0% at full 25% coverage) of the fixed pre-edit margin policy. It rules out the interpretation that this simple margin policy is uniformly selective at 80% across domains, while the burned PTB-XL re-scoring does not confirm criterion 2 on independent data.

**The two tests are not independent pre-specified confirmations.** Both use the same gate version and ECG modality family (PTB-XL 12-lead, CinC single-lead, and MIT-BIH/Apnea-ECG from the v1 series). They are one criterion-1 replication, not two separate confirmations.

**Clustering and level of analysis.** CinC has record identifiers but no patient identifiers, so its split is record-disjoint, not patient-disjoint; same-person records could cross arms. PTB-XL has patient identifiers and a patient-disjoint split, but the exact binomial p treats 200 beats from 189 patients as independent and no patient-cluster interval accompanies it; the binomial p is anti-conservative as a measure of patient-level evidence.

**The v1 record remains what it was.** All four v1 positives rest on post-hoc TRAIN choices; two are bone-age datasets and two Flood siblings; several policies are gate-conditioned composites; one positive had two technical retries with unchanged protocol, model and threshold. There is no human evaluation, no official counterfactual baseline with a shared metered call counter, no formal selective-risk guarantee, and no passing test outside the original family.

**The audits are exploratory and TRAIN-only.** Scores, endpoints and signs were informed by earlier TRAIN diagnostics; development files overlap in origin with some block datasets; residual target-selection provenance remains because every saved row came from the working-only target rule. They do not show that these are impossible in principle, only that neither is supported here. L4+ selectivity remains open.

**A relaxed gate changes the endpoint.** Passing at half of eight donors rather than both of two makes L3+^pool rates incomparable with v1 L3+, and the 52.5% and 51.5% figures should not be read as an improvement over any v1 positive. Specificity (at most 0.10 random flips in 100 controls) and the wrong-class condition are unchanged, and passed at 90.2% and 83.2% among issued cards. The v1 record also carries disclosed errata (a TRAIN count typo in MiddlePhalanxTW, a W count discrepancy for Flood, secondary arms sharing TEST windows) that do not change the criteria.

## 7. A confirmatory protocol for selective issuance

A confirmatory study should test whether a card can be issued selectively at 80% precision and 25% coverage without using gate outcomes, on a domain new to the project, under a protocol fixed before any TEST access.

1. **Pre-specify the gate version.** Freeze either the original 2/2 gate or gate v2 (m = 8, k = 4, at least two records) before any data are read; a v2 result must not be compared with v1 L3+.
2. **Select the domain before the data.** Choose a cohort outside the ECG family with patient or subject identifiers and a defined class contrast, not already burned. Freeze window length, resampling, extraction, class mapping and split policy.
3. **Define the policy without gate leakage.** Use only pre-edit or pre-verification features available before the full search; never post-edit probabilities, W or final gate booleans. Fix estimator, features, signs and threshold on TRAIN only. Require every selected case to be issued and the score of an unissued case to be unable to enter the selected set: rank only issued cards, or assign a score strictly below every finite issued score. Do not map an unissued card to a finite constant such as −1.0.
4. **Fix criteria, sample size and clustering in advance.** Keep criterion 1 (at least 30%, one-sided exact p < 0.05 against 0.20) and criterion 2 (at least 80% precision at coverage of at least 25%, all selected cards issued). Fix the TEST size so the top 25% contains at least 50 cards, and fix beat-level versus record-level sampling. Pre-specify a cluster-aware primary analysis, with the exact binomial as a secondary, anti-conservative quantity.
5. **Treat the policy as the object under test.** If criterion 2 fails, report the failure with its cluster interval and do not switch policy on the same TEST. If it succeeds, report the lower confidence bound: 90% precision with a lower bound of 71% at n = 21, as in one v1 positive, is weaker evidence than the point estimate suggests.
6. **Record lineage and keep one-shot discipline.** State before the TEST read the full lineage of gate and policy (including selection on a development fold), and the TRAIN-side prospective check that the policy is computable without gate outcomes. Append the burn row before TEST arrays are read, record protocol, code and data hashes, allow no retry, and report even an aborted TEST. Two external units count as two confirmations only if gate and policy were fixed before either dataset was seen.

## 8. Conclusion

Verification protocol v1 turned a local flip into an inspectable card through donor isolation, transport, specificity, seam, noise and delay gates, levels, replay and a burn registry. Its clean series yielded four positives and nine negatives, with the positives resting on post-hoc TRAIN choices and family replicates; external-domain protocols failed both criteria and a frozen selective recipe replicated on 0/24 blocks. The TRAIN-only audits show gate-conditioned circularity at L4+, no viable gate-blind transfer, failure of split conformal risk control, confidence tiers as measurement caution, and rejection of pre-search refusal. Gate version v2 meets criterion 1 in two one-shot external ECG tests (105/200 = 52.5% and 103/200 = 51.5%) while failing criterion 2 through a scoring flaw and a 66.0% shortfall. Both are PARTIAL positives and burned; the gate was selected on fold 9 and the two units are not independent confirmations. Selective issuance remains unresolved and requires a confirmatory test on a new domain.

## References

1. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal Risk Control. ICLR. arXiv:2208.02814.
2. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., Lei, L. (2025). Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. Annals of Applied Statistics 19(2):1641–1662. DOI: 10.1214/24-AOAS1998.
3. Ates, E., Aksar, B., Leung, V. J., Coskun, A. K. (2021). Counterfactual Explanations for Multivariate Time Series. ICAPAI 2021, pp. 1–8. DOI: 10.1109/ICAPAI49758.2021.9462056; arXiv:2008.10781.
4. Bahri, O., Li, P., Filali Boubrahimi, S., Hamdi, S. M. (2024). Discord-based counterfactual explanations for time series classification. Data Mining and Knowledge Discovery 38:3347–3371. DOI: 10.1007/s10618-024-01028-9.
5. Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. Annals of Statistics 51(2). DOI: 10.1214/23-AOS2276.
6. Bento, J., Saleiro, P., Cruz, A. F., Figueiredo, M. A. T., Bizarro, P. (2021). TimeSHAP: Explaining Recurrent Models through Sequence Perturbations. KDD. DOI: 10.1145/3447548.3467166.
7. Delaney, E., Greene, D., Keane, M. T. (2021). Instance-based Counterfactual Explanations for Time Series Classification. ICCBR. DOI: 10.1007/978-3-030-86957-1_3; arXiv:2009.13211.
8. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS. arXiv:1705.08500.
9. Hendrickx, K., Perini, L., Van der Plas, D., Meert, W., Davis, J. (2024). Machine learning with a reject option: a survey. Machine Learning 113:3073–3110. DOI: 10.1007/s10994-024-06534-x.
10. Kan, Z., Rezaei, S., Liu, X. (2024). Benchmarking Counterfactual Interpretability in Deep Learning Models for Time Series Classification. arXiv:2408.12666.
11. Li, P., et al. (2026). Counterfactual Explanation Bake-Off: A Review and Experimental Evaluation for Time Series Classification. Machine Learning 115:114. DOI: 10.1007/s10994-026-07056-4.
12. Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
13. Pugnana, A., Perini, L., Davis, J., Ruggieri, S. (2024). Deep Neural Network Benchmarks for Selective Classification. DMLR 1(17):1–58. arXiv:2401.12708.
14. Refoyo, M., Boleas, Y., Luengo, D. (2026). FastPACE: Fast PlAnning of Counterfactual Explanations for time series classification. Data Mining and Knowledge Discovery. DOI: 10.1007/s10618-026-01242-7.
15. Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
16. Stradiotti, L., Pesenti, D., Teso, S., Davis, J. (2025). Knowing What You Cannot Explain: Learning to Reject Low-Quality Explanations. arXiv:2507.12900v3; LNCS 2026, pp. 188–204. DOI: 10.1007/978-3-032-37657-2_11.
17. Traub, J., et al. (2024). Overcoming Common Flaws in the Evaluation of Selective Classification Systems. NeurIPS 2024, pp. 2323–2347. DOI: 10.52202/079017-0076; arXiv:2407.01032.
