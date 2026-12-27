# Beyond the Flip: Donor-Transport Verification and the Limits of Selective Issuance for Time-Series Counterfactual Explanations

## Abstract

A counterfactual explanation for a time-series classifier often is an interval replacement that flips the predicted class. A flip alone is insufficient: one needs to know what was replaced, whether the effect survives donor exchange, noise and shift, is specific to the interval, and may be withheld. We treat them as executable cards built from TRAIN donors of another class and study verification and selective issuance rather than flip generation. Verification protocol v1 combines donor isolation, gates for held-out transport, specificity, seam and range, noise and delay, levels L0–L5, replay, a burn registry and two co-primary criteria. Its clean one-shot series has 13 completed protocols (four met both criteria, five only criterion 1, four neither) and one aborted; three external-domain protocols failed both and a frozen selective recipe passed 0/24 blocks. Three TRAIN-only audits show gate-conditioned circularity at L4+, no gate-blind transfer, failed conformal risk control, a confidence-tier caution and rejected pre-search refusal. Gate v2 (m = 8 held-out target donors from at least two records, pass if at least 4 of 8 flip) was selected from seven thresholds on PTB-XL fold 9 and tested one-shot on fold 10 (L3+^pool 105/200 = 52.5%, p = 2.29e-24; criterion 2 3/50 = 6.0% through a scoring flaw) and CinC 2017 (103/200 = 51.5%, p = 4.35e-23; criterion 2 33/50 = 66.0%). In both, criterion 1 was met and co-primary criterion 2 failed: status is PARTIAL, not a positive result. The tests share one selected gate, CinC's protocol and policy were fixed after the PTB-XL burn, p-values ignore selection and 16 burned protocols, and the tests are a sequential replication, not independent confirmations. Selective issuance remains unresolved. This is a verification protocol and audit record, not a state-of-the-art explainer, causal claim, human study or selective-risk guarantee.

**Keywords:** counterfactual explanations, time series, verification protocol, selective issuance, held-out tests, negative results

## 1. Introduction

A counterfactual explanation for a time-series classifier answers: what minimal change to this window makes the model predict another class? Common constructions replace a subsequence with fragments of a real target-class example or perturb components directly (Ates et al., 2021; Bahri et al., 2024; Delaney et al., 2021; Refoyo et al., 2026). A flip alone is not enough: one needs to know which interval was replaced and with which donor, whether the effect survives donor exchange, noise or shift, whether a random interval of the same shape flips the model, and whether the card replays. A procedure that issues explanations only when evidence is adequate must also refuse, and the value of refusal must be measured.

The gap is twofold: single-split flip rates do not separate a robust card from an artefact of one donor or one window and rarely compare against random intervals of matched geometry, while a policy fitted to gate outcomes that later label a card valid looks accurate by construction. Evaluation studies of time-series counterfactuals report validity, proximity, sparsity, plausibility and robustness (Kan et al., 2024; Li et al., 2026; Santos et al., 2026) and noise sensitivity (Chukwu et al., 2025), but not donor-isolated held-out transport, calibrated specificity or selective-issuance analysis. Selective and guarded explanations choose which attributions or candidates to release (Paes et al., 2024; Stradiotti et al., 2026; Löfström et al., 2026), without counterfactual cards, donor transport or one-shot tests. Selective classification supplies refusal and coverage (Geifman and El-Yaniv, 2017; Hendrickx et al., 2024; Pugnana et al., 2024; Traub et al., 2024); conformal risk control rests on exchangeability (Angelopoulos et al., 2024, 2025), which rows sharing donors, seeds and datasets do not satisfy (Barber et al., 2023). Protocols exist for counterfactuals under model change (Kostrzewa and Zięba, 2026) and prospective transport audit (Shabani Nia and Karkehabadi, 2026); attribution methods give importance scores, not an executable intervention (Bento et al., 2021; Lundberg and Lee, 2017; Ribeiro et al., 2016). The niche verified here is a time-series card protocol, a burn registry and negative audits of selective issuance.

We define **verification protocol v1** — cards are intervals plus TRAIN donor fragments, the donor bank isolated from fitting data, and each card passes a gate cascade and receives a level L0–L5 — and report its clean one-shot series. Three TRAIN-only audits test whether the selection producing the positives can be reproduced without the gate outcome it certifies. We then introduce **gate version v2**, a pooled-transport criterion adopted when the original 2/2 gate limited validity on beat-level ECG data: transport uses m = 8 held-out donors from at least two records and passes if at least 4 of 8 flip, with L3+^pool distinct from L3+. The gate was selected from a seven-threshold sweep on PTB-XL fold 9; held-out PTB-XL fold 10 and CinC 2017 were tested one-shot. Both meet criterion 1 and fail co-primary criterion 2: protocol status is PARTIAL, not a positive result.

## 2. Protocol v1: cards, gates, and rules of evidence

### 2.1 Cards and donor isolation

Given a fitted classifier f, a window x, predicted class A and alternative B, the explainer searches single contiguous intervals from a length grid (default 5–24 steps, capped at 35% of window length) so that replacing the interval with a fragment of a TRAIN donor of class B changes f(x) to B. The official TRAIN split is divided into fit (model training) and donor (search and policy calibration); the model never sees the donor bank. A card stores the mask, donor indices, probabilities before and after, gate outcomes, level, working confidence W and model-call count; replay must reproduce the verdict. Validity is model- and operator-relative: a card certifies sensitivity of that classifier on a window, not causality, physical realizability or prediction correctness; several primary models have near-chance TEST accuracy (0.500).

### 2.2 Gates and levels

Issued candidates (flip on both working donors) pass six gates: held-out transport on two donors not used in search and, in corrected protocols, not seen in fitting; specificity (no wrong-class donor flips the model, at most 0.10 of 100 random same-geometry intervals flip it); minimality for multi-component masks; seam and range (boundary jumps within the TRAIN 99th percentile, values within TRAIN range); noise stability (flip in at least 4 of 5 Gaussian repeats at 0.10 of TRAIN standard deviation); and delay invariance (success after shifting by 10% of length). L0 is refusal, L1 working donors only, L2 adds transport, L3 adds specificity (valid portable), L4 adds minimality, seam/range and noise, L5 adds delay. W is the mean of four working-gate components, used for ordering and policies; it is not a calibrated probability. Early target ranking used the verification level, including transport; that bias was corrected, and clean results rank targets by working features only. Policies using gate outcomes or post-edit statistics are gate-conditioned composites, partly by construction.

### 2.3 Rules of evidence

Clean one-shot TEST means the protocol was frozen before the official TEST was read, target selection was working-only, and the TEST was used once and burned. Two pre-registered co-primary criteria were both required: criterion 1, L3+ of at least 30% of TEST cases with one-sided exact binomial p < 0.05 against p0 = 0.20; criterion 2, selective L3+ precision of at least 80% at coverage of at least 25%. A class with fewer than five TEST windows aborts, with zero cards evaluated and the TEST still burned. The 42 clean development blocks (seven datasets, 60 cards each) and 24 saved development files (eight datasets, 1,680 cards) are TRAIN-only, share donors, seeds, windows and models, and are not exchangeable.

**Adaptive sequence and multiplicity.** Gate v2 chose k = 4 from a seven-threshold sweep (k = 2..8) on PTB-XL fold 9; fold 10 is a held-out fold within PTB-XL, not external. CinC's protocol and fixed policy were frozen after the PTB-XL fold-10 TEST was burned; the policy assigns −∞ to unissued cards and cites the PTB-XL 3/50 outcome. Sixteen protocols have been burned. Exact p-values treat each TEST as independent and ignore gate selection, protocol choice and multiplicity. The pooled donor set is the eight MSE-nearest target donors, not a probability sample; the two-record rule constrains donor records (`ecg_id`), not patients.

## 3. Evidence from protocol v1

### 3.1 The one-shot series

Sixteen clean protocols were opened and burned: 15 completed, one aborted; 13 completed form the v1 series (Table 1; four positives, nine negatives), two are gate v2 tests (Section 5), and the registry holds four earlier non-clean rows (20 total).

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

*Table 1. Protocol v1 clean one-shot series. The first ten rows are the original benchmark; external rows and the aborted row were added later; L3+ is the original 2/2 definition.*

The four positives passed both criteria: MiddlePhalanxOutlineAgeGroup (n = 60, L3+ 29/60 = 48.3%, p = 8.15 × 10^-7; policy 19/21 = 90.5% at 35.0%), MiddlePhalanxTW (n = 128, L3+ 83/128 = 64.8%, p = 3.97 × 10^-28; 32/32 = 100%) and FloodModeling1/3_disc (n = 80 each, L3+ 60.0% and 47.5%; 19/20 = 95.0%). Wilson lower bounds of 71.1%, 89.3% and 76.4% leave three of four below 80%, and every positive selected dataset, model, configuration or policy on TRAIN. Two are bone-age and two Flood siblings; criterion 2 on MiddlePhalanxTW and both Floods is gate-conditioned composite selection, and MPAG's policy uses post-edit/selected features fitted on TRAIN L3+ labels.

Among the negatives, SyntheticControl, Computers, DistalPhalanxOutlineAgeGroup, PowerCons and AsphaltRegularityUni passed criterion 1 but failed criterion 2 (policy 60.0–78.6%); PowerCons reached 73.3% after 86.7% in development, AsphaltRegularityUni 60.0% after 88.9%/84.4%. FloodModeling2_disc failed both (21.8%; class 0 at 0/40). External-domain protocols failed both: MIT-BIH 11.25% (p = 0.987; 5/20 = 25.0%), Apnea-ECG 11.67% (p = 0.969; 3/15 = 20.0%), UCI 287 21.0% (p = 0.389; 20/50 = 40.0%). ProximalPhalanxTW aborted at zero cards (class 0 had two TEST windows). The frozen selective recipe passed 0/24 blocks; its best block reached 78.1%, one hit short, at 5% L4+.

![Clean one-shot protocol v1 results: L3+ validity and selective precision with Wilson 95% intervals.](figures/q1_fig2_v1_protocols.png)

*Figure 1. Clean one-shot protocol v1 results: absolute validity (criterion 1) and selective precision (criterion 2).*

On a budget-matched TRAIN comparison, competitor proxies had high raw flip rates (180/180, 176/180, 148/180 pairs) but verified L4+ on only 16 (8.9%), 18 (10.0%) and 1 (0.6%) against 63 (35.0%) for the legacy pipeline under the same gates (Delaney et al., 2021); call counts differed.

### 3.2 Accuracy is not a proxy for validity

Across 42 clean development blocks, accuracy had no positive association with validity: versus L4+, Spearman ρ = −0.270 (p = 0.084), Pearson r = −0.573 (p = 7.4 × 10^-5); with clean TEST rows (n = 57), ρ = −0.137 (p = 0.309), r = −0.226 (p = 0.091). The defensible claim is the absence of a positive proxy.

![Accuracy vs L4+ validity across 42 clean development blocks.](figures/q1_fig1_accuracy_validity.png)

*Figure 2. Classifier accuracy is not a positive proxy for local counterfactual validity.*


## 4. TRAIN-only audits: where the selective signal comes from

All three audits are exploratory, post-hoc and use only saved TRAIN artifacts (42 blocks, 2,520 cards; 24 development files, 1,680 cards); no TEST was opened. Every saved row came from the working-only target rule, so "gate-blind" and "pre-search" mean blindness to W and post-edit statistics, not independence from target selection.

### 4.1 Gate-conditioned circularity, and no gate-blind transfer

The pre-specified H4 (adds rank(W)) against PV4 (pre-verification features) in top-25% L3+ precision on 42 blocks gave Δ = −0.003 (unit-bootstrap 95% CI [−0.038; +0.033]; dataset-cluster [−0.059; +0.046]); 38% of blocks were positive. Window-grouped, Δ = +0.011 [−0.059; +0.075]. A development-only gap of about +0.11 did not replicate, so circularity was **not confirmed** at the primary endpoint. A post-hoc L4+ contrast was positive: Δ = +0.089 [+0.041; +0.143] on blocks, +0.184 [+0.148; +0.229] on development. Under leave-one-dataset-out transfer the gate-blind bar (80% L3+ precision at 25% coverage on at least 6 of 8 development datasets) failed; the best gate-blind score passed 3/7 eligible datasets (15/24 files, mean L3+ 0.745), PV4 1/7 (8/24, 0.672), gate-conditioned references H4 1/7 and SC6 3/7. **No viable gate-blind 2/2 policy was found.**

### 4.2 Split conformal risk control fails its assumptions

At α = 0.20 the stress test produced no usable bound: rows share donors, seeds, windows and datasets, so exchangeability fails. Under the pre-specified ratio rule (E + 1)/(S + 1) ≤ α, 63–94% of block folds were empty, the bound was violated in 0.31–0.72 of non-empty folds, and pooled conditional risk was 0.20–0.31 against nominal 0.20. Class gaps were large (e.g. 0.30 against 0.82 in FloodModeling1_disc); a per-class variant raised zero-selected class cells from 0.36–0.40 to 0.52–0.56, deselecting minority classes rather than certifying them. At 2–15 selected cards per class, no class-conditional guarantee is feasible; none is claimed.

### 4.3 Confidence-qualified gate certification

Clopper–Pearson tiers from stored gate booleans: transport 2/2 0.1581 against 0.15; specificity 90/100 0.8238, 100/100 0.9638 against 0.8; noise 4/5 0.2836, 5/5 0.4782 against 0.4; nominal joint bounds for tiers 3–5 0.120, 0.048, 0.048. Only booleans are stored; on 15 of 24 development files gate diagnostics are empty, leaving noise counts missing for 1,008 issued rows. Realised precision was 100% on all non-vacuous files (24/24, 9/24, 8/24 at tiers 3–5) but is tautological: levels are deterministic functions of the same booleans, so certified sets are subsets of the labels scored. Pooled coverage was 47.8%, 9.2%, 1.8%; under leave-one-dataset-out ranking L4+ lost 0.079 at 25% coverage (AP −0.210) and development L4+ fell from 678 to 154. Verdict: **measurement caution, not a method**.

### 4.4 Pre-search refusal is rejected

Six scores were fixed to test refusal before the donor search from pre-edit observables. The pre-specified rule required either 80% L3+ precision at 25% coverage on at least six development datasets under leave-one-dataset-out transfer, or PV4 precision within 5 percentage points with a cut of at least 40% in mean calls per selected card. **All six scores failed both parts**; dataset-level pass was 0/8. The best score reached development mean L3+ of 0.522/0.549 against 0.681/0.667 for PV4 (paired difference −0.159, 95% CI [−0.246; −0.080]); on 42 blocks its mean L3+ was 0.400, below random (0.439). Selected-subset calls fell by only 0.9–18.0% relative to PV4, with a 15.9–28.7 percentage point precision loss; the apparent 71–79% saving of total calls is structural. Refusal before search is not supported; this does not prove no feature set could work prospectively.

## 5. Pooled-transport gate version v2

### 5.1 Why the gate was changed

Protocol v1 requires the flip to persist on two held-out donors. On beat-level ECG data this gate, not specificity, was binding: on PTB-XL fold 9, 2/2 reached L3+ 57/200 = 28.5%, transport among issued 67/151 = 44.4%, specificity 140/151 = 92.7%. An earlier preflight on folds 1–9 failed a pre-registered no-burn gate (fold-9 accuracy 0.710, L3+ 4/200, transport 20/54 = 37.0%). Pooling held-out donors and requiring a majority replaces an all-or-nothing condition on two donors with a majority rate across eight selected donors, while the pool stays disjoint from fit, working donors and wrong-class controls; other gates are unchanged. The donor bank has 1,000 records from 977 patients; the m = 8 nearest donors must span at least two records, which is not a patient constraint (fold-9 sets spanned 4–8 records). The cost is a relaxed gate: L3+^pool is incomparable with L3+ and expected to be higher in part by construction.

### 5.2 Definition and selection lineage

Gate `pooled_transport_m8_k4_v2` keeps the two working donors and the two base held-out donors used for seam and delay windows. For the selected interval it takes the first m = 8 target-class donors excluding the two working donors; the eight must span at least two donor records, else the last is replaced by the nearest eligible donor from another record. Transport passes if at least k = 4 of the 8 donors flip. L3+^pool equals issued AND pooled transport AND specificity; L4+^pool and L5+^pool add the unchanged non-transport gates. The 4/8 majority was selected in an exploratory fold-9 diagnostic on 200 validation beats, where k = 2..8 were reported (L3+^pool 0.640, 0.625, 0.555, 0.470, 0.340, 0.205, 0.100); 4/8 gave L3+^pool 111/200 = 55.5%, transport 122/151 = 80.8%, specificity 140/151 = 92.7% on 151/200 issued cards. The gate was selected on fold 9, not original v1; k = 4 is one cell of a seven-cell sweep, with no multiplicity adjustment. Fold 10 was unread before one-shot scoring; both TEST splits are burned; no tuning or retry followed.

### 5.3 PTB-XL fold 10

PTB-XL v1.0.3 (100 Hz, Lead II) used official folds: 1–8 fit and donor, 9 development and policy fitting, 10 TEST. Windows are beat-level, T = 80; the model is extra-trees on the standard 12-feature representation (300 trees; fold-9 accuracy 0.750, TEST accuracy 0.66, NORM 0.71, abnormal 0.61). The TEST sample is 200 beats, 100 per class, from 191 records of 189 patients. Criterion 1 was met: L3+^pool 105/200 = 52.5%, one-sided exact p = 2.29 × 10^-24 against p0 = 0.20. Of 153/200 issued cards (76.5%), 120 passed pooled transport (78.4%) and 138 specificity (90.2%); 62/100 normal and 43/100 abnormal beats were L3+^pool, spanning 103 patients. Patient-cluster bootstrap of L3+ (189 patients, B = 2,000) gives 45.7–59.6% (Wilson 45.6–59.3%); the pre-specified 10,000-resample version is unreported. Criterion 2 failed: 3/50 = 6.0%. The frozen logistic policy was fitted on fold-9 rows (151 rows, seven gate-blind pre-edit/search-geometry features, correlated, no cross-validation). On TEST the runner ignored the issued flag, imputed all-null features as raw −1.0 and scored every row: all 47 unissued rows have identical all-None features and produce +5.4574, outranking every issued logit (range −1.5006 to +0.8361), so the top 50 held 47 unissued and 3 issued cards. Applying the intended −1.0 sentinel after scoring would give 50 issued with 42 hits (84%); this exploratory rescue fails as a rule because six issued logits are below −1.0, and a unit test must assert no unissued card enters the top K. Fold 10 is burned; status is PARTIAL (criterion 1 met, co-primary criterion 2 failed), not a positive result.

### 5.4 CinC 2017 Normal-vs-AF

The second test replicated gate v2 on a separate dataset; it is an exploratory sequential replication, not an independent confirmatory test, because the protocol and policy were frozen after the PTB-XL fold-10 burn. CinC 2017 (300 Hz, single lead) was split by a label-blind hash of record identifiers; TEST records 80–99 hold 1,107 eligible Normal/AF records. Signals were resampled to 100 Hz and cut into T = 80 windows with matching model, features and configuration. The TEST sample is 200 beats (100 Normal, 100 AF) from 158 records (90 Normal, 68 AF); descriptive accuracy 0.635. Criterion 1 was met: L3+^pool 103/200 = 51.5%, one-sided p = 4.35 × 10^-23. Issued 173/200 (86.5%); transport among issued 132/173 = 76.3%, specificity 144/173 = 83.2%; 67 cards reached L4+^pool and 9 L5+^pool. Record-cluster bootstrap (158 clusters, B = 2,000) gave 44.7–58.3%. Criterion 2 failed without a scoring flaw. The fixed gate-blind policy has no fitted parameters: score the pre-edit top-1 minus top-2 margin for issued cards, assign −∞ to unissued cards, take the top K = ceil(0.25n) = 50. All 50 selected were issued; 33 were L3+^pool, precision 66.0% against 80% required (bootstrap interval 51.8–77.6%; P(criterion 2 met) 0.009). Validation had shown the risk (35/50 = 70.0%), disclosed and not tuned. A pre-freeze amendment removed validation accuracy (0.595) from the no-burn gate, with no other change. At K = 50 the criterion is underpowered (Section 6). Status is PARTIAL, not a positive result; the TEST is burned.

### 5.5 What the two tests establish

Both tests met criterion 1 (52.5% and 51.5%) on beat-level ECG windows. They are a selected-gate exploratory sequential replication: both share gate v2 selected on fold 9, the CinC protocol and policy followed the PTB-XL burn, and no difference test was run. They do not establish selective issuance.

![Held-out/one-shot ECG tests under selected gate v2 (not independent confirmations).](figures/q1_fig3_external_v2.png)

*Figure 3. Held-out/one-shot ECG tests under selected gate v2 (not independent confirmations). Both met criterion 1; neither met criterion 2 (PTB-XL fold 10 had a policy scoring flaw; CinC used the fixed margin policy).*


### 5.6 Theory: estimands, power, and selection

Let a card be $c=(x,I,B)$ with donor-population transport probability $p_T(c)=E_{D\sim P_B}[Y(c,D)\mid x,I,B]$, where $Y(c,d)$ indicates that replacing interval $I$ with a fragment from donor $d$ flips the model to target $B$. Under i.i.d. donor sampling, the original 2/2 gate passes with probability $p_T^2$, whereas the pooled 8/4 gate passes with $sum_{s=4..8} C{8}{s}p_T^s(1-p_T)^{8-s}$: at $p_T=0.5$ these are 0.25 and 0.637, and at $p_T=0.8$ they are 0.64 and 0.990. The 2/2 rule is an all-or-nothing veto with $SE(p_hat_2)<= 0.354$. The eight donors used by v2 are not an i.i.d. sample: they are the MSE-nearest correctly predicted target donors, constrained only by two records rather than patients, so $p_hat_8$ estimates a local, selection-conditioned mean $p_NN$, not $p_T$. The pooled gate reduces Monte Carlo variance and all-or-nothing fragility but is a relaxed, selected endpoint.

For criterion 1, a one-sided exact binomial test of $H_0:\theta<=0.20$ at $n=200$ with the 30% floor rejects at 60/200 (combined exact $p=4.98x10^{-4}$); its power is only about 0.53 at true $\theta=0.30$ and 0.94 at $\theta=0.35$, because the 30% floor caps power at the boundary. The Wilson 95% interval at 105/200 is [0.456, 0.593]. For criterion 2, with $K=ceil(0.25n)=50$ and true selected precision 0.80, a point rule "precision $>=0.80$" passes only with probability $P_{50}(0.80)=0.584$; no finite $K$ gives 80% power at true 0.80 against a boundary null. A one-sided test of $H_0:p<=0.70$ against 0.80 at $\alpha=0.05$ needs $K\approx119$ for 80% power; hence the design recommendation $K>=120$. With base rate $q$ and coverage $c=0.25$, reaching 0.80 precision requires $TPR>=0.2/q$ and $FPR<=0.05/(1-q)$; at $q=0.525$ this requires AUC about 0.75 (0.73 at $q=0.55$), so a base rate near 52% cannot reach 80% selective precision without strong gate-blind ranking. Using post-search flip counts is circular.

For specificity, 100 random controls with the $F<=10$ rule have only 0.583 probability of passing when the true random-flip rate is 0.10; the one-sided 95% Clopper–Pearson upper bound at 10/100 is 0.164, so passing certifies only $q_R<=0.16$, not $<=0.10$. Certification of $q_R<=0.10$ at 95% one-sided confidence requires $F<=4$ (upper bound 0.089). Finally, selecting $k=4$ from seven fold-9 thresholds, testing 16 burned protocols, and freezing CinC after the PTB-XL burn mean the reported p-values are not adjusted for selection or multiplicity; the tiny criterion-1 p-values survive Bonferroni, but selection and clustering biases remain. These are standard binomial, Wilson, Clopper–Pearson and selective-classification facts; the contribution is their application to donor-isolated card verification, not a new statistical primitive. Exact rational identities and inequalities for the gate pass probabilities (p=1/2, 4/5), the n=60 binomial tail/threshold and criterion-1 power, the K=50 criterion-2 pass probability, and the specificity F≤10/F≤4 control sums were formalized in Lean 4.37.1 without `sorry` (`.research/lean/`, report `.research/LEAN_MATH_CHECK.md`); Wilson/Clopper–Pearson quantiles, n=80/200 values, the AUC–precision relation and cluster/multiplicity calculations remain unformalized standard facts (overall status PARTIAL).

### 5.7 Validation baselines

Under the same 200 validation cases, model, donor bank and gates, BEACON pooled-v2 cards were compared with random same-geometry interval replacement, random donor-fragment replacement, zero-fill occlusion, and random top-25% selection (validation only, not TEST confirmatory). On PTB-XL fold 9, BEACON reached L3+$^{\rm pool}$ 111/200 = 55.5% (issued 151, transport 80.8%, specificity 92.7% among issued), versus 6/200 = 3.0% for random donor intervals (issued 23), 2/200 = 1.0% for random donor fragments (issued 46), and 11/200 = 5.5% for zero-fill occlusion (issued 55); random top-25% precision was 55.4% versus 40/50 = 80.0% for the fixed margin policy. On CinC 2017 validation, BEACON reached 96/200 = 48.0% (issued 160, transport 73.1%, specificity 85.0%), versus 3/200 = 1.5%, 9/200 = 4.5% and 9/200 = 4.5% for the three controls; random top-25% was 48.0% versus 35/50 = 70.0% for the margin policy. These validation comparisons show that the gate pipeline is not explained by arbitrary splices or zero-fill and that the selective policy carries signal over random ranking; they are not a substitute for TEST baselines and do not confirm criterion 2.

### 5.8 Development-bench architecture check (TRAIN/val only)

On a 13-dataset TRAIN-only development bench (official TRAIN splits split fit/donor/val; no TEST arrays; window-level split disclosed), the current pooled-v2 pipeline reached micro L3+\(^{\rm pool}\) 423/1546 = 27.4%, issued 59.8%, transport 67.4%, specificity 75.5% and fixed-margin policy top-25% 53.7%. A pre-registered architecture change—working-panel voting on six nearest target donors requiring at least 3/6 flips, with the held-out pooled panel kept disjoint and a deterministic fallback to the baseline rule when fewer than 14 target donors are available—improved micro L3+\(^{\rm pool}\) to 43.0% (issued 69.5%, transport 71.3%, specificity 90.2%, policy 59.0%); macro L3+\(^{\rm pool}\) 42.2% vs 26.9%, policy 60.3% vs 51.8%. The fallback was invoked only on insufficient-support datasets and reproduced baseline exactly; dataset-level negatives remained (ElectricDeviceDetection, TwoPatterns policy). On HARTH validation, the same change raised L3+\(^{\rm pool}\) from 19/200 = 9.5% to 41/200 = 20.5% and policy precision from 38% to 52%, still below the pre-specified gate. These are exploratory development results on TRAIN/validation only; they were not used to re-open any burned TEST and do not confirm criterion 2.

## 6. Limitations and reproducibility

**Adaptive selection.** Gate v2 (m = 8, k = 4, two-record rule) was chosen from a seven-threshold sweep on PTB-XL fold 9 after the 2/2 gate failed; CinC's protocol was fixed after the PTB-XL fold-10 burn. The p-values ignore selection, protocol order and 16 burned tests; the two PARTIAL results are not a pre-registered confirmation of protocol v1.

**Criterion 2: failed and underpowered.** The PTB-XL failure is the scoring flaw above: 47 unissued rows received a constant +5.4574, leaving 3 issued in the top 50. Post hoc, sentinel scoring on the burned split gives 42/50 = 84% and the fixed margin rule 40/50 = 80.0% (Wilson 67.0–88.8%); both are exploratory, six issued logits fall below −1.0, and neither confirms criterion 2. CinC's 33/50 = 66.0% does not support 80% precision: at K = 50 a true-80% policy passes with probability only 0.584, and "all selected issued" conflates issuance with precision. A confirmatory test should rank issued cards only (or score unissued cards at −∞) and use K ≥ 120 or a pre-registered interval criterion.

**Non-independence.** Both tests use the same selected gate and ECG family (PTB-XL, CinC, MIT-BIH/Apnea-ECG); they are one criterion-1 replication, not two confirmations, and no PTB-XL–CinC difference test was run.

**Clustering and donor diversity.** CinC has record but no patient identifiers, so its split is record-disjoint, not patient-disjoint. PTB-XL is patient-disjoint; patient-cluster bootstrap (B = 2,000) gives 45.7–59.6%, while the exact binomial p treats 200 beats from 189 patients as independent and is anti-conservative.

**Missing baselines, theory, ablations and human evidence.** No TEST-time baseline (Native Guide-style donors, random same-geometry intervals, occlusion/attribution) was run under the same gates and call budget; the TRAIN comparison in Section 3.1 has unequal call counts. Thresholds p0 = 0.20, 30%, 80% and 25% coverage lack a theory or power justification. There is no human evaluation, no selective-risk guarantee, and no ablation of m = 8, the two-record rule or gate components. The v1 record remains four positives resting on post-hoc TRAIN choices, external-domain failures and a frozen recipe passing 0/24 blocks.

**The audits are exploratory and TRAIN-only.** Scores, endpoints and signs were informed by earlier TRAIN diagnostics; development files overlap in origin with some block datasets; residual target-selection provenance remains. They show these are unsupported here, not impossible in principle. L4+ selectivity remains open.

**A relaxed gate changes the endpoint.** L3+^pool at 4/8 is incomparable with v1 L3+; 52.5% and 51.5% are not improvements over any v1 positive. Disclosed v1 errata (a TRAIN count typo in MiddlePhalanxTW, a W count discrepancy for Flood, secondary arms sharing TEST windows) do not change the criteria.

**Reproducibility.** Protocols, runners, policy JSON, wrappers, burn manifests and LOCK hashes are stored with the reports; figures and criterion-2 rankings reproduced from saved rows, but raw signals were not re-executed. Model and donor caches point to `/tmp/opencode` (about 144 and 166 MB) and must be archived. Burn dates are nominal: `authorized_utc` postdates the freeze commits, while hashes and append-before-read order match.

## 7. A confirmatory protocol for selective issuance

A confirmatory study should test whether a card can be issued selectively at 80% precision and 25% coverage without gate outcomes, on a new domain, under a protocol fixed before any TEST access.

1. **Pre-specify the gate version.** Freeze the 2/2 gate or gate v2 (m = 8, k = 4, two records) before any data are read; never compare v2 with v1 L3+.
2. **Select the domain before the data.** Choose a cohort outside ECG with patient or subject identifiers and a defined class contrast, not already burned; freeze window length, resampling, extraction, class mapping and split.
3. **Define the policy without gate leakage.** Use only pre-edit or pre-verification features; never post-edit probabilities, W or gate booleans. Fix estimator, features, signs and threshold on TRAIN only. Rank only issued cards, or score unissued cards below every finite issued score; never map them to a finite constant such as −1.0, and test that none enters the top K.
4. **Fix criteria, sample size and clustering in advance.** Keep criterion 1 (at least 30%, one-sided exact p < 0.05 against 0.20) and criterion 2 (at least 80% precision at 25% coverage, all selected issued). Fix the top 25% to contain at least 120 cards, and fix beat- versus record-level sampling. Pre-specify a cluster-aware primary analysis; the exact binomial is secondary and anti-conservative.
5. **Treat the policy as the object under test.** If criterion 2 fails, report the failure with its cluster interval and do not switch policy on the same TEST. If it succeeds, report the lower bound: 90% precision with a lower bound of 71% at n = 21 (one v1 positive) is weaker evidence than the point estimate.
6. **Record lineage, multiplicity and one-shot discipline.** State before the TEST read the full lineage of gate and policy (selection fold, sweeps, adaptive order) and the TRAIN-side check that the policy needs no gate outcomes. Append the burn row before reading arrays, record hashes, allow no retry, and report aborted tests. Two external units count as two confirmations only if gate and policy were fixed before either dataset was seen and selection-robust uncertainty is reported.

## 8. Conclusion

Verification protocol v1 turned a local flip into an inspectable card through donor isolation, gates, levels, replay and a burn registry. Its clean series yielded four positives and nine negatives; the positives rest on post-hoc TRAIN choices and family replicates, external-domain protocols failed both criteria, and a frozen selective recipe replicated on 0/24 blocks. The TRAIN-only audits show gate-conditioned circularity at L4+, no viable gate-blind transfer, split conformal risk control failure, confidence tiers as measurement caution and rejection of pre-search refusal. Gate v2 meets criterion 1 in two held-out/one-shot ECG tests (52.5% and 51.5%) but fails co-primary criterion 2 through a scoring flaw and a 66.0% shortfall. Protocol status is PARTIAL in both, not a positive result; one gate came from a seven-threshold sweep on fold 9, the CinC protocol and policy followed the PTB-XL burn, and the tests are not independent confirmations. Selective issuance remains unresolved. The contribution is a verification protocol, a burn registry and a negative audit record, not a state-of-the-art method.

## References

1. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., Schuster, T. (2024). Conformal Risk Control. ICLR. arXiv:2208.02814.
2. Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., Lei, L. (2025). Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control. Annals of Applied Statistics 19(2):1641–1662. DOI: 10.1214/24-AOAS1998.
3. Ates, E., Aksar, B., Leung, V. J., Coskun, A. K. (2021). Counterfactual Explanations for Multivariate Time Series. ICAPAI 2021, pp. 1–8. DOI: 10.1109/ICAPAI49758.2021.9462056; arXiv:2008.10781.
4. Bahri, O., Li, P., Filali Boubrahimi, S., Hamdi, S. M. (2024). Discord-based counterfactual explanations for time series classification. Data Mining and Knowledge Discovery 38:3347–3371. DOI: 10.1007/s10618-024-01028-9.
5. Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. Annals of Statistics 51(2). DOI: 10.1214/23-AOS2276.
6. Bento, J., Saleiro, P., Cruz, A. F., Figueiredo, M. A. T., Bizarro, P. (2021). TimeSHAP: Explaining Recurrent Models through Sequence Perturbations. KDD. DOI: 10.1145/3447548.3467166.
7. Chukwu, E. C., Schouten, R. M., Tabak, M., Pechenizkiy, M. (2025). Counterfactual Explanations for Time Series Should be Human-Centered and Temporally Coherent in Interventions. arXiv:2512.14559.
8. Delaney, E., Greene, D., Keane, M. T. (2021). Instance-based Counterfactual Explanations for Time Series Classification. ICCBR. DOI: 10.1007/978-3-030-86957-1_3; arXiv:2009.13211.
9. Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS. arXiv:1705.08500.
10. Hendrickx, K., Perini, L., Van der Plas, D., Meert, W., Davis, J. (2024). Machine learning with a reject option: a survey. Machine Learning 113:3073–3110. DOI: 10.1007/s10994-024-06534-x.
11. Kan, Z., Rezaei, S., Liu, X. (2024). Benchmarking Counterfactual Interpretability in Deep Learning Models for Time Series Classification. arXiv:2408.12666.
12. Kostrzewa, M., Zięba, M. (2026). Robust to Which Model Change? A Unified Evaluation of Robust Counterfactual Explanations. arXiv:2609.30918.
13. Li, P., et al. (2026). Counterfactual Explanation Bake-Off: A Review and Experimental Evaluation for Time Series Classification. Machine Learning 115:114. DOI: 10.1007/s10994-026-07056-4.
14. Löfström, T., Hjort, A., Löfström, H. (2026). Guarded Explanations: Conformal-Style Filtering for Distribution-Aware Rule Conditions. PMLR 329:422–438.
15. Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
16. Paes, L. M., Wei, D., Calmon, F. P. (2024). Selective Explanations. NeurIPS 2024. DOI: 10.52202/079017-1765; arXiv:2405.19562.
17. Pugnana, A., Perini, L., Davis, J., Ruggieri, S. (2024). Deep Neural Network Benchmarks for Selective Classification. DMLR 1(17):1–58. arXiv:2401.12708.
18. Refoyo, M., Boleas, Y., Luengo, D. (2026). FastPACE: Fast PlAnning of Counterfactual Explanations for time series classification. Data Mining and Knowledge Discovery. DOI: 10.1007/s10618-026-01242-7.
19. Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
20. Santos, B. Z., Lira, M. F. A., Cerri, R., Prudêncio, R. B. C. (2026). TSCFEval: A Model-Agnostic Framework for Evaluating Time Series Classification Counterfactuals. CCIS 2026, pp. 98–120. DOI: 10.1007/978-3-032-45470-6_5.
21. Shabani Nia, R., Karkehabadi, A. (2026). Measurable Does Not Imply Transportable: A Prospective Audit of Model Explanations in Multi-Year Field Trials. arXiv:2611.25692.
22. Stradiotti, L., Pesenti, D., Teso, S., Davis, J. (2025). Knowing What You Cannot Explain: Learning to Reject Low-Quality Explanations. arXiv:2507.12900v3; LNCS 2026, pp. 188–204. DOI: 10.1007/978-3-032-37657-2_11.
23. Traub, J., et al. (2024). Overcoming Common Flaws in the Evaluation of Selective Classification Systems. NeurIPS 2024, pp. 2323–2347. DOI: 10.52202/079017-0076; arXiv:2407.01032.
