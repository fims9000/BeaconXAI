# Why the pooled m=8/k=4 v2 series is not a clean Q1 positive

Unit = one beat-window case; PTB-XL fold-10 TEST: 200 cases (191 `ecg_id`, 189 patients); CinC 2017 TEST: 200 cases (158 records). L3+^pool = issued ∧ transport (≥4/8 flips) ∧ specificity calibrated; criterion 1 = rate≥0.30 (binomial vs 0.20); criterion 2 = top K=ceil(0.25n)=50 gate-blind cards all issued and precision≥0.80. Numbers recomputed from `test_report.json` rows match the reports.

## 1. Recomputation and stability

| Quantity | PTB-XL fold-9 val | PTB-XL fold-10 TEST | CinC val | CinC TEST |
|---|---:|---:|---:|---:|
| L3+ (n=200) | 111 (55.5%) | 105 (52.5%) | 96 (48.0%) | 103 (51.5%) |
| issued | 151 (75.5%) | 153 (76.5%) | 160 (80.0%) | 173 (86.5%) |
| transport / issued | 122/151 (80.8%) | 120/153 (78.4%) | 117/160 (73.1%) | 132/173 (76.3%) |
| specificity / issued | 140/151 (92.7%) | 138/153 (90.2%) | 136/160 (85.0%) | 144/173 (83.2%) |
| top-25% policy precision | — (in-sample) | 3/50 (6%) *bug* | 35/50 (70%) | 33/50 (66%) |

Criterion 1 holds in both TESTs: exact p=2.3e-24 and 4.3e-23; Wilson 95% CI 0.456–0.593 (PTB), 0.446–0.583 (CinC); cluster bootstrap 0.451–0.595 and 0.447–0.583. Val→TEST transport is stable (Δ +3.2/−2.4pp; L3+ Δ +3.5/−3.0pp): no transfer collapse. Failure is selective precision, not criterion 1.

## 2. PTB-XL criterion 2 failure is a scoring bug

Protocol: unissued cases score −1.0. `_score_policy` instead imputed the seven null features as −1.0 into the fitted scaler/logistic. All 47 unissued rows get identical score +5.457; issued scores are −1.501 to +0.836. All 47 unissued outrank every issued row, so top 50 = 47 unissued + 3 issued → selected_issued 3/50, hits 3/50. This failure is 100% an implementation bug, not feature or base-rate weakness.

Post hoc (burned data, exploratory only): applying the same frozen coefficients but ranking issued rows only gives 42/50=84% L3+ (bootstrap 95% CI 0.74–0.94; P(≥0.80)=0.86); the simpler fixed `margin_top1_top2_before` rule also gives 40/50=80% (CI 0.66–0.88; P(≥0.80)=0.42). Among issued rows base rate is already 105/153=68.6%. Required ranking strength for 80% top-25% among issued is ~AUC 0.64 (binormal); observed margin AUC 0.63, corrected-logistic AUC 0.69. Thus PTB could have passed criterion 2; it cannot be resurrected as confirmatory because the protocol forbids re-scoring.

## 3. CinC criterion 2: weak pre-edit feature + base-rate ceiling

Among issued rows base rate is 103/173=59.5%. Top-50 random expectation is 59.5% (hypergeometric P(≥40/50)=3.2e-4). To reach 80% at the top 28.9% of issued cards requires AUC≈0.712 under a binormal model. The frozen policy's `margin_before` reaches only AUC 0.615 (33/50=66%; one-sided binomial vs 0.80 p=0.014; record-cluster bootstrap CI 0.52–0.78, P(criterion2)=0.014). Margin quartiles are non-monotone: Q1 13/38=34%, Q2 32/46=70%, Q3 29/45=64%, Q4 29/44=66%; excluding low-margin cases helps the base rate but not enough.

Strictly pre-edit stored features do not help: `p_target_before` is collinear with margin (same 33/50); grouped-by-record CV logistic margin+p_target gives 33/50, AUC 0.599; RF gives 30/50 (AUC 0.541). Record-level aggregates also fail: record mean margin 34/50 (AUC 0.592), record mean `flip_rate` 29/50, true class y AUC 0.495. By contrast, post-search card evidence (`flip_count`, `flip_rate`, `mask_length`, donor count) yields CV RF 49/50=98% (AUC 0.938) and HGB 50/50 (AUC 0.929). But `transport_pass` is exactly `flip_count≥4` (verified for all issued rows), so selecting on `flip_count` is gate evidence, not a gate-blind predictor; it would make criterion 2 near-tautological. This is the central trade-off: the label is a post-edit gate outcome, while the policy is restricted to pre-edit signal.

Subgroups (whole-sample L3+): PTB class0 62/100 vs class1 43/100; `pred==y` 66/132=50% vs `pred!=y` 39/68=57%. CinC class0 54/100 vs class1 49/100; `pred==y` 55/127=43% vs `pred!=y` 48/73=66% (issued-conditional 52.9% vs 69.6%). Within CinC `pred!=y`, margin top-50 is 38/50=76%, still <80%. Class and correctness are unavailable at policy time, and class-only or record-only selection does not reach 80%.

## 4. Bounds and counterfactuals on saved rows

| Bound / change | PTB | CinC |
|---|---:|---:|
| Oracle top-50 among issued | 50/50 (positives 105≥50) | 50/50 (positives 103≥50) |
| Oracle if repair all gates, current issued | 153/200=76.5% | 173/200=86.5% |
| Max L3+ if all unissued also pass | 152/200=76.0% | 130/200=65.0% |
| Transport threshold k=3/8 | 116/200=58.0% | 117/200=58.5% |
| Transport threshold k=2/8 | 127/200=63.5% | 128/200=64.0% |

Among issued cards, transport fails 33 (PTB) and 41 (CinC); specificity fails 15 and 29. All unissued cases (47 PTB, 27 CinC) are `no_working_interval`. Therefore CinC L3+ cannot reach 65% under current mechanics unless every currently unissued case also passes (65% ceiling); k=2/8 alone stays at 64% and weakens the transport gate (validity trade-off). PTB can reach 65% only by raising conditional pass from 68.6% to ≥85% at current issuance, or by issuing more (ceiling 76%).

## 5. Root-cause ranking

1. **PTB policy/selection mechanics bug** (decisive, deterministic): unissued −1.0 feature imputation → all 47 unissued outrank issued; corrected score would give 42/50=84%.
2. **CinC weak admissible pre-edit feature + base-rate ceiling**: base 59.5% among issued, observed AUC 0.615 vs ~0.712 needed; 66% precision, CI includes only up to 0.78.
3. **Gate mechanics limit L3+**: transport is the largest loss (41/173 CinC, 33/153 PTB), plus 27/47 `no_working_interval`; ceiling with current issuance is 65% CinC.
4. **Domain/record difficulty is secondary**: record clustering is mild (PTB 6 multi-beat issued records; CinC 26/141); record/label features carry no useful signal, and the single-lead beat-vs-record-AF mismatch adds nothing beyond weak pre-edit features.

## 6. What is confirmed / refuted / impossible

Confirmed: criterion 1 in both TESTs; val→TEST stability; PTB criterion-2 failure caused by the scoring bug; CinC margin policy is genuinely below 80%. Refuted: "pooled gate fails external validity" (criterion 1 holds), "CinC failure is transfer collapse" (val 70% → test 66%, base stable), "record-level features solve selection" (no). Impossible without changing mechanics: ≥80% CinC top-25 using frozen pre-edit margin/probability (AUC gap ~0.10; max ~66–70% in val); L3+≥65% CinC at current gate/issuance (ceiling exactly 65%, requiring all 27 no-working-interval cases to pass); any confirmatory repair of the burned TESTs. Using post-search flip evidence would reach 98–100% but is circular.

Limitations: all repairs are post hoc on burned data; PTB CI is wide; required-AUC is binormal-approximate; CinC has no patient IDs; TEST positives are record-clustered; CinC saved rows lack PTB donor-bank features.

## 7. Concrete changes and minimal next check

1. Fix selection mechanics: hard-mask unissued to −inf after scoring; add a unit test that top-K never contains unissued and never impute policy features for unissued. Expected PTB-type gain: 6%→84%.
2. Expand admissible pre-edit features to include donor-bank agreement (`dist_work_ratio_bank`, `target_pool_frac_correct`, candidate count), calibration/uncertainty, beat quality/noise, and record aggregates; fit with nested record-grouped CV. Target AUC≥0.71 at 60% base; stop if val top-25 precision <0.75.
3. Raise L3+ only via search/issuance or specificity: reduce `no_working_interval` and specificity failures (29 CinC, 15 PTB); if relaxing transport k, pre-register the validity trade-off (k=3/8 gives ~58%, k=2/8 ~64%, not ≥65%).
4. Do not use `flip_count`/`mask_length` for criterion 2 unless the claim is redefined as card-level triage, not gate-blind selective validity. Separate coverage from precision in future protocols.

Minimal budget: zero new signal reads; validate fixes on saved rows only. Only if a fresh unburned dataset passes a pre-registered val gate (top-25 precision ≥0.75, AUC ≥ required, issued≥0.50) open one TEST; otherwise finalize as protocol/negative-result paper and never re-score burned TEST.
