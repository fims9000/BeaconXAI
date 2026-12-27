# STATE (24 Dec 2026)

Current phase: clean TEST series complete; feasible unburned aeon datasets exhausted.

## Summary

- Clean leak-free one-shot TEST protocols opened/burned: 16 (15 completed + 1 aborted; original/v1 series 13 completed with 4 positives; plus two pooled-transport v2 new-gate protocols: PTB-XL fold 10 and CinC 2017, both PARTIAL with criterion 1 met).
- Positive under both frozen co-primary criteria (4): MPAG, MiddlePhalanxTW/H4, FloodModeling1_disc/SC6, FloodModeling3_disc/SC6.
- Negative (9): SyntheticControl, Computers k=4, DPAG, PowerCons, AsphaltRegularityUni/PV4, FloodModeling2_disc/SC6, MIT-BIH Arrhythmia (external), Apnea-ECG (external), UCI 287 (external).
- Aborted (1): ProximalPhalanxTW (class0=2 TEST windows <5).
- Audit benchmark: 82 rows; 15 clean TEST rows; 42 clean dev blocks; 10 policy-level TEST; 15 historical all-target.
- Harness ledger: 4 verified_confirmatory, 7 negative, 1 aborted, 7 exploratory (PV4_exploratory, gate_blind_audit, confidence_tier_audit, presearch_triage_audit, gt_beacon_bench, cc_card_phase0, ptbxl_preflight; CLAIMS.md also lists preverification_v2, empirical_negative_v2, mitbih_external_negative, apnea_external_negative, uci287_external_negative), 3 assumptions (22 claims total).
- Tests: `pytest -q` — 643 passed; docs refs/links rechecked after audit integration.

## Gate status

- Director: current priority = preserve honest evidence, decide between new external idea vs finalization; human Sponsor owns submission.
- Scientist plan: `.research/CLAIMS.md` and protocols frozen; no new TEST candidates currently.
- Data Steward lock: `.research/config_locked.json` + `.research/config_locked.sha256`.
- Engineer run: all confirmatory runners committed; no active run.
- Evaluator verify: `artifacts/audit_benchmark_2026_12_19/report.json` rebuilt (82 rows).
- Reviewer: `.research/reviews/` (index); verdicts PASS/CONDITIONAL documented.
- Librarian: this STATE/CLAIMS/SOURCES set; `artifacts/burned_tests.md` complete.
- Hookkeeper: `scripts/harness_squared.py validate` OK; full pytest OK.

## Blocked / exhausted

- Available unburned aeon datasets exhausted: screens 1–8, 108 unlisted `tsc_zenodo` keys → only weak, multivariate C>12, huge, or already used sets.
- Pre-verification policy v2 did not beat H4/SC6; PV4 failed Asphalt TEST (60%).
- L4+ selectivity, human evaluation, equal-budget official TS-CF baselines remain open.

## Gate-blind prospective triage audit (24 Dec 2026)

TRAIN-only audit on saved artifacts (`artifacts/prospective_triage_audit_2026_12_24/`, protocol written before scoring): H1a primary circularity Δ H4−PV4 on 42 blocks LOSO = −0.003 (95% CI crosses 0; L4+ secondary Δ = +0.089 positive); H1b LODO no viable gate-blind prospect (PV4 1/7 datasets, best V2_logistic_L4 3/7, mean L3 0.745, threshold ≥6/8 not met; H4/SC6 also fail); H1c split-CRC α=.20 fails exchangeability/vacuity (non-empty violation 0.31–0.72; empty folds 63–94% blocks); H1d class-conditional gaps large and Mondrian vacuous (class deselection). Status: EXPLORATORY/negative audit — no new TEST opened, no VERIFIED claim.

## Confidence-qualified gate certification audit (24 Dec 2026)

TRAIN-only study (`artifacts/confidence_tier_audit_2026_12_24/`): finite-sample CP95 tiers on stored gate evidence (transport 2/2 lower 0.158, specificity 90/100 lower 0.824, noise 4/5 lower 0.284). Calibration on dev is 100% but tautological (labels are deterministic functions of the same gate booleans); LODO L3+ delta 0.000, L4+ cp_level -0.079 matched@25% / AP -0.210, cp_strength 0.000; tiers heavily demote/vacuous (dev L4+ 678->154; 15/24 files zero tier 4). Verdict: MEASUREMENT_CAUTION_NOT_A_METHOD (cosmetic relabelling risk). No TEST, no VERIFIED claim.

## Idea Analyst triage (24 Dec 2026)

`.research/IDEAS_ANALYSIS.md`: after Gate-Blind audit the project should finalize as evaluation-protocol/audit paper; no new experiments on saved TRAIN artifacts (Rank 2/3 have since completed and are integrated as negative/measurement-caution results). Rank 1 keep as exploratory negative (L4+ secondary only); conformal keep as measured failure of exchangeability (no guarantee language); Rank 2 was conditional on the pre-specified LODO/call rule and failed (REJECT); Rank 3 measurement caution; fuzzy/KAN and SOTA/causal/human claims reject; protocol v3 blocked (needs new external data). Citation hygiene fixed 24 Dec after Reviewer P0: EN refs rebuilt as 17 cited entries (removed wrong/uncited arXiv 11–14 and duplicate Geifman; kept Hendrickx/Pugnana/Traub/Angelopoulos/Barber/Stradiotti); "60–360 / ≥6/8" wording corrected; Rank 2/3 completed and integrated as negatives/caution.

## Pre-search triage audit (24 Dec 2026)

TRAIN-only study (`artifacts/presearch_triage_audit_2026_12_24/`, protocol fixed before scoring): all six G0 pre-search scores fail the pre-registered rule. LODO 0/8 datasets (0/7 eligible) reach L3>=0.80@cov>=0.25; best dev mean L3 0.522/0.549 (PS_logistic_G0_L3) vs PV4 0.681/0.667 (paired G0−PV4 −0.159 to −0.287, CIs exclude 0); selected-subset model-call cut vs PV4 only 0.9–18.0% (<40%) with 15.9–28.7 pp precision loss; class-conditional thresholds fail 42-block LOSO worst-class test. Verdict: REJECT pre-search G0 triage on saved TRAIN artifacts (honest exploratory negative); no TEST, no VERIFIED claim.

## Dreamer v2 / Idea Analyst v2 (24–25 Dec 2026)

Dreamer v2 (`.research/IDEAS_v2.md`) proposed GT-BEACON synthetic interval-injection bench (Rank 1, prior 0.45), occlusion-necessity (Rank 2), m-of-k donor certification (Rank 3); rejected KAN/fuzzy/neural, conformal/Mondrian rehashes, new external data without gate-free endpoint, equal-budget SOTA/human. Idea Analyst v2 (`.research/IDEAS_ANALYSIS_v2.md`) verdict: **STOP experiments and finalize the current evaluation-protocol/audit paper**. GT-BEACON is not implementation-ready (`explainer.py` has no gate-blind target selector; mask selection is working-gate-conditioned; synthetic GT XAI benchmarks already exist: XTSC-Bench, xaitimesynth, TimePNS); H1/H2 thresholds arbitrary and H2 two PASS branches weaken falsifiability; occlusion-necessity model-dependent; m-of-k cosmetic. Park GT-BEACON as separate future protocol. External scout (`.research/EXTERNAL_DATA_SCOUT.md`) found conditional candidates (MIT-BIH, CinC 2017 AF, Apnea-ECG; no public official TEST; derived univariate; licence/dependence caveats) — parked because no viable gate-blind policy exists.

## GT-BEACON synthetic bench (25 Dec 2026)

`artifacts/gt_bench_2026_12_25/` (protocol SHA 42a31727..., runner frozen before scoring): **BENCH_UNUSABLE** — bench-validity guards I1/I2/I3 failed for F1 (0.587/0.500/0.450) and F3 (0.542/0.383/0.367); F2 passed (0.917/0.833/0.183). H1/H2 not evaluated per kill rule; selector audit 30/30 pass, 5/5 invariance tests; no real-data claim, no tuning/rerun. External MIT-BIH TRAIN-only implementation in progress.

## External MIT-BIH one-shot TEST (25 Dec 2026)

Frozen protocol `artifacts/external_mitbih_protocol_2026_12_25/protocol.md` (Amendment 1 MLII-by-name; SHA f525da1a...), committed code/selector/policy/lock manifests (`3aa0808`, authorization `43229ee`); DS1-only TRAIN preflight and policy fit (186 rows, 47 L3+). Single DS2 TEST opened 2026-12-23T16:24Z, burned row appended; **FAIL**: criterion 1 L3+ 9/80=11.25% (p=0.987, Wilson 6.0–20.0%), criterion 2 selective 5/20=25% at 25% coverage; issued 77, L4+ 0, L5+ 0; available_by_class N 42181/S 1782/V 3201/F 387; selected 20/class; record-clustered bootstrap L3+ 3.5–15.5%, selective 6.7–39.1%; comparators random 3/20, rankavg 4/20, W top25 5/20. No tuning/retry. Evidence: `artifacts/external_mitbih_2026_12_25/test_report.json`; burn row in `artifacts/burned_tests.md`.

## External Apnea-ECG one-shot TEST (25 Dec 2026)

Frozen protocol `artifacts/external_apnea_protocol_2026_12_25/PROTOCOL_DRAFT.md` (FROZEN; T=1500@25Hz, min_mask_fraction=0.10, pre_edit_saliency, explicit 20/15 record split, 30/class TEST cap) committed `982fbd7`; TRAIN-only preflight val acc 0.530, val L3+ 24/171=14.0%; policy artifact SHA a67915f4... Single TEST opened 2026-12-23, burned; **FAIL**: criterion 1 L3+ 7/60=11.67% (p=.969, Wilson 5.8–22.2%), criterion 2 selective 3/15=20.0% at 25% coverage; issued 50, L4+ 3, L5+ 2; failure reasons transport 33, non_specific 10, no_working_interval 10, noise 4, delay 1; gates transport 17/50, specificity 34/50, noise 25/50, delay 20/50, seam 50/50; mask length 150–450 (0 below 150); comparators random 1/15, rankavg 1/15, W 2/15, all-issued 7/50; record-clustered bootstrap L3+ 4.7–19.4%, selective 0–38.5%. No tuning/retry. Evidence: `artifacts/external_apnea_2026_12_25/test_report.json`.

## CC-CARD Phase 0 (25 Dec 2026)

TRAIN-only record-disjoint MIT-BIH DS1 N-vs-V Phase 0 (`artifacts/cc_card_phase0_2026_12_25/`, protocol SHA 989829e5..., no TEST): baseline val acc 0.8256; baseline issued 171, transport 83/171=0.485, L3+ 81/258=0.314; CC-CARD issued 44, transport 32/44=0.727 (Δ +24.2 pp, clustered CI −6.9..+43.0), L3+ 13/258=0.050 (Δ −26.4 pp, CI −32.2..−20.6); coverage guard failed (0.171 < 0.5×0.663). **Verdict KILL** — neither pre-registered bar with CI lower >0; no external TEST opened after kill.

## PTB-XL folds 1–9 preflight (25 Dec 2026)

`artifacts/external_ptbxl_2026_12_26/` (folds 1–9 only; fold-10 metadata/signals never read/downloaded; raw CSV deleted): 7,200 sampled records (fit 6000/donor 1000/val 200); extra_trees_current12 fold-9 acc 0.710 (logreg 0.470); fold-9 cards L3+ 4/200=0.02, transport 20/54=0.370, issued 54/200=0.27; **no-burn gate FAIL** (acc <0.75, L3+ <0.35, transport <0.65, issued frac <0.50). No policy fitted; PTB-XL fold 10 unburned. CC-CARD wrapper artifact-local; `explainer.py` restored byte-identical to HEAD; full pytest 664 passed.

## PTB-XL fold-9 diagnostics (25 Dec 2026)

All fold 1–9 only; fold 10 untouched/unburned. Standard config A (T=1000, ET current12): val acc 0.710, issued 145/200, L3+ 30/200=0.15, transport 39/145=0.269, spec 126/145=0.869. Donor-consensus K=8: L3+ 38/200=0.19, transport 50/145=0.345, spec 0.717; K=20/50 transport 0.43–0.46 but spec collapse. Min-margin/band 5–20%: transport 0.349–0.364, spec 0.48–0.50, L3+ 12. Richer ET features acc 0.765, L3+ 0.16, transport 0.350. MLP flat acc 0.555. Beat-level T=80 ET current12: acc 0.750, issued 151/200, L3+ 0.285, transport 0.444, spec 0.927; beat variants logreg L3+ 0.205/transport 0.540, richer T80 L3+ 0.175, T120 L3+ 0.155 — none reach gate (L3+ ≥0.35 & transport ≥0.50–0.65). New short-T external candidates: UCI 287 Chest Accelerometer protocol in progress; InsectSound backup (license/leakage caveats); UCI Epileptic blocked.

## External UCI 287 one-shot TEST (25 Dec 2026)

Frozen protocol `artifacts/external_uci287_2026_12_26/protocol.md` (SHA b39daf0d; T=80, frac 0.65, lengths ≤52, budget 40, ET current12; val subjects {7,13} selected config; TEST subjects {11,14,15} one-shot). TEST opened/burned; **FAIL**: criterion 1 L3+ 42/200=21.0% (Wilson 15.9–27.2%, p=.389), criterion 2 selective 20/50=40.0% at 25% coverage; issued 131/200 (65.5%), transport 58/131=44.3%, specificity 108/131=82.4%; L4+ 36, L5+ 7; failure reasons transport 73, no_working_interval 69, non_specific 16, noise 6, delay 29; comparators random top25 9/50=18%; subject-clustered bootstrap L3+ 14.7–26.7% (3 subjects). Val L3+ 32% dropped to 21% on TEST. No tuning/retry. Evidence: `artifacts/external_uci287_2026_12_26/test_report.json`.

## PTB-XL fold-10 pooled-transport v2 TEST (25 Dec 2026) — PARTIAL POSITIVE

Frozen new-gate protocol `artifacts/external_ptbxl_fold10_pool_2026_12_26/protocol.md` (gate `pooled_transport_m8_k4_v2`: m=8 held-out target donors from ≥2 records, pass if ≥4/8 flip; NOT original 2/2 L3+; fold-9-selected disclosed). Fold-10 one-shot TEST opened/burned: **PARTIAL — criterion 1 MET**, criterion 2 FAILED. L3+^pool **105/200 = 52.5%**, one-sided p = **2.29e-24** vs p0=0.20 (Wilson not computed here); issued 153/200=76.5%; pooled transport 120/153=78.4%; specificity 138/153=90.2%; by class NORM 62/100, abnormal 43/100; positives across 103/189 patients. Criterion 2: pre-edit policy selected top 50 but only 3 issued (precision 3/50=6.0%) — policy scoring artifact flaw (unissued score -1.0 ranked above negative issued logits); criterion 2 not met. Fold 10 burned; no tuning/retry. Evidence: `artifacts/external_ptbxl_fold10_pool_2026_12_26/test_report.json`.

## CinC 2017 external pooled-transport v2 TEST (25 Dec 2026) — PARTIAL POSITIVE (replication)

Frozen protocol `artifacts/external_cinc2017_2026_12_26/protocol.md` (SHA c3191227; Normal vs AF records, split 0-57/58-69/70-79/TEST 80-99; T=80 beats; ET current12; pooled transport m=8/k=4; fixed margin policy). One-shot TEST opened/burned: **PARTIAL — criterion 1 MET**, criterion 2 FAILED. L3+^pool **103/200 = 51.5%**, one-sided p = **4.35e-23** vs p0=0.20; issued 173/200=86.5%; transport 132/173=76.3%; specificity 144/173=83.2%; L4+ 67, L5+ 9; accuracy descriptive 0.635; 158 distinct records; record-cluster bootstrap L3+ 44.7–58.3%, policy precision 51.8–77.6% (boot P criterion2 met 0.009). Criterion 2: 33/50=66.0% (all 50 issued) vs 80% required. No tuning/retry. Evidence: `artifacts/external_cinc2017_2026_12_26/test_report.json`.

## HAPT protocol assessment (25 Dec 2026)

`artifacts/external_hapt_protocol_2026_12_26/` protocol draft written. Scientist blocker: UCI HAPT (id 341) is an updated release of UCI HAR with the same 30 volunteers/phone/activities; UCI HAR is already used in this repo; HAPT is unburned but **not an independent cohort**, so even a PASS would be same-family evidence and unlikely to close Q1 cleanly. Recommendation: park HAPT; no TEST opened. Current Q1 package stands on two external criterion-1 partial positives (PTB-XL fold 10, CinC 2017) under pooled-transport v2 + audit/negative body + final Q1 manuscript PASS-WITH-MINOR.

## UCI 481 EMG preflight (25 Dec 2026)

`artifacts/external_uci481_2026_12_26/` + amended protocol draft: structural STOP first (fs ~1000 Hz not 200; runs ~1.72 s; one malformed line 34/1), pre-freeze amendments applied; TRAIN-only rerun: val acc 0.5417 (logreg 0.5556), issued 67/72, L3+^pool 35/72=0.486, transport 0.716, spec 0.806, fixed margin policy top25 11/18=0.611. No-burn gate FAIL (accuracy/policy); TEST subjects {04,10,11,26,30,33} unread/unburned. Scout3 file added. No new independent unburned dataset remains; Q1 package stands as finalized.

## tremordb preflight (25 Dec 2026)

`artifacts/external_tremordb_2026_12_26/` (DBS ON vs OFF; fit 7/donor 3/val 2/TEST 3): ASCII decoder verified; val 100 windows: acc 0.68, issued 76, L3+^pool 44/100=0.44, transport 58/76=0.763, spec 61/76=0.803; fixed margin policy top25 16/25=0.64. No-burn gate FAIL (acc<0.75, spec<0.85, policy low); TEST {g2,g13,s15} unread/unburned. Scout4 added; no new independent unburned dataset with passing val gate remains; Q1 package finalized.

## Daphnet / wearable-stress preflight (26 Dec 2026)

- Daphnet FoG (`artifacts/external_daphnet_2026_12_26/`): 64 Hz verified; structural ABORT — donor subjects S04/S10 have zero freeze samples (donor class-1=0); TEST {S01,S09} unread. Diagnostic val acc 0.7167, L3+^pool 0.2667.
- Wearable stress (`artifacts/external_wearable_stress_2026_12_26/`): EDA 4 Hz, tags verified via official notebook; val 62 cards: acc 0.5323, issued 34/62, L3+^pool 9/62=0.145, transport 16/34=0.471, spec 24/34=0.706, margin policy top25 4/16=0.25. Gate FAIL; TEST {S01,S04,S06,f06,f12,f18} unread/unburned.
- Scouts 5/6 added (`EXTERNAL_DATA_SCOUT_5.md`, `_6.md`): no further unburned dataset passing val gate; Q1 package stands finalized (two external criterion-1 partial positives on pooled v2; criterion 2 open).

## UCI 283 ADL preflight (26 Dec 2026)

`artifacts/external_uci283_2026_12_26/`: fs 32 Hz verified; strict-parse layout deviations (MODEL dirs, noncanonical tokens); window counts gave val class1=0, donor class0=5/<2 subjects, pooled m=8 impossible → structural ABORT; TEST {f1,m3,m5} unread. No model/cards scored; no lock. Scouts 5/6/7 candidate pool exhausted; Q1 package remains finalized (pooled v2 two external criterion-1 partial positives; criterion 2 open).

## Q1 theory/baselines/HARTH (26 Dec 2026)

- Theory section `.research/Q1_THEORY_SECTION.md` written (estimands, power, specificity, selection; K=50 pass prob ~0.584; K>=120).
- Validation baselines `artifacts/q1_baselines_2026_12_26/`: BEACON pooled-v2 strongly dominates random interval/donor/occlusion on PTB-XL fold9 (55.5% vs 1-5.5%) and CinC val (48% vs 1.5-4.5%); fixed margin policy 80%/70% vs random top25 55.4%/48%.
- HARTH preflight `artifacts/external_harth_2026_12_26/`: val acc 0.98 but issued 38/200 (no_working_interval 162), L3+^pool 19/200=9.5%, transport 23/38=60.5%, spec 33/38=86.8%, policy 19/50=38%; gate FAIL; TEST unread/unburned.
- No new dataset passes gate; Q1 manuscript revision (audit framing/title/P0-P1 fixes) in `docs/beacon_2026/paper_q1_v2_en.md` (5,196 words, commit fd1410d).

## Multi-dataset TRAIN/val dev bench (26 Dec 2026)

`artifacts/dev_bench_2026_12_26/` (13 univariate aeon TRAIN-only datasets with val split; no TEST): pooled n=1546, val acc 74.7%, issued 59.8%, L3+^pool 27.4%, transport 67.4%, spec 75.5%, fixed margin policy top25 53.7%. Per-dataset pass reference gate only 1/13 (PhalangesOutlinesCorrect), policy top25 only DistalPhalanxOutlineCorrect; both 0/13. Architecture bottleneck (transport/specificity/policy) is broad across domains, not dataset-specific; dev bench ready for architecture iteration without touching TEST.

## Dev-bench architecture iteration (27 Dec 2026)

- Reserve-panel donor ladder on 6 datasets (`dev_bench_arch_2026_12_26/`): transport 76.2→81.5%, policy top25 58.5→67.8%, specificity unchanged; SyntheticControl broke due to donor shortage.
- Reserve + deterministic nearest-8 fallback on full 13-dataset bench (`dev_bench_arch2_2026_12_26/`): micro L3+^pool 27.2% vs 27.4%, transport 67.3% vs 67.4%, policy 55.0% vs 53.7%, spec unchanged; 6-dataset reserve subset L3+ 39.4% vs 36.9%, policy 73.8% vs 64.5%; fallback fixed small-donor datasets but full-bench net L3+ slightly negative (EDD 21→8, Chlorine 17→14). Mixed/not clearly better overall; exploratory dev only, no TEST.

## Working-panel voting architecture (27 Dec 2026)

`artifacts/dev_bench_arch4_2026_12_26/` (TRAIN/val, full 13 datasets, no TEST): working-panel voting (6 nearest target donors >=3/6) + pooled held-out m=8/k=4 disjoint panel + deterministic baseline fallback when donor support insufficient. Micro vs baseline: issued 69.5% vs 59.8%, L3+^pool 43.0% vs 27.4%, transport 71.3% vs 67.4%, specificity 90.2% vs 75.5%, fixed margin policy top25 59.0% vs 53.7%; macro L3+ 42.2% vs 26.9%, policy 60.3% vs 51.8%. Fallback only on insufficient support (matches baseline exactly); dataset-level negatives remain (EDD, TwoPatterns policy). Exploratory dev only; no TEST.

## HARTH arch4 val (27 Dec 2026)

`artifacts/external_harth_arch4_2026_12_26/`: working-panel voting + fallback on HARTH val (200, 2 subjects): issued 67/200 vs 38, L3+^pool 41/200=20.5% vs 9.5%, transport 43/67=64.2% vs 60.5%, specificity 65/67=97.0% vs 86.8%, margin policy 26/50=52.0% vs 38.0%; gate FAIL (L3+<35%, issued<50%); TEST unread/unburned. Arch4 remains exploratory validation-only improvement, not confirmatory.

## WVS policy test (27 Dec 2026)

`artifacts/dev_bench_arch5_2026_12_27/` (13-dataset TRAIN/val bench, no TEST): WVS vote_sel top25 micro 0.690 vs arch4 margin 0.590 (baseline 0.537), macro 0.665 vs 0.603; 9/13 improved, 3 degraded (Yoga, GunPointAgeSpan, DistalPhalanx), dataset-bootstrap CI of macro gain includes 0 [-2.2,+14.4] pp, heavy ties; GO threshold (0.78/+15pp) not met -> NO-GO exploratory partial signal; no TEST. Dataset candidates continue: CinC 2022 PCG (942 patients, 1.3GB) / Sleep-EDF subset (197 recordings, 8.1GB).

## PCG 2022 preflight (27 Dec 2026)

`artifacts/external_pcg2022_2026_12_27/`: CirCor v1.0.3 fit/donor/val only (6540 files, 523.7MB SHA-verified; TEST 94 patients blocked; 0 accessed); T=200 @200Hz, ET current12, arch4 working-panel voting. Val 200: acc 0.590 (label-permutation 0.61 -> model at chance), issued 177/200, L3+^pool 123/200=61.5%, transport 132/177=74.6%, specificity 168/177=94.9%, margin policy top25 28/50=56%. Gate FAIL (G1 accuracy; permutation indicates no learned signal); TEST unread/unburned. No commit? (committed this step). Sleep-EDF subset remains unused backup.

## Sleep-EDF subset protocol (27 Dec 2026)

`artifacts/external_sleepedf_protocol_2026_12_27/PROTOCOL_DRAFT.md`: Sleep-EDF Expanded v1.0.0 SC subset (40 records/40 subjects: fit 23 / donor 6 / val 5 / TEST 6, subject-disjoint, manifest hash `947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`), single channel EEG Fpz-Cz, 100->25 Hz polyphase, T=750, per-epoch z-score, Wake(0) vs Sleep(1); ET current12 + arch4 (6>=3/6, pooled m=8/k=4, fallback) + fixed margin policy; preflight gate G1-G5 (acc>=0.75, L3+^pool>=0.35, transport>=0.50, spec>=0.85, issued>=20 & >=0.50); TEST criteria H1/H2; ODC-BY; parser artifact-local (MNE/pyedflib absent); pre-lock only fit/donor/val (1.70 GB); TEST unread. Reviewer audit (`.research/reviews/sleepedf_protocol_review_2026_12_27.md`): not lock-ready; P0/P1 amendments applied pre-TEST (lock split, fallback exceptions, exact sampler, nominal H1/cluster guard, parser/guard details). Worker preflight running with amendments; no TEST access. Honest prior P(PASS both) ~0.02-0.08.

## Sleep-EDF preflight RESULT (27 Dec 2026)

`artifacts/external_sleepedf_2026_12_27/`: TRAIN/val only (fit 23/donor 6/val 5 subjects; 34 pairs SHA-verified; TEST 6 records unread, 0 bytes). Val n=200 (100 Wake/100 Sleep): balanced acc **0.750** (micro 0.750), issued **173/200=0.865**, **L3+^pool 134/200=0.670**, transport 154/173=0.890, specificity 153/173=0.884; failures: delay 74, noise 38, no_working 27, non_specific 20, transport 19, seam 2; fallback 0. Fixed margin policy top25 descriptive 36/50=0.720 (<0.80); random all-val mean 0.670, issued-only mean 0.775. Label permutation val acc 0.52; spectral delta Sleep<Wake / theta Sleep>Wake / alpha Sleep>Wake (no pre-registered STOP, but caution); determinism 2/2. Gate G1-G5 **PASS** -> `PREFLIGHT_GATE_PASS`. Honest caveats: G1 exactly at threshold, 5-subject val, policy below 0.80, PREFLIGHT_LOCK not sealed before preflight bytes (code hashes in report). `LOCK_MANIFEST.json` sealed; `BURN_MANIFEST_DRAFT.json` NOT authorized. **TEST burn requires Sponsor written authorization before any TEST byte.**

## Sleep-EDF ONE-SHOT TEST RESULT (27 Dec 2026)

Sponsor authorized one TEST burn; burn row appended before any TEST byte (`0384fc4`), TEST 6 records/6 subjects 298,222,546 bytes SHA-verified; frozen model reproduced val preds 200/200. TEST n=200 (100 Wake/100 Sleep): balanced acc **0.720**, issued **174/200=0.870**, transport 0.747, specificity 0.931; **H1 criterion 1 nominal MET: L3+^pool 120/200=0.600, exact one-sided p=4.63e-35 vs 0.20**; cluster guard met (6/6 subjects with hits, top share 0.217; cluster bootstrap L3+ CI 0.508–0.696); **H2 criterion 2 FAILED: fixed margin policy top25 24/50=0.480 (<0.80)**, all 50 issued; random all-val mean 0.600, issued-only mean 0.689. Decision **PARTIAL**; no tuning/retry; TEST BURNED. Third pooled-v2 external one-shot test: criterion 1 met on all three (PTB-XL 52.5%, CinC 51.5%, Sleep-EDF 60.0%), criterion 2 failed on all three (6% flawed, 66%, 48%). Artifacts `artifacts/external_sleepedf_2026_12_27/test_report.json`, `TEST_SUMMARY.md`.

## Final Q1 checks after Sleep-EDF (28 Dec 2026)

Reviewer (read-only): **near-ready, no P0**; all Sleep-EDF numbers verified; P1/P2 fixes applied (p0=0.20, Figure 3 ECG-only caption, dev-bench regressions wording, burn count consistency, TRAIN/val wording, fallback `<2 distinct donor records`, random means/p95, Lean n=60 vs n=200 note, burn registry table order). Hookkeeper: `harness_squared.py validate` PASS; git clean; LOCK_MANIFEST 14/14 hashes match; BURN_MANIFEST authorized & matches TSV TEST rows; burn row present; targeted pytest 14 passed. Commits `bde287b`, `49629e4`. No new TEST; submission/authorship remains Sponsor decision.

## Next decision (Director/Sponsor)

Recommended by Idea Analyst v2: STOP experiments and finalize the evaluation-protocol/audit package (paper/EN, RU manuscript, handoff, audit benchmark); park GT-BEACON and external candidates (MIT-BIH/CinC2017/Apnea-ECG) as future work. No new TEST; no submission/external communication by agents (Sponsor only). Finalization gate Reviewer PASS; harness validate OK; 643 tests passed.
