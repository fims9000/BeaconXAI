# Internal Q1 review — `docs/beacon_2026/paper_q1_v2_en.md` (26 Dec, HEAD 0d3a677)

Not independent external review.

**Verdict: not Q1-ready.** Rates 52.5%/51.5% are verified, but it overstates a selected-gate, criterion-2-failed audit as an “external PARTIAL positive” and lacks theory, TEST baselines, ablations, human evidence.

## P0 — blocks the claim
1. **“PARTIAL positives”/“external” overclaim.** L5, 107, 111, 117–119, 126, 151; Fig 3 PNG/script. Both fail co-primary criterion 2 (3/50; 33/50), mandatory under L29, yet are called positives. PTB-XL fold 10 is held-out within the dataset whose fold 9 selected the gate—not external. Fix: “criterion 1 met, criterion 2 failed”; “held-out fold 10” vs “external CinC”; rename Fig 3; PARTIAL = protocol status, not positive.
2. **Adaptive sequence/multiplicity undisclosed.** L99, 103, 111, 124, 128. CinC `protocol.md` §0.2 (L20–27) was written after PTB fold-10 TEST was burned, sets policy to −∞ and cites PTB’s 3/50; commit fce888f postdates result commit f61bba0 (24 Dec). L103 selects k from a 7-threshold fold-9 sweep; p-values ignore selection and 16 burned protocols. L99 calls the 8 MSE-nearest donors a “donor-population” estimate—not a probability sample; ≥2 ecg_id ≠ ≥2 patients. Fix: disclose CinC timing/policy lineage; label exploratory selected-gate replications; drop population wording; report donor patient diversity.

## P1 — substantive
3. **Pre-specified PTB analysis missing; TEST accuracy absent.** PTB protocol §7 (L227–231) requires patient-cluster bootstrap (10,000 resamples, seed 2026122610); report has none and L130 admits it. Recomputed (B=2000): 45.7–59.6% (Wilson 45.6–59.3); add it and per-class/correctness breakdowns. §5.3 omits TEST accuracy 0.66 (0.71/0.61), giving only fold-9 0.750; L3+ is 62% vs 43% by class.
4. **Criterion 2 underpowered/mis-specified.** L145 repeats “at least 50 cards”; at K=50 a true-80% policy passes with P=0.584; “all selected issued” conflates issuance and precision. Require K≥120 or pre-registered non-inferiority/CI; rank issued only; state as design limitation (L29, 145).
5. **Closest work uncited.** L13 ignores selective/guarded explanations (Paes 2024; Löfström 2026), TSCFEval 2026, noise robustness (Chukwu 2025), model-change (Kostrzewa 2026) and transportability (Shabani Nia 2026). Claim only the verified niche: TS card protocol + burn registry + negative audits.
6. **No TEST baselines, theory or human evidence.** L64 compares TRAIN-only proxies with unequal call counts; no raw-flip/random-interval/native-guide/occlusion TEST baseline; p0=.20/30%/80%/25% unjustified; beat windows with 12 global features are scored against record labels; L132 admits no human study. Add baselines, criterion/construct justification and user study, or position as audit/negative-results paper; drop applied framing (L11).
7. **Ablations/statistics.** No ablation of m=8, two-record rule or gate components; no m sweep; L68 p-values ignore shared blocks/datasets; L81 “pre-specified” H4 sits in a post-hoc audit; no PTB–CinC difference test.
8. **Reproducibility/package.** No code/data statement or supplement; LOCK_MANIFEST points models/donors to `/tmp/opencode` (144/166 MB); no authors/funding/competing interests. Archive hashes, code, policy JSON; add statement.

## P2 — fix
- **Burn metadata:** hardcoded date “2026-12-25” (PTB runner L359–360; CinC L54); BURN_MANIFEST authorized_utc postdates freeze commits (24 Dec 21:04/22:40 +0300) and reports. Hashes and append-before-read match; use actual UTC or document nominal dates.
- **Sentinel/consistency:** L107 −1.0 rescue conflicts with L144 “never map … to a finite constant”; six issued scores are <−1.0; rescue holds only because ≥50 issued exceed −1.0. Use issued-only/−∞ (still 42/50). L126 “rules out” → “does not support” (post-hoc PTB margin 40/50, lower 67%).
- **Features/figures:** L107 “seven pre-edit” overstates—`log1p_n_working_candidates`, `interval_len_frac` are post-search; say gate-blind pre-edit/search-geometry; note 151 rows, 7 correlated features, no CV.

## Verified / not blocking
Recomputed: PTB 105/200, p=2.29e-24; issued 153, transport 120/153, specificity 138/153, 62/43 by class, 103 patients, +5.457 bug, post-hoc 42/50; CinC 103/200, p=4.35e-23; issued 173, transport 132/173, specificity 144/173, 33/50, bootstrap 44.7–58.3/51.8–77.6. SHAs match LOCK; burn rows and figures reproduce. Unverified: raw re-execution, TEST-unread-before-lock, bibliography, `/tmp` caches.

## Better titles
1. **Verification and Selective Issuance of Counterfactual Interval Explanations: Protocol, Audit, and Two ECG Stress Tests**
2. **Beyond the Flip: Donor-Transport Verification and the Limits of Selective Issuance for Time-Series Counterfactual Explanations**
3. **Held-Out Donor Transport for Counterfactual Interval Explanations: A Verification Protocol, TRAIN-Only Audits, and Two One-Shot ECG Studies**

**Abstract framing:** question → artifact (v1 protocol, 13 one-shot protocols, 4 post-hoc positives, three audits) → v2 (gate selected on fold 9; fold 10 + external CinC meet absolute criterion 52.5%/51.5%; selective criterion fails in both; PTB re-scoring exploratory) → burn lineage/non-independence → no SOTA/causal/human/selective-risk claim. Drop “positive”, “external”, “burned” from sentence one.
