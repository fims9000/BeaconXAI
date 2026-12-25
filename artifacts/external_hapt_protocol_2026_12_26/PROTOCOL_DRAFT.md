# DRAFT pre-registration: UCI HAPT (id 341) external confirmation of pooled-transport v2 (m=8, k=4) + fixed pre-edit margin policy

**Status: DRAFT — not frozen, not locked, no model fit, no dataset or signal downloaded or read.**
Only public UCI metadata pages were read while preparing this file. `HAPT Data Set.zip` was not downloaded; no raw `.txt` signal, feature matrix, label file, or official TEST file was opened. No `aeon`. No other repository file was edited; this is not a commit and does not authorize a TEST open.

- **Dataset:** UCI Machine Learning Repository id **341**, "Smartphone-Based Recognition of Human Activities and Postural Transitions" (HAPT), donated 2015-07-28. Public page: `https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions`.
- **DOI / license:** DOI **10.24432/C54G7M**; **CC BY 4.0** (attribution required). Cite Reyes-Ortiz, Anguita, Oneto & Parra (2015).
- **Planned artifact directory (this directory):** `artifacts/external_hapt_protocol_2026_12_26/`.
- **Prepared:** 2026-12-25. **Planned one-shot TEST row date:** to be set by human after lock; do not open TEST before lock.
- **Repo status:** **unburned as a dataset** — 0 hits for HAPT / id 341 / DOI 10.24432/C54G7M in `artifacts/burned_tests.md`, `.research/CLAIMS.md`, `.research/STATE.md`, or the 2026-12-22 TEST-usage audit. **But it is NOT independent of the UCI HAR cohort already used in this repo** (see §0).

## 0. Honest disclosure and bottom line (read first)

1. **HAPT is an updated release of the SAME UCI HAR cohort, not a new external cohort.** The UCI HAR page (id 240, DOI 10.24432/C54S4K, CC BY 4.0) reports 30 volunteers aged 19–48, six basic activities, Samsung Galaxy S II on the waist, 50 Hz, 2.56 s / 128-sample windows, 10,299 instances. The HAPT page reports the same 30 volunteers aged 19–48, the same six basic activities plus six postural transitions, the same phone/waist/50 Hz/2.56 s processing, and 10,929 instances. HAPT explicitly says it is an updated version of UCI HAR providing raw inertial signals and added transition labels. UCI HAR is heavily used in this repository (official 9-subject TEST, official 21-subject TRAIN, internal held-out TRAIN subjects; see `.research/`, `artifacts/concept_architecture_protocol_2026-12-18.md`, `artifacts/beacon_verified_counterfactual_2026-11-21.md`). Thus **all 30 HAPT subjects belong to a cohort whose data/outcomes already informed this repo's prior work**; subject-disjointness *inside* HAPT does not make the TEST subject-disjoint from prior UCI HAR exposure.
2. **Likely window overlap for the six basic activities.** Public totals are 10,929 (HAPT) and 10,299 (UCI HAR); the 630-window difference is consistent with the six added transition classes. The protocol does NOT rely on that arithmetic as fact, but the human must assume that a basic-activity subset (e.g., Walking vs Sitting/Standing) probably overlaps UCI HAR windows and labels. This is a **source-dataset re-release**, not a new modality, new subjects, or independent external source. Any PASS is weak evidence for Q1 external validity and must carry this limitation.
3. **New gate version, not original BEACON L3+.** This protocol uses `pooled_transport_m8_k4_v2`: transport passes iff at least 4 of 8 held-out target-class donor windows from **at least 2 distinct donor subjects** flip to the target. The endpoint is always labelled **`L3+^pool`**, never original BEACON `L3+`.
4. **Gate and policy were selected on prior data.** `m=8, k=4` was selected in the exploratory PTB-XL fold-9 diagnostic; the fixed pre-edit margin policy (`margin_top1_top2_before`, unissued `-inf`, top `ceil(25%)`) was tested on burned PTB-XL fold 10 and CinC 2017. PTB-XL criterion 1 passed (52.5%) but criterion 2 failed due to an unissued `-1.0` scoring bug; CinC with the corrected `-inf` rule met criterion 1 (51.5%) but failed criterion 2 (66.0% vs ≥80%). HAPT is a fresh-dataset test of the already-selected design, not a new gate search. No HAPT signal/threshold is used to choose m/k, features, policy, or criteria.
5. **No official four-arm split.** HAPT ships a 70/30 volunteer Train/Test feature partition (UCI page); we do **not** use it or its 561-feature matrices. Our fit/donor/val/TEST subject-disjoint split is built here, label-blind, from subject IDs only. The official Train/Test files are not read.
6. **Public labels are visible in metadata; signals are blinded.** Activities are public; no HAPT signal or label row was read while drafting. Confirmatory integrity rests on signal blindness before SHA lock, frozen code, and one-shot scoring.

## 1. PLAN

### 1.1 Narrow question, unit, targets, reason

**Question.** On a frozen subject-disjoint external split of HAPT raw accelerometer magnitude, using the binary subset **Walking vs Sitting/Standing** (T=128 at 50 Hz, one channel, per-window z-score), do standard BEACON cards with pooled-transport v2 (`m=8, k=4`, ≥2 donor subjects) reach:

1. **Criterion 1 (absolute validity):** `L3+^pool ≥ 30%` of TEST cases with one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed gate-blind policy — rank **issued** cases by pre-edit `margin_top1_top2_before` descending, score **unissued = `-inf`**, select top `ceil(0.25 n)` — reaches `L3+^pool` precision `≥ 80%` at coverage `≥ 25%`.

**Unit of analysis.** One non-overlapping 128-sample window (2.56 s at 50 Hz) of `||a(t)||_2`, per-window z-scored, is one **case/card**. The **subject** is the cluster and the sampling unit; every window inherits its labelled activity run. One subject contributes many cases. Subject-disjoint arms are asserted by subject ID.

**Target quantities.** `θ = P(L3+^pool)` over sampled TEST cases; `π = P(L3+^pool | Q)`, where `Q` is the fixed-policy selected set of size `K = ceil(0.25 n)`; coverage `= |Q ∩ issued| / n`. Also report issued fraction, pooled transport among issued, specificity among issued, per-class/per-subject breakdowns, failure reasons, and subject-clustered bootstrap.

**Practical/theoretical reason.** The remaining Q1 gap is criterion 2 (selective ≥80% @25%) with the pooled-transport v2 gate and the corrected fixed margin policy: PTB-XL fold 10 failed criterion 2 due to a policy bug; CinC 2017 passed criterion 1 but reached only 66.0% selective precision. HAPT offers a fresh unburned dataset with strong basic-activity signal and 30 subjects (enough for a real subject-disjoint split), but it is the same UCI HAR cohort/sensor/task family and is therefore a **weak external candidate** (see §0 and final recommendation).

### 1.2 Hypothesis, mechanism, alternatives, refutation

- **H1 (criterion 1).** `L3+^pool` rate ≥ 0.30 and exact one-sided p < 0.05 vs `p0 = 0.20`.
  *Mechanism:* Walking windows have periodic acceleration magnitude; static Sitting/Standing windows are near-constant. Short local masks (5–24 samples = 0.10–0.48 s) spliced from target-class donors can produce target flips that survive majority transport over 8 held-out donors and the specificity gate.
  *Falsified by:* rate `< 0.30`, or exact binomial `p ≥ 0.05`; descriptively, if failures are dominated by transported/non-specific failures or if >50% of `L3+^pool` hits come from ≤2 TEST subjects.
- **H2 (criterion 2).** Fixed `margin_top1_top2_before` ranking of issued cases has precision ≥ 0.80 at coverage ≥ 0.25.
  *Mechanism:* larger pre-edit top1–top2 margin marks a clearer class-specific pattern, so an edit that flips the target is more likely to be specific and transportable; margin is available before card verification and uses no gate outcome.
  *Alternative:* high margin means the model is confident in the **predicted** class, so flipping to the opposite target may be **harder**; margin could anti-correlate with transport. (This was suspected in the CinC protocol and remains a live risk.)
  *Falsified by:* fewer than `K` selected cases issued (coverage < 0.25), or precision `hits/K < 0.80`, or random top-25% selection matching/exceeding the policy (descriptive).

**Alternative explanations / threats:** (a) same 30 subjects and likely same base recordings as UCI HAR already used in this repo; (b) public labels/family familiarity and gate/policy selected on prior datasets; (c) repeat windows from the same subject/trial, so effective n is much lower than 200; (d) static Sitting/Standing windows after per-window z-score are mostly amplified sensor noise, making the task partly noise discrimination; (e) accelerometer magnitude discards orientation/axis-specific transition cues; (f) leakage or split/selector error (guarded by prefix/hash and assertions); (g) `L3+^pool` is a gate-derived label, not a causal/clinical claim.

### 1.3 Requirements / Assumptions / Facts

**Requirements.**
- **R1.** Freeze before any TEST signal read: dataset/zip hash, labels/activity mapping, channel, T, windowing, z-score, subject split, caps/seeds, model, `BeaconConfig`, pooled wrapper, fixed policy, no-burn gate, TEST criteria, decision rule, SHA-lock manifest.
- **R2.** TEST-subject raw files are never opened, read, listed by content, or summarized before SHA lock. Preflight reads only fit/donor/val subjects.
- **R3.** Fit/donor/val/TEST subjects are disjoint by construction and asserted after loading; fit only fits model; donor only builds donor bank; val only runs no-burn gate and descriptive policy diagnostic; TEST is one-shot.
- **R4.** Explicit `target = 1 - pred`; `explain_best_target` forbidden. Fixed policy is strictly pre-edit and gate-blind; unissued cases are ranked after all issued cases.
- **R5.** One-shot TEST: any open of a TEST raw file burns TEST permanently; no retry, no re-split, no threshold/policy/m/k/feature change after first TEST read.
- **R6.** No `aeon`; no HAPT 561-feature matrices; no official 70/30 HAPT split; no fallback dataset.

**Assumptions.**
- **A1.** HAPT raw files follow the public UCI description: `RawData/acc_expXX_userYY.txt` and `gyro_expXX_userYY.txt` contain 3 columns per sample at 50 Hz; `RawData/labels.txt` has columns `(experiment_id, user_id, activity_id, start_sample, end_sample)`; `activity_labels.txt` maps activity IDs 1–12 to names. Actual file names/columns/counts must be verified at preflight; mismatch stops (no silent transpose/re-map beyond documented header parsing).
- **A2.** `user_id` is the subject ID in `1..30`; each subject has one or more experiments. Windows are formed only inside contiguous same-label intervals; per-subject/per-activity availability may vary. If an arm has `<5` eligible/sampled windows in either class, abort (TEST: burned, 0 cards).
- **A3.** `||a(t)||_2` includes gravity and body motion; per-window z-score removes the mean and scale, retaining within-window temporal shape/periodicity. Static Sitting/Standing both have ~1 g magnitude; merging them as class 0 is intentional and avoids orientation-dependent sitting-vs-standing separation. This choice is fixed from metadata/domain reasoning, **not** from inspecting HAPT signals.
- **A4.** Non-overlapping 128-sample windows preserve label purity better than 50%-overlap windows and reduce near-duplicate clustering. This differs from HAPT's published 50%-overlap feature windows; it is a deliberate pre-specified design, not a reproduction of HAPT feature extraction.
- **A5.** Exact binomial treats cases as independent; repeated windows per subject violate independence, so p-values are anti-conservative. Subject-clustered bootstrap and per-subject breakdown are reported; decision stays on the frozen criteria.
- **A6.** Public UCI metadata are accurate; no signal distribution/yield/class balance is verified before preflight. Cap feasibility is an assumption, not a fact.

**Facts (verified from public pages on 2026-12-25).**
- **F1 (dataset).** UCI id 341, HAPT; 10,929 instances; 30 volunteers aged 19–48; six basic activities (walking, walking upstairs, walking downstairs, standing, sitting, laying) + six postural transitions (stand-to-sit, sit-to-stand, sit-to-lie, lie-to-sit, stand-to-lie, lie-to-stand); Samsung Galaxy S II on waist; 3-axis linear acceleration and 3-axis angular velocity at 50 Hz; 2.56 s / 128-sample windows. DOI 10.24432/C54G7M; CC BY 4.0; zip 75.9 MB, 133 files listed.
- **F2 (raw layout).** UCI additional information lists `RawData/acc_expXX_userYY.txt`, `RawData/gyro_expXX_userYY.txt`, `RawData/labels.txt` (exp, user, activity, start, end), `activity_labels.txt`, `features.txt`, `Train/` and `Test/` feature files with subject IDs. We use only `RawData/` + label maps.
- **F3 (predecessor).** UCI id 240, UCI HAR: 30 volunteers aged 19–48, same six activities, same phone/waist/50 Hz/2.56 s, 10,299 instances; DOI 10.24432/C54S4K; CC BY 4.0. HAPT page says it is an updated version with raw signals and transition labels. UCI HAR is already used across this repo; HAPT is therefore same cohort/sensor/activity family and probably overlapping base windows.
- **F4 (gate lineage).** PTB-XL fold-10 one-shot (burned): `L3+^pool 105/200=52.5%` (criterion 1 met), issued 153/200, transport 120/153, specificity 138/153; criterion 2 failed 3/50 due to unissued `-1.0` bug. CinC 2017 (burned): `L3+^pool 103/200=51.5%` (criterion 1 met), issued 173/200, transport 132/173, specificity 144/173; criterion 2 33/50=66.0% (all issued) with fixed `-inf` policy. m=8/k=4 selected on PTB-XL fold 9; fold 10 and CinC burned.
- **F5 (model/config).** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features per channel at C=1); frozen `BeaconConfig` defaults as listed below. Pooled wrapper is `PooledTransportExplainer` from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` (to be copied byte-identical and SHA-locked).
- **F6 (repo status).** HAPT/id-341/DOI has 0 hits in burned log/audit; UCI HAR is not a clean new external source and its 30 subjects are already represented in prior repo evidence. No HAPT signal was read for this draft.

### 1.4 Mathematical object

Let a labelled contiguous activity interval be `r = (e, u, a, [s, e))` for experiment `e`, subject `u ∈ {1..30}`, activity `a ∈ {1..12}`. Raw acceleration is `A_r ∈ R^{L_r × 3}` at 50 Hz. Magnitude is
`m_r(t) = sqrt(A_{r,t,1}^2 + A_{r,t,2}^2 + A_{r,t,3}^2) ∈ R_{≥0}`.
For non-overlapping offsets `k = 0,1,..., floor(L_r/128)-1`, window `w_{r,k} = m_r(s+128k : s+128(k+1)) ∈ R^{128}`. Per-window z-score:
`z_{r,k}(t) = (w_{r,k}(t) - mean(w_{r,k})) / max(std_pop(w_{r,k}), 1e-8)`.
Exclusions: non-finite values; `std_pop(w) <= 1e-12` (flatline); activity not in `{SITTING, STANDING, WALKING}`; windows spanning label boundaries; remainder of run after the last full 128-sample block. Label `y=0` for Sitting/Standing, `y=1` for Walking. Input shape per case: `[128, 1]`. There are no decorative formulas here: each object maps directly to the loader and `FeatureExtraTrees`.

Arm assignment is a function of subject ID only:
`key(u) = sha256(("2026122601:hapt:" + str(u)).encode()).hexdigest()`; sort `u ∈ {1..30}` by `(key(u), u)`; ranks 1–16 → fit, 17–21 → donor, 22–25 → val, 26–30 → TEST (frozen IDs in §2.2). This is label-blind. The model is `f_θ: R^{128×1} → Δ_2`, fit only on fit windows. For case `i`: `p^(i) = f_θ(z_i)`, `pred_i = argmax p^(i)`, target `τ_i = 1 - pred_i`, pre-edit margin `M_i = p_(1) - p_(2)` (binary `= |2p_1 - 1|`). Candidate mask `I_i = [a, a+L)`, `L ∈ {5,7,9,12,16,20,24}` and `a ∈ {0..128-L}`, `L/128 ≤ 0.35`; splice `z' = splice(z_i, donor_j, I_i)` (donor from correct-target donor bank). Gates: `A_i` issued; `T_i = 1[Σ_{j=1..8} 1[argmax f_θ(z'_{i,j}) = τ_i] ≥ 4]` with the 8 held-out target donors from ≥2 distinct donor subjects; `S_i` = specificity calibrated (100 random same-length controls, flip rate ≤ 0.10; binary wrong-class group vacuous). `L_i = L3+^pool_i = A_i ∧ T_i ∧ S_i`. Secondary `L4+^pool = L_i ∧ minimal ∧ seam_pass ∧ noise_stable`; `L5+^pool = L4+^pool ∧ delay_pass_unchanged`.

Policy score: `score_i = M_i` if `A_i`, else `-∞`; sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q` = first K. Note `M_i` is pre-edit and ignores `T_i, S_i`; the binary case has `M_i = |2p_1-1|`. Coverage `= |Q ∩ A|/n`; with `K=ceil(0.25n)`, coverage ≥0.25 holds iff every case in `Q` is issued. Precision `= |Q ∩ L|/K`; if fewer than K issued, criterion 2 fails regardless (no top-up). This policy uses no fitted coefficients.

**Extremes/counterexamples.** If a subject has no complete 128-sample block for a class, it contributes zero cases; if any arm class has <5 windows, abort. If static windows are near-constant before z-score, z-scoring turns them into noise; this could create spurious easy separability or unstable transport — report window std and per-subject counts. High margin may identify hard-to-flip cases; policy could fail even if criterion 1 passes. If `pooled` donor selection cannot find 8 eligible donors from ≥2 subjects, abort rather than relax m/k. If `issued < K`, `-∞` cases enter Q and criterion 2 must fail, not be rescued by substituting a different target/policy. A single TEST subject can dominate hits; require per-subject reporting; if >50% hits come from ≤2 subjects, do not claim subject-level generalization (descriptive). Exact binomial p ignores subject clustering; it is anti-conservative, reported only because it is the frozen rule.

## 2. Data, split, download, preprocessing

### 2.1 Source and files

- Public UCI static zip: `https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip` (UCI page lists 75.9 MB; HEAD 200, 2026-12-25; not downloaded). SHA-256 and byte size recorded at download; source change stops the protocol (no substitute).
- Files used: `RawData/acc_expXX_userYY.txt`, `RawData/gyro_expXX_userYY.txt` (gyro unused in primary; only acc magnitude), `RawData/labels.txt`, `activity_labels.txt`. The `Train/` and `Test/` 561-feature files (`X_train.txt`, `X_test.txt`, `y_*.txt`, `subject_id_*.txt`) are **not** used; reading them is forbidden pre-lock. `features.txt`/`features_info.txt` are unused.
- Structural checks: raw files finite numeric, exactly 3 columns, sample rate documented 50 Hz; `labels.txt` has 5 columns; start/end within signal length; activity map has expected names; user IDs in 1..30. Exclusions are counted, never hidden; if an arm class drops below 5 available or sampled windows, abort.
- **TEST blindness:** pre-lock preflight opens only fit/donor/val raw files (25 subjects) and metadata maps. TEST raw files (5 subjects) are not opened, listed, or parsed until SHA lock + authorized burn manifest + burn-log row. Any TEST access pre-lock invalidates and burns.

### 2.2 Frozen subject-disjoint split (label-blind)

Salt `2026122601:hapt:`; `key(u) = sha256(...)`; rank by `(key, u)`; ranks 1–16 fit, 17–21 donor, 22–25 val, 26–30 TEST. Computed from public subject IDs only; no labels or signals.

| arm | n subj | subject IDs | fingerprint (sha256 of newline-joined sorted IDs) |
|---|---:|---|---|
| fit | 16 | 1, 3, 5, 6, 7, 10, 11, 12, 16, 17, 20, 21, 22, 23, 26, 29 | `c99594a3a4e1cbc267f79c2f4e205c7ada9ef50c08fd3c82ae25d7c596ca2e9a` |
| donor | 5 | 2, 4, 18, 19, 28 | `2ccd42643749a0ce73c8c75d6d7b15d1a1068aa98ff70aac220d2b651d23a172` |
| val | 4 | 13, 14, 24, 25 | `5337269622b1f45f92a48ad985fbd390a9c337c5cd1b8f7bd6c476e05352cdfa` |
| TEST | 5 | 8, 9, 15, 27, 30 | `076c8416fbc5ded113956172e84c428e2fd05e916a6c21a702a93bb45039cf9d` |

Assert pairwise disjoint and that every loaded window's subject ID is in its arm. **No re-split.** The split is label-blind; class counts are computed only after assignment and reported per arm. If subject IDs in `labels.txt` differ from `1..30`, stop (do not silently re-rank). TEST subjects are never opened before lock.

### 2.3 Labels, windows, preprocessing (frozen)

- Class mapping by activity **name** from `activity_labels.txt`: class 1 = `WALKING`; class 0 = `SITTING` or `STANDING`; all other activities (WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, LAYING, STAND_TO_SIT, SIT_TO_STAND, SIT_TO_LIE, LIE_TO_SIT, STAND_TO_LIE, LIE_TO_STAND) are excluded at window level. No merging of transitions. Verify names; if missing, abort.
- For each contiguous same-activity interval `(e,u,a,start,end)` in `labels.txt`, convert 1-based inclusive endpoints once to 0-based half-open `[start-1, end)`; let `L = end-(start-1)`; `n = floor(L/128)`; windows are `[start-1+128k, start-1+128k+128)` for `k=0..n-1` and must lie fully inside the labelled interval. Remainder dropped; no overlapping windows; a window never crosses activity boundaries.
- Signal: accelerometer magnitude `sqrt(ax^2+ay^2+az^2)`; no filtering, no gravity subtraction, no smoothing. Per-window z-score `(w-mean)/max(std_pop,1e-8)`. Exclude non-finite or `std_pop <= 1e-12`. T=128 samples = 2.56 s at 50 Hz; C=1. Every window inherits its run label.

### 2.4 Arm sampling, caps, seeds

Pool all eligible windows per arm and class, sort by `(subject_id, experiment_id, window_start)`, sample without replacement with `numpy.random.default_rng(seed_base + c)` up to the cap; re-sort selected cases by `(subject_id, experiment_id, window_start)` and assign `case_index = 0..n-1`. Caps: **fit 800/class, donor 200/class, val 100/class, TEST 100/class**. (If fewer eligible than cap, use all; only `<5/class` aborts.) Expected TEST n = 200 if at least 100/class available; actual n reported. Seeds: fit `2026122701+c`, donor `2026122702+c`, val `2026122703+c`, TEST `2026122704+c`; per-case card seed `2026122706 + case_index`; bootstrap `2026122710`; random-policy control `2026122707`; label-permutation `2026122711`.

### 2.5 Model, card config, pooled wrapper

- **Primary model:** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features: mean, std, min, max, rms, mean-abs-diff, q25, q75, 4 log FFT-band powers). Fit only on `(X_fit, y_fit)`. No `logreg_flat` as primary; if reported descriptively, it cannot change decisions.
- **Frozen `BeaconConfig`:** `lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `seed=20261219` (per-case overridden by `2026122706+case_index`), `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `selector="ranked_cal"`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `candidate_selection="length_balanced"`. Use explicit `explain(x, target=1-pred, source_id=ci)`; `explain_best_target` forbidden.
- **Donor bank:** donor arm windows with subject IDs; ≤200/class. `PooledTransportExplainer(model, X_donor, y_donor, donor_records=donor_subject_ids, config=cfg, transport_m=8, transport_k=4)`; wrapper copied byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` and SHA-locked. Pooled held-out donors: first 8 target-class donors disjoint from the two working donors; if all 8 come from one subject, replace the last with the nearest following eligible donor from another subject; if <8 eligible or <2 subjects, abort (never relax).
- **Gate version:** `pooled_transport_m8_k4_v2`. `L3+^pool` as in §1.4. Always label `L3+^pool`; never report as original BEACON `L3+`. `L4+^pool`/`L5+^pool` secondary/descriptive.

## 3. No-burn gate, fixed policy, criteria, analysis

### 3.1 No-burn gate on TRAIN val (all required; TEST remains unread)

Using val subjects (4 subjects, ≤100/class, expected n=200), all cards:
- **G1** val accuracy ≥ 0.75.
- **G2** val `L3+^pool` rate ≥ 0.35 (0.30 boundary reported descriptively, not gating; changing it requires a pre-lock amendment).
- **G3** pooled transport among issued ≥ 0.50.
- **G4** specificity calibrated among issued ≥ 0.85.
- **G5** issued count ≥ 20 and issued fraction ≥ 0.50.
Any fail → **STOP**, TRAIN-only report, TEST unread, no re-split/retune. No policy fitting; val top-25% fixed-margin precision is descriptive only.

### 3.2 Fixed pre-edit margin policy (criterion 2; no fitting)

For each card, `score_i = margin_top1_top2_before` if `issued_i`, else `-inf` (never `-1.0`, never fitted). Sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q = first K`. Criterion 2 passes iff all K selected cases are issued (coverage ≥ 0.25) and `|Q ∩ L3+^pool| / K ≥ 0.80`. At n=200, K=50, need 50/50 issued and ≥40 hits. No top-up/replacement; no alternative policy if this fails. Report random top-25% control descriptively.

### 3.3 Co-primary TEST criteria and decision

1. **Criterion 1 (absolute):** `k/n ≥ 0.30` AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20` (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`); report Wilson 95% CI. At n=200, k ≥ 60 is required (rate binds; exact p also <0.05).
2. **Criterion 2 (selective):** all `K=ceil(0.25n)` policy-selected cases issued AND precision `hits/K ≥ 0.80`; report Wilson 95% CI and selected breakdown.

**Decision.** `PASS` = criterion 1 AND criterion 2; `PARTIAL` = criterion 1 only; `FAIL` = otherwise; `ABORT` (burned, 0 cards) = `<5` available/sampled TEST windows in either class, any subject overlap, SHA/lock/guard violation, source/wrapper/execution failure before all TEST cases scored. No alternative endpoint, threshold, policy, m/k, weak-label, or re-split may rescue a failure. No retry. Any pre-lock TEST access burns.

### 3.4 Baselines, controls, clustering, evidence levels

- **Descriptive baselines:** old 2/2 held-out transport `L3+` on the same TEST cards; random top-25% control (10,000 draws, seed 2026122707; random subset of all cases) with hits/K distribution; chance accuracy 0.50 (class-balanced caps); label-permutation fit control (seed 2026122711; permute fit labels, retrain, val accuracy expected ~0.50); random-interval specificity positive control (flip rate ≤ 0.10). Binary makes wrong-class specificity control vacuous (disclosed). Gate-conditioned `W` top-25% is not a substitute for the fixed margin policy; report only as exploratory.
- **Positive/negative guards:** synthetic fixtures for hash split/reproducibility, subject-disjoint assertions, `-inf` ordering and coverage failure, multi-subject donor requirement, flatline/non-finite exclusion, and TEST-path rejection pre-lock. No real TEST data in fixtures.
- **Subject-clustered uncertainty:** resample the 5 TEST subjects with replacement (10,000 resamples, seed 2026122710); for each draw, pool their TEST cases with duplicates and recompute overall `L3+^pool` rate and fixed-policy precision with `K=ceil(0.25 n_boot)`; report percentile 95% CI and bootstrap P(criterion 1 met)/P(criterion 2 met) descriptively. Also report per-subject counts, top contributing subjects, max subject share of hits, per-class breakdowns, failure reasons, and distinct donor subjects per card. Exact binomial treats cases independent and is anti-conservative; decision stays on frozen rule.
- **Fairness / leakage:** same preprocessing/model/config across arms; subjects disjoint; donors and val never fit; gate-blind policy uses pre-edit margin and issued only; no post-edit or gate feature; no TEST-derived choice; target uses working gate (disclosed; criterion 1 unaffected; criterion 2 does not use target/masks). Class-balanced caps mean TEST prevalence is not the population prevalence; results are conditional on balanced sampling.
- **Evidence levels distinguished:** synthetic fixture < TRAIN fit/donor diagnostic < TRAIN val no-burn gate < frozen one-shot TEST < deployment. This protocol can reach only frozen TEST; deployment/clinical utility is out of scope. **Additionally, because HAPT is the UCI HAR cohort, even frozen TEST is not independent external-cohort evidence.**

## 4. Execution, budget, SHA-lock, no-tuning

**Sequence.** (1) Human approves DRAFT and resolves the cohort-overlap question; (2) Data Steward downloads zip, records SHA/size, verifies file layout using only metadata/labels; creates `config_locked.json` + SHA; (3) preflight opens only fit/donor/val raw files, builds windows, fits model, builds donor bank, runs val gate/controls, writes report; (4) Reviewer/Hookkeeper verify no TEST file/path touched and guard tests pass; (5) only if gate PASS, commit protocol/runner/wrapper/config/model/donor/val artifacts, write burn manifest, append burn-log row before TEST; (6) one-shot TEST opens only 5 TEST-subject raw files, scores all, writes `test_report.json` with decision/criteria/bootstrap/breakdowns; (7) no retry.

**Download/compute estimate.** One UCI zip ≤75.9 MB (actual bytes recorded). Preflight: all raw files belonging to the 25 fit/donor/val subjects (multiple experiments per subject; exact file list recorded at preflight; gyro files may be left unparsed because primary uses accelerometer magnitude only) plus labels; expected <50 MB text, fit ≤1600, donor ≤400, val ≤200 windows. TEST: 5 subjects, ≤200 cards. Prior external 200-card runs were ~200–500 s wall clock; expect <2 CPU-hours total, <4 GB RAM, no GPU, no aeon. Budget cap 6 CPU-hours; abort and report if exceeded, no partial substitution.

**SHA-lock checklist (pre-TEST).** Lock hashes of: this protocol; subject-split manifest; zip file; activity labels/labels metadata used; loader/runner/wrapper/guard tests; `beaconxai/explainer.py`; model pickle + donor arrays/subject IDs; val report; policy rule constant; preflight report; burn manifest; git clean commit. `LOCK_MANIFEST.json` + `BURN_MANIFEST.json`; burn row in `artifacts/burned_tests.md`; Data Steward/Librarian update `config_locked.json`, STATE/CLAIMS/SOURCES after human-approved steps. **No TEST content pre-lock.**

**No-tuning rule.** After first TEST read, no change to dataset/labels/subset/channel/activity mapping, windowing, z-score, split, caps, seeds, model, features, `BeaconConfig`, gate m/k/subject rule, policy, thresholds, criteria, or decision. Post-TEST analyses are exploratory on burned data and cannot support confirmatory claims.

## 5. Risks, counterexamples, honest prior, novelty

**Main risks / what can go wrong.**
1. **Cohort/source overlap (dominant risk).** Same 30 subjects, same phone/waist/50 Hz, same six basic activities as UCI HAR; basic-activity windows probably overlap UCI HAR windows already used in this repo. A PASS cannot be sold as independent external-subject or new-modality evidence; it is at best a fresh-dataset re-release test. Reviewer/Sponsor should weigh whether this can close a Q1 gap at all.
2. **Static-window z-score degeneracy.** After per-window z-score, Sitting/Standing magnitude windows may be amplified sensor noise; Walking vs Static may be easy by periodicity, but localized masks may still be transport-fragile. Exclude flatline; report window std and failure reasons.
3. **Margin direction.** High pre-edit margin means confidence in the *predicted* class; flipping to the opposite target may be harder, so the fixed descending-margin policy can fail even when criterion 1 passes (CinC: 66% at 25% coverage). No sign flip/tuning after val/TEST.
4. **Subject clustering with 5 TEST subjects.** Effective n is small; hits may concentrate in 1–2 subjects. Bootstrap has only 5 clusters and is coarse; report per-subject shares; do not claim subject-generalization if hits concentrate.
5. **Donor subject diversity.** Donor arm has 5 subjects, 200/class cap; pooled 8 donors may come from 1–2 subjects; wrapper enforces ≥2, but report distinct donor subjects per card. If donor arm lacks 8 eligible target-class donors, abort (no relaxed m/k).
6. **Raw layout/counts unknown.** File naming, labels indexing, 50 Hz alignment, missing experiments, and per-subject class availability are unverified (no data read). Structural mismatch or <5/class aborts; do not remap silently.
7. **Public labels/familiarity and gate selection.** m=8/k=4 chosen on PTB-XL fold 9; policy fixed after PTB-XL/CinC outcomes; HAPT is same family as heavily used UCI HAR. Design optimism remains.
8. **n=200 / balanced caps.** Criterion 2 needs 50/50 issued and ≥40 hits; wide CI. No optional stopping, no sample inflation after first TEST read.
9. **Compute/zip logistics.** 75.9 MB zip, 133 files; download may fail or file layout may differ. Retry with backoff; if source/path changes, STOP; no alternate dataset.

**Honest prior.** Because HAPT basic activities overlap UCI HAR and the model has strong 12-feature signal, G1 accuracy likely passes; but L3+^pool requires transportable localized masks, which is uncertain for periodic Walking vs near-constant Static. I estimate `P(no-burn gate passes) ≈ 0.35–0.50`, conditional `P(criterion 1) ≈ 0.35–0.50`, `P(criterion 2) ≈ 0.20–0.35`, overall `P(PASS both) ≈ 0.04–0.09`. Many outcomes will be PARTIAL/FAIL or STOP; a negative/no-burn result is a valid and likely outcome. Because of the cohort overlap, even PASS would be a **weak, same-family** confirmation, not a clean new external cohort.

**What is NOT novelty.** HAPT itself, UCI HAR-family activity recognition, subject-hash split engineering, raw-window extraction, 12-feature ExtraTrees, pooled donor m=8/k=4, gate-blind margin policy, subject-clustered bootstrap, or another external test. At most, this is a frozen same-cohort re-release test of the pooled-transport v2 gate plus the corrected fixed margin policy on a binary HAPT subset, with an honest negative/partial/PASS outcome and explicit disclosure that it is not independent of UCI HAR. It likely does **not** close the Q1 criterion-2 gap cleanly; human should consider parking HAPT and finalizing the evaluation/audit paper instead.

## 6. Human decisions / data needed before lock

1. **Approve or reject the candidate on integrity grounds.** Confirm whether a same-30-subject, same-sensor, likely overlapping UCI HAR re-release can count as an external confirmatory test for Q1. Recommended default: **do not burn TEST on HAPT** unless the claim is explicitly narrowed to "fresh-dataset re-release, same cohort"; consider stopping/finalizing instead.
2. If proceeding: approve subset **Walking vs Sitting/Standing**, accelerometer magnitude, non-overlapping T=128 windows at 50 Hz, per-window z-score; confirm no gyro/axis alternative will be tested.
3. Approve subject split salt/rank and arms (fit 16 / donor 5 / val 4 / TEST 5), TEST subjects {8,9,15,27,30}, and the decision to ignore HAPT's official 70/30 Train/Test split and 561-feature matrices.
4. Approve caps (800/200/100/100), seeds, `extra_trees_current12` primary (no logreg primary), `BeaconConfig` defaults, and no-burn gates G1–G5 (G2 default 0.35; amend before lock if 0.30 preferred).
5. Approve fixed policy (`margin_top1_top2_before` desc, unissued `-inf`, K=ceil(25%), no fitting), co-primary criteria, abort `<5/class`, cluster bootstrap, and no-tuning/no-retry rule.
6. Name Data Steward (zip/SHA lock and config lock), Reviewer (guard/leakage check), Hookkeeper (tests); authorize download/compute and one-shot TEST only after gate PASS; confirm CC BY 4.0 attribution/citation and that no `aeon`, no HAPT feature matrices, and no TEST raw file is read pre-lock.
