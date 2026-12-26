# DRAFT pre-registration: UCI 779 HARTH external confirmation of pooled-transport v2 (m=8, k=4) + fixed pre-edit margin policy

**Status: DRAFT — not frozen, not locked, no model fit, no dataset or signal downloaded or read.**
Only public metadata pages and metadata JSON files were read while preparing this file. No HARTH `.csv`, Parquet signal table, `windows.npz`, label row, or TEST signal was opened. No `aeon`. No other repository file was edited; this is not a commit and does not authorize a TEST open.

- **Dataset:** UCI Machine Learning Repository id **779**, "HARTH" (Human Activity Recognition Trondheim), donated 2023-02-20. Public page: `https://archive.ics.uci.edu/dataset/779/harth`.
- **DOI / license:** DOI **10.24432/C5NC90**; **CC BY 4.0** (attribution required). Cite Logacjov, Bach, Kongsvold, Bårdstu & Mork (2021), *Sensors* 21(23):7853, DOI 10.3390/s21237853.
- **Planned artifact directory (this directory):** `artifacts/external_harth_protocol_2026_12_26/`.
- **Prepared:** 2026-12-26. **Planned one-shot TEST date:** to be set by human after lock; do not open TEST before lock.
- **Repo status:** **unburned as a dataset** — 0 hits for HARTH / id 779 / DOI 10.24432/C5NC90 in `artifacts/burned_tests.md`, `.research/CLAIMS.md`, `.research/STATE.md`, or the 2026-12-22 TEST-usage audit. **HAR-family overlap is disclosed:** UCI HAR and HAPT are heavily represented in this repo; HARTH is a different 22-subject cohort with different sensors and free-living recordings, but the same broad activity-recognition task family. It is not a new modality or new task.

## 0. Honest disclosure and bottom line (read first)

1. **HARTH is a genuinely different subject cohort from UCI HAR/HAPT (22 subjects, two Axivity AX3 sensors at lower back and right thigh, free-living, 12 UCI activity codes), but it is still the HAR family.** It is a stronger subject-independence test than HAPT (which is an updated release of the same 30 UCI HAR volunteers), yet a PASS would not establish a new modality or a non-HAR task. All 22 HARTH subjects are independent of the UCI HAR/HAPT subjects; no HARTH subject appears in UCI HAR/HAPT.
2. **The candidate's "8 activities" applies to the Hugging Face mirror's pre-segmented windows, not to UCI HARTH as distributed.** UCI metadata lists 12 annotated activities: walking, running, shuffling, stairs (ascending), stairs (descending), standing, sitting, lying, cycling (sit), cycling (stand), cycling (sit, inactive), cycling (stand, inactive). The HF mirror's `windows.npz` contains 8 classes: walking, running, shuffling, stairs up, stairs down, standing, sitting, lying. Our primary binary subset uses only walking and sitting/standing, so it is unaffected by the extra cycling/transport codes.
3. **Window length was verified; the protocol does not use 5 s / T=250.** The original HARTH paper (`Sensors` 2021) segmented 1 s windows (T=50 at 50 Hz) with majority label voting. The HF mirror's `windows/windows.json` states `length=100`, `seconds=2.0`, `rate_hz=50`; `windows.npz` has 56,477 windows of 6 channels and 100 samples. HAR70+ uses 5 s / T=250, which is a different paper/dataset preprocessing, not this mirror. We freeze **T=100 samples = 2.0 s at 50 Hz** and do not resample or crop.
4. **Single-file `windows.npz` cannot be used before lock without exposing TEST signals.** It stores all 22 subjects in one `X` array; loading `X` for preflight would read TEST signal values into memory. To preserve strict pre-lock TEST blindness, the primary source is the mirror's **per-subject continuous Parquet files** (`continuous/sub-SXXX__back_thigh.parquet`), and we build non-overlapping T=100 windows inside contiguous same-activity runs. `windows.npz` is not read pre-lock and is not used for primary scoring. This is a deliberate integrity choice, not a reproduction of the mirror's window builder.
5. **New gate version, not original BEACON L3+.** The endpoint is always labelled **`L3+^pool`**, never original BEACON `L3+`.
6. **Gate and policy were selected on prior data.** `m=8, k=4` was selected in an exploratory PTB-XL fold-9 diagnostic; the fixed pre-edit margin policy (`margin_top1_top2_before`, unissued `-inf`, top `ceil(25%)`) was tested on burned PTB-XL fold 10 and CinC 2017. PTB-XL criterion 1 passed (52.5%) but criterion 2 failed due to an unissued `-1.0` scoring bug; CinC with the corrected `-inf` rule met criterion 1 (51.5%) but failed criterion 2 (66.0% vs >=80%). HARTH is a fresh-cohort test of the already-selected design, not a new gate search.
7. **Only 4 TEST subjects.** The split is 12 fit / 4 donor / 2 val / 4 TEST. Effective cluster-level n is 4; the exact binomial p-value treats cases as independent and is anti-conservative. Subject-clustered bootstrap is reported but is coarse with 4 clusters. This limits any subject-level generalization claim even if criteria pass.
8. **No official split is used.** UCI HARTH is distributed as per-subject recordings, not an official train/test split. Our split is built here, label-blind, from subject IDs only.

## 1. PLAN

### 1.1 Narrow question, unit, targets, reason

**Question.** On a frozen subject-disjoint external split of HARTH continuous accelerometer recordings, using the binary subset **Walking vs Sitting/Standing** (6 channels, T=100 samples = 2.0 s at 50 Hz, per-window per-channel z-score), do standard BEACON cards with pooled-transport v2 (`m=8, k=4`, >=2 donor subjects) reach:

1. **Criterion 1 (absolute validity):** `L3+^pool >= 30%` of TEST cases with one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed gate-blind policy — rank **issued** cases by pre-edit `margin_top1_top2_before` descending, score **unissued = `-inf`**, select top `ceil(0.25 n)` — reaches `L3+^pool` precision `>= 80%` at coverage `>= 25%`.

**Unit of analysis.** One non-overlapping 100-sample window of 6 accelerometer channels from one subject is one **case/card**. The **subject** is the cluster and the sampling unit; every window inherits its labelled activity. One subject contributes many cases. Subject-disjoint arms are asserted by subject ID.

**Target quantities.** `theta = P(L3+^pool)` over sampled TEST cases; `pi = P(L3+^pool | Q)`, where `Q` is the fixed-policy selected set of size `K = ceil(0.25 n)`; coverage `= |Q intersect issued| / n`. Also report issued fraction, pooled transport among issued, specificity among issued, per-class/per-subject breakdowns, failure reasons, and subject-clustered bootstrap.

**Practical/theoretical reason.** The remaining Q1 gap is criterion 2 (selective >=80% @25% coverage) with pooled-transport v2 and the corrected fixed margin policy: PTB-XL fold 10 failed criterion 2 due to the policy bug; CinC 2017 passed criterion 1 but reached only 66.0% selective precision. HARTH offers an unburned, different-subject, two-sensor, free-living HAR cohort; it is a better independence test than HAPT but still same-family. It tests whether the chosen gate/policy transfers beyond ECG-like and UCI HAR-like data.

### 1.2 Hypothesis, mechanism, alternatives, refutation

- **H1 (criterion 1).** `L3+^pool` rate >= 0.30 and exact one-sided p < 0.05 vs `p0 = 0.20`.
  *Mechanism:* Walking windows have periodic acceleration in back and thigh channels; Sitting/Standing windows are near-static. Short local masks (5-24 samples = 0.10-0.48 s) spliced from target-class donors can produce target flips that survive majority transport over 8 held-out donors from >=2 subjects and the specificity gate.
  *Falsified by:* rate < 0.30, or exact binomial p >= 0.05; descriptively, if failures are dominated by transport-failed or non-specific failures, or if >50% of `L3+^pool` hits come from <=2 TEST subjects.
- **H2 (criterion 2).** Fixed `margin_top1_top2_before` ranking of issued cases has precision >= 0.80 at coverage >= 0.25.
  *Mechanism:* larger pre-edit top1-top2 margin marks a clearer class-specific pattern, so an edit that flips the target is more likely to be specific and transportable; margin is available before card verification and uses no gate outcome.
  *Alternative:* high margin means the model is confident in the **predicted** class, so flipping to the opposite target may be **harder**; margin could anti-correlate with transport. Also, in free-living data, a high-margin window may be an easy periodic walking window whose local splice is not robust across donor subjects.
  *Falsified by:* fewer than `K` selected cases issued (coverage < 0.25), or precision `hits/K < 0.80`, or random top-25% selection matching/exceeding the policy (descriptive).

**Alternative explanations / threats:** (a) free-living label noise, activity transitions, and per-window z-score turning static windows into amplified sensor noise; (b) two sensors give 6 channels and strong class signal, but donor transport across body placement/subject may be heterogeneous; (c) repeated windows from the same subject/recording, so effective n is much lower than 200; (d) the HF mirror is a third-party conversion; (e) label-blind split still has only 2 val and 4 TEST subjects, so gate and test are noisy; (f) gate/policy selected on prior datasets; (g) leakage or split/selector error (guarded by prefix/hash and assertions); (h) `L3+^pool` is a gate-derived label, not a clinical or causal claim.

### 1.3 Requirements / Assumptions / Facts

**Requirements.**
- **R1.** Freeze before any TEST signal read: mirror commit/SHA, per-subject file hashes, activity mapping, channel set, T, window rule, z-score, subject split, caps/seeds, model, `BeaconConfig`, pooled wrapper, fixed policy, no-burn gate, TEST criteria, decision rule, SHA-lock manifest.
- **R2.** TEST-subject Parquet files are never opened, read, listed by content, or summarized before SHA lock. Preflight reads only fit/donor/val subjects (18 files). `windows.npz` is not read pre-lock because it contains all subjects in one array.
- **R3.** Fit/donor/val/TEST subjects are disjoint by construction and asserted after loading; fit only fits model; donor only builds donor bank; val only runs no-burn gate and descriptive policy diagnostic; TEST is one-shot.
- **R4.** Explicit `target = 1 - pred`; `explain_best_target` forbidden. Fixed policy is strictly pre-edit and gate-blind; unissued cases are ranked after all issued cases.
- **R5.** One-shot TEST: any open of a TEST Parquet file burns TEST permanently; no retry, no re-split, no threshold/policy/m/k/feature change after first TEST read.
- **R6.** No `aeon`; no `windows.npz`; no official UCI/HF split; no fallback dataset.

**Assumptions.**
- **A1.** The mirror's per-subject Parquet files have the documented columns: `time_s`, `recording`, `back_acc_x`, `back_acc_y`, `back_acc_z`, `right_thigh_acc_x`, `right_thigh_acc_y`, `right_thigh_acc_z`, `activity`. `activity` is the authors' label string or empty. Actual schema, row counts, and person IDs must be verified at preflight; mismatch stops (no silent remap).
- **A2.** Subject IDs are `S006, S008, S009, S010, S012-S029` (22 subjects). `time_s` has gaps where removed stretches were dropped; `recording` is the original recording/session. A contiguous run is broken by activity change, empty activity, `recording` change, or `time_s` jump > 0.1 s. S006 has 10 ms timestamp spacing instead of 20 ms even though the sampling semantics are 50 Hz; we window by **row count** (100 rows), not timestamp, and the 10 ms spacing is below the 0.1 s gap threshold. This is the one known clock anomaly; it is disclosed, not silently corrected.
- **A3.** UCI class names map by name: `walking` -> y=1; `sitting` or `standing` -> y=0; all other names excluded at window level. No merging of running/shuffling/stairs/lying/cycling/transport. If names missing or ambiguous, abort.
- **A4.** Per-channel z-score removes mean and scale, retaining within-window temporal shape/periodicity. Static Sitting/Standing windows may be largely noise after z-score; merging them is intentional and avoids orientation-dependent sitting-vs-standing separation. This choice is fixed from metadata/domain reasoning, not from inspecting HARTH signals.
- **A5.** Non-overlapping 100-row windows preserve label purity and reduce near-duplicate clustering. This differs from the original HARTH 1 s majority-vote windows and from the mirror's pre-segmented 2 s windows; it is a deliberate pre-specified design, not a reproduction.
- **A6.** Exact binomial treats cases as independent; repeated windows per subject violate independence, so p-values are anti-conservative. Subject-clustered bootstrap and per-subject breakdown are reported; decision stays on the frozen criteria.
- **A7.** Public metadata are accurate; per-subject class counts and cap feasibility are not verified before preflight. A cap shortfall is handled by using all eligible windows; low-count abort rules apply.

**Facts (verified from public metadata on 2026-12-26).**
- **F1 (dataset).** UCI id 779 HARTH; 22 subjects, 8 female, age 38.6 +/- 14 (25-68); two Axivity AX3 accelerometers at lower back and right front thigh; 50 Hz; about 35.7 h in `back_thigh`; 6,461,328 rows; UCI lists 12 activity codes; DOI 10.24432/C5NC90; CC BY 4.0. UCI archive page lists `harth.zip` 296.4 MB.
- **F2 (mirror).** `imics-lab-txst/harth` (HF dataset), commit `18d13fc1da2103492454d3f3b5cab443c4c23699`, license CC BY 4.0. README/manifest: 22 per-subject `continuous/*__back_thigh.parquet` files, values unchanged from the UCI distribution, columns as in A1; `windows.npz` has 56,477 windows, 6 channels, 100 samples, 8 classes; `windows.json` states `rate_hz=50`, `length=100`, `seconds=2.0`, `reserved_subjects=[14,23]`; `manifest.json` records source zip SHA-256 `2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a`. `check.json`: 300/300 sampled mirror windows found as contiguous slices.
- **F3 (window-length facts).** Original HARTH paper: non-overlapping 1 s windows (50 samples) with majority voting; HF mirror: pre-segmented 2 s windows (100 samples); HAR70+ paper: 5 s windows (250 samples). No 5 s windows exist in this mirror.
- **F4 (repo status / overlap).** HARTH/id-779/DOI has 0 hits in burned log/audit; UCI HAR is used in this repo; HAPT is a draft same-cohort UCI HAR re-release. HARTH subjects are independent of UCI HAR/HAPT subjects, but the task/sensor family overlaps. No HARTH signal was read for this draft.
- **F5 (gate lineage).** PTB-XL fold-10 one-shot (burned): `L3+^pool 105/200=52.5%` (criterion 1 met), issued 153/200, transport 120/153, specificity 138/153; criterion 2 failed 3/50 due to unissued `-1.0` bug. CinC 2017 (burned): `L3+^pool 103/200=51.5%` (criterion 1 met), issued 173/200, transport 132/173, specificity 144/173; criterion 2 33/50=66.0% (all issued) with fixed `-inf` policy. m=8/k=4 selected on PTB-XL fold 9; fold 10 and CinC burned.
- **F6 (model/config).** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features per channel; with C=6, 72 features). Frozen `BeaconConfig` defaults as listed below. Pooled wrapper is `PooledTransportExplainer` from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` (copy byte-identical and SHA-lock). `extra_trees_current12` local copy is from `artifacts/external_ptbxl_2026_12_26/ptbxl_models.py`; no aeon.

### 1.4 Mathematical object

Let a contiguous labelled run be `r = (u, a, [s, e))` for subject `u`, activity name `a`, row interval `[s, e)` in a per-subject Parquet file. Raw acceleration is `A_r in R^{L_r x 6}` in g, with channels ordered as `back_x, back_y, back_z, thigh_x, thigh_y, thigh_z`. For non-overlapping offsets `k = 0, 1, ..., floor(L_r/100)-1`, window

`w_{r,k}(t, c) = A_r(s + 100k + t, c)`, `t = 0..99`, `c = 1..6`.

Per-window per-channel z-score:

`z_{r,k}(t, c) = (w_{r,k}(t, c) - mu_{r,k,c}) / max(sigma_{r,k,c}, 1e-8)`,

where `mu_{r,k,c}` and `sigma_{r,k,c}` are the mean and population standard deviation over `t = 0..99` for channel `c`. Exclusions: non-finite values; any channel with `sigma_{r,k,c} <= 1e-12`; activity not in `{walking, sitting, standing}`; runs broken by gaps/recording change; remainder of a run after the last full 100-row block. Label `y = 1` for walking, `y = 0` for sitting/standing. Input shape per case: `[100, 6]`. There are no decorative formulas here: each object maps directly to the loader and `FeatureExtraTrees`.

Arm assignment is a function of subject ID only:

`key(u) = sha256(("2026122602:harth:" + str(u)).encode()).hexdigest()`.

Sort `u` in `{S006, S008, S009, S010, S012..S029}` by `(key(u), u)`. Ranks 1-12 -> fit, 13-16 -> donor, 17-18 -> val, 19-22 -> TEST. Frozen IDs and fingerprints are in `subject_split_manifest.json`. This is label-blind and uses no labels or signals.

The model is `f_theta: R^{100 x 6} -> Delta_2`, fit only on fit windows. For case `i`: `p^(i) = f_theta(z_i)`, `pred_i = argmax p^(i)`, target `tau_i = 1 - pred_i`, pre-edit margin `M_i = p_(1) - p_(2)` (binary `= |2 p_1 - 1|`). Candidate mask `I_i = [a, a+L)`, `L in {5,7,9,12,16,20,24}`, `a in {0..100-L}`, `L/100 <= 0.35`; splice `z' = splice(z_i, donor_j, I_i)` across all 6 channels (donor from the correct-target donor bank). Gates:

- `A_i` = issued (the explainer's working-donor candidate found and gates produced a card).
- `T_i = 1[ sum_{j=1..8} 1[argmax f_theta(z'_{i,j}) = tau_i] >= 4 ]`, with 8 held-out target-class donors from >=2 distinct donor subjects, disjoint from the two working donors.
- `S_i` = specificity calibrated: 100 random same-length interval controls, flip rate <= 0.10. In the binary task, the wrong-class donor group is vacuous; the random-interval control is still applied.
- `L_i = L3+^pool_i = A_i AND T_i AND S_i`.
- Secondary/descriptive: `L4+^pool_i = L_i AND minimal AND seam_pass AND noise_stable`; `L5+^pool_i = L4+^pool_i AND delay_pass_unchanged`.

Policy score: `score_i = M_i` if `A_i`, else `-inf`; sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q` = first `K`. Note `M_i` is pre-edit and ignores `T_i, S_i`. Coverage `= |Q intersect A|/n`; with `K=ceil(0.25 n)`, coverage >= 0.25 holds iff every case in `Q` is issued. Precision `= |Q intersect L|/K`; if fewer than `K` issued, criterion 2 fails regardless (no top-up). This policy uses no fitted coefficients.

**Extremes/counterexamples.** If a subject has no complete 100-row block for a class, it contributes zero cases. If any arm class has <5 sampled windows, abort. Donor arm must supply >=10 eligible target-class windows from >=2 subjects (2 working + 8 held-out disjoint) and per-card pooled selection must find 8 from >=2 subjects after excluding the two working donors; otherwise abort, never relax m/k. If TEST n < 40 (K < 10), abort on power grounds. If static windows are near-constant before z-score, z-scoring turns them into noise; report pre-z-score std and per-subject counts. High margin may identify hard-to-flip cases; policy could fail even if criterion 1 passes. If issued < K, `-inf` cases enter Q and criterion 2 must fail, not be rescued by substituting a different target/policy. A single TEST subject can dominate hits; require per-subject reporting. Exact binomial p ignores subject clustering; it is anti-conservative, reported only because it is the frozen rule.

## 2. Data, split, download, preprocessing

### 2.1 Source and files

- **Primary source:** HF mirror `imics-lab-txst/harth` at commit `18d13fc1da2103492454d3f3b5cab443c4c23699`; files `continuous/sub-SXXX__back_thigh.parquet` for each subject, plus `manifest.json` and `windows/windows.json` metadata. The mirror README states values are unchanged from the UCI distribution. `windows/windows.npz` is **not** used pre-lock and not used in primary scoring (because it contains all 22 subjects in one array).
- **Official UCI zip:** `https://archive.ics.uci.edu/static/public/779/harth.zip` (296.4 MB) is not downloaded for this protocol. If the mirror is unavailable or its per-file hashes do not match the lock, STOP; do not silently switch to UCI CSVs or another mirror without a pre-lock amendment.
- **Structural checks:** Parquet schema exactly as A1; `time_s` nondecreasing; `activity` strings; label names expected; subject ID from filename and `person` if present; row counts and missing values; monitor S006 timestamp spacing. Exclusions are counted, never hidden. If an arm class drops below 5 available windows, abort.
- **TEST blindness:** pre-lock preflight opens only fit/donor/val Parquet files (18 subjects) and metadata maps. TEST Parquet files (4 subjects: S012, S024, S025, S026) are not opened, listed by content, or parsed until SHA lock + authorized burn manifest + burn-log row. Any TEST access pre-lock invalidates and burns. `windows.npz` is not opened at all pre-lock.

### 2.2 Frozen subject-disjoint split (label-blind)

Salt `2026122602:harth:`; `key(u) = sha256(...)`; rank by `(key, u)`; ranks 1-12 fit, 13-16 donor, 17-18 val, 19-22 TEST. Computed from public subject IDs only; no labels or signals.

| arm | n subj | subject IDs | fingerprint (sha256 of newline-joined sorted IDs) |
|---|---:|---|---|
| fit | 12 | S006, S010, S014, S015, S016, S018, S019, S020, S021, S023, S027, S029 | `ad2e118644c62797b4f7f7131e8d4d1406665c237c25eef79b3649579b207ba7` |
| donor | 4 | S008, S009, S013, S028 | `76addab6f95ef6d4a4a07417faab3b7f73438629a058710c0c1ee535121d9312` |
| val | 2 | S017, S022 | `09fe341e3850c70a4a88db9a1b8c8a957bb36d19b92633df745b801db49cc3a3` |
| TEST | 4 | S012, S024, S025, S026 | `1d81b7d5bdc9743d6a3b61826abad1540f8ce3c2a3acf45992b91c13ac48ab07` |

Assert pairwise disjoint and that every loaded window's subject ID is in its arm. **No re-split.** The mirror's `reserved_subjects=[14,23]` is from other work; the hash places both in fit, so TEST contains no mirror-reserved subject. This is coincidence of the hash and is disclosed, not tuned. Class counts are computed only after assignment and reported per arm. If subject IDs differ, stop (do not silently re-rank). TEST subjects are never opened before lock.

### 2.3 Labels, windows, preprocessing (frozen)

- Class mapping by activity **name**: `walking` -> y=1; `sitting` or `standing` -> y=0; all other activities excluded at window level. No merging of transitions/cycling/running/stairs/lying. Verify names; if missing, abort.
- For each subject file, identify contiguous runs where activity is in the selected class set and constant; break on empty activity, activity change, `recording` change, or `time_s` jump > 0.1 s. For a run `[s, e)`, let `n = floor((e-s)/100)`; windows are `[s+100k, s+100k+100)` for `k=0..n-1`. Remainder dropped; no overlapping windows; a window never crosses activity/gap boundaries.
- Signal: all 6 channels in g; no low-pass filtering, no gravity subtraction, no smoothing, no resampling. Per-window per-channel z-score `(w - mean)/max(std_pop, 1e-8)`. Exclude non-finite or any-channel `std_pop <= 1e-12`. T=100 samples = 2.0 s at 50 Hz; C=6. Every window inherits its run label.
- Note: the mirror's pre-segmented `windows.npz` is not used; our windows are built from continuous rows. `windows.json` is used only to fix T=100 and confirm 50 Hz/6 channels. This keeps TEST blind but means the exact window set can differ from `windows.npz`; report this as a design difference.

### 2.4 Arm sampling, caps, seeds

Pool all eligible windows per arm and class, sort by `(subject_id, recording, window_start)`, sample without replacement with `numpy.random.default_rng(seed_base + c)` up to the cap; re-sort selected cases by `(subject_id, recording, window_start)` and assign `case_index = 0..n-1`. Caps: **fit 800/class, donor 200/class, val 100/class, TEST 100/class**. If fewer eligible than cap, use all; only `<5/class` aborts, and donor must still have >=10/class from >=2 subjects. Expected TEST n=200 if at least 100/class available; actual n reported. Seeds: fit `2026122701+c`, donor `2026122702+c`, val `2026122703+c`, TEST `2026122704+c`; per-case card seed `2026122706 + case_index`; bootstrap `2026122710`; random-policy control `2026122707`; label-permutation `2026122711`.

### 2.5 Model, card config, pooled wrapper

- **Primary model:** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features per channel: mean, std, min, max, rms, mean-abs-diff, q25, q75, 4 log FFT-band powers; 72 features for C=6). Fit only on `(X_fit, y_fit)`. No `logreg_flat` as primary; if reported descriptively, it cannot change decisions.
- **Frozen `BeaconConfig`:** `lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `seed=20261219` (per-case overridden by `2026122706+case_index`), `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `selector="ranked_cal"`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `candidate_selection="length_balanced"`. Use explicit `explain(x, target=1-pred, source_id=ci)`; `explain_best_target` forbidden.
- **Donor bank:** donor arm windows with subject IDs; <=200/class. `PooledTransportExplainer(model, X_donor, y_donor, donor_records=donor_subject_ids, config=cfg, transport_m=8, transport_k=4)`; wrapper copied byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` and SHA-locked. Pooled held-out donors: first 8 target-class donors disjoint from the two working donors; if all 8 come from one subject, replace the last with the nearest following eligible donor from another subject; if <8 eligible or <2 subjects, abort (never relax).
- **Gate version:** `pooled_transport_m8_k4_v2`. `L3+^pool` as in section 1.4. Always label `L3+^pool`; never report as original BEACON `L3+`. `L4+^pool`/`L5+^pool` secondary/descriptive.

## 3. No-burn gate, fixed policy, criteria, analysis

### 3.1 No-burn gate on TRAIN val (all required; TEST remains unread)

Using val subjects (2 subjects, S017/S022, <=100/class, expected n=200; if n<40 abort), all cards:
- **G1** val accuracy >= 0.75.
- **G2** val `L3+^pool` rate >= 0.35 (0.30 boundary reported descriptively, not gating; changing it requires a pre-lock amendment).
- **G3** pooled transport among issued >= 0.50.
- **G4** specificity calibrated among issued >= 0.85.
- **G5** issued count >= 20 and issued fraction >= 0.50.
Any fail -> **STOP**, TRAIN-only report, TEST unread, no re-split/retune. No policy fitting; val top-25% fixed-margin precision is descriptive only. Val has only 2 subject clusters; do not interpret val bootstrap as precise.

### 3.2 Fixed pre-edit margin policy (criterion 2; no fitting)

For each card, `score_i = margin_top1_top2_before` if `issued_i`, else `-inf` (never `-1.0`, never fitted). Sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q = first K`. Criterion 2 passes iff all K selected cases are issued (coverage >= 0.25) and `|Q intersect L3+^pool| / K >= 0.80`. At n=200, K=50, need 50/50 issued and >=40 hits. No top-up/replacement; no alternative policy if this fails. Report random top-25% control descriptively.

### 3.3 Co-primary TEST criteria and decision

1. **Criterion 1 (absolute):** `k/n >= 0.30` AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20` (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`); report Wilson 95% CI. At n=200, k >= 60 is required (rate binds; exact p = 0.000498). At n=40, k >= 13 (0.325; k=12 gives p > 0.05). At n=60, k >= 18.
2. **Criterion 2 (selective):** all `K=ceil(0.25n)` policy-selected cases issued AND precision `hits/K >= 0.80`; report Wilson 95% CI and selected breakdown.

**Decision.** `PASS` = criterion 1 AND criterion 2; `PARTIAL` = criterion 1 only; `FAIL` = otherwise; `ABORT` (burned, 0 cards) = `<5` available/sampled TEST windows in either class, TEST n<40, any subject overlap, donor pool incapable of m=8/k=4 from >=2 subjects, SHA/lock/guard violation, source/wrapper/execution failure before all TEST cases scored. No alternative endpoint, threshold, policy, m/k, weak-label, or re-split may rescue a failure. No retry. Any pre-lock TEST access burns.

**Power note (pre-registered, nominal, ignores clustering).** Expected n=200, K=50. Criterion 1: at true theta=0.30, power approx 0.53 (the boundary is deliberately hard); theta=0.35, 0.94; theta=0.40, 0.999. Criterion 2 at K=50: at true precision=0.80, power approx 0.58; 0.85, 0.88; 0.90, 0.99. Because there are only 4 TEST subjects, actual effective power is lower than these nominal case-level numbers; cluster bootstrap will be coarse. Hard floor n>=40 (K>=10); below that ABORT rather than make a subject-level claim from a handful of cases.

### 3.4 Baselines, controls, clustering, evidence levels

- **Descriptive baselines:** old 2/2 held-out transport `L3+^old` on the same TEST cards; random top-25% control (10,000 draws, seed 2026122707; random subset of all cases) with hits/K distribution; chance accuracy 0.50 under balanced caps (or actual class proportion if unbalanced); label-permutation fit control (seed 2026122711; permute fit labels, retrain, val accuracy expected ~0.50); random-interval specificity positive control (flip rate <= 0.10). Binary makes wrong-class specificity control vacuous (disclosed). Gate-conditioned `W` top-25% is not a substitute for the fixed margin policy; report only as exploratory.
- **Positive/negative guards:** synthetic fixtures for hash split/reproducibility, subject-disjoint assertions, `-inf` ordering and coverage failure, multi-subject donor requirement, flatline/non-finite exclusion, gap/activity-boundary window rejection, S006 row-count windowing, and TEST-path rejection pre-lock. No real TEST data in fixtures. Guard must reject any pre-lock access to TEST Parquet paths and to `windows.npz`.
- **Subject-clustered uncertainty:** resample the 4 TEST subjects with replacement (10,000 resamples, seed 2026122710); for each draw, pool their TEST cases with duplicates and recompute overall `L3+^pool` rate and fixed-policy precision with `K=ceil(0.25 n_boot)`; report percentile 95% CI and bootstrap P(criterion 1 met)/P(criterion 2 met) descriptively. Also report per-subject counts, top contributing subjects, max subject share of hits, per-class breakdowns, failure reasons, and distinct donor subjects per card. Exact binomial treats cases independent and is anti-conservative; decision stays on frozen rule.
- **Fairness / leakage:** same preprocessing/model/config across arms; subjects disjoint; donors and val never fit; gate-blind policy uses pre-edit margin and issued only; no post-edit or gate feature; no TEST-derived choice; target uses working gate (disclosed; criterion 1 unaffected; criterion 2 does not use target/masks). Class-balanced caps mean TEST prevalence is not the population prevalence; results are conditional on balanced sampling.
- **Evidence levels distinguished:** synthetic fixture < TRAIN fit/donor diagnostic < TRAIN val no-burn gate < frozen one-shot TEST < deployment. This protocol can reach only frozen TEST on one external HAR cohort; deployment/clinical utility is out of scope. HARTH is subject-independent of UCI HAR/HAPT, but it is still same-family HAR; it does not establish cross-modality or cross-task universality.

## 4. Execution, budget, SHA-lock, no-tuning

**Sequence.** (1) Human approves DRAFT and resolves the source/channel/split decisions; (2) Data Steward downloads only fit/donor/val Parquet files + metadata, records SHA/size, verifies schema/window extraction, creates `config_locked.json` + SHA; (3) preflight opens only fit/donor/val raw files, builds windows, fits model, builds donor bank, runs val gate/controls, writes report; (4) Reviewer/Hookkeeper verify no TEST file/path touched, no `windows.npz` touched, guard tests pass; (5) only if gate PASS, commit protocol/runner/wrapper/config/model/donor/val artifacts, write burn manifest, append burn-log row before TEST; (6) one-shot TEST opens only 4 TEST-subject Parquet files, scores all, writes `test_report.json` with decision/criteria/bootstrap/breakdowns; (7) no retry.

**Download/compute estimate.** Mirror commit + metadata tiny; fit/donor/val 18 continuous Parquet files roughly 140-180 MB; TEST 4 files roughly 35-40 MB after lock (exact sizes recorded). No `windows.npz` (111.6 MB) download needed. Preflight: fit <=1600, donor <=400, val <=200 windows; TEST <=200 cards. Prior external 200-card runs were ~200-500 s wall clock; expect <2 CPU-hours total, <4 GB RAM, no GPU, no aeon. Budget cap 6 CPU-hours; abort and report if exceeded, no partial substitution.

**SHA-lock checklist (pre-TEST).** Lock hashes of: this protocol; `subject_split_manifest.json`; HF commit; each downloaded Parquet file (LFS SHA-256 and bytes); metadata `manifest.json`/`windows.json`; loader/runner/wrapper/guard tests; `beaconxai/concept_adapters.py`; `beaconxai/explainer.py`; model pickle + donor arrays/subject IDs; val report; policy rule constant; preflight report; burn manifest; git clean commit. `LOCK_MANIFEST.json` + `BURN_MANIFEST.json`; burn row in `artifacts/burned_tests.md`; Data Steward/Librarian update `config_locked.json`, STATE/CLAIMS/SOURCES after human-approved steps. **No TEST content pre-lock.**

**No-tuning rule.** After first TEST read, no change to dataset/labels/subset/channel mapping/activity mapping/window rule/z-score/split/caps/seeds/model/features/`BeaconConfig`/gate m/k/subject rule/policy/thresholds/criteria/decision. Post-TEST analyses are exploratory on burned data and cannot support confirmatory claims.

## 5. Risks, counterexamples, honest prior, novelty

**Main risks / what can go wrong.**
1. **Single-NPZ TEST exposure (resolved by design).** `windows.npz` contains all 22 subjects; opening it pre-lock would expose TEST signals. The protocol uses per-subject Parquet files to keep TEST unopened. If the team insists on pre-segmented windows, a trusted splitter must create per-arm files outside the runner before preflight; that is a separate decision and is not assumed here.
2. **Third-party conversion.** The HF mirror is not the official UCI zip; the README says values unchanged and `check.json` found 300/300 sampled windows as slices, but we have not independently verified all rows. Lock commit and per-file hashes; mismatch STOP.
3. **Free-living label noise and window extraction.** Our non-overlapping T=100 windows built from continuous rows may differ from the mirror's 2 s windows (majority vote/stride unknown). This is a deliberate pre-specified design, but it means results are not a reproduction of the mirror's benchmark numbers.
4. **Static-window z-score degeneracy.** After per-window z-score, Sitting/Standing windows may be amplified sensor noise; Walking vs Static may be easy by periodicity, but localized masks may still be transport-fragile. Exclude flatline; report window std and failure reasons.
5. **Margin direction.** High pre-edit margin means confidence in the *predicted* class; flipping to the opposite target may be harder, so the fixed descending-margin policy can fail even when criterion 1 passes (CinC: 66% at 25% coverage). No sign flip/tuning after val/TEST.
6. **Only 4 TEST subjects and 2 val subjects.** Effective n is small; hits may concentrate in 1-2 subjects. Bootstrap has only 4 clusters and is coarse; report per-subject shares. If >50% of hits come from <=2 subjects, do not claim subject-level generalization (descriptive caveat). Val gate with 2 subjects is noisy but is the pre-registered gate; no extra val subjects may be added after seeing counts.
7. **Donor diversity.** Donor arm has 4 subjects, 200/class cap; pooled 8 donors may come from 1-2 subjects; wrapper enforces >=2, but report distinct donor subjects per card. If donor arm lacks >=10 target-class donors from >=2 subjects, abort (no relaxed m/k).
8. **Class availability unknown.** Per-subject counts are not verified without reading signals. Val S017/S022 or donor S008/S009/S013/S028 may be short of walking or sitting/standing; abort rules apply. No re-split.
9. **Public labels/familiarity and gate selection.** m=8/k=4 chosen on PTB-XL fold 9; policy fixed after PTB-XL/CinC outcomes; HARTH is same task family as heavily used UCI HAR. Design optimism remains.
10. **Compute/source logistics.** Mirror availability, Parquet schema, or file hashes may fail. Retry with backoff; if source/path changes, STOP; no alternate dataset.

**Honest prior.** HARTH gives a strong model signal (walking vs static, two sensors, 72 features), so val accuracy likely passes. But `L3+^pool` requires transportable localized masks across 8 donors, and free-living heterogeneous recordings may make that fragile; criterion 2 has already failed on CinC. I estimate `P(no-burn gate passes) ~ 0.30-0.45`, conditional `P(criterion 1) ~ 0.30-0.45`, `P(criterion 2) ~ 0.20-0.35`, overall `P(PASS both) ~ 0.04-0.10`. Many outcomes will be PARTIAL/FAIL or STOP; a negative/no-burn result is a valid and likely outcome. Even PASS is a same-family, 4-TEST-subject external result, not deployment evidence.

**What is NOT novelty.** HARTH itself, HAR activity recognition, two-sensor wearable benchmark, subject-hash split engineering, raw-window extraction, 12-feature ExtraTrees, pooled donor m=8/k=4, gate-blind margin policy, subject-clustered bootstrap, or another external test. At most, this is a frozen external-cohort test of the pooled-transport v2 gate plus the corrected fixed margin policy on a binary HARTH subset, with an honest negative/partial/PASS outcome and explicit 4-cluster and HAR-family limitations. It does not by itself close the Q1 criterion-2 gap; human should weigh whether a 4-TEST-subject HAR test is worth burning.

## 6. Human decisions / data needed before lock

1. **Approve or reject the candidate on value grounds.** HARTH is a different-subject external cohort (better than HAPT's same-cohort re-release) but still HAR family; confirm whether this is worth a one-shot TEST given only 4 TEST subjects.
2. **Approve source.** Use HF mirror `imics-lab-txst/harth` commit `18d13fc...` per-subject continuous Parquet, or require official UCI `harth.zip` re-windowing. Confirm that pre-lock use of `windows.npz` is forbidden because of single-array TEST exposure.
3. **Approve subset and channels.** Binary **Walking vs Sitting/Standing**; 6 channels from both sensors (back + right thigh), per-channel z-score. Confirm no single-sensor/magnitude or 3-class variant will be run; if the candidate intended one 3-axis sensor, specify which sensor before lock.
4. **Approve T=100.** T=100 samples = 2.0 s at 50 Hz from mirror metadata; no 5 s/T=250, no resampling/crop. Confirm window extraction rule (non-overlapping 100 rows, break on activity/recording/gap >0.1 s).
5. **Approve subject split salt/ranks and arms (12/4/2/4)**, TEST subjects `{S012,S024,S025,S026}`, and note reserved subjects S014/S023 fall in fit. No re-split after counts.
6. **Approve caps (800/200/100/100), seeds, `extra_trees_current12` primary (no logreg primary), `BeaconConfig` defaults, and no-burn gates G1-G5** (G2 default 0.35; amend before lock if 0.30 preferred).
7. **Approve fixed policy (`margin_top1_top2_before` desc, unissued `-inf`, K=ceil(25%), no fitting), co-primary criteria, n>=40 floor, cluster bootstrap, and no-tuning/no-retry.**
8. **Name Data Steward (source/SHA lock and config lock), Reviewer (guard/leakage check), Hookkeeper (tests); authorize download/compute and one-shot TEST only after gate PASS; confirm CC BY 4.0 attribution/citation and that no `aeon`, no `windows.npz`, and no TEST Parquet file is read pre-lock.**
