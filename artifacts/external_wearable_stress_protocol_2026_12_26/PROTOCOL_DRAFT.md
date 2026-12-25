# DRAFT pre-registration: PhysioNet wearable-device-dataset (stress session) external confirmation of pooled-transport v2 (m=8, k=4) + fixed gate-blind margin policy

**Status: DRAFT — not frozen, not locked, no model fit, no dataset or signal file downloaded or read.**
Only public PhysioNet pages and top-level metadata (`README.txt`, `Data_Dictionary.csv`, `Stress_Level_v1.csv`, `Stress_Level_v2.csv`, `subject-info.csv`, `data_constraints.txt`, `SHA256SUMS.txt`) were read while preparing this file. No per-subject `EDA.csv`, `BVP.csv` or `tags.csv` was downloaded or opened; the zip was not downloaded; no aeon. This file is not a commit and does not authorize a TEST open.

- **Dataset:** "Wearable Device Dataset from Induced Stress and Structured Exercise Sessions", version 1.0.1, PhysioNet (`https://physionet.org/content/wearable-device-dataset/1.0.1/`; DOI `10.13026/he0v-tf17`; ODC-BY 1.0; Hongn, Bosch, Prado & Bonomini, *Scientific Data* 2025). Only the `Wearable_Dataset/STRESS/` session of the 36 stress volunteers is in scope; `AEROBIC` (30 volunteers) and `ANAEROBIC` (31 volunteers) are out of scope (same volunteers; not used).
- **Planned artifact directory (this directory):** `artifacts/external_wearable_stress_protocol_2026_12_26/`.
- **Prepared:** 2026-12-26. **Planned one-shot TEST row date:** set by human after lock; do not open TEST before lock.
- **Repo status:** **unburned** — no `wearable-device-dataset` / `he0v-tf17` entry in `artifacts/burned_tests.md`, protocols or reports; only metadata notes in `.research/EXTERNAL_DATA_SCOUT_5.md`.

## 0. Honest disclosure and bottom line (read first)

1. **New modality/task in this lab, not new method.** Wearable wrist EDA under induced acute stress is a new sensor/domain for the lab (prior external one-shots were ECG, accelerometry, tremor), but its protocol, split and preprocessing are ours, not an official benchmark split. No clinical/diagnostic claim: stress induction is an experimental state, not a diagnosis.
2. **New gate version, not original BEACON L3+.** Transport uses `pooled_transport_m8_k4_v2`: pass iff at least **4 of 8** held-out target-class donor windows from **at least 2 distinct donor subjects** flip to the target. Every endpoint is labelled **`L3+^pool`**, never original BEACON `L3+`.
3. **Gate and policy were selected on prior data.** `m=8, k=4` was selected on PTB-XL fold 9. The fixed policy (`margin_top1_top2_before` descending among issued, unissued `-inf`, top `ceil(25% n)`) was tested on burned PTB-XL fold 10 (criterion 1 PASS 52.5%; criterion 2 FAIL 6.0% due to an unissued `-1.0` scoring bug), burned CinC 2017 (criterion 1 PASS 51.5%; criterion 2 FAIL 66.0% vs >=80%), and failed preflight/no-burn gates on UCI 287 (TEST FAIL), Daphnet, tremordb, UCI 481. This dataset is a fresh test of an already-selected design, not a gate or policy search.
4. **Channel: EDA only (4 Hz), not BVP.** EDA is the direct sympathetic-arousal channel and is valid for `f07` (per `data_constraints.txt`, only EDA and ACC are valid for `f07` because the wristband cover blocked PPG/TEMP). BVP is motion/contact sensitive and would need downsampling at 5% of T; it is excluded. T=80 samples = **20.0 s** at 4 Hz.
5. **Label contrast: Baseline vs stress tasks, task types collapsed; rest segments excluded.** Class `0` = the initial **Baseline** segment only (3 min); class `1` = union of stress-task segments (**Stroop** [V1 only], **TMCT**, **Real Opinion**, **Opposite Opinion**, **Subtract**) collapsed; **First Rest** and **Second Rest** are excluded. This is an experimental baseline-vs-task contrast, not baseline-vs-rest or stress-level rating. V1 has Stroop and V2 does not (protocol change); the split is stratified by protocol version to balance V1/V2 across arms.
6. **Three published data constraints handled before split.** (a) `f14` is **excluded** before split: data are split into `f14_a` (baseline) and `f14_b` (rest of protocol), and `SHA256SUMS.txt` shows `f14_a/tags.csv` is the empty file (`e3b0c442...b855`), so baseline boundaries are unavailable. (b) `S02` EDA has duplicated raw values starting at file line 6195 (`data_constraints.txt`); pre-registered rule: keep lines 1–6194 of `STRESS/S02/EDA.csv`, drop from line 6195 onward, verify on fit preflight. (c) `f07` keeps EDA (valid); its BVP/TEMP are not used.
7. **No per-window z-score.** EDA stress response is largely tonic amplitude elevation; per-window z-scoring would force every window to mean 0 / unit variance and erase the contrast. Pre-registered: **per-record z-score** over the retained record (`(x - mean_r)/max(std_pop_r,1e-8)`), label-blind; absolute between-subject scale is discarded, within-record amplitude contrast is preserved.
8. **Public metadata facts verified 2026-12-26.** `SHA256SUMS.txt` lists 36 STRESS folders = `S01–S18` (V1, 18) and `f01–f13,f14_a,f14_b,f15–f18` (V2, 18 volunteers); each folder has `ACC,BVP,EDA,HR,IBI,TEMP,tags` CSV. README: Empatica E4; session start row 1 UTC, sample-rate row 2; tags are cleaned UTC event marks of protocol segment boundaries; V1 has 8 stress segments, V2 has 7; `subject-info.csv` confirms 18 V1 + 18 V2 and `f07` wrong wristband placement, `f14` connection loss; `data_constraints.txt` confirms `S02` duplicate rows and `f14` split. Top-level metadata SHA-256: README `7fe978ad...bfc33`, Data_Dictionary `70642e6a...921ecb`, Stress_Level_v1 `728ddaa1...bf1370`, Stress_Level_v2 `cbb51cd3...2dbf1`, subject-info (not pre-hashed here; hash at lock), data_constraints (hash at lock), SHA256SUMS (hash at lock).
9. **Tags format is not yet inspected.** The exact `tags.csv` representation (ordered boundary marks vs start/end pairs) must be verified at TRAIN-only preflight (fit/donor/val only) before lock. This is a declared pre-lock blocker, not a hidden assumption (§2.3, §6).

## 1. PLAN

### 1.1 Narrow question, unit, target quantities, reason

**Question.** On a frozen subject-disjoint external split of the PhysioNet STRESS session (binary Baseline vs collapsed stress tasks; EDA 4 Hz, T=80 samples = 20 s, per-record z-score), do standard BEACON cards built with `extra_trees_current12` under the frozen pooled-transport gate (`m=8, k=4`, >=2 donor subjects) reach:

1. **Criterion 1 (absolute validity):** `L3+^pool >= 30%` of sampled TEST windows with one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed gate-blind policy — rank **issued** windows by pre-edit `margin_top1_top2_before` descending, score **unissued = `-inf`**, select top `ceil(0.25 n)` — reaches `L3+^pool` precision `>= 80%` at coverage `>= 25%`.

**Unit of analysis.** One non-overlapping T=80 EDA window (20 s, one channel) is a *case/card*. A subject is the *cluster* and the independence unit of the split; all windows from a subject share that subject's label segments. Analysis is at case level with subject-clustered sensitivity.

**Target quantities.** `theta = P(L3+^pool | frozen TEST cases)`, `n <= 100`; `pi = P(L3+^pool | Q)`, `Q` = fixed-policy top `K = ceil(0.25 n)` cases; coverage `= |Q ∩ A|/n` where `A` = issued set. Report issued fraction, pooled transport among issued, specificity among issued, `L4+^pool`/`L5+^pool`, per-subject and per-version breakdowns, and subject-clustered bootstrap.

**Why now / practical/theoretical reason.** All prior external ECG tests passed criterion 1 with pooled transport (~52%) but failed criterion 2 (6% with the bug, 66% after fixing `-inf`); non-ECG preflights stopped at val gates. A fresh wearable EDA domain tests whether pooled donor transport and the fixed pre-edit margin policy transfer to a slow, tonic physiological channel where the label is an experimental state and per-window normalization would destroy the signal.

**Hypotheses, mechanism, alternatives, refutation.**

- **H1 (criterion 1).** `L3+^pool >= 0.30`, exact binomial `p < 0.05` vs 0.20. Mechanism: 8 held-out target-class donors from >=2 donor subjects provide a majority transport test tolerant of single-donor artefacts; 20 s EDA windows have enough amplitude/tonic structure to flip across donors when a card is valid; specificity calibration filters random-interval flips.
- **H2 (criterion 2).** Top `K` fixed-margin cases (unissued `-inf`) are all issued and `L3+^pool` precision `>= 0.80`. Mechanism: larger pre-edit top1-top2 margin identifies cases where a target flip is more likely to survive donor transport.
- **Alternative explanations.** (a) EDA stress elevation is within-subject and may be captured by tonic/record effects; per-record z-score reduces subject scale but cannot remove a subject's baseline/task ordering; some non-stationarity remains. (b) High margin may mean confidence in the predicted class, making the opposite-target flip *harder* — H2 may fail even if H1 holds. (c) Windows from one subject are correlated; a few subjects can dominate hits. (d) Tags/segment timing error, button-press latency and EDA response lag can blur the first window of a task; no per-window z-score mitigates amplitude erasure but does not fix timing. (e) The gate/policy were selected on prior data (design optimism).
- **Falsifiers / decision rule.** H1 is refuted if TEST `L3+^pool` rate `< 0.30` or exact binomial `p >= 0.05`. H2 is refuted if fewer than `K` selected cases are issued (coverage `< 0.25`) or `hits/K < 0.80`. If the val no-burn gate fails, TEST remains unread and no external claim is made. If positives concentrate in <=2 TEST subjects, subject-level generality is not supported (descriptive warning; decision remains pre-registered).

### 1.2 Requirements / Assumptions / Facts

**Requirements (R).**

- **R1.** Freeze before any TEST file read: label mapping, subject-id hash split, preprocessing/T, model, `BeaconConfig`, pooled gate wrapper, fixed policy, val no-burn gate, TEST criteria, decision rule, seeds, caps, and SHA-lock manifest. No post-TEST tuning, threshold search, re-split or retry.
- **R2.** Only fit/donor/val subjects' `EDA.csv` and `tags.csv` may be downloaded pre-lock; do **not** download the full zip (it contains TEST files), BVP/ACC/HR/IBI/TEMP, or any TEST subject file before lock.
- **R3.** Subject-disjoint fit/donor/val/TEST; donor bank never used for fitting; val never used for fitting or donor; TEST never used for tuning.
- **R4.** Gate-blind fixed policy only: pre-edit `margin_top1_top2_before`, unissued `-inf`, no fitted policy, no gate-conditioned features, no sign flip, no substitution.
- **R5.** One-shot TEST only after SHA lock, guard tests, val gate PASS, burn manifest and burn-log row. Any TEST open burns the split permanently.
- **R6.** No aeon; no synthetic substitutes on real arms; exclusions counted and reported, never hidden.

**Assumptions (A; each has a preflight check or is disclosed).**

- **A1.** ODC-BY 1.0, DOI `10.13026/he0v-tf17`; 36 STRESS subjects (18 V1, 18 V2); EDA 4 Hz, tags UTC; file layout as listed in `SHA256SUMS.txt`.
- **A2.** `tags.csv` gives ordered boundary times for the documented segment sequence; one of the two frozen parser forms (§2.3) applies. Verified at TRAIN-only preflight before lock.
- **A3.** Protocol segment order matches `Stress_Level_v1.csv` / `Stress_Level_v2.csv`: V1 `[Baseline, Stroop, First Rest, TMCT, Second Rest, Real Opinion, Opposite Opinion, Subtract]` (8); V2 `[Baseline, TMCT, First Rest, Real Opinion, Opposite Opinion, Second Rest, Subtract]` (7).
- **A4.** A 3-min baseline provides ~9 T=80 windows per subject at 4 Hz (exact counts verified on fit/donor/val preflight, TEST only after lock). Stress-task total durations are sufficient to provide >=5 windows/class per arm; if not, abort.
- **A5.** `f14` is excluded pre-split (split folders; `f14_a/tags.csv` empty per SHA256SUMS); `S02` retained via line-6195 truncation; `f07` EDA valid; all verified on fit/donor/val where applicable (`S02` fit, `f07` val).
- **A6.** Exact binomial treats windows as independent; subject clustering violates this (anti-conservative). The decision uses the pre-registered exact binomial; subject-clustered bootstrap, per-subject counts, and leave-one-subject-out are descriptive.
- **A7.** Binary task: wrong-class specificity control group is vacuous; `specificity_calibrated` is the unchanged random same-length interval check (100 random intervals, threshold 0.10).
- **A8.** `L3+^pool = issued & pooled_transport_pass & specificity_calibrated`; `L4+^pool`/`L5+^pool` are secondary descriptive only.

**Facts (known from repo/artifacts/public metadata; to verify in preflight).**

- **F1 (unburned).** Dataset has 0 hits in `artifacts/burned_tests.md`; only `EXTERNAL_DATA_SCOUT_5.md` metadata notes. Not used in prior protocols.
- **F2 (metadata).** 36 stress volunteers (18 V1 `Sxx`, 18 V2 `fxx`), Empatica E4; EDA 4 Hz in microsiemens; BVP 64 Hz, TEMP 4 Hz, ACC 32 Hz; EDA/BVP/TEMP etc. per folder; top-level metadata and `SHA256SUMS.txt` read; no signals read. Public `data_constraints.txt`: `S02` duplicated EDA/BVP/TEMP/ACC rows (EDA from row 6195), `f07` only EDA+ACC valid, `f14` split baseline/rest across `f14_a`/`f14_b`; `f14_a/tags.csv` empty (SHA256SUMS).
- **F3 (split; see §2.2).** 35 eligible subjects after `f14` exclusion: fit 19, donor 6, val 4, TEST 6; stratified by V1/V2, label-blind hash salt `2026122601:wearable_stress:`. Exact subject sets and fingerprint hashes in §2.2.
- **F4 (prior gate/policy outcomes).** PTB-XL fold 10: `L3+^pool 105/200=52.5%` (criterion 1 PASS), criterion 2 FAIL 3/50=6.0% (`-1.0` unissued bug). CinC 2017: criterion 1 `103/200=51.5%` PASS; criterion 2 `33/50=66.0%` FAIL. UCI 287: TEST FAIL (`L3+ 42/200=21.0%`, selective `20/50=40.0%`). Daphnet/tremordb/UCI 481: preflight gates FAIL, TEST unread. Gate `m=8, k=4` selected on PTB-XL fold 9.
- **F5 (model/config).** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features: mean, std, min, max, rms, mean-abs-diff, q25, q75, 4 log1p FFT-band powers). Standard frozen T=80 `BeaconConfig` below. `PooledTransportExplainer` wrapper byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py`, SHA-256 `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`; `beaconxai/explainer.py` unchanged.
- **F6 (known vs to verify).** Known: model/feature adapter, card config, gate v2 wrapper, fixed policy, criteria, prior outcomes, metadata counts/hashes, `f14` exclusion basis, `S02` row number, `f07` EDA validity. To verify at TRAIN-only preflight: tags CSV format/segment order/durations, EDA header/sample-rate row and initial UTC parsing, alignment of tags to EDA samples, finite/flatline counts, window counts/class per arm, donor bank >=10 target windows/class and >=2 donor subjects, `S02` truncation, val gate feasibility, exact file set per subject.

### 1.3 Mathematical object, dimensions, exclusions, implementation connection

Let `S = {S01..S18, f01..f18} \ {f14}` be the 35 eligible subjects, split `S = S_fit ⊔ S_donor ⊔ S_val ⊔ S_test` (§2.2). Each subject `s` has one retained EDA record `x_s ∈ R^{N_s}` (microsiemens) and one tag boundary list; `N_s` verified at preflight (S02 truncated at line 6195; no other truncation). Record z-score `z_s(t) = (x_s(t) - mean(x_s)) / max(std_pop(x_s), 1e-8)` over all finite retained samples; if `std_pop <= 1e-12` or non-finite fraction >0, exclude subject and count.

Segments `I_{s,j} = [a_{s,j}, b_{s,j})` in samples, `j = 0..K_s-1`, from `tags.csv` relative to the EDA initial UTC: `b_{s,j} = a_{s,j+1}`; `K_s = 8` (V1) or `7` (V2). Segment labels: `y_{s,j} = 0` for `Baseline`; `y_{s,j} = 1` for stress tasks (all listed task segments, collapsed); rests are excluded (`y` undefined, no windows). Windows: for each retained segment `j` of length `L_{s,j} = b_{s,j} - a_{s,j}`, `W_{s,j,k}(t) = z_s(a_{s,j} + 80 k + t)`, `t = 0..79`, `k = 0..floor(L_{s,j}/80) - 1`; remainder dropped; no cross-segment or overlapping windows; window label `y_{s,j}`; input shape `[80, 1]`. Exclude non-finite windows and flatline windows after scaling (`std_pop(W) <= 1e-12`); record all exclusion counts.

Window: T=80 = 20.0 s at 4 Hz; mask lengths `(4,5,6,7,9,12,13,16,18,20,24)` samples = 1.0–6.0 s; largest 24 < `max_changed_fraction*80 = 28`. Card target `tau_i = 1 - pred_i`; working donors `pool[:2]`; pooled held-out donors `pool[2:10]`, `m=8`, >=2 distinct donor `subject_code`; flip `F_{i,j} = 1[argmax f_theta(splice(z_i, donor_j, I_i)) = tau_i]`; `T_i = 1[sum_j F_{i,j} >= 4]`; `S_i` = unchanged specificity calibrated; `A_i` = issued; **`L_i = L3+^pool_i = A_i & T_i & S_i`**. Secondary `L4+^pool = L_i & minimal & seam_pass & noise_stable`; `L5+^pool = L4+^pool & delay_pass_unchanged`. Always report `L3+^pool`, never original `L3+`.

Policy score `score_i = M_i = margin_top1_top2_before` if `A_i`, else `-inf`; sort all cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q` = first `K`; coverage `= |Q ∩ A|/n`; precision `= |Q ∩ L|/K`; if `|Q ∩ A| < K`, criterion 2 fails (no top-up). Estimands `theta = n^{-1} sum_i L_i`, `pi = |Q ∩ L|/K`; Wilson 95% CI; one-sided exact binomial vs `p0=0.20`. At expected `n=100`: criterion 1 needs `k >= 30` (30/100, p=0.0112); criterion 2 needs all `K=25` issued and `hits >= 20`. At `n=60`: `K=15`, `>=12` hits and `k >= 18` for criterion 1 (p=0.0427). Actual `n` governs; no sample inflation.

**Extremes/counterexamples.** If a subject has no eligible baseline or stress windows, it contributes zero there; any arm with `<5` available or sampled windows/class aborts. If donor pool has `<10` target-class windows or the pooled 8 cannot span >=2 donor subjects, abort (never relax m/k or subject rule). If `issued < K`, `-inf` entries enter `Q` and criterion 2 must fail. High margin can anti-correlate with flip success; H2 can fail while H1 passes. A single TEST subject can dominate hits; report per-subject shares. If `n` is small, binomial thresholds are computed from actual `n`; no extension.

## 2. Data, split, download, preprocessing

### 2.1 Source and files

- Public page: `https://physionet.org/content/wearable-device-dataset/1.0.1/`; DOI `10.13026/he0v-tf17`; ODC-BY 1.0. Cite Hongn et al. (2025) *Scientific Data* 12, `10.1038/s41597-025-04845-9`, and PhysioNet.
- Files per STRESS subject: `Wearable_Dataset/STRESS/<subject>/{EDA.csv,tags.csv}` only (plus top-level metadata). Use per-file PhysioNet URLs under `/files/wearable-device-dataset/1.0.1/`; verify each downloaded file against the published `SHA256SUMS.txt` entry. Do **not** download the zip, BVP/ACC/HR/IBI/TEMP, or AEROBIC/ANAEROBIC folders. If any file is missing or SHA mismatch, STOP (no substitute source).
- **Subject-file mapping:** 36 STRESS folder names from `SHA256SUMS.txt`: `S01..S18`, `f01..f13`, `f14_a`, `f14_b`, `f15..f18`; `f14_a`+`f14_b` are one excluded subject `f14`; all other folders map 1:1 to subjects `Sxx`/`fxx`. Preflight loads only fit/donor/val EDA+tags; TEST EDA+tags only after lock.
- **TEST blindness:** pre-lock opens top-level metadata and fit/donor/val `EDA.csv`/`tags.csv` only. TEST subject files (`S01,S04,S06,f06,f12,f18` EDA/tags) are never listed/downloaded/opened before SHA lock + guards + burn row. Any pre-lock TEST access invalidates and burns.

### 2.2 Frozen subject-disjoint split (label-blind, protocol-version stratified)

Hash: `key(s) = sha256(("2026122601:wearable_stress:" + s).encode()).hexdigest()`; sort subjects within each protocol version by `(key(s), s)` ascending (using the full hex digest). Allocation within V1 (18 subjects): ranks 1–10 fit, 11–13 donor, 14–15 val, 16–18 TEST. Within V2 (17 subjects, `f14` excluded): ranks 1–9 fit, 10–12 donor, 13–14 val, 15–17 TEST. Computed from subject IDs/version only; no labels or signals. No re-split.

| arm | V1 subjects | V2 subjects | n | subject-set SHA-256 (sorted IDs, newline-joined) |
|---|---|---|---:|---|
| fit | S02,S03,S07,S09,S10,S11,S13,S14,S15,S16 | f01,f02,f04,f08,f10,f11,f13,f15,f16 | 19 | `31e5e5c8c03cff57ed7c32e6f8f1f6b9ed0dc38653cb7ebb34a67b4cadab1d4d` |
| donor | S05,S12,S18 | f05,f09,f17 | 6 | `db53434906f0e6eb258623fb08006e50e368d7f333fa13caee96ee9c3c4b3ea5` |
| val | S08,S17 | f03,f07 | 4 | `aa81041b03dcedb38228ddca81780e1fac9946d3e4285d6e7fca71588814477a` |
| TEST | S01,S04,S06 | f06,f12,f18 | 6 | `78c4effcd0ea6369b183ebe4f498c86c12433f5fcd407ac9ac5cbdbe9ca760b1` |

Assert pairwise subject-disjointness (`|union| = 35`, `f14` excluded) and that every window's subject belongs to its arm. `S02` is in fit (its truncation rule is verified pre-lock); `f07` is in val (EDA-valid check pre-lock). No re-split.

### 2.3 Labels, tags, windows, preprocessing (frozen)

- **Tag parsing (pre-lock verification required).** Read numeric UTC timestamps from `tags.csv` in ascending order, deduplicate exact repeats; first segment starts at first boundary; expected boundary forms: (i) `K_s+1` unique boundaries for `K_s` segments, segment `j = [t_j, t_{j+1})`; or (ii) `2 K_s` unique start/end marks, segment `j = [t^{start}_j, t^{end}_j)`. Verify duration >0, non-overlapping, within the EDA record; convert to sample index `idx = round((t_tag - t0_EDA) * 4)` and clamp to `[0, N_s]`. If neither form fits, or durations/order fail, exclude the subject pre-lock if in fit/donor/val (count it); for TEST apply the same frozen check, count exclusions, abort if `<5/class`. **If preflight shows tags encode a different convention (e.g. labeled segments or extra marks), STOP before lock with TEST unread and amend the protocol.** No signal-derived tuning.
- **Segment label map (collapsed task types, frozen).** V1 order `[Baseline, Stroop, First Rest, TMCT, Second Rest, Real Opinion, Opposite Opinion, Subtract]`: y=0 Baseline; y=1 Stroop, TMCT, Real Opinion, Opposite Opinion, Subtract; exclude First Rest, Second Rest. V2 order `[Baseline, TMCT, First Rest, Real Opinion, Opposite Opinion, Second Rest, Subtract]`: y=0 Baseline; y=1 TMCT, Real Opinion, Opposite Opinion, Subtract; exclude First Rest, Second Rest. No split by task type; Stroop is V1-only (disclosed).
- **EDA parsing.** Empatica EDA file row 1 = initial UTC timestamp, row 2 = sampling rate (must equal 4.0 Hz; else STOP), following rows = one-column EDA in microsiemens. Non-finite values → exclude subject/window (counted). Verify header/format on fit/donor/val preflight.
- **S02 truncation:** keep file lines 1–6194 of `STRESS/S02/EDA.csv`, discard line 6195 onward (as published in `data_constraints.txt`); verify on fit preflight that truncation removes duplicated values and leaves usable windows; if verification fails, exclude `S02` from fit pre-lock (fit 18 subjects) and document. No other truncation.
- **Normalisation:** per-record z-score `z_s = (x_s - mean_r)/max(std_pop_r, 1e-8)` over all finite retained samples; **no per-window z-score** (would erase tonic stress amplitude); flatline record `std_pop <= 1e-12` excluded; flatline windows excluded. No filtering, detrending, smoothing, or augmentation. Input `[80,1]` per window; T=80 = 20.0 s.

### 2.4 Arm sampling, caps, seeds

Pool all eligible windows per arm/class, sort by `(subject_id, segment_index, window_start)`, sample without replacement per class `c in {0,1}` with `numpy.random.default_rng(seed_arm + c)` up to cap, re-sort selected cases by `(subject_id, segment_index, window_start)`, assign `case_index = 0..n_a-1`. Caps: **fit 150/class, donor 50/class, val 35/class, TEST 50/class**; if fewer available than cap, use all. Abort if any arm has `<5` available or sampled windows in either class. Donor arm must supply >=10 target-class windows/class and span >=2 distinct donor subjects; else abort. Expected TEST `n <= 100` (6 subjects x <=9 baseline = 54 baseline available; stress capped at 50). Seeds: fit `2026122621+c`, donor `2026122622+c`, val `2026122623+c`, TEST `2026122624+c`; per-case card seed `2026122626 + case_index`; random-policy control `2026122627`; subject-cluster bootstrap `2026122630`; label-permutation control `2026122631`.

### 2.5 Model, card config, pooled wrapper

- **Primary model (only TEST model):** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features), fit only on `(X_fit, y_fit)` (<=300 windows). Copy the model class from `artifacts/external_ptbxl_2026_12_26/ptbxl_models.py` / existing adapter without importing aeon; hash the copy. Donor bank = donor-arm windows only (`<=100`); model pickle/donor arrays/val report locked before TEST.
- **Frozen standard T=80 `BeaconConfig` (no scaling/tuning):** `lengths=(4,5,6,7,9,12,13,16,18,20,24)`, `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `seed=20261219` (overridden per case), `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `selector="ranked_cal"`, `candidate_selection="length_balanced"`. Explicit `explain(x, target=1-pred, source_id=ci)`; `explain_best_target` forbidden. Disclose that `ranked_cal`/`length_balanced` use verification-gate information during candidate selection/ranking (same frozen pipeline as prior protocols); policy features are strictly pre-edit margin.
- **Donor bank and wrapper:** `PooledTransportExplainer(model, X_donor, y_donor, donor_records=donor_subject_codes, config=cfg, transport_m=8, transport_k=4)`, wrapper copied byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` (SHA `adf0d511...321f61`); `beaconxai/explainer.py` unchanged. Integer subject codes (needed by wrapper dtype): `S01–S18 -> 1–18`, `f01–f18 -> 101–118` (`f14` excluded); distinct donor records = distinct subject codes. Pooled held-out donors = first 8 target-class donors disjoint from working donors `pool[:2]`; require >=8 eligible and >=2 distinct donor subject codes (replace last with nearest following eligible from another subject per wrapper rule; if impossible, abort). Report distinct donor subjects per card. Gate version `pooled_transport_m8_k4_v2`; always label `L3+^pool`.

## 3. No-burn gate, fixed policy, criteria, analysis, controls

### 3.1 No-burn gate on TRAIN val (val subjects only; TEST unread)

Using val subjects `S08,S17,f03,f07` (<=35/class, expected n<=70), all cards:
- **G1** val accuracy >= 0.75.
- **G2** val `L3+^pool` rate >= 0.35 (a 0.30 boundary is reported descriptively, not gating; changing requires pre-lock amendment).
- **G3** pooled transport among issued >= 0.50.
- **G4** specificity calibrated among issued >= 0.85.
- **G5** issued count >= 20 and issued fraction >= 0.50.

Any fail → **STOP**; write TRAIN-only report; TEST remains unread/unburned. Also preflight abort if `<5/class` available/sampled in any arm, subject overlap, donor pool `<10` target windows/class or pooled donors cannot span >=2 donor subjects, metadata/hash mismatch, tag parser failure, or loader failure. Report label-permutation fit control (fit labels permuted, seed `2026122631`, retrain; val accuracy expected ~0.50; >0.75 suggests leakage), donor-bank accuracy, per-class accuracy, distinct donor subjects, failure reasons, and val fixed-policy top-25% diagnostic (descriptive only).

### 3.2 Fixed pre-edit margin policy (criterion 2; no fitting)

For each TEST card `score_i = margin_top1_top2_before` if issued, else `-inf` (never `-1.0`, never fitted, no sign flip). Sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q = first K`. Criterion 2 passes iff all K selected are issued AND `|Q ∩ L3+^pool|/K >= 0.80`. No top-up/replacement/alternative policy. Unit tests: issued score (even 0.0) ranks above every unissued `-inf`; `|Q ∩ A| < K` forces criterion-2 failure.

### 3.3 Criteria, decision, analysis (frozen)

- **Criterion 1 (primary):** `L3+^pool count / n >= 0.30` AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20` (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`) using actual `n`; report Wilson 95% CI.
- **Criterion 2 (co-primary):** fixed policy top `K = ceil(0.25 n)` selects all K issued (coverage `K/n >= 0.25`) AND `L3+^pool` precision `>= 0.80`.
- **Decision:** `PASS` = criterion 1 AND criterion 2; `PARTIAL` = criterion 1 only; `FAIL` = otherwise; `ABORT` (burned, 0 cards evaluated) = `<5` available/sampled windows/class, subject overlap, `<8` eligible pooled donors or `<2` donor subjects, SHA/guard/lock violation, tag/loader failure in TEST, or execution failure before all TEST cases scored. No retry with altered settings.
- **Subject-clustered uncertainty (descriptive):** resample TEST subjects (6 clusters) with replacement 10,000 times, seed `2026122630`; pool sampled cases from selected subjects (duplicates retained), compute `L3+^pool` rate and policy precision; report point estimate, percentile 95% CI, per-subject window/issued/L3+ counts, leave-one-subject-out range, and ICC. Also report per-class, per-version, prediction-correctness breakdowns, failure reasons/levels, mask lengths, issued/transport/specificity fractions. Exact binomial is anti-conservative under clustering; decision remains on pre-registered criteria.

### 3.4 Baselines, controls, evidence levels

- **Descriptive baselines (not gating):** old 2/2 held-out transport `L3+` on the same TEST cards; random top-25% control (10,000 random subsets of size K from all cases, seed `2026122627`, report precision distribution); random top-25% among issued; all-issued `L3+^pool` rate; chance accuracy 0.50; label-permutation fit control; random-interval specificity rate (`<=0.10` positive control). Binary wrong-class specificity control is vacuous (disclosed). Gate-conditioned `W` top-25% is not substituted; report only as exploratory if at all.
- **Positive/negative guards:** synthetic fixtures for split hash/reproducibility, subject-disjoint assertions, `-inf` ordering/coverage failure, >=2 donor-subject enforcement, tag boundary parsing, baseline/rest/task mapping, S02 truncation, flatline/non-finite exclusion, and TEST-path rejection pre-lock; a synthetic pooled-gate fixture with deterministic 4/8 vs 3/8 flips verifies wrapper counting and `L3+^pool` definition. No real TEST data in fixtures; all guard tests pass before lock.
- **Evidence levels:** synthetic fixture ≠ in-distribution val (same dataset, val subjects) ≠ subject-disjoint TEST (same dataset, unseen subjects) ≠ prospective deployment/clinical use. Only frozen TEST supports an external confirmation claim; val and all post-TEST analyses are not confirmatory. Public labels/metadata are visible; confirmatory integrity rests on pre-lock signal blindness, frozen code, lock hashes, and one-shot scoring.

## 4. Execution, download/compute budget, SHA-lock, no tuning

**Sequence.** (1) Human approves DRAFT, resolves tag-format blocker at TRAIN-only preflight, confirms exclusions/caps/G2; (2) Data Steward verifies top-level metadata hashes, creates `config_locked.json` + `.sha256` and lock manifest; (3) preflight downloads only fit/donor/val EDA+tags files (29 subjects x 2 files; verify SHA against `SHA256SUMS.txt`), verifies tags/EDA format, builds windows, fits model on fit, builds donor bank, runs val gate + controls, writes report; (4) Reviewer/Hookkeeper verify no TEST file/path touched, guard tests pass, explainer unchanged; (5) only if val gate PASS, commit protocol/runner/wrapper/config/model/donor/val artifacts, write burn manifest, append burn-log row to `artifacts/burned_tests.md` before TEST; (6) one-shot TEST downloads only the 6 TEST subjects' EDA+tags files, verifies SHA, scores all cards, writes `test_report.json` with decision/criteria/bootstrap/breakdowns; (7) no retry, no tuning.

**Download/compute.** Preflight: 29 fit/donor/val subjects x (EDA+tags) ≈58 small CSV files (EDA 4 Hz ~ a few thousand samples each; expected <15 MB total; actual bytes recorded); model fit <=300 windows; val <=70 cards. TEST: 6 subjects x 2 files (<3 MB expected), <=100 cards. Expect <1–2 CPU-hours, <4 GB RAM, no GPU, no aeon. Budget cap: 4 CPU-hours; abort and report if exceeded without partial substitution. Network failure: retry with backoff; if URL/file set/hash changes, STOP and report blocker, no alternate source/dataset.

**SHA-lock checklist (all before any TEST read).** This `PROTOCOL_DRAFT.md` (final frozen copy); runner/loader/wrapper/guard tests; `beaconxai/explainer.py`; copied `FeatureExtraTrees` adapter; frozen config JSON; top-level metadata files + `SHA256SUMS.txt`; split fingerprints + salt; manifest of fit/donor/val EDA/tags paths + SHA; model pickle; donor arrays + donor subject-code mapping; val report; policy rule constant (no fitted artifact); burn manifest; git clean commit. Record TEST file SHA after lock only (from downloaded bytes). Burn row in `artifacts/burned_tests.md`; Data Steward/Librarian update STATE/CLAIMS/SOURCES after human-approved steps.

**No-tuning rule.** After first TEST read, no change to label map, exclusions, split, EDA channel, T, normalization, caps, seeds, model, features, config, gate m/k/subject rule, policy, thresholds, criteria, or decision. Post-TEST analyses are exploratory on burned data and cannot support confirmatory claims.

## 5. Risks, counterexamples, honest prior, novelty

**Risks / what can go wrong.**

1. **Tags blocker (highest pre-lock risk).** `tags.csv` structure/segment names are unverified; if the cleaned tags use labeled segments or a different mark count/convention, the parser must be amended before lock with TEST unread, or the protocol stops.
2. **Slow EDA dynamics and short task segments.** T=80 = 20 s; Real Opinion/Opposite Opinion/Subtract are 30 s each, yielding at most 1 window each; Stroop/TMCT durations unknown; baseline ~9 windows/subject. Some TEST subjects may contribute few stress windows; if `<5/class` or donor pool `<10`/`<2 subjects`, abort. Actual `n` may be <100.
3. **EDA response lag and timing error.** Button-press/tag latency and EDA response lag blur the first window of a segment; no edge trimming is applied (pre-registered). This adds label noise near boundaries and can lower `L3+^pool`; it is not tuned away post hoc.
4. **Per-record z-score limitations.** Removes absolute between-subject scale (good for subject-disjoint generalisation) but uses the whole record's mean/std (label-blind transductive within-record scaling) and does not remove subject-specific baseline/task ordering; residual subject effects remain. Per-window z-score is forbidden because it erases amplitude contrast.
5. **Classifier capacity on 12 generic features.** `extra_trees_current12` on 20 s per-record z-scored EDA may have only moderate val accuracy (G1 >=0.75 may fail); EDA is noisy and motion-sensitive; preflight stop is an expected outcome.
6. **Margin direction and policy.** High margin means confidence in the predicted class, so flipping to the opposite target may be harder; fixed descending-margin policy can fail criterion 2 while criterion 1 passes. No sign flip or retune allowed.
7. **Clustering / few subjects.** TEST has 6 subjects (max 50 baseline windows; 6 clusters); hits may concentrate in <=2 subjects; exact binomial assumes independence and is anti-conservative; subject-clustered CI will be wide/descriptive. Report per-subject shares; no subject-generalisation claim if concentrated.
8. **Data constraints.** `S02` truncation interpretation (line numbers include header rows) may fail preflight; `f14` excluded (one fewer fit/V2 subject); `f07` only EDA valid; other hidden connection losses may reduce windows. All exclusions counted; no silent imputation.
9. **Gate/policy lineage.** `m=8,k=4` selected on PTB-XL fold 9; fixed policy failed CinC at 66% and PTB-XL due bug; design optimism remains. This is not an independent gate development test.
10. **Label contrast.** Baseline vs collapsed stress tasks is an experimental state contrast, not clinical stress diagnosis; V1 has Stroop while V2 does not (balanced split; disclosed); rest segments excluded, so results do not apply to rest/recovery detection.

**Honest prior.** Val no-burn gate is a major bottleneck: P(gate PASS) ≈ 0.25–0.40 (mainly G1/G2 on EDA with generic 12 features, 4 val subjects, n<=70). Conditional on gate PASS: P(criterion 1) ≈ 0.35–0.50 (pooled gate passed criterion 1 on two ECG external tests at ~52%, but EDA is a new modality and slow task response may weaken cards); P(criterion 2) ≈ 0.15–0.25 (fixed `-inf` rule reached 66% on CinC vs >=80%; no external pass yet); P(PASS both) ≈ 0.08–0.15; overall positive probability ≈ 0.02–0.06. A negative/no-burn backstop is a legitimate and likely result.

**What is NOT novelty.** The wearable-device-dataset itself (established PhysioNet 2025 release); EDA preprocessing/window choice; subject-hash split; 12-feature ExtraTrees; pooled donor m=8/k=4; fixed gate-blind margin policy; subject-clustered bootstrap; another external test. At most, this is a **first frozen subject-disjoint external confirmation of pooled-transport v2 plus the fixed `-inf` margin policy on an unburned wearable EDA stress cohort**, with an honest negative/partial/PASS outcome and explicit limitations (single slow channel, experimental-state labels, V1/V2 collapse, small subject count).

## 6. Human decisions / data needed before lock

1. Approve this DRAFT; confirm split salt `2026122601:wearable_stress:`, V1/V2 stratification, `f14` exclusion, `S02` line-6195 truncation (fallback exclude S02 pre-lock), and `f07` EDA retention.
2. Approve **per-file** pre-lock download of fit/donor/val `EDA.csv`+`tags.csv` only (29 subjects; no zip, no BVP/ACC/HR/IBI/TEMP, no TEST file) and TEST download only after lock; confirm ODC-BY attribution.
3. Resolve the **tags format blocker** from TRAIN-only preflight (fit/donor/val only) before lock; if different from §2.3 forms, amend pre-lock with TEST unread or STOP.
4. Confirm EDA-only channel (not BVP), T=80=20 s, per-record z-score (no per-window z-score), standard T=80 card config, and `extra_trees_current12`.
5. Confirm caps (fit 150/class, donor 50/class, val 35/class, TEST 50/class), seeds, donor >=2-subject rule, and val no-burn gate thresholds G1–G5 (G2 default 0.35; amend before lock if 0.30 preferred).
6. Name Data Steward for `config_locked.json`+SHA, Reviewer for independent leakage/guard check, Hookkeeper for guard tests; authorize one-shot TEST open and burn-log row only after val gate PASS; confirm no retry and no tuning; accept subject-level (not clinical/deployment) evidence and the negative/no-burn backstop.
