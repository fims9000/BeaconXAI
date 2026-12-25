# DRAFT pre-registration: UCI 245 Daphnet Freezing of Gait external confirmation of pooled-transport v2 (m=8, k=4) + fixed pre-edit margin policy

**AMENDMENT 1 (pre-lock, pre-TEST, 2026-12-26):** see `PROTOCOL_AMENDMENT_1.md` in this directory. Because the initial TRAIN-only preflight aborted when donor subjects S04/S10 showed zero freeze (code 2) samples (dataset documentation: users 4 and 10 did not show any freeze), Amendment 1 excludes S04/S10 from all arms, keeps TEST `{S01,S09}` unchanged and unread, and fixes the remaining split deterministically by sorted subject ID: fit `{S02,S03}`, donor `{S05,S06}`, val `{S07,S08}`. All preprocessing/model/pooled gate v2/fixed policy/criteria remain unchanged. The original text below is retained for audit; §2.2 split is superseded by Amendment 1.

**Status: DRAFT (as amended by Amendment 1) — not frozen, not locked; no TEST opened.**
Initial TRAIN-only preflight (original split) aborted due to donor freeze scarcity; see `artifacts/external_daphnet_2026_12_26/initial_split_ABORT_archive/`. Only fit/donor/val records of Amendment 1 are read; TEST records remain unopened.
Only the public UCI dataset page, UCI metadata API, and the public file-name listing were read while preparing this file. The zip was not downloaded; no raw `.txt` record, annotation row, or TEST-subject file was opened. No `aeon`. No other repository file was edited; this is not a commit and does not authorize a TEST open.

- **Dataset:** UCI Machine Learning Repository id **245**, "Daphnet Freezing of Gait" (donated 2013-03-06). Public page: `https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait`.
- **DOI / license:** DOI **10.24432/C56K78**; **CC BY 4.0** (attribution required). Cite Roggen, Plotnik & Hausdorff (2010).
- **Planned artifact directory (this directory):** `artifacts/external_daphnet_protocol_2026_12_26/`.
- **Prepared:** 2026-12-25. **Planned one-shot TEST row date:** set by human after lock; do not open TEST before lock.
- **Repo status:** **unburned** — 0 hits for Daphnet / id 245 / DOI 10.24432/C56K78 / "freezing of gait" in `artifacts/burned_tests.md`, protocols, reports, or `.research/` except metadata scout `EXTERNAL_DATA_SCOUT_6.md`.

## 0. Honest disclosure and bottom line (read first)

1. **New dataset / new task, same wearable-accelerometry family.** Daphnet is a different cohort (10 PD patients, lab gait/ADL tasks) and a different target (freezing of gait, FoG) from ECG datasets, but it is **not a new sensor modality**: chest/wrist accelerometry external attempts already exist and failed their gates (UCI 287 TEST FAIL; UCI 313/481 gate fail; UCI HAPT is a UCI HAR re-release). Any claim is task-level, not new-modality evidence.
2. **New gate version, not original BEACON L3+.** Transport uses `pooled_transport_m8_k4_v2`: pass iff at least **4 of 8** held-out target-class donor windows from **at least 2 distinct donor records** flip to the target. The endpoint is always **`L3+^pool`**, never original `L3+`.
3. **Gate and policy were selected on prior data.** `m=8, k=4` was selected on PTB-XL fold 9; the fixed pre-edit margin policy (`margin_top1_top2_before` descending, unissued `-inf`, top `ceil(25%)`) was tested on burned PTB-XL fold 10 (criterion 1 PASS 52.5%, criterion 2 FAIL 6.0% due to an unissued `-1.0` bug), burned CinC 2017 (criterion 1 PASS 51.5%, criterion 2 FAIL 66.0% vs ≥80%), and tremordb (preflight no-burn gate FAIL, TEST unread). Daphnet is a fresh-dataset test of an already-selected design, not a new gate search. No Daphnet signal/class count is used to choose m/k, features, policy, channel, or thresholds.
4. **Labels: freeze vs non-freeze, NOT freeze vs matched walking.** The UCI metadata defines annotation `0` = not part of experiment, `1` = experiment, **no freeze (can be any of stand, walk, turn)**, `2` = freeze. Therefore class 0 is a **heterogeneous no-freeze** class (stand/walk/turn), not pure walking. There is no separate transition or "other" code; code `0` is excluded, and mixed windows are excluded by the pre-registered majority rule. This limits the interpretation: the binary contrast is `freeze` vs `no-freeze`, and class-1 composition may vary by subject/record.
5. **Rare, uneven freeze labels and only 10 subjects.** Freeze (`2`) is a minority class; per-subject/record freeze counts are unknown pre-load. The label-blind split gives **2 TEST subjects (3 records)** and **2 donor subjects (2 records)**. If an arm lacks `<5` windows/class, the donor bank lacks `<10` target-class windows/class or cannot span ≥2 donor records, or donor/TEST freeze counts are small, the protocol aborts or loses power. No re-split after seeing counts.
6. **64 Hz is literature, not on the UCI page.** The page gives time in ms and says nothing about sampling frequency; 64 Hz comes from the dataset paper (Bachlin et al. 2010). The loader verifies the time column at preflight; if median Δt ≠ 15.625 ms, STOP (no resampling; T=128 would not be 2 s).
7. **No official split.** No subject-disjoint split is provided; ours is built here, label-blind, from subject IDs only. Public labels are in the per-sample annotation column, which is visible in metadata; signal/annotation rows were not read while drafting. Confirmatory integrity rests on signal blindness before SHA lock, frozen code, and one-shot scoring.
8. **Public metadata facts verified 2026-12-25.** 10 subjects (`S01`–`S10`), 17 data files listed (`S01R01,R02; S02R01,R02; S03R01,R02,R03; S04R01; S05R01,R02; S06R01,R02; S07R01,R02; S08R01; S09R01; S10R01`), **9 accelerometer channels** (ankle/thigh/trunk × forward/vertical/lateral, mg) + time (ms) + annotation = 11 columns, 237 instances (page), 20.5 MB zip. Public dataset page lists annotation meanings 0/1/2 as above.

## 1. PLAN

### 1.1 Narrow question, unit, target quantities, reason

**Question.** On a frozen subject-disjoint external split of UCI 245 Daphnet (binary **freeze** vs **non-freeze**; annotation `0` excluded; single derived ankle-vertical acceleration channel; T=128 at 64 Hz = 2.0 s), do standard BEACON cards with pooled-transport v2 (`m=8, k=4`, ≥2 donor records) reach:

1. **Criterion 1 (absolute validity):** `L3+^pool ≥ 30%` of sampled TEST cases with one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed gate-blind policy — rank **issued** cases by pre-edit `margin_top1_top2_before` descending, score **unissued = `-inf`**, select top `ceil(0.25 n)` — reaches `L3+^pool` precision `≥ 80%` at coverage `≥ 25%`.

**Unit of analysis.** One non-overlapping 128-sample window (`T=128`, 2.0 s at 64 Hz) of the derived single channel, z-scored per record, is one **case/card**. The **subject** is the cluster/sampling unit; the **record** is the file unit. Every window inherits its majority annotation label. Subject-disjointness is asserted by subject ID.

**Target quantities.** `θ = P(L3+^pool)` over sampled TEST cases; `π = P(L3+^pool | Q)` where `Q` is the fixed-policy selected set of size `K = ceil(0.25 n)`; coverage `= |Q ∩ issued| / n`. Also report issued fraction, pooled transport among issued, specificity among issued, per-class and per-subject/record breakdowns, failure reasons, distinct donor records per card, and cluster bootstrap.

**Practical/theoretical reason.** The remaining Q1 gap is criterion 2 (selective ≥80% at ≥25% coverage) with the pooled-transport v2 gate and corrected fixed margin policy: no clean external gate-blind run has met it (PTB-XL 6% bug, CinC 66%, UCI 287 40%, tremordb/UCI 481 failed no-burn gates). Daphnet offers a fresh unburned cohort with a strong local high-frequency leg-burst signature (FoG), 10 subjects for a real subject-disjoint split, and a binary task, but **rare/uneven freeze labels and only 2 TEST subjects** make it a high-variance, high-abort-risk external test.

### 1.2 Hypothesis, mechanism, alternatives, refutation

- **H1 (criterion 1).** `L3+^pool` rate ≥ 0.30 AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20`.
  *Mechanism:* FoG manifests as high-frequency (≈3–8 Hz) shank oscillation bursts distinguishable from non-freeze windows; short local masks (5–24 samples = 78–375 ms) spliced from target-class donor windows can flip the target on a majority of 8 held-out donors and stay specific.
  *Falsified by:* rate `< 0.30`, or exact binomial `p ≥ 0.05`; descriptively, if failures are dominated by `transport_failed`/`non_specific`, or if >50% of `L3+^pool` hits come from ≤2 TEST subjects (here the whole TEST arm is 2 subjects, so per-subject concentration is reported, not rescued).
- **H2 (criterion 2).** Fixed `margin_top1_top2_before` ranking of issued cases gives precision ≥ 0.80 at coverage ≥ 0.25.
  *Mechanism:* larger pre-edit top1–top2 margin marks a clearer class-specific pattern, so a successful opposite-class edit is more likely to be specific and transportable; margin is available before card verification and uses no gate outcome.
  *Alternative:* high margin means confidence in the **predicted** class, so flipping to the opposite target may be **harder**; margin could anti-correlate with transport (consistent with CinC 66%).
  *Falsified by:* fewer than `K` selected cases issued (coverage < 0.25), or `hits/K < 0.80`, or random top-25% selection matching/exceeding the policy (descriptive).

**Alternative explanations / threats:** (a) label heterogeneity — class 0 includes standing/turning, so separation may partly encode posture/task rather than walking-vs-freeze; (b) freeze prevalence is high because the lab protocol emphasized eliciting freezes, not daily-life prevalence; (c) windows from the same subject/record are strongly correlated and 2 TEST subjects is a tiny effective n; (d) rare freeze labels can concentrate in one TEST subject/donor record, or make TEST infeasible; (e) short masks (78–375 ms) may be shorter than a 3–8 Hz cycle or too short to flip a global 2 s-window ET feature vector; (f) single-axis choice and per-record z-score discard absolute amplitude/orientation; (g) public labels, gate/policy selected on prior datasets -> design optimism; (h) leakage/split/selector error (guarded by salt, hash fingerprints, assertions); (i) `L3+^pool` is a gate-derived label, not a causal/clinical claim.

### 1.3 Requirements / Assumptions / Facts

**Requirements.**
- **R1.** Freeze before any TEST signal read: dataset zip hash, label mapping, channel, T, segmentation/windowing, z-score, subject split, caps/seeds, model, `BeaconConfig`, pooled wrapper, fixed policy, no-burn gate, TEST criteria, decision rule, SHA-lock manifest.
- **R2.** TEST-subject raw files (`S01`, `S09`, 3 records) are never opened, read, listed by content, or summarized before SHA lock. Preflight opens only fit/donor/val records (14 records). Listing public file names is allowed (public metadata).
- **R3.** Fit/donor/val/TEST subjects are disjoint by construction and asserted after loading. Fit only fits model; donor only builds donor bank; val only runs no-burn gate; TEST is one-shot.
- **R4.** Explicit `target = 1 - pred`; `explain_best_target` forbidden. Fixed policy is strictly pre-edit and gate-blind; unissued cases rank after all issued cases (`-inf`, never `-1.0`).
- **R5.** One-shot TEST: any open of a TEST raw file burns TEST permanently; no retry, no re-split, no threshold/policy/m/k/feature/channel change after first TEST read.
- **R6.** No `aeon`; no alternative channel/magnitude; no fallback dataset; no silent remapping.

**Assumptions.**
- **A1.** Each record is whitespace-separated 11 columns: time (ms), 9 accelerometer channels (mg) in the UCI order ankle-forward, ankle-vertical, ankle-lateral, thigh-forward, thigh-vertical, thigh-lateral, trunk-forward, trunk-vertical, trunk-lateral, annotation (0/1/2). 64 Hz; actual columns/rate/annotation values verified at preflight; mismatch STOP (no silent transpose/remap beyond documented parsing).
- **A2.** Annotation is per-sample; code `0` = not part of experiment, `1` = experiment no freeze (stand/walk/turn), `2` = freeze. Actual per-subject/per-record class availability and counts unknown before preflight; if any arm lacks `<5` available/sampled windows/class, abort (TEST: burned, 0 cards).
- **A3.** The ankle-vertical channel captures the freeze-related high-frequency shank oscillation; per-record z-score removes sensor offset/subject gain while preserving within-record relative burst amplitude. Absolute between-record amplitude is discarded (disclosed), not recovered.
- **A4.** Non-overlapping aligned `T=128` windows are a deliberate pre-specified design, not a reproduction of overlapping-window literature baselines; 2 s at 64 Hz and annotation-majority purity are fixed before signal access.
- **A5.** Exact binomial treats cases as independent; multiple windows per subject/record violate independence, so p-values are anti-conservative. Cluster bootstrap and per-subject/record breakdown are reported; decision stays on the frozen criteria.
- **A6.** Public UCI metadata are accurate; sampling rate is taken from the dataset paper and must be verified from the time column. Class counts/cap feasibility are assumptions, not facts.

**Facts.**
- **F1 (source).** UCI 245 metadata verified via public page/API 2026-12-25: 10 subjects, 237 instances, 9 accelerometer channels + time + annotation, annotation definitions 0/1/2, CC BY 4.0, DOI 10.24432/C56K78; public file listing has 17 `.txt` data files (names in §2.2). Zip URL `https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip` HEAD 200 on 2026-12-25 (size not returned; page reports 20.5 MB); not downloaded.
- **F2 (sampling).** 64 Hz is reported in the dataset literature (Bachlin et al. 2010), not on the UCI page; the time column is the preflight check.
- **F3 (repo).** Daphnet unburned (0 hits); not in prior protocols/reports; 2026-12-22 TEST audit does not list it.
- **F4 (prior gate results).** PTB-XL fold 10: `L3+^pool 105/200=52.5%` (criterion 1 PASS), issued 153/200, pooled transport 120/153, specificity 138/153; criterion 2 FAIL 3/50=6.0% (`-1.0` unissued bug). CinC 2017: criterion 1 `103/200=51.5%` PASS, criterion 2 `33/50=66.0%` FAIL. UCI 287: FAIL (L3+ 42/200=21.0%, selective 20/50=40.0%). tremordb: TRAIN preflight gate FAIL (G1 val acc 0.68; G4 specificity 0.8026; G2/G3 passed). UCI 481: preflight gate FAIL, TEST unread.
- **F5 (model/config).** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on 12 `time_series_window_features(x, n_fft_bands=4)` features (mean, std, min, max, rms, mean-abs-diff, q25, q75, 4 log1p FFT-band powers). Standard frozen `BeaconConfig` defaults (below). `PooledTransportExplainer` wrapper byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py`, SHA-256 `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`; `beaconxai/explainer.py` unchanged.
- **F6 (known vs to verify).** Known from artifacts: model/feature adapter, card config, gate v2 wrapper, fixed policy, criteria, previous external outcomes, UCI metadata. To verify at preflight (fit/donor/val only): actual column layout/separator, 64 Hz from time deltas, annotation values {0,1,2}, per-record signal length, non-finite/flatline counts, class counts, donor bank ≥10 target-class windows/class and ≥2 records, fit/donor/val gate feasibility, file set equals the 17 listed names. TEST is verified only after lock.

### 1.4 Mathematical object (maps directly to loader/cards; no decorative formulas)

- Subjects `S = {S01,...,S10}`, split `S = S_fit ⊔ S_donor ⊔ S_val ⊔ S_test` (§2.2); records `R_s` (17 files total). For record `r`, time `τ_r ∈ R^{L_r}` (ms), raw channel `u_r ∈ R^{L_r}` (mg, col index 2 = ankle vertical), annotation `a_r ∈ {0,1,2}^{L_r}`, `r ∈ R`.
- Time verification: `Δt = diff(τ_r)`; require `|median(Δt) - 15.625| ≤ 0.5 ms` and `<1%` of `|Δt - median(Δt)| > 1 ms`; else STOP. Segments split where `Δt > 50 ms`; windowing restarts per segment. Record z-score `z_r(t) = (u_r(t) - mean_r) / max(std_pop_r, 1e-8)` over all finite samples of the record; if `std_pop_r ≤ 1e-12`, exclude the record and count it. Per-record (not per-window) scaling keeps within-record amplitude contrast.
- For each segment of length `L`, non-overlapping windows `W_{r,k}(t) = z_r(seg_start + 128k + t)`, `t = 0..127`, `k = 0..floor(L/128)-1`. Count annotations in the window: `c_j = #{t : a_r(...) = j}`, `j ∈ {0,1,2}`, `c_0 + c_1 + c_2 = 128`.
  - Keep as **freeze** (`y=1`) iff `c_0 = 0` and `c_2 ≥ ceil(0.80·128) = 103`;
  - Keep as **non-freeze** (`y=0`) iff `c_0 = 0` and `c_1 ≥ 103`;
  - Otherwise discard (any code-0 sample, or mixed/transition window with dominant fraction <80%). Remainder after the last full block dropped. Exclude non-finite or flatline windows (`std_pop(W) ≤ 1e-12`). Every kept window has shape `[128, 1]`; keep `(subject_id, record_id, window_start, y)`. Record every exclusion count.
- The 80% majority (not >50%) is intentional label-purity: a 64/64 split is ambiguous and transitions are excluded. Report all-window and pure-window (`c_1=128` or `c_2=128`) counts descriptively; only the frozen rule gates.
- Arm pools: all eligible windows in the arm, sorted by `(subject_id, record_id, window_start)`, sampled without replacement per class `c ∈ {0,1}` with `numpy.random.default_rng(seed_base_arm + c)` up to cap; selected cases re-sorted by `(subject_id, record_id, window_start)` and indexed `case_index = 0..n_a-1`. Caps/seeds in §2.4. If any arm has `<5` available or sampled windows/class, abort.
- Model `f_θ : R^{128×1} → Δ_2`, trained only on fit windows. For case `i`: `p^(i) = f_θ(z_i)`, `pred_i = argmax p^(i)`, target `τ_i = 1 - pred_i`, pre-edit margin `M_i = p_(1) - p_(2)` (binary `= |2 p_1 - 1|`). Working donors `pool[:2]`; held-out pooled donors `pool[2:10]`, `m=8`, distinct donor records ≥2; flip `F_{i,j} = 1[argmax f_θ(splice(z_i, donor_j, I_i)) = τ_i]`, mask `I_i = [a, a+L)`, `L ∈ {5,7,9,12,16,20,24}`, `a ∈ {0..128-L}`; `T_i = 1[Σ_{j=1..8} F_{i,j} ≥ 4]`. `A_i` = issued; `S_i` = specificity calibrated (100 random same-length intervals, flip rate ≤ 0.10; binary wrong-class specificity group vacuous, disclosed). **`L_i = L3+^pool_i = A_i ∧ T_i ∧ S_i`.** Secondary `L4+^pool = L_i ∧ minimal ∧ seam_pass ∧ noise_stable`; `L5+^pool = L4+^pool ∧ delay_pass_unchanged`. Always report `L3+^pool`, never original BEACON `L3+`.
- Policy score: `score_i = M_i` if `A_i`, else `-∞`; sort all cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q = first K`. Coverage `= |Q ∩ A|/n`; since `K=ceil(0.25n)`, coverage ≥0.25 holds iff every selected case is issued. Precision `= |Q ∩ L|/K`; if `|Q ∩ A| < K`, criterion 2 fails (no top-up/replacement).
- Estimands: `θ = n^{-1} Σ_i L_i`; `π = |Q ∩ L|/K`. Exact binomial one-sided vs `p0=0.20`; Wilson 95% CI. At `n=60`: criterion 1 needs `k ≥ 18` (18/60=30.0%, exact p=0.0427); criterion 2 needs `K=15`, 15/15 issued, hits ≥12. At `n=50`, even 15/50=30.0% gives exact p=0.0607 (criterion 1 unattainable); at `n=45`, 14/45 gives p=0.0521. Actual `n` is reported; no sample inflation.

**Extremes/counterexamples.** If a record/subject has no eligible freeze windows, it contributes zero freeze cases; any arm `<5/class` aborts. If the record z-score std is zero, the record is excluded. If freeze windows come from only one donor record, pooled `m=8` across ≥2 records is impossible -> abort (never relax m/k or record rule). If issued `<K`, `-∞` cases enter `Q` and criterion 2 must fail. High margin may mark hard-to-flip cases, so H2 can fail even if H1 passes. A single TEST subject can dominate hits; report shares; exact binomial ignores clustering and is anti-conservative. If `n<55`, criterion 1 is practically unattainable; this is a pre-registered, disclosed power limitation, not a reason to change criteria post hoc.

## 2. Data, split, download, preprocessing

### 2.1 Source and files

- Public zip: `https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip` (UCI page reports 20.5 MB; HEAD 200 on 2026-12-25, size not returned; not downloaded). SHA-256 and byte size recorded at download; source change stops the protocol (no substitute).
- Data files (public page listing, under `dataset_fog_release/dataset/`): `S01R01.txt`, `S01R02.txt`, `S02R01.txt`, `S02R02.txt`, `S03R01.txt`, `S03R02.txt`, `S03R03.txt`, `S04R01.txt`, `S05R01.txt`, `S05R02.txt`, `S06R01.txt`, `S06R02.txt`, `S07R01.txt`, `S07R02.txt`, `S08R01.txt`, `S09R01.txt`, `S10R01.txt` (17 files). If the zip data-file set differs, STOP pre-lock after name listing only.
- Structural checks: numeric finite values; 11 columns per non-empty line; time/annotation ranges; annotation values subset of `{0,1,2}`; time-delta 64 Hz check; rows consistent with file listing. Exclusions counted, never hidden.
- **TEST blindness:** pre-lock preflight opens only the 14 fit/donor/val records (§2.2) and public metadata. TEST records (`S01R01`, `S01R02`, `S09R01`) are not downloaded, opened, or parsed until SHA lock + authorized burn manifest + burn-log row. Any pre-lock TEST access invalidates and burns.

### 2.2 Frozen subject-disjoint split (label-blind)

`key(s) = sha256(("2026122603:daphnet:" + s).encode()).hexdigest()`; `h(s) = int(key[:8], 16) % 100`; sort `s ∈ {S01,...,S10}` by `(h(s), s)` ascending; ranks 1–4 fit, 5–6 donor, 7–8 val, 9–10 TEST. Computed from subject IDs only; no labels/signals. No re-split.

| rank | subject | h |
|---:|---|---:|
| 1 | S02 | 17 |
| 2 | S03 | 19 |
| 3 | S08 | 38 |
| 4 | S06 | 45 |
| 5 | S10 | 61 |
| 6 | S04 | 74 |
| 7 | S05 | 82 |
| 8 | S07 | 83 |
| 9 | S09 | 84 |
| 10 | S01 | 92 |

| arm | subjects | records | subject fingerprint (sha256 of newline-joined sorted IDs) | record fingerprint |
|---|---|---|---|---|
| fit | S02, S03, S08, S06 | S02R01,R02; S03R01,R02,R03; S06R01,R02; S08R01 | `2f5d12d01d921cf628e1180a827a10577fd0e79cfb47cbb326d8a833179ae819` | `c2b52d9cb37e281eb451dc5d9f643d2ae43efc1b2c271aea72e241c8a30967bc` |
| donor | S10, S04 | S10R01; S04R01 | `63614271545d810a71c076090b89b05fb4079bf7ee0304b14e2d2061def51bf8` | `0962a7af623e8cb60114ca91bf2255bcbe61913ce8b72f4e3e0f51c3040e29fe` |
| val | S05, S07 | S05R01,R02; S07R01,R02 | `671b035784320a4a0c08e7cd4208d1721b559d6921f626ec088e0fae94ec8206` | `1dd9be6429371defcaa91f75a43b9ab1d3f276555e4795e6bcaf65bfbe0d84ed` |
| TEST | S09, S01 | S09R01; S01R01,R02 | `8fcb7c5a69873503e0eb9c392778bfacfd8476fc44110868aca88e9461937d5f` | `ba83a5ba16a8897892ee2c8e700aba3fea77c749fc9ef5f3d36274235eb6bdba` |

Assert pairwise disjoint subjects and records and that every loaded window's subject/record is in its arm. **No re-split.** Class counts are computed after assignment and reported per arm. TEST subjects are never opened before lock. Donor has exactly 2 records (`S04R01`, `S10R01`, one per donor subject), so the ≥2 donor-record rule requires both to supply eligible target-class windows; if not, abort.

### 2.3 Labels, windows, preprocessing (frozen)

- Class mapping from UCI annotation: `y=1` freeze = code `2`; `y=0` non-freeze = code `1`; code `0` excluded. **Disclosure:** code `1` is "experiment, no freeze (stand, walk, turn)", not matched walking; the task is freeze vs non-freeze.
- Windowing: segment at time gaps `>50 ms`; non-overlapping 128-sample blocks aligned to each segment start (`k = 0..floor(L/128)-1`); remainder dropped. Window label by pre-registered majority/overlap rule in §1.4: `c_0 = 0` and `max(c_1,c_2) ≥ 103`; else discard. Transition/mixed windows and any window touching code `0` are discarded (counts reported). No overlapping windows; no cross-segment windows.
- Channel: ankle vertical acceleration (column index 2 in 0-based 11-column layout; 3rd column; units mg). Justification: FoG is characterized by high-frequency shank/ankle oscillation, strongest on the ankle vertical axis, preserving sign/oscillatory structure; avoids mixing axes/gravity baseline via magnitude. No filtering, no smoothing, no gravity subtraction.
- Normalisation: per-record z-score `z = (u - mean_r)/max(std_pop_r, 1e-8)` over all finite samples of the chosen channel in the record, then window. No per-window z-score (would erase within-record burst amplitude). Exclude non-finite samples/windows and flatline windows after scaling (`std_pop ≤ 1e-12`); if record `std_pop ≤ 1e-12`, exclude the record. Disclose that absolute between-record amplitude is discarded.
- Input shape per case `[128, 1]`; T=128 = 2.0 s only after 64 Hz verification.

### 2.4 Arm sampling, caps, seeds

Pool all eligible windows per arm/class, sort by `(subject_id, record_id, window_start)`, sample without replacement with `numpy.random.default_rng(seed_base + c)`, re-sort selected cases and assign `case_index`. Caps: **fit 300/class, donor 60/class, val 60/class, TEST 30/class**. If fewer eligible than cap, use all; only `<5/class` aborts. Donor must have ≥10 target-class windows/class for m=8 (2 working + 8 pooled) and the donor bank must span both donor records; else abort. Expected TEST `n = 60` only if ≥30 freeze windows are available across `S01`/`S09`; actual `n` reported. Seeds: fit `2026122701+c`, donor `2026122702+c`, val `2026122703+c`, TEST `2026122704+c`; per-case card seed `2026122706 + case_index`; random-policy control `2026122707`; bootstrap `2026122710`; label-permutation `2026122711`.

### 2.5 Model, card config, pooled wrapper

- **Primary model:** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features). Fit only on `(X_fit, y_fit)`. No `logreg_flat` as primary; if reported, descriptive only.
- **Frozen `BeaconConfig` (standard defaults, no scaling/tuning):** `lengths=(5,7,9,12,16,20,24)`, `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `seed=20261219` (per-case overridden by `2026122706 + case_index`), `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `selector="ranked_cal"`, `candidate_selection="length_balanced"`. At T=128, lengths 5–24 = 78–375 ms and 24 < 0.35·128 = 44.8. Use explicit `explain(x, target=1-pred, source_id=ci)`; `explain_best_target` forbidden.
- **Donor bank:** ≤60/class donor windows with `donor_records = ["S04R01", "S10R01"]` (record IDs; coincide 1:1 with donor subjects in this split). `PooledTransportExplainer(model, X_donor, y_donor, donor_records=donor_record_ids, config=cfg, transport_m=8, transport_k=4)`, wrapper copied byte-identical from `artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py` and SHA-locked. Pooled held-out donors: first 8 target-class donors disjoint from the two working donors; if all 8 come from one donor record, replace the last with the nearest following eligible donor from the other donor record; if <8 eligible or <2 records, abort (never relax). Report distinct donor records per card.
- **Gate version:** `pooled_transport_m8_k4_v2`; `L3+^pool` as in §1.4; always label with `^pool`.

## 3. No-burn gate, fixed policy, criteria, analysis

### 3.1 No-burn gate on TRAIN val (all required; TEST remains unread)

Using val subjects (S05, S07; 4 records; ≤60/class, expected n≤120), all cards:
- **G1** val accuracy ≥ 0.75.
- **G2** val `L3+^pool` rate ≥ 0.35 (0.30 boundary reported descriptively, not gating; changing requires pre-lock amendment).
- **G3** pooled transport among issued ≥ 0.50.
- **G4** specificity calibrated among issued ≥ 0.85.
- **G5** issued count ≥ 20 and issued fraction ≥ 0.50.
Any fail → **STOP**, TRAIN-only report, TEST unread, no re-split/retune. Val top-25% fixed-margin precision is descriptive only; not used for policy fitting.

### 3.2 Fixed pre-edit margin policy (criterion 2; no fitting)

For each card `score_i = margin_top1_top2_before` if issued, else `-inf` (never `-1.0`, never fitted). Sort all TEST cases by `(score_i desc, case_index asc)`; `K = ceil(0.25 n)`; `Q = first K`. Criterion 2 passes iff all K selected cases are issued AND `|Q ∩ L3+^pool|/K ≥ 0.80`. At `n=60`, `K=15`, need 15/15 issued and ≥12 hits. No top-up/replacement; no sign flip; no alternative policy. Unit tests: any issued score (even 0.0) ranks above every unissued `-inf`; `|Q ∩ A| < K` forces criterion-2 failure.

### 3.3 Co-primary TEST criteria and decision

1. **Criterion 1 (absolute):** `k/n ≥ 0.30` AND one-sided exact binomial `p < 0.05` vs `p0 = 0.20` (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`); report Wilson 95% CI.
2. **Criterion 2 (selective):** all `K = ceil(0.25 n)` selected cases issued AND precision `hits/K ≥ 0.80`; report Wilson 95% CI and selected breakdown.

**Decision.** `PASS` = criterion 1 AND criterion 2; `PARTIAL` = criterion 1 only; `FAIL` = otherwise; `ABORT` (burned, 0 cards) = `<5` available/sampled TEST windows/class, any subject/record overlap, SHA/lock/guard violation, or source/wrapper/execution failure before all TEST cases are scored. No alternative endpoint/threshold/policy/m/k/re-split may rescue a failure. No retry. Any pre-lock TEST access burns.

### 3.4 Baselines, controls, clustering, evidence levels

- **Descriptive baselines:** old 2/2 held-out transport `L3+` on the same TEST cards; random top-25% control (10,000 draws, seed `2026122707`; random subset of all cases) with hits/K distribution; chance accuracy 0.50 (balanced caps); label-permutation fit control (seed `2026122711`; permute fit labels, retrain, val accuracy expected ~0.50); random-interval specificity positive control (flip rate ≤0.10). Binary makes wrong-class specificity control vacuous (disclosed). Gate-conditioned `W` top-25% is not a substitute; report only exploratory.
- **Positive/negative guards:** synthetic fixtures for hash split/reproducibility, subject/record-disjoint assertions, `-inf` ordering and coverage failure, ≥2 donor-record enforcement, flatline/non-finite exclusion, majority/annotation exclusion, and TEST-path rejection pre-lock. No real TEST data in fixtures.
- **Clustered uncertainty:** subject-clustered bootstrap over the 2 TEST subjects (10,000 resamples, seed `2026122710`) is extremely coarse (only 3 distinct resample patterns); also report record-clustered bootstrap over the 3 TEST records (same seed; recompute `θ` and fixed-policy precision with `K=ceil(0.25 n_boot)`), per-subject/record counts, max subject share of hits, per-class breakdowns, failure reasons, distinct donor records per card. Exact binomial treats cases independent and is anti-conservative; decision stays on the frozen rule.
- **Fairness / leakage:** same preprocessing/model/config across arms; subjects/records disjoint; donors/val never fit; gate-blind policy uses pre-edit margin and issued only; no post-edit/gate feature; no TEST-derived choice; target uses working gate (disclosed; criterion 1 unaffected; criterion 2 does not use target/masks). Class-balanced caps mean TEST prevalence is not population prevalence; results are conditional on balanced sampling.
- **Evidence levels distinguished:** synthetic fixture < TRAIN fit/donor diagnostic < TRAIN val no-burn gate < frozen one-shot TEST < deployment. This protocol can reach only frozen TEST with 2 subjects; clinical/daily-life utility is out of scope.

## 4. Execution, budget, SHA-lock, no-tuning

**Sequence.** (1) Human approves DRAFT; (2) Data Steward downloads zip, records SHA/size, verifies file layout and 17-file set from names/metadata; creates `config_locked.json` + SHA; (3) preflight opens only fit/donor/val records, verifies 64 Hz/columns/annotations, builds windows, fits model, builds donor bank, runs val gate/controls, writes report; (4) Reviewer/Hookkeeper verify no TEST file/path was touched and guard tests pass; (5) only if gate PASS, commit protocol/runner/wrapper/config/model/donor/val artifacts, write burn manifest, append burn-log row before TEST; (6) one-shot TEST opens only 3 TEST records, scores all, writes `test_report.json` with decision/criteria/bootstrap/breakdowns; (7) no retry.

**Download/compute estimate.** One UCI zip ≈20.5 MB (page; actual bytes recorded). Preflight: 14 fit/donor/val text records; fit ≤600, donor ≤120, val ≤120 windows (expected). TEST: 3 records, ≤60 cards. Prior external runs of 60–200 cards took seconds to ~10 min; expect <1 CPU-hour total, <2 GB RAM, no GPU, no `aeon`. Budget cap 3 CPU-hours; abort and report if exceeded, no partial substitution.

**SHA-lock checklist (pre-TEST).** Lock hashes of: this protocol; subject/record split manifest; zip file; loader/runner/wrapper/guard tests; `beaconxai/explainer.py`; model + donor arrays/record IDs; val report; policy rule constants; preflight report; burn manifest; clean git commit. `LOCK_MANIFEST.json` + `BURN_MANIFEST.json`; burn row in `artifacts/burned_tests.md`; Data Steward/Librarian update config/STATE/CLAIMS/SOURCES after human-approved steps. **No TEST content pre-lock.**

**No-tuning rule.** After first TEST read, no change to dataset/labels/channel, z-score, segmentation/window/majority rule, split, caps, seeds, model, features, `BeaconConfig`, gate m/k/record rule, policy, thresholds, criteria, or decision. Post-TEST analyses are exploratory on burned data and cannot support confirmatory claims.

## 5. Risks, counterexamples, honest prior, novelty

**Main risks / what can go wrong.**
1. **Rare/uneven freeze labels (dominant risk).** Freeze is a minority class; with a label-blind split, `S01`/`S09` may yield `<5` freeze windows (abort), or `<30` (n<60 and criterion 1 nearly unattainable; n=50 with 15/50 gives p=0.061). Donor `S04R01`/`S10R01` must each supply freeze windows to satisfy both the ≥10/class bank and ≥2-record pooled rule. Preflight can check fit/donor/val only; TEST counts are unknown until one-shot. No re-split after counts; a no-burn/abort outcome is valid and likely enough that this should be weighed before lock.
2. **Label heterogeneity.** Class 0 (`code 1`, no freeze) includes stand, walk, turn; not matched walking. The model may exploit posture/task differences (e.g., standing) and class-0 composition may vary by subject/record; a PASS does not establish walking-vs-freeze specificity.
3. **Short masks vs burst structure.** `lengths=(5,...,24)` = 78–375 ms; a 78 ms mask is shorter than one 3–8 Hz cycle (125–333 ms); local masks may be too small to flip a global 2 s-window ET feature vector, or may flip only by removing an entire burst. G2/G3/G4 may fail despite strong val accuracy; no length scaling/tuning.
4. **Sampling-rate verification.** 64 Hz is not stated on the UCI page; if the time column is not 64 Hz (or has gaps/resolution changes), T=128 is not 2 s; STOP rather than resample.
5. **Single-axis and normalization choice.** "Ankle vertical" is vertical in the sensor frame, not world frame; sensor orientation/sign may differ across subjects. Per-record z-score discards between-record absolute amplitude (freeze bursts are larger, so relative amplitude within record survives). Magnitude/orientation-invariant alternative is not tested; disclose.
6. **Tiny TEST sample and boundary donor pool.** 2 TEST subjects / 3 records: hits can concentrate in one subject; subject bootstrap is coarse; exact binomial anti-conservative. Donor = 2 records (the minimum for ≥2 records), so pooled transport is effectively a 2-record consensus; report distinct donor records.
7. **Policy direction and prior failures.** High pre-edit margin may mark hard-to-flip cases; the fixed margin policy has never reached 80% on a clean external gate-blind run (CinC 66%, PTB-XL bug, UCI 287 40%). Criterion 2 may fail even if criterion 1 passes. No sign flip/tuning.
8. **Low power / multiplicity.** n=60 balanced (30/30) is small; if true rate 0.30, exact criterion 1 is on the knife-edge (18/60 p=0.0427); if 0.35, moderate power. Caps are class-balanced, not population prevalence. No optional stopping or inflation.
9. **Design optimism / family.** m/k selected on PTB-XL fold 9; policy fixed after PTB-XL/CinC; accelerometer-family external tests have failed; public labels visible. A PASS would be task-level external evidence, not a causal/clinical result.
10. **Logistics/format.** Zip layout, whitespace/columns, decimal format, row counts may differ; STOP on structural mismatch, no fallback. TEST records must stay untouched pre-lock.

**Honest prior.** `P(no-burn gate passes) ≈ 0.20–0.30`: G1 likely but not certain (heterogeneous class 0, 4 fit subjects; tremordb G1 0.68), G4/G2/G3 are the bottlenecks given short masks and prior specificity failures (tremordb G4 0.80). Conditional on gate pass, `P(criterion 1) ≈ 0.25–0.40` (low n, 2 subjects, possible freeze scarcity), `P(criterion 2) ≈ 0.10–0.20` (never met cleanly externally), so `P(PASS both) ≈ 0.02–0.06`. There is also a substantial `P(ABORT at preflight/TEST) ≈ 0.20–0.35` from donor/TEST freeze scarcity. A negative/no-burn/PARTIAL outcome is the most likely result and is a valid result.

**What is NOT novelty.** Daphnet itself, UCI 245, FoG detection, subject-hash split engineering, single-axis choice, windowing/majority labeling, per-record z-score, 12-feature ExtraTrees, pooled donor `m=8/k=4`, the fixed gate-blind margin policy, cluster bootstrap, or another external test. At most, this is a **first frozen subject-disjoint external confirmation attempt of the pooled-transport v2 gate plus the corrected fixed (`-inf`) margin policy on an unburned PD freezing-of-gait accelerometry cohort**, with explicit disclosure that class 0 is heterogeneous non-freeze, freeze labels are rare/uneven, TEST has only 2 subjects, and single-axis/per-record scaling choices discard absolute amplitude.

## 6. Human decisions / data needed before lock

1. **Approve candidate and split:** accept 10 subjects → fit 4 / donor 2 / val 2 / TEST 2 (salt `2026122603:daphnet:`; fit `{S02,S03,S06,S08}`, donor `{S04,S10}`, val `{S05,S07}`, TEST `{S01,S09}`), with the explicit risk that a label-blind split may abort on freeze scarcity and cannot be re-split. Confirm no re-split after class counts are seen.
2. **Approve label mapping and window rule:** `0` excluded, `1` = non-freeze (stand/walk/turn; **not** matched walking), `2` = freeze; non-overlapping 128-sample windows; keep if zero code-0 samples AND ≥103/128 of one code; exclude mixed/transition windows; report pure-window counts descriptively.
3. **Approve preprocessing:** ankle vertical acceleration (column index 2, mg), no filtering/smoothing, per-record z-score over all finite samples, 64 Hz verified from time column at preflight (STOP if mismatch), T=128 = 2 s; no magnitude alternative post hoc.
4. **Approve caps/seeds/model/config:** fit 300/class, donor 60/class, val 60/class, TEST 30/class; seeds in §2.4; `extra_trees_current12`; frozen `BeaconConfig` defaults; pooled wrapper SHA `adf0d5…`.
5. **Approve gates and criteria:** G1–G5 (G2 default 0.35; change to 0.30 only by pre-lock amendment), co-primary criteria (L3+^pool ≥30% exact p<0.05 vs 0.20; selective ≥80% at coverage ≥25%), fixed policy (`margin_top1_top2_before` desc, unissued `-inf`, K=ceil(25%)), abort rules (`<5/class`, donor `<10/class` or `<2` records, pooled `<8`/`<2` records), cluster bootstrap, no-tuning/no-retry.
6. **Authorize data/compute and roles:** Data Steward for zip SHA/lock and `config_locked.json`; preflight download/parse of fit/donor/val only; Reviewer/Hookkeeper leakage/guard checks; one-shot TEST download only after SHA lock + burn manifest + burn-log row; confirm CC BY 4.0 attribution/citation (Roggen, Plotnik & Hausdorff 2010); confirm no `aeon` and no TEST content pre-lock.
