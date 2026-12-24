# DRAFT pre-registration: PhysioNet/CinC Challenge 2017 single-lead ECG external confirmation of pooled-transport v2 (m=8, k=4) + fixed gate-blind margin policy

**Status:** **DRAFT — not frozen, not locked, no model fit, no signals downloaded or read.**
Only public metadata (`REFERENCE-v3.csv`, and two fit-arm `.hea` headers) were read while preparing this file. `TEST` signal files were never requested or opened. `training2017.zip` was not downloaded. No aeon. This file is not a commit and does not authorize a TEST open.

- **Dataset:** PhysioNet/Computing in Cardiology Challenge 2017, "AF Classification from a Short Single Lead ECG Recording", version 1.0.0 (DOI 10.13026/d3hm-sf11, ODC-BY 1.0), public training set: 8,528 labelled records, 300 Hz, 9–61 s, one ECG lead.
- **Status in repo:** **unburned** (0 hits for CinC/Challenge-2017 in `artifacts/burned_tests.md`; only background mentions in `.research/EXTERNAL_DATA_SCOUT*.md` and `IDEAS*.md`).
- **Planned artifact directory (this directory):** `artifacts/external_cinc2017_protocol_2026_12_26/`.
- **Prepared:** 2026-12-24. **Planned one-shot TEST row date:** to be set by human after lock; do not open TEST before lock.

## 0. Honest disclosure and relation to prior evidence (read first)

1. **New gate version, not original BEACON L3+.** This protocol uses `pooled_transport_m8_k4_v2`: transport passes iff at least 4 of 8 held-out target-class donors from **at least 2 donor records** flip to the target. The endpoint is always labelled **`L3+^pool`**, never original BEACON `L3+`.
2. **Gate was selected on prior data.** `m=8, k=4` was chosen in the exploratory PTB-XL fold-9 diagnostic, not on CinC data. CinC 2017 is therefore a fresh-dataset confirmation test of an already-selected design, not a new gate search. No CinC signal or threshold is used to choose m, k, features, or policy.
3. **Prior PTB-XL fold-10 result (burned).** Fold-10 one-shot TEST under this new gate gave `L3+^pool = 105/200 = 52.5%` (criterion 1 met, p=2.29e-24 vs p0=0.20), issued 153/200, pooled transport 120/153, specificity 138/153. Criterion 2 failed 3/50 = 6.0% because of a **policy scoring bug**: unissued cards were scored `-1.0`, above negative issued logits. This protocol fixes the policy to **unissued = `-inf`** and tests the fixed rule on a fresh unburned dataset. This is a design fix, not a retune of the PTB-XL result; PTB-XL fold 10 remains burned and is not reused.
4. **ECG family overlap.** PTB-XL (12-lead clinical ECG, fold 10 burned), MIT-BIH Arrhythmia (2-lead ECG, external TEST burned, FAIL) and Apnea-ECG (single-lead ECG, external TEST burned, FAIL) are already in the burned/used ECG family. CinC 2017 is a different consumer single-lead cohort and a different task (record-level N vs AF), but it is **the same ECG modality family, not a new modality**. UCI 287 and UCI 313 non-ECG external tests also failed their no-burn gates.
5. **No patient identifiers.** Public CinC 2017 metadata has record IDs and labels only, no patient/user ID. The strongest enforceable split is **record-disjoint**; patient-disjointness cannot be verified. Same-person records could cross arms. All claims are record-level, not patient-level, and this is a material limitation.
6. **Public labels are visible.** `REFERENCE-v3.csv` (including labels of TEST-arm records) was read as public metadata to freeze the label-blind record-id hash split and verify feasibility counts. Labels cannot be blinded; TEST signal arrays/headers were not opened. Confirmatory integrity rests on signal blindness before lock, frozen code, and one-shot scoring.
7. **Public metadata facts (recomputed 2026-12-24).** `REFERENCE-v3.csv`: 8,528 rows, no header, SHA-256 `ae517e474b0bc89a7517ad876b5b4dadc6c94f680d0665c04746db9432df855b`; labels `N=5076, A=758, O=2415, ~=279`; record IDs `A00001`…`A08528` unique. PhysioNet page lists `training2017.zip` = 99,226,822 bytes (HEAD; not downloaded). Individual record files are public at `training/{record_id[:3]}/{record_id}.mat` and `.hea` (HEAD verified for A00001, A08528, A00004; only fit-arm headers were read). The header example reports 1 signal, 300 Hz, format `16+24`, gain `1000/mV`, ECG.

## 1. PLAN

### 1.1 Narrow question, unit, target quantities, reason

**Question.** On a frozen record-disjoint external split of PhysioNet/CinC Challenge 2017 (binary Normal `N` vs AF `A`; `O` and `~` excluded), do BEACON cards built with the frozen `extra_trees_current12` model and standard T=80 card config under the new pooled-transport gate (`m=8, k=4`, ≥2 donor records) reach:

1. **Criterion 1 (absolute validity):** `L3+^pool ≥ 30%` of TEST cases with one-sided exact binomial `p < 0.05` against `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed gate-blind policy — rank **issued** cases by pre-edit `margin_top1_top2_before` descending, score **unissued = `-inf`**, select top `ceil(0.25 n)` — reaches `L3+^pool` precision `≥ 80%` at coverage `≥ 25%`.

**Unit of analysis.** One 80-sample beat window at 100 Hz (`T=80`, 0.8 s, one channel) is one case/card. A record is the cluster and the label unit; every beat inherits its record's label. No patient IDs.

**Target quantities.** `θ = P(L3+^pool)` over sampled TEST cases; `π = P(L3+^pool | selected top ceil(0.25n))`; coverage `= |Q ∩ issued| / n`; `Q` is the fixed-policy selected set of size `K=ceil(0.25n)`. Also report issued fraction, pooled transport among issued, specificity among issued, per-class and per-record breakdowns, and record-clustered bootstrap.

**Practical/theoretical reason.** Prior external ECG one-shots failed at L3+ ≈ 11–12% (MIT-BIH, Apnea-ECG), and PTB-XL fold 10 passed criterion 1 with the pooled gate but failed criterion 2 because of a policy bug. A fresh unburned consumer single-lead ECG cohort is a meaningful test of whether pooled donor majority transport plus a fixed pre-edit margin policy transfers record-disjointly; it is also expected to be a hard test because AF is a rhythm diagnosis while the model sees single beats.

### 1.2 Hypothesis, mechanism, alternatives, refutation

- **H1.** Pooled 8-donor majority transport (`≥4/8`, ≥2 records) yields `θ ≥ 0.30` with exact one-sided `p < 0.05` vs `0.20`.
  **Mechanism:** a single donor flip is noisy; requiring 4/8 independent-ish donor flips suppresses one-record/one-donor artifacts and raises transport among issued.
- **H2.** Fixed pre-edit margin ranking of issued cards yields top-25% precision `≥ 0.80` with coverage `≥ 0.25`.
  **Mechanism:** confident pre-edit predictions (large margin) mark cards whose target flip is more reproducible; margin is available before card verification and does not use transport/specificity outcomes.
- **Alternative explanations.** (a) High margin means the model is confident in the *opposite* class, so target flip may be *harder*; margin could anti-correlate with transport. (b) Multiple beats from the same record are correlated; apparent positives may come from a few records. (c) Unknown patient overlap across arms due to missing patient IDs. (d) Public labels and same-ECG-family familiarity. (e) Gate m/k selected on PTB-XL fold 9 may be optimistic. (f) `L3+^pool` is a gate-derived label; its probability is not a causal or clinical claim.
- **Falsifiers / decision rule.** H1 is refuted if TEST `L3+^pool` rate `< 0.30` or exact binomial `p ≥ 0.05`. H2 is refuted if fewer than `K` selected cases are issued (coverage `< 0.25`) or precision `= hits/K < 0.80`. If the val no-burn gate fails, TEST remains unread and no external claim is made. If criterion 1 passes but most positives concentrate in few records or record-clustered intervals are uninformative, record-level generalisation is not supported (reported descriptively; decision remains preregistered).

### 1.3 Requirements / Assumptions / Facts

**Requirements.**

- **R1.** Freeze before any TEST signal read: label rule, record-id hash split, preprocessing, beat caps/seeds, model, `BeaconConfig`, pooled gate wrapper, fixed policy, no-burn gate, TEST criteria, decision rule, and SHA-lock manifest. No post-TEST tuning, threshold search, re-split, or retry.
- **R2.** TEST signal files (`training/<arm>/<TEST record>.mat`, and TEST headers) must never be downloaded, listed by content, or read before lock; any pre-lock TEST signal access invalidates the protocol and permanently burns the split. Pre-lock preflight downloads only fit/donor/val `N`/`A` records.
- **R3.** Fit, donor, val, TEST record sets are disjoint by construction and asserted after loading. Fit arm only fits the model; donor arm only builds the donor bank; val arm is used only for the no-burn gate, descriptive policy diagnostic, and preflight; TEST is one-shot.
- **R4.** Explicit `target = 1 - pred`; no `explain_best_target`. Candidate selection uses the unchanged `ranked_cal` / `length_balanced` config and working donors; gate-blind selective policy uses only pre-edit `margin_top1_top2_before` and issued status.
- **R5.** Preserve negative results; no claim of new modality, patient-level validation, or deployment.
- **R6.** Human sign-off, Data Steward SHA lock/config lock, independent Reviewer check, Hookkeeper guard tests, and burn-log row before TEST.

**Assumptions.**

- **A1.** `REFERENCE-v3.csv` is the authoritative public label file; labels are record-level `N/A/O/~`; other label versions and hidden official test (3,658 unlabelled records) are out of scope.
- **A2.** Each record `.mat` has a 1-D ECG variable `val`; `.hea` gives 1 signal, 300 Hz and length. Loader robustly flattens `val`; structural errors are counted, not imputed.
- **A3.** Record-level hash split is label-blind and yields enough N/A records/beats; actual beat availability is verified only at preflight from fit/donor/val signals.
- **A4.** `resample_poly(up=1, down=3)` + record z-score + fixed `find_peaks` yields ≥5 beats/class in every arm. If not, abort; no alternative detector, lead, or window.
- **A5.** Donor arms contain ≥10 eligible target-class donor beats per class and pooled donor sets can span ≥2 donor records; if not, abort (no downgrade of m/k or record rule).
- **A6.** Exact binomial treats cases as independent; record clustering violates this. The decision uses the prespecified exact binomial, and record-clustered bootstrap and per-record breakdowns are reported descriptively.
- **A7.** No patient IDs exist, so record-disjoint is the maximum verifiable isolation.
- **A8.** `L3+^pool = issued & pooled_transport_pass & specificity_calibrated`; `L4+^pool`/`L5+^pool` are secondary descriptive only.

**Facts (known from repo/artifacts and public metadata).**

- **F1 (unburned).** CinC 2017 has 0 hits in `artifacts/burned_tests.md`; only pre-existing scout/idea notes. ECG family members PTB-XL, MIT-BIH, Apnea-ECG are burned (see §0).
- **F2 (metadata).** 8,528 records; `N=5076, A=758, O=2415, ~=279`; SHA-256 above; record IDs unique; 300 Hz, 9–61 s single lead; ODC-BY 1.0; DOI 10.13026/d3hm-sf11.
- **F3 (split counts, record-id hash; see §2.2).** fit 4,989 records (N 2,946; A 484), donor 1,035 (N 644; A 80), val 835 (N 507; A 66), TEST 1,669 (N 979; A 128); all arms ≥66 A records and ≥507 N records, so caps are feasible in record count (actual beats to be verified).
- **F4 (prior).** PTB-XL fold-10 pooled gate: `L3+^pool 105/200=52.5%`, issued 153/200, transport 120/153, specificity 138/153, criterion 1 PASS, criterion 2 FAIL (3/50) due to unissued `-1.0` scoring bug. Fold-9: `L3+^pool 111/200=55.5%`, transport 122/151=80.8%, spec 140/151=92.7%, accuracy 0.750. m/k selected on fold 9; fold 10 burned.
- **F5 (model/config).** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` from `scripts/build_counterfactual_card.py` on 12 `time_series_window_features(x, n_fft_bands=4)` features; standard T=80 config from the PTB-XL beat protocol and UCI 313 preflight (exact values below). `PooledTransportExplainer` wrapper SHA-256 `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`; `beaconxai/explainer.py` unchanged.
- **F6 (known gap).** No gate-blind policy has transferred externally; PTB-XL criterion 2 never actually tested the fixed `-inf` margin rule. The present protocol is the first clean test of that exact rule.

### 1.4 Mathematical object, dimensions, exclusions, implementation connection

Let `R = {r_1,…,r_8528}` be public records, `y_r ∈ {N,A,O,~}`. Keep `Y(r) = 0` for `N`, `1` for `A`; discard `O` and `~` (E4). Partition `R = R_fit ⊔ R_donor ⊔ R_val ⊔ R_test` by the fixed hash below; all four sets are record-disjoint. For record `r`, raw signal `x_r ∈ R^{N_r}`, `N_r ∈ [2700, 18300]` (9–61 s at 300 Hz); after downsampling `N'_r = ceil(N_r/3) ∈ [900, 6100]` at 100 Hz. Preprocessing `g` is applied per record:

1. `z_r = (x_r - mean(x_r)) / max(std_pop(x_r), 1e-8)`; flatline `std_pop <= 1e-12` is E1.
2. `P_r = scipy.signal.find_peaks(z_r, distance=30, prominence=0.8)`; keep `p` with `p-40 >= 0` and `p+40 <= N'_r`. `distance=30` = 0.30 s (200 bpm ceiling); `prominence=0.8` z-units; no polarity flip.
3. Windows `w_{r,p} = z_r[p-40:p+40] ∈ R^{80}`; per-beat z-score `(w - mean(w)) / max(std_pop(w), 1e-8)`; non-finite or beat `std <= 1e-12` is E2. No synthetic replacement.
4. `T=80` samples = 0.8 s; mask lengths `(4,5,6,7,9,12,13,16,18,20,24)` = 40–240 ms; one channel; label `Y(r)` inherited by every beat.

Arm pools: all valid beats from all N/A records in the arm are pooled per class `c ∈ {0,1}`, sorted by `(record_id, peak_idx)`, and sampled without replacement with `numpy.random.default_rng(seed_base + c)` up to `cap_a` per class. Selected cases are re-sorted by `(record_id, peak_idx)` and assigned `case_index = 0..n_a-1`. Caps: **fit 3000/class, donor 200/class, val 100/class, TEST 100/class**. Seeds: `fit=2026122601+c`, `donor=2026122602+c`, `val=2026122603+c`, `TEST=2026122604+c`; per-case card seed `2026122606 + case_index`; bootstrap `2026122610`; random-policy control `2026122607`; label-permutation control `2026122611`. If an arm has `<5` available or sampled beats in either class, abort (TEST: burned, 0 cards).

Model `f_θ: R^{80×1} → Δ_2`, `extra_trees_current12` trained only on `(X_fit, y_fit)`; donor bank `(X_donor, y_donor, record_id_donor)` has ≤400 beats. For case `i`: probabilities before `p^(i) = f_θ(x_i)`; `pred_i = argmax p^(i)`; target `τ_i = 1 - pred_i`; pre-edit margin `M_i = p_(1) - p_(2)` (binary `=|p_1 - p_0| = |2 p_1 - 1|`). `BeaconExplainer` builds candidate masks with working donors `pool[:2]` and unchanged specificity calibration (`n_random=100`, threshold `0.10`, random same-length controls; binary means no wrong-class group). `PooledTransportExplainer` sets `pooled held-out donors = pool[2:10]` excluding working donors, requires `m=8` and ≥2 distinct `record_id` (replace the last by the nearest following eligible donor from another record if all 8 are from one record). Flip `F_{i,j} = 1[argmax f_θ(splice(x_i, donor_j, I_i)) = τ_i]`; `T_i = 1[Σ_j F_{i,j} ≥ 4]`; `S_i` = unchanged specificity calibrated; `A_i` = issued; **`L_i = L3+^pool_i = A_i ∧ T_i ∧ S_i`**. Secondary `L4+^pool = L_i ∧ minimal ∧ seam_pass ∧ noise_stable`; `L5+^pool = L4+^pool ∧ delay_pass_unchanged`. Always report `L3+^pool`, never original `L3+`.

Fixed policy: `s_i = M_i` if `A_i`, else `s_i = -∞` (never `-1.0`, never any fitted coefficient). Sort all cases by `s_i` descending, ties by `case_index` ascending; `K = ceil(0.25 n)`; `Q = first K`. Because `K=ceil(0.25n)`, coverage `|Q∩A|/n ≥ 0.25` holds iff every case in `Q` is issued. Precision `= |Q∩L|/K` (if `|Q∩A|<K`, criterion 2 fails regardless of hits; no top-up/replacement). No policy fitting on val or TEST; val top-25% is reported descriptive only.

**Extremes/counterexamples.** Binary margin equals `|2p_1-1|`; high margin may identify cases where the opposite-class target is *hard* to flip, so H2 could fail even if H1 passes. If issued `<K`, some scored entries are `-∞`; criterion 2 must fail, not be rescued by changing the policy. If donor `pool` has `<10` target beats or pooled set spans one record, abort. A single record can contribute multiple beats; record-clustered resampling is required. Flatline/inverted leads may yield no peaks; exclusion counts are reported, not hidden. Formulas are descriptive; no causal/clinical claim.

## 2. Data, split, download, preprocessing

### 2.1 Source and files

- Public challenge page: `https://physionet.org/content/challenge-2017/1.0.0/`; DOI `10.13026/d3hm-sf11`; ODC-BY 1.0. Cite Clifford et al., CinC 2017.
- Metadata: `REFERENCE-v3.csv` (SHA-256 `ae517e47…855b`; 8,528 rows, no header).
- Signal files per record: `training/{rec[:3]}/{rec}.mat` + `.hea` (public URLs; example directory `training/A00/`; HEAD verified for fit/test paths, no signal body read). Loader verifies `.hea` reports 300 Hz, 1 signal, length matching `val`; uses `.mat` key `val` flattened to 1-D. Structural load error is counted as an exclusion; if an arm class then has `<5` beats, abort. No fallback to another source or hidden official test.
- **TEST blindness / download rule.** Do **not** download `training2017.zip` (99,226,822 bytes) pre-lock: it contains TEST signals. Preflight downloads only the 4,727 eligible N/A records in fit/donor/val (3,430 + 724 + 573 `mat+hea`; O/~ skipped). After lock, TEST mode downloads only the 1,107 eligible N/A TEST records (979 N + 128 A) and never reads O/~. No signal is downloaded in the preparation of this DRAFT.

### 2.2 Frozen record-level hash split (label-blind)

On every record id `rec` (including O/~), compute
`h(rec) = int(sha256(("2026122601:cinc2017:" + rec).encode()).hexdigest()[:8],16) % 100`.

| arm | rule `h` | records | N | A | O | `~` | N/A eligible |
|---|---|---:|---:|---:|---:|---:|---:|
| fit | `0..57` | 4989 | 2946 | 484 | 1402 | 157 | 3430 |
| donor | `58..69` | 1035 | 644 | 80 | 277 | 34 | 724 |
| val | `70..79` | 835 | 507 | 66 | 234 | 28 | 573 |
| TEST | `80..99` | 1669 | 979 | 128 | 502 | 60 | 1107 |

Split fingerprints (SHA-256 of newline-joined sorted IDs): fit `d13a5cc1…48b2`, donor `4e9211f5…f945`, val `176fdbf6…b3c8`, TEST `d09b7f66…0f62`; eligible N/A subsets: fit `d269e7ce…9456`, donor `4ea74833…36b8`, val `823f5fac…d45`, TEST `24495f17…c309`. Record-id sets are pairwise disjoint; assert `R_fit ∩ R_donor = R_fit ∩ R_val = … = ∅` and assert sampled beat record IDs remain in their arm. **No re-split.** Hash is label-blind; it was only counted after assignment. Because no patient ID exists, no patient-level claim is made.

### 2.3 Preprocessing and beat sampling (frozen)

- Downsample 300→100 Hz exactly `scipy.signal.resample_poly(x, up=1, down=3)` (default polyphase FIR; no extra filter; 100 Hz because T=80 then = 0.8 s, matching the frozen T=80 card config).
- Whole-record z-score `(x-mean)/max(pop_std,1e-8)`, then `scipy.signal.find_peaks(z, distance=30, prominence=0.8)`; interior peaks only `p-40 >= 0`, `p+40 <= len(z)`; window `[p-40,p+40)`; per-beat z-score `(w-mean)/max(pop_std,1e-8)`; input shape `[N,80,1]`.
- Label is record label: 0=`N`, 1=`A`; exclude `O`/`~` at record level before pooling. Do not use likelihood scores, do not relabel beats, do not filter by rhythm/length.
- Pool/sort/sample as §1.4 with caps **fit 3000/class, donor 200/class, val 100/class, TEST 100/class** and seeds §1.4. Record every exclusion and available/sampled count. Abort if any arm class has `<5` available or sampled beats. Donor arm must contain ≥10 target beats per class for m=8 pooling; pooled donor set must span ≥2 records; else abort.
- Record-level case metadata: `case_index, record_id, y, pred, target, margin, issued, gates, transport flip_count, intervals, donor_indices, donor_record_ids, failure_reason`.

## 3. Model, card config, gate, and fixed selective policy

- **Model (frozen):** `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300, seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12 features: mean, std, min, max, rms, mad, q25, q75, plus 4 log FFT band powers). Fit only on fit-arm sampled beats; fit arm 6,000 max; no class weighting; `ExtraTreesClassifier(max_features="sqrt", min_samples_leaf=1, random_state=20261219, n_jobs=-1)`.
- **Card config (frozen standard T=80 beat baseline):** `lengths=(4,5,6,7,9,12,13,16,18,20,24)`, `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `selector="ranked_cal"`, `candidate_selection="length_balanced"`; per-case seed `2026122606 + case_index`; explicit `target=1-pred`; `explain_best_target` forbidden.
- **Gate wrapper:** artifact-local copy of `PooledTransportExplainer` (same code/SHA as PTB-XL/UCI 313; only `_audit_selected` transport is overridden): target donor pool exact `_donor_indices(target,x)`; working `pool[:2]`; base held-out for seam/delay `pool[2:4]`; pooled `m=8` eligible target donors excluding working, from `pool[2:10]` with ≥2 distinct donor records; pass iff `≥4/8` flips. Specificity calibration, minimality, seam, noise, delay unchanged. `L3+^pool=issued ∧ pooled_transport_pass ∧ specificity_calibrated`. Report L4+/L5+ as secondary only.
- **Fixed gate-blind policy (no fitted parameters):** `s_i = margin_top1_top2_before_i` if issued, else `-∞`; rank descending, ties `case_index` ascending; `K=ceil(0.25n)`; select top `K`. In binary `margin = |p_1-p_0| = |2p_1-1|`. Never map unissued to `-1.0`; add a unit test that any issued score (even 0.0) ranks above every unissued score and that `|Q∩A|<K` forces criterion-2 failure. The policy is fixed before any val or TEST data; val top-25% is descriptive only and must not alter policy, margin, sign, or K.

## 4. Pre-registered gates, criteria, decision, controls, and analysis

### 4.1 No-burn gate on TRAIN val (all required; TEST remains unread)

Val = 200 sampled beats (100/class cap; actual `n_val` if fewer). Required:
- **G1** val accuracy `≥ 0.75` (at least 150/200).
- **G2** val `L3+^pool` rate `≥ 0.35` (primary; 0.30 lower boundary also reported descriptively, not gating). If human prefers 0.30, it must be changed before lock and recorded as an amendment; defaults here are 0.35.
- **G3** pooled transport among issued `≥ 0.50`.
- **G4** specificity calibrated among issued `≥ 0.85`.
- **G5** issued count `≥ 20` and issued fraction `≥ 0.50` (≥100/200).

**Any fail → STOP.** Write TRAIN-only report; TEST remains unread and unburned for any future protocol. Also preflight abort if `<5/class` available/sampled in any arm, record overlap, donor pool `<10` target beats or pooled donor set cannot span ≥2 records, metadata/hash mismatch, guard failure, or source/loader failure. Report label-permutation fit control (fit labels permuted with seed 2026122611; val accuracy should be ≈0.50; >0.75 suggests leakage), donor-bank accuracy, distinct donor record counts, per-class accuracy, and val policy top-25% diagnostic (descriptive).

### 4.2 One-shot TEST criteria and decision (only after lock and gate pass)

Let actual `n_test` be sampled TEST beats (cap 100/class, expected `n=200`), `k = #L3+^pool`.
1. **Criterion 1 (primary/co-primary):** `k/n ≥ 0.30` AND one-sided exact binomial `scipy.stats.binomtest(k, n, 0.20, alternative="greater").pvalue < 0.05`; report Wilson 95% CI. At `n=200`, `k≥60` is required (rate binds; exact p will also be <.05).
2. **Criterion 2 (co-primary):** all `K=ceil(0.25 n)` selected cases must be issued (coverage `=K/n≥0.25`), AND `hits/K ≥ 0.80` where `hits = |Q ∩ L3+^pool|`. At `n=200`, `K=50`, need ≥40 hits and 50/50 issued. Report Wilson CI and selected breakdown.

**Decision.** `PASS` = criterion 1 and criterion 2; `PARTIAL` = criterion 1 only; `FAIL` = otherwise; `ABORT (burned, 0 cards)` = `<5` available or sampled TEST beats in either class, any record overlap, SHA/lock/guard violation, source failure, wrapper error, or execution failure before all TEST cases are scored. No alternative endpoint, threshold, policy, m/k, or re-split may rescue a failed criterion. No retry; any pre-lock TEST signal access invalidates and burns.

### 4.3 Baselines, controls, clustering, evidence levels

- **Baselines (descriptive, not gating):** old 2/2 held-out transport `L3+` on the same TEST cards; random-policy top-25% control (10,000 draws, seed 2026122607; random subset of all cases) with hits/K distribution; chance accuracy 0.50; label-permutation fit control; random-interval specificity rate ≤0.10. Binary makes wrong-class specificity control vacuous (disclosed). Gate-conditioned `W` top-25% is not substituted for the fixed margin policy; report only if pre-specified as exploratory.
- **Positive/negative guards:** unit fixtures for record-disjoint split, hash reproducibility, `-inf` unissued ordering/coverage failure, multi-record donor requirement, and TEST-path rejection pre-lock; synthetic tests must pass before lock. No real TEST data in fixtures.
- **Clustered uncertainty:** record-clustered bootstrap over `record_id` clusters (all sampled beats in a cluster resampled together), 10,000 resamples, seed 2026122610; percentile 95% CI for overall `L3+^pool` rate and selected precision; report number of records/clusters, per-class and per-record counts, top contributing records, and failure reasons. Exact binomial treats cases independent and is anti-conservative under repeat-beat clustering; decision stays on the frozen rule, bootstrap is descriptive/inferential honesty.
- **Fairness / leakage:** identical preprocessing/model/config across arms; fit/donor/val/TEST record-disjoint; donors and val never fit; gate-blind policy uses pre-edit margin only; no post-gate feature; no TEST-derived choice; target selection uses working gate (disclosed; criterion 1 unaffected; criterion 2 does not use target or masks). Class-balanced beat caps mean TEST prevalence is not the clinical prevalence of AF; results are case-level conditional on balanced sampling.
- **Evidence levels distinguished:** synthetic fixture < TRAIN fit/donor diagnostic < TRAIN val no-burn gate < frozen one-shot TEST < deployment. This protocol can reach only frozen TEST; deployment/clinical utility is out of scope.

## 5. Execution, budget, SHA-lock, and no-tuning

**Sequence.** (1) Human approves DRAFT, resolves G2 (default 0.35) and caps; (2) Data Steward creates `config_locked.json` + SHA and lock manifest; (3) preflight downloads only fit/donor/val N/A records, verifies split/records/beats, fits model on fit, builds donor bank, runs val gate + controls, writes report; (4) Reviewer/Hookkeeper verify no TEST file/path touched and guard tests pass; (5) if gate PASS, commit protocol/runner/wrapper/config/model/donor/val artifacts, write burn manifest and burn-log row before TEST; (6) one-shot TEST downloads only eligible TEST records, scores all, writes `test_report.json` with `decision`, actual n, all criteria, bootstrap, breakdowns; (7) no retry.

**Download/compute.** Preflight: 4,727 record `.mat+.hea` (~100–160 MB estimated; actual bytes recorded), metadata, 6,000 fit beats, 400 donor beats, 200 val cards. TEST: 1,107 eligible records (~30–45 MB), 200 cards. Prior PTB-XL 200 cards had elapsed_seconds 212.59 (wall-clock, reported by its report); expect <1 CPU-hour total, <4 GB RAM, no GPU, no aeon. Budget cap: 4 CPU-hours; abort and report if exceeded without partial substitution. Network failure: retry with backoff; if source/path changes, STOP and report blocker, no alternate dataset.

**SHA-lock checklist (pre-TEST).** Lock hashes of: this protocol; `config_locked.json`; runner/loader/wrapper/guard tests; `beaconxai/explainer.py`; model pickle + donor arrays/metadata; val report; policy rule constant; metadata CSV; per-record file manifest (paths/SHA for preflight and future TEST list; TEST hashes recorded after lock only); burn manifest; git clean commit. `LOCK_MANIFEST.json` and `BURN_MANIFEST.json`; burn row in `artifacts/burned_tests.md`; no pre-lock TEST content. Data Steward/Librarian update STATE/CLAIMS/SOURCES after human-approved steps.

**No-tuning rule.** After the first TEST read, no change to label rule, exclusions, split, resampling, R-peak rule, T, caps, seeds, model, features, config, gate m/k/record rule, policy, thresholds, criteria, or decision. Post-TEST analyses are exploratory on burned data and cannot support confirmatory claims.

## 6. Risks, counterexamples, honest prior, novelty

**Main risks / what can go wrong.**

1. **No patient IDs (highest integrity risk).** Record-disjoint = not patient-disjoint; repeated users could leak across arms. Cannot be fixed with public data; any PASS is record-level only.
2. **Beat-level model vs record-level AF label.** AF is a rhythm diagnosis; `extra_trees_current12` on z-scored single-beat windows may not capture RR irregularity or P-wave absence. G1 accuracy ≥0.75 and G2 ≥0.35 may fail at val; expected outcome is often STOP before TEST.
3. **Margin direction.** High top1–top2 margin means model is confident in the *predicted* class, so flipping to the opposite target may be harder; the fixed descending-margin policy may yield low precision. This is a preregistered fixed rule; no sign flip or tuning after val/TEST.
4. **Record clustering / few records.** TEST caps 100/class from 128 A records and 979 N records; effective n may be lower than 200; positives can concentrate in few records. Report record counts and cluster bootstrap; do not claim patient/record-generalization if concentrated.
5. **Donor record diversity.** Donor A arm has only 80 records and cap 200 A beats (~2.5/record); pooled 8 donors may still come from few records (≥2 enforced). Report distinct donor records per card; if wrapper cannot satisfy ≥2, abort.
6. **Single-lead polarity/quality.** Fixed positive-peak `find_peaks` on z-scored lead can miss inverted/low-amplitude R peaks or over-detect; fixed rule may exclude records unevenly. Count exclusions and peaks/beat availability; no polarity or detector change.
7. **Public labels and same-family familiarity.** TEST labels are public; CinC is same ECG family as burned PTB-XL/MIT-BIH/Apnea; no new-modality claim; no patient-level external validity.
8. **Gate lineage.** m=8/k=4 was selected on PTB-XL fold 9; PTB-XL fold 10 criterion 1 passed (52.5%) but criterion 2 had a policy bug. This protocol tests a fixed policy on a new dataset, but design optimism remains; the result is still not independent of gate development.
9. **n=200 limits.** Criterion 2 at K=50 with ≥40 hits has wide CI; criterion 1 needs 60/200. Both are fixed; no sample-size inflation or optional stopping.
10. **Data/file logistics.** Per-record URLs, 4,727 preflight files, `.mat`/header format mismatches, or rate limits can block; no silent zip fallback or substitute source.

**Honest prior.** No-burn gate is the main bottleneck: I estimate `P(gate passes) ≈ 0.25–0.35` (mostly G1/G2, given beat-vs-rhythm mismatch). Conditional on gate pass, `P(criterion 1) ≈ 0.40–0.55`, `P(criterion 2) ≈ 0.20–0.35`, and `P(PASS both) ≈ 0.10–0.20`; overall positive probability ≈ **0.03–0.07**. The PTB-XL fold-10 52.5% pooled L3+ is a real prior for criterion 1 but was one split with a broken policy and selected gate; CinC is not expected to be easier. A negative/no-burn backstop is a valid result.

**What is NOT novelty.** CinC 2017 itself, record-hash split engineering, resampling/R-peak/T=80 beat extraction, 12-feature ExtraTrees, pooled donor m=8/k=4, gate-blind margin policy, record-clustered bootstrap, or another external test. At most, this is a **first frozen record-disjoint external confirmation of the pooled-transport v2 gate plus the corrected fixed margin policy on an unburned consumer single-lead ECG cohort**, with an honest record-level negative/partial/PASS outcome and the no-patient-ID limitation stated explicitly.

## 7. Human decisions / data needed before lock

1. Approve this DRAFT and authorize **per-record** download of fit/donor/val N/A signals and CPU compute; confirm no `training2017.zip` pre-lock (it contains TEST bytes) and no aeon.
2. Confirm frozen caps (fit 3000/class, donor 200/class, val 100/class, TEST 100/class), hash salt `2026122601:cinc2017:`, and split counts/hashes.
3. Confirm **G2** no-burn threshold: default 0.35; if 0.30 is preferred, amend before lock. Confirm G1/G3/G4/G5.
4. Confirm that **record-level** (not patient-level) evidence is acceptable given no patient IDs, and that same-ECG-family overlap is disclosed.
5. Name Data Steward for `config_locked.json` SHA lock, Reviewer for independent guard/leakage check, Hookkeeper for guard tests; authorize one-shot TEST open + burn-log row only after gate PASS; confirm no retry and no tuning.
6. Confirm ODC-BY 1.0 attribution/citation and that hidden official test (3,658 unlabelled) is excluded.
