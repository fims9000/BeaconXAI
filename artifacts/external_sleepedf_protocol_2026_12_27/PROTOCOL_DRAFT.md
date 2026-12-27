# DRAFT pre-registration: PhysioNet Sleep-EDF Expanded external one-shot test of arch4 working-panel voting + pooled m=8/k=4 + fixed margin policy (Wake vs Sleep)

**Status: DRAFT — not frozen, not locked; no PSG or hypnogram bytes read or downloaded.**
Only public metadata were read while preparing this file: the PhysioNet Sleep-EDF
Expanded page/DOI/licence, PhysioNet `SHA256SUMS.txt` (SHA-256
`1bc88e19e2e921f7851d7cf61e31ceb8f6d670211ca546a323e9db5a77525edf`), and the
pre-existing split manifest `SELECTED_RECORDS.tsv` (SHA-256
`947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`). No
`.edf` file, EDF header, signal array, or annotation array was opened. No TEST
recording was downloaded, listed by content, parsed, or scored. No repository
file other than this draft was edited; no commit; this does not authorize a
TEST open.

- **Dataset:** PhysioNet Sleep-EDF Database Expanded v1.0.0 (DOI
  **10.13026/C2X676**, ODC Attribution License v1.0). 197 whole-night PSG
  recordings at 100 Hz: **153 sleep-cassette (SC)** recordings from 78 healthy
  subjects (no sleep medication; about 20 h/night) and **44 sleep-telemetry
  (ST)** recordings from 22 subjects (temazepam study; about 9 h/night). Each
  PSG has a matching hypnogram with 30 s sleep-stage annotations.
  Cite: B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L.
  Oberyé, *IEEE Trans. Biomed. Eng.* 47(9):1185–1194 (2000); and PhysioNet.
- **Artifact directory:** `artifacts/external_sleepedf_protocol_2026_12_27/`.
  **Prepared:** 2026-12-27. Planned one-shot TEST date: set by human after
  lock and a passing TRAIN/val preflight.
- **Repo status:** Sleep-EDF is unburned: no row in `artifacts/burned_tests.md`;
  no repo analysis uses it (only an unused `scripts/preprocess_sleep_edf.py`).
  No signal download or array access exists in this artifact directory.

## 0. Requirements / Assumptions / Facts (read first)

### Requirements
1. Human sign-off on this candidate, subset, preprocessing, gate, criteria and
   TEST burn; named Data Steward (data/SHA/config lock), Reviewer (leakage and
   guard audit), Hookkeeper (guard tests; Lean recompile if any), Engineer
   (deterministic runner) and Analyst (bootstrap/report).
2. All code, config, parser, split manifest, model and threshold values are
   SHA-locked in `PREFLIGHT_LOCK.json` before the first preflight signal byte,
   and re-sealed into the final `LOCK_MANIFEST.json` before any TEST fetch;
   amendments are allowed only for guard/parser/fallback defects found before
   TEST and must be logged in `PROTOCOL_AMENDMENTS.md` that records they were
   made without looking at TEST labels. `BURN_MANIFEST.json` is authorized
   after G1-G5 PASS and before the single TEST opening; TEST burn row appended
   to `artifacts/burned_tests.md` before the first TEST byte. No unrecorded
   threshold, feature, split or policy changes; no tuning or retry after val or
   TEST.
3. Only fit/donor/val (34 selected records, 1,695,916,618 bytes) may be
   downloaded pre-lock/preflight. TEST (6 records, 298,222,546 bytes) stays
   unread until final lock and burn authorization. Unselected Sleep-EDF records
   and the other nights of selected subjects are never downloaded.

### Assumptions (to verify before lock / preflight)
1. The 40-record manifest was produced before any signal/label read by a
   deterministic filename-hash procedure; its exact membership and arm labels
   are the frozen split. Its generating salt/script is not embedded in the TSV
   and must be documented by the Data Steward; if it cannot be reproduced,
   treat the manifest itself as the pre-registered split (no re-split after
   signal access).
2. Every selected SC PSG has a 100 Hz `EEG Fpz-Cz` channel and a parseable
   hypnogram; every arm has enough Wake epochs after exclusions (hard abort
   `<5/class`); donor arm has at least two distinct donor subjects per target
   class. If a structural check fails, stop and report; do not substitute a
   channel/record.
3. The 40-record subset is not a random sample of the 153 SC records; external
   generalisation is limited to this frozen subset, especially to the 6 TEST
   subjects. 25 Hz/T=750 retains enough Wake-vs-Sleep low-frequency structure
   for a descriptive test; it is a deliberate coarse view.

### Facts from metadata / precedent
- `SELECTED_RECORDS.tsv` (created 2026-12-27 18:41, before this draft) has **40
  SC records from 40 distinct subject codes** (`SC4ss`, one night per subject):
  **fit 23 / donor 6 / val 5 / TEST 6**, subject-disjoint. All rows are
  sleep-cassette; no ST/temazepam record is included. Each row carries PSG and
  hypnogram filename, byte size and SHA-256 copied from PhysioNet
  `SHA256SUMS.txt`. Split sizes (PSG+hypnogram): fit 23 records/1,154,737,022 bytes; donor 6
  records/301,289,216 bytes; val 5 records/239,890,380 bytes; TEST 6
  records/298,222,546 bytes; ALL 40 records/1,994,139,164 bytes.
- Prior external line: MIT-BIH, Apnea-ECG, UCI 287, PTB-XL, CinC 2017 are
  burned; PTB-XL/CinC criterion 1 passed under pooled m=8/k=4, criterion 2
  failed (3/50; 33/50). Arch4 (working-panel 6 >=3/6; disjoint pooled m=8/k=4;
  fallback) was selected on dev benchmarks and preflighted on HARTH/PCG; these
  data are not independent of that design development. No sleep-EEG external
  test has been burned.
- Environment fact: `.venv` currently has numpy 2.3.5, scipy 1.17.1,
  scikit-learn 1.8.0; **MNE and pyedflib are not installed**. An artifact-local
  EDF/EDF+ reader (or a pinned, lock-approved dependency) is required before
  preflight; no signal was read to prepare this draft.

**Honest prior.** Wake vs Sleep on 30 s EEG is a learnable contrast, so a
balanced val accuracy >=0.75 is plausible. `L3+^pool` additionally requires a
localised splice from a donor window to flip >=4/8 held-out target donors from
>=2 distinct donor subjects while passing specificity, minimality, seam, noise
and (secondary) delay; the 25 Hz/T=750 view, epoch z-score, only 6 donor
subjects and 6 TEST subjects make transport and the 80%-precision selective
criterion fragile. Given the majority-negative external line, I estimate
`P(no-burn gate passes) ~0.20–0.35`, `P(criterion 1 | gate) ~0.15–0.35`,
`P(criterion 2 | gate) ~0.10–0.25`, overall `P(PASS both) ~0.02–0.08`. A
NO-BURN, PARTIAL or FAIL outcome is the likely valid result.

**What is NOT novelty.** Sleep-EDF, EEG sleep staging, 25 Hz resampling,
per-epoch z-score, 12-feature ExtraTrees, subject-disjoint hash split, pooled
donor transport m=8/k=4, arch4 working-panel voting, fixed margin policy and
yet another external test are not new methods. At most this is a first frozen
sleep-EEG external test of the already-selected architecture and selective
policy, with explicit negative/partial possibilities and small-cluster limits.
It is not clinical validation or deployment evidence.

## 1. Question, unit, target, hypotheses, decision rule

**Question.** On the frozen 40-record, subject-disjoint Sleep-EDF subset
(Wake vs Sleep; SC only), do BEACON cards from `extra_trees_current12` under
arch4 + pooled transport `m=8, k=4` + fixed margin policy reach:

1. **Criterion 1 (nominal absolute validity):** `L3+^pool >= 30%` of TEST
   cases with one-sided exact binomial `p < 0.05` against `p0 = 0.20`. This is
   an **epoch-level nominal** test: with only 6 subject clusters it is
   anti-conservative, so it does not by itself establish subject-level
   validity. A cluster-robust reading additionally requires at least 3 of the
   6 TEST subjects to contribute >=1 `L3+^pool` hit and no single subject to
   contribute >50% of hits; report both and label the H1 result `nominal` if
   the cluster guard is not met.
2. **Criterion 2 (selective validity):** the fixed gate-blind policy (Sec. 4)
   has `L3+^pool` precision `>= 80%` at top `K = ceil(0.25 n)` and all `K`
   selected cases are issued (`|Q ∩ A| = K`; otherwise criterion 2 fails).

**Unit of analysis.** One annotated 30 s epoch, single channel `EEG Fpz-Cz`,
resampled to 25 Hz, `T=750` samples, per-epoch z-score, is one case/card.
The subject/recording (one record per selected subject) is the cluster and
label unit; every epoch inherits its hypnogram label. For a balanced sample:
`y_i in {0,1}` with **0 = Wake (W)** and **1 = Sleep (N1+N2+N3+N4+REM)**.
`n = 200` planned TEST cases (100/class; actual n may be lower after caps and
exclusions). Because Wake epochs are scarcer than Sleep, class counts are the
sampled counts after caps and may be unequal; state them and report both
micro (all cases) and balanced accuracy (`0.5*(TP/(TP+FN)+TN/(TN+FP))` with
0=Wake, 1=Sleep; denominator = all cases of that class) plus per-subject case
shares. Refusal/error cards, including wrapper exceptions, count in the
denominator `n` as non-issued.

**Target quantity.** `theta = (1/n) sum_i 1{issued_i and transport_pass_i and
specificity_calibrated_i}` on TEST (`L3+^pool`), and fixed-policy precision
`hits/K`. Exact binomial null for H1 is `X ~ Binomial(n, 0.20)`, one-sided
upper tail; clustering makes this anti-conservative, so subject-cluster
bootstrap is reported descriptively (Sec. 5). Note `n` is small: for `n<44`
or `n=45` at exactly 30%, the one-sided binomial test cannot reach `p<0.05`;
actual `n` and the exact p are reported without rescue.

**Hypotheses and falsification.** H1: `theta >= 0.30` with exact one-sided
`p < 0.05` vs 0.20. H2: fixed top-25% policy precision `>= 0.80` with all K
cases issued. **Decision:** `PASS` iff H1 and H2; `PARTIAL` iff H1 only; `FAIL`
otherwise. Observing `theta < 0.30` or `p >= 0.05`, or policy precision <0.80
or fewer than K issued, refutes the corresponding claim; no post-hoc rescue,
sign flip, top-up, re-split or retry is permitted. Mechanism: Wake vs Sleep
differs in low-frequency EEG structure (delta/theta/alpha); a target-class
donor splice should shift the 12 features enough for ExtraTrees to flip across
held-out donors. Alternative explanation: subject/record-specific scale or
artefact leakage; per-epoch z-score removes gross scale, random controls test
specificity, and label-permutation/spectral controls test label/pipeline
validity.

## 2. Data, split, preprocessing, sampling (frozen)

- **Source and download.** Per-file HTTPS from
  `https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/<FILENAME>` into
  `/tmp/opencode/sleepedf_subset_2026_12_27` (outside git). Verify byte size and
  SHA-256 against `SELECTED_RECORDS.tsv` for every file. Pre-lock fetch only the
  34 fit/donor/val PSG+hypnogram pairs; no zip, no ST, no other SC records, and
  no TEST bytes until after lock + burn. ODC-BY 1.0 attribution and citation
  are retained in the report.
- **Arms (subject-disjoint; one night per subject; no subject in two arms).**
  | arm | subjects/records | files | PSG bytes | use |
  |---|---:|---:|---:|---|
  | fit | 23 | 46 | 1,154,639,104 | train model only |
  | donor | 6 | 12 | 301,264,128 | donor bank only |
  | val | 5 | 10 | 239,866,240 | no-burn preflight / descriptive policy |
  | TEST | 6 | 12 | 298,199,808 | one-shot after lock/burn only |
  | total | 40 | 80 | 1,993,969,280 | |
- **Channel and header check.** Read EDF header and require native sampling
  rate 100.0 Hz and exactly one channel whose normalised label is `eeg fpz-cz`
  (lowercase, collapsed whitespace). Missing/duplicate channel or wrong fs is a
  structural STOP; no Pz-Oz substitution and no silent resampling from another
  rate. Only the chosen EEG channel is used; EOG/EMG/respiration/event marker
  are ignored.
- **Hypnogram labels and epoch extraction.** Parse the matching hypnogram EDF
  annotation channel (EDF+); reject EDF+D/discontiguous or non-16-bit layouts
  as structural STOP. Require PSG and hypnogram record start times aligned to
  within 1 s (otherwise STOP; no silent time shift). Parse annotation onsets
  with `decimal.Decimal` string arithmetic (avoid binary-float rounding) and
  convert to sample index `int((t*100).to_integral_value(ROUND_HALF_EVEN))`.
  Keep annotations with description in `{Sleep stage W, Sleep stage 1, Sleep
  stage 2, Sleep stage 3, Sleep stage 4, Sleep stage R}` and duration 30.0 s
  (tolerance 0.5 s). Map `W -> 0`; stages `1,2,3,4,R -> 1`. Exclude `Movement
  time`, `Sleep stage ?`, other/unknown labels, non-30 s annotations, any
  annotation interval overlapping a previously kept annotation by >0.5 s
  (kept in onset order; overlapping later annotations are excluded and
  counted), and epochs with `start<0` or `start+3000` beyond the channel
  sample count. For each kept annotation at onset `t` (s), take native 100 Hz
  samples `[start, start+3000)`; require exact 3000 finite samples. Log all
  exclusions by reason and never relabel/substitute a channel or record.
- **Resampling and normalisation.** Resample each 3000-sample epoch 100 -> 25
  Hz by anti-aliased polyphase decimation (`resample_poly(up=1, down=4)`,
  deterministic default filter) to `T=750`; then per-epoch z-score:
  `x <- (x - mean(x)) / std(x)` with population `ddof=0`; exclude epochs with
  `std < 1e-8` or non-finite values. Output `float32` shape `[750, 1]`. No
  extra filtering, notch, baseline correction, artefact rejection, amplitude
  feature, or label-derived processing. This deliberately attenuates >12.5 Hz
  (including most sleep-spindle energy) and removes absolute amplitude.
- **Sampling caps and seeds (exact algorithm locked).** Target caps per class:
  fit 800, donor 200, val 100, TEST 100; per-record caps: fit 100/class,
  donor 50/class, val 25/class, TEST 25/class. For each arm and class: list
  eligible epochs sorted deterministically by (subject code, onset sample);
  create `numpy.random.default_rng(seed)` with fit `2026122801`, donor
  `2026122802`, val `2026122803`, TEST `2026122804`; shuffle the sorted list
  once with `rng.permutation`; then do round-robin passes over records in the
  order their first shuffled epoch appears, taking the next unused shuffled
  epoch from each record while that record has `<per_record_cap` taken, until
  the arm-class total cap is reached or all epochs are exhausted. No extra
  RNG calls; no replacement. Cases are ordered after sampling by (manifest arm
  order, subject code, onset sample), assigned `case_index = 0..n-1`. Hard
  abort if any arm has `<5` available/sampled epochs in either class, or if
  the donor arm has fewer than two distinct donor subjects supporting a target
  class. No top-up from unselected records; report actual per-arm/per-class
  counts and per-subject shares.
- **Leakage control.** Fit, donor, val and TEST records are disjoint by subject
  code; other nights of selected subjects are not in the manifest and are
  never read. No epoch array is reused across arms. Hypnogram labels are used
  only for epoching/labelling and arm sampling, never as model features.
  Model fitting uses fit arm only; donor bank uses donor arm only; val is used
  only for the pre-registered no-burn gate and descriptive policy. TEST has no
  pre-lock access.

## 3. Model, card config, arch4 gate (frozen from prior design)

- **Model `extra_trees_current12`:** `ExtraTreesClassifier(n_estimators=300,
  max_features="sqrt", min_samples_leaf=1, random_state=20261219, n_jobs=-1)`
  fitted on fit-arm epochs only using the 12 generic features from
  `time_series_window_features(x, n_fft_bands=4)` (mean, std, min, max, rms,
  MAD of differences, q25, q75, plus 4 log FFT-band powers for C=1), exact
  implementation copied from the frozen adapters and SHA-locked. Target rule:
  `pred = argmax p`; `target = 1 - pred`; `explain_best_target` forbidden.
- **Beacon config:** `lengths = mixed_b25_lengths(750) =
  (5,7,9,12,16,20,24,38,60,82,120,165,225)`, `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
  `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
  `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`,
  `selector="ranked_cal"`, `candidate_selection="length_balanced"`; per-case
  seed `2026122806 + case_index`. No post-hoc length/config change.
- **Arch4 wrapper (artifact-local, SHA-locked; no edits to
  `beaconxai/explainer.py`):** working panel = 6 nearest target-class donor
  windows `pool[:6]`; working success iff a candidate mask flips `>=3/6`
  working donors; margins/specificity/noise/delay/seam use that same panel
  (seam working check first two panel donors). Seam/delay held-out donors are
  `pool[6:8]`; pooled transport uses `m=8,k=4` on the first 8 eligible target
  donors disjoint from the working panel (`pool[6:14]`) via unchanged
  `select_pooled_heldout`, requiring `>=2` distinct donor records. **Fallback:**
  if eligible target-donor pool `<6+8=14` or distinct donor records `<2`, use
  the baseline rule for that card (2 working donors `pool[:2]` with 2/2
  required, heldout `pool[2:4]`, pooled m=8/k=4 on `pool[2:10]`); decide before
  search from `_donor_indices(target, x)` only; record `fallback_used` per card.
  If after applying fallback the distinct-record pool is still `<2` or the
  eligible pool has `<6` working donors (fallback) / `<14` for primary, the
  card is `issued=false` (shortage), never an uncaught exception. Extend the
  fallback pool to all remaining distinct-record donors `pool[wpn:]` when the
  contiguous slice is short, and guard-test that `select_pooled_heldout`
  RuntimeError never escapes: any wrapper exception is caught, logged as
  `issued=false` and kept in the denominator `n` (no retry, no alternate
  seed). Donor record ID = donor subject code (distinct subjects, not epochs).
  Seam/delay held-out donors are `pool[6:8]` in the primary path and
  `pool[2:4]` in fallback; pooled transport uses `_donor_indices` (correctly
  predicted target-class donors) and is drawn from `pool[6:14]` / `pool[2:10]`;
  the deliberate overlap between seam/delay and pooled sets is inherited from
  frozen arch4 and is not an independent held-out set (reported as such).
- **Gate definitions:** `L3+^pool = issued AND pooled_transport_pass AND
  specificity_calibrated`; `L4+^pool = L3+^pool AND minimal AND seam AND noise`;
  `L5+^pool = L4+^pool AND delay_unchanged` (secondary only). `issued` requires
  the working-search/candidate-audit path to yield an issued card; refusals and
  shortages are non-issued and remain in `n`. Pooled transport passes iff
  `>=4/8` pooled held-out donors flip to target (`m=8,k=4`); no other gate
  change.

## 4. Fixed gate-blind selective policy (no fitted parameters)

Let `A = {i : issued_i}`. For each case `i`: `s_i = p_top1_i - p_top2_i`
(pre-edit class probabilities of the predicted class minus the runner-up,
sorted descending; for binary this is `|p_1-p_0| = |2p_1-1|`) if `issued_i`,
else `-inf`. This is a positive confidence margin by definition; `s_i` is
checked to be `>=0` for issued binary cases (a negative value or NaN is a
card-level STOP and `issued=false`, sign flip forbidden). Rank descending;
ties by `case_index` ascending; `K = ceil(0.25 n)`; `Q = first K`. `hits =
#{i in Q : L3+^pool_i}`, where `L3+^pool_i` is only true for issued cases;
`precision = hits/K`; `coverage = |Q ∩ A|/n`. Criterion 2 passes iff `hits >=
ceil(0.8*K)` and `|Q ∩ A| = K` (>=0.80 precision and all K issued). No top-up,
no fitted coefficients, no sign flip, no mapping of unissued to finite scores.
If fewer than K cases are issued, criterion 2 fails regardless of hit count.

## 5. Preflight (fit/donor/val only), controls, and one-shot TEST procedure

### 5.1 No-burn preflight (no TEST access)
Download/parse only fit, donor, val. Structural checks: byte/SHA match;
100 Hz/Fpz-Cz channel present; hypnogram parsing; fit/donor/val >=5/class;
donor support >=2 distinct subjects per target class; no subject overlap;
finite/z-score exclusions logged; determinism rerun on two val cases exact.

Run the frozen model, arch4 wrapper and fixed policy on 200 val cases (100/class
target). Report val accuracy, issued count/fraction, `L3+^pool`,
transport-among-issued, specificity-among-issued, L4+/L5+, failure reasons,
fallback counts, per-class/per-subject breakdown, pooled donor distinct
records, fixed-policy top25 (descriptive), random top25 control.

**Pre-registered no-burn gate (all required):** G1 val accuracy `>=0.75`;
G2 val `L3+^pool >=0.35`; G3 transport among issued `>=0.50`; G4 specificity
among issued `>=0.85`; G5 issued count `>=20` and issued fraction `>=0.50`.
Accuracy is balanced (100/100 target). Fixed-policy val precision is
descriptive only and does not gate. If any G fails, **do not download or open
TEST**; stop, report, no tuning/retry.

**Pre-registered controls (fit/val only):**
- **Label-permutation negative control:** refit the same model on fit with
  labels permuted (seed `2026122811`), evaluate val; expect accuracy near 0.50.
  If permuted val accuracy `>0.65`, stop and treat as pipeline/leakage failure
  before any TEST burn.
- **Spectral positive control (fit arm):** per-epoch relative delta
  (0.5–4 Hz), theta (4–8 Hz), alpha (8–12.5 Hz) power; report Sleep vs Wake
  medians. Pre-registered STOP condition: if median Sleep delta < median Wake
  delta **and** median Sleep theta < median Wake theta (both reversed), stop
  for label/channel/alignment error before any TEST burn; no threshold tuning.
- **Random top-25% policy controls:** draw 10,000 random subsets of size
  `K=ceil(0.25 n)` from (a) all val cases and (b) issued val cases only, seed
  `2026122807` (same RNG, all-case draws then issued-only draws); report
  hit-rate mean/p95/p99 and number of draws with all K issued. **Specificity
  controls** are the card-specific random-flip calibration already in the
  wrapper.

### 5.2 TEST one-shot (only after lock + burn authorization)
1. Guards: frozen `protocol.md`; SHA-locked `LOCK_MANIFEST.json` and
   authorized `BURN_MANIFEST.json`; no Sleep-EDF row in
   `artifacts/burned_tests.md`; clean tree; `test_report.json` absent. The
   guarded loader must reject any record whose arm is `TEST`, any TEST
   filename/record code, any TEST SHA-256, and any URL containing a TEST
   record; self-test all four rejection paths (arm, filename, SHA, URL) on
   dummy inputs before the run. Pre-lock loader accepts only arms
   fit/donor/val.
2. Append burn row **before any TEST byte**: e.g. `| Sleep-EDF Expanded | date
   | One-shot external TEST opened under frozen protocol + authorized
   BURN_MANIFEST (Wake vs Sleep; do not reuse for tuning) | protocol.md |
   test_report.json | **BURNED** — TEST opened |`.
3. Download the 6 TEST PSG+hypnogram pairs only; verify SHA-256/size; parse
   with frozen preprocessing; sample TEST 100/class with seed `2026122804`
   (hard abort if `<5/class`, but TEST stays burned). Abort on hash/format/
   channel failure; no replacement.
4. Score all sampled TEST cases once with frozen model/config/wrapper/policy;
   write `test_report.json` with `official_test_arrays_read: true`,
   `official_test_burned: true`, decision `PASS`/`PARTIAL`/`FAIL`.
5. **Criteria (fixed):** H1/Criterion 1: `L3+^pool >=0.30` and exact
   one-sided binomial `p<0.05` vs `p0=0.20` on all `n` TEST cases; H2/Criterion
   2: `K=ceil(0.25n)`, `precision=hits/K>=0.80`, and `|Q∩issued|=K` (all K
   issued; coverage >=0.25; if fewer issued, fail). Decision: PASS iff both,
   PARTIAL iff H1 only, FAIL otherwise.
6. **Subject-cluster uncertainty:** draw 6 subject clusters with replacement
   (`6` draws per replicate; a subject may appear 0..6 times), seed
   `2026122810`, B=2000. For each replicate, include all sampled TEST cases of
   each drawn subject (repeated subject draws duplicate its cases), recompute
   `L3+^pool` and fixed-policy precision from the fixed test predictions
   (no model refit; policy ranking recomputed within replicate if K changes
   with its size; report definition). Report 95% percentile CI, per-subject
   breakdown and top-subject share of hits. With 6 clusters this is coarse and
   descriptive only; exact binomial is the primary nominal criterion and is
   anti-conservative under clustering. If >50% of `L3+^pool` hits come from
   <=2 subjects, do not claim subject-level generalisation.
7. Report also val accuracy (descriptive), TEST accuracy, per-class counts,
   issued/failure reasons, transport/specificity among issued, L4+/L5+,
   fallback counts, pooled donor distinct subjects, random-top25/label-
   permutation controls, hashes, guard/burn metadata. No tuning rule: after
   the first TEST read, nothing about labels, exclusions, split, channel,
   resampling, z-score, T, caps, seeds, model, features, config, arch4 m/k/
   fallback, policy, thresholds, criteria or decision may change. Post-TEST
   analyses are exploratory on burned data.

## 6. Download/compute budget and SHA lock

- **Download:** pre-lock 34 PSG+hyp pairs = 1,695,916,618 bytes (about 1.70
  GB); post-lock 6 TEST pairs = 298,222,546 bytes (about 0.30 GB); total
  selected 1.994 GB (not the 8.1 GB full Expanded archive). Cache outside git;
  no unselected files. 
- **Compute:** resampling/feature extraction is per 30 s epoch; 200 val + 200
  TEST cards at T=750, 13 mask lengths, budget 25, n_random 100. Provisional
  preflight budget <=2 h and TEST <=2 h on 16 cores (`--jobs 4`), hard timeout
  12 h total; if exceeded, stop and report, no criterion change. Model fit on
  <=1600 fit windows x 12 features is seconds. No cloud/GPU required.
- **Preflight lock / final lock (fresh SHA-256):** before the first preflight
  byte, `PREFLIGHT_LOCK.json` seals protocol, runner, `sleepedf_io` parser,
  preprocessing, `arch4_wrapper.py`, `pool_transport_wrapper.py`, model
  adapter/features, `SELECTED_RECORDS.tsv`, `SHA256SUMS.txt`, config (lengths,
  mask params, seeds, caps, thresholds), and the no-TEST guard; the guard
  self-test rejects any test-arm id/filename/SHA/URL before burn. Defects
  found pre-TEST may be amended only via logged `PROTOCOL_AMENDMENTS.md`
  (no TEST label access); after preflight they are re-sealed in
  `LOCK_MANIFEST.json` together with the same files and the preflight report.
  Burn manifest authorization and clean commit precede the one-shot
  invocation. Only the frozen runner may read TEST. Any hash, schema,
  channel, sampling-rate or length mismatch is a STOP, not an amendment.

## 7. Risks, counterexamples, what could go wrong
1. **Small TEST cluster:** only 6 TEST subjects / 200 epochs; epochs are not
   independent, so exact binomial can overstate significance. Subject-cluster
   bootstrap is coarse; hits may concentrate in 1–2 subjects. Do not claim
   subject-level or population generalisation.
2. **Coarse preprocessing:** 25 Hz antialias removes >12.5 Hz (spindles,
   beta/gamma) and per-epoch z-score removes absolute amplitude; Wake vs Sleep
   may rely on features attenuated here. If val accuracy is near chance, that
   is a valid negative result; no fs/T/channel tuning.
3. **Label and epoch parsing:** hypnogram annotation strings/durations,
   `Movement time`/unknown stages, and onset rounding could mislabel or drop
   epochs. Verify on fit only; log exclusions; no fallback relabelling.
4. **Class scarcity / subject cap:** Wake epochs are rarer than Sleep; cap or
   exclusion may reduce n below 200; abort `<5/class`; report actual n and
   subject shares.
5. **Donor dominance and fallback:** nearest 6 target donors may come from one
   subject; pooled rule requires >=2 donor subjects, but donor arm has only 6
   subjects, so panels are correlated. Fallback is fixed and must be verified
   against baseline outcomes; shortages are non-issued.
6. **Margin direction:** high pre-edit margin can mark confident, hard-to-flip
   cases; criterion 2 has failed on prior burned external tests (3/50, 33/50).
   No sign flip or policy fitting.
7. **Design optimism / same author line:** pooled m=8/k=4, arch4, and policy
   were selected on prior datasets; Sleep-EDF is new but not independent of
   design evolution. Public labels/benchmarks exist; a PASS is one modest
   external test.
8. **Source/licence/format drift:** PhysioNet page/licence can change; SHA-256
   pins come from `SHA256SUMS.txt`; require ODC-BY 1.0 attribution and exact
   file hashes. EDF+ annotation quirks or missing MNE/pyedflib are structural
   blockers, not reasons to substitute data.

## 8. Human decisions / data needed before lock
1. **Accept or reject the 40-record subset and 6-subject TEST** (23/6/5/6;
   1.99 GB total; TEST 0.30 GB). If 6 TEST subjects is too weak, re-draw a
   larger TEST split from the 153 SC records **before any signal read**, with
   a fully recorded hash rule; otherwise freeze this manifest. Confirm 40
   records is acceptable (the prompt's 30 is illustrative).
2. **Data Steward:** verify and record the manifest's filename-hash selection
   rule/salt (if unreproducible, freeze the TSV itself as pre-registered);
   verify all 40 record hashes against `SHA256SUMS.txt`; lock
   `SELECTED_RECORDS.tsv` SHA-256
   `947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f`.
   Create `PREFLIGHT_LOCK.json` before preflight bytes and `LOCK_MANIFEST.json`
   before any TEST bytes; log any pre-TEST guard/parser/fallback amendments in
   `PROTOCOL_AMENDMENTS.md` without TEST access.
3. **Approve preprocessing:** `EEG Fpz-Cz` only, 100 Hz -> 25 Hz anti-aliased
   (`T=750`), per-epoch z-score, 30 s annotations, labels `0=Wake`,
   `1=N1–N4+REM`, exclusion rules; accept loss of >12.5 Hz.
4. **Approve parser/dependency:** install a pinned EDF/EDF+ reader (or
   artifact-local pure Python parser; MNE/pyedflib are absent from `.venv`);
   SHA-lock it and guard it against TEST before burn.
5. **Approve gate/criteria/no-tuning:** preflight G1–G5 (acc >=0.75,
   L3+^pool >=0.35, transport >=0.50, specificity >=0.85, issued >=20 and
   >=0.50); TEST H1/H2; fixed margin policy (unissued `-inf`, top ceil25%);
   subject-cluster bootstrap descriptive; random/label-permutation/spectral
   controls; no retry.
6. **Authorize roles and the single TEST burn** (Runner/Analyst/Reviewer/
   Hookkeeper; burn row before first TEST byte; final commit after lock).
   Written confirmation is required; this draft does not authorize any signal
   download or TEST access. A formal Lean statement of the endpoint/decision
   rule is possible but no Lean file is written under this draft-only task;
   no machine-checked theorem is claimed.
