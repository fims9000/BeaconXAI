# DRAFT pre-registered protocol (NOT FROZEN): UCI 481 EMG Data for Gestures — external confirmation of pooled-transport v2 gate (m=8, k=4) + fixed gate-blind selective policy

**Status: DRAFT, not frozen, not locked; no dataset, zip, or signal downloaded or read.**
Only public UCI metadata/page and an HTTP HEAD of the zip URL were read while
drafting (2026-12-25). No UCI 481 signal, label row, subject recording, or
archive member was opened; no model fit; no card computed; no `aeon`. Only new
files under `artifacts/external_uci481_protocol_2026_12_26/` were written (this
file and `subject_split_manifest.json`). No other file edited; no commit.
Nothing in this draft authorizes opening TEST: TEST subjects must not be read
until this protocol, config, split, wrapper, runner, and guards are SHA-locked
and a human signs off.

**Dataset.** UCI Machine Learning Repository id **481**, "EMG Data for Gestures",
DOI **10.24432/C5ZP5C**, **CC BY 4.0** (UCI page License block; API `license`
is null), creators N. Krilova, I. Kastalskiy, V. Kazantsev, V.A. Makarov,
S. Lobov (2018; page last updated 2024-04-13). Cite the dataset and DOI in any
use. Planned artifact dir: this directory. Prepared 2026-12-25.

**Bottom line up front.**
1. UCI 481 is **unburned** in this repo (0 hits for 481 / C5ZP5C / "EMG Data
   for Gestures" in `artifacts/burned_tests.md`, `.research/CLAIMS.md`,
   `.research/STATE.md`; only `.research/EXTERNAL_DATA_SCOUT_3.md` mentions it).
2. It is **not an independent modality**: EMG family overlaps the already-used
   `SemgHandMovementCh2`/`SemgHandSubjectCh2` (TRAIN-only exploratory blocks,
   weak results) and UCI 313 sEMG (different cohort, 5 subjects; its preflight
   stopped at val G1, acc 0.5083, TEST never opened). Different cohort and
   different acquisition (8-ch MYO bracelet vs 2-ch forearm), but same
   modality, same 12-feature ET, same gate/policy.
3. This is a **confirmation test of an already-selected gate + fixed policy**
   (m=8/k=4 selected on PTB-XL fold-9 diagnostics; margin policy fixed after
   burned PTB-XL fold-10 and CinC 2017), not a new method and not a gate
   search. UCI 481 was selected by metadata only (`EXTERNAL_DATA_SCOUT_3.md`).
4. Binary subset **rest (class 1) vs fist (class 2)**, chosen from the public
   class definitions alone (no signal inspected). Because we use per-window
   z-score, the trivial amplitude contrast is removed; this tests shape/spectrum
   only and is a deliberately hard, honest version of the contrast.
5. Honest prior is low (EMG-family prior: UCI 313 val acc 0.508; SemgHand weak;
   CinC criterion 2 failed 66.0% vs >=80%): P(STOP at val) is the most likely
   outcome. See §8.

---

## 1. PLAN

### 1.1 Narrow question, unit, targets, reason

**Question.** On a frozen, subject-disjoint external split of UCI 481, binary
subset **class 1 (hand at rest) vs class 2 (hand clenched in a fist)**, using a
pre-specified univariate derivation of the 8 MYO EMG channels, 100 Hz, T=80
(0.8 s) windows, per-window z-score, do standard BEACON cards with
**pooled-transport v2 (`m=8`, `k=4`)** reach:

1. **Criterion 1 (absolute validity):** `L3+^pool >= 30%` of one-shot TEST
   windows with one-sided exact binomial `p < 0.05` vs `p0 = 0.20`;
2. **Criterion 2 (selective validity):** the fixed pre-edit, gate-blind policy
   (`margin_top1_top2_before` descending over **issued** cards, **unissued =
   `-inf`**, top `K = ceil(0.25 n)`) reaches `L3+^pool` precision `>= 80%` at
   coverage `>= 25%`?

**Unit of analysis.** One non-overlapping window of 80 samples (0.8 s at
100 Hz), C=1, per-window z-scored, fully inside a maximal contiguous run of a
target-class label, is a **case/card**. The **subject** is the sampling and
clustering unit (split unit); the recording run and series are lower-level
clusters. One TEST subject contributes up to 2 series x 1 fist run x 3 windows
= 6 fist windows (and a capped number of rest windows).

**Target quantities.** `theta = P(L3+^pool | TEST)` over n sampled TEST cases
(expected n=72); `pi = P(L3+^pool | Q)` where `Q` is the fixed-policy selected
set of size `K = ceil(0.25 n)` (expected 18); coverage `= |Q ∩ issued|/n`. Report
Wilson 95% CIs, one-sided exact binomial p, subject-clustered bootstrap CI,
per-class/per-subject/per-series breakdowns, failure reasons, issued fraction,
transport among issued, specificity among issued, and L4+/L5+ descriptive.

**Reason.** The pooled gate and the corrected selective policy have been
tested only on ECG/other-signal external sources (PTB-XL fold 10: C1 52.5%,
C2 6.0% under a now-fixed `-1.0` unissued bug; CinC 2017: C1 51.5%, C2 66.0%;
UCI 313 stopped at val). A fresh unburned dataset with **36 subjects** allows a
subject-disjoint split with 6 TEST and 6 donor subjects — enough to test
cross-subject donor transport and subject-clustered uncertainty, which the
5-subject UCI 313 could not. Practical reason: establish whether the frozen
gate + fixed policy generalises beyond ECG to a raw EMG source without
reusing burned tests, and record an honest PASS/PARTIAL/FAIL/STOP.

### 1.2 Hypotheses, mechanism, alternative explanations, refutation

- **H1 (Criterion 1).** `theta >= 0.30` and exact one-sided p `< 0.05` vs
  `p0 = 0.20`. *Mechanism:* within a 0.8 s rest/fist window, a short local edit
  (4–24 samples = 40–240 ms) spliced from a held-out target-class donor window
  shifts the ET prediction to the target class, and >= 4 of 8 pooled held-out
  donor windows (from >= 2 donor subjects) produce the same flip, while 100
  random same-length intervals rarely flip (<= 0.10). *Refuted by:* rate
  `< 0.30` or p `>= 0.05`; descriptively, by failure reasons dominated by
  `transport_failed`/`non_specific`, or by > 50% of L3+ hits coming from <= 2
  TEST subjects.
- **H2 (Criterion 2).** Fixed top-margin selection has precision `>= 0.80` at
  coverage `>= 0.25`. *Mechanism:* larger pre-edit top1-top2 margin means a
  clearer rest/fist pattern, so a flip that survives the gates is more likely
  specific/transportable. *Alternative:* high-margin windows are *more* stable
  and harder to flip (CinC 2017: 66.0% precision); low-margin windows are more
  fragile and may pass transport/specificity more often. *Refuted by:*
  precision `< 0.80`, any unissued card in the selected K (coverage `< 0.25`
  at `K=ceil(n/4)`), or the random top-25% control matching/exceeding policy
  precision.
- **Alternative explanations for any PASS:** (a) donor transport dominated by
  1–2 donor subjects (wrapper enforces >= 2 distinct donor subjects only);
  (b) hits concentrated in 1–2 TEST subjects with atypical electrode
  placement/signal; (c) rest class 1 includes pauses/transition windows with
  residual muscle activity (label noise); (d) mean-abs derivation picks up
  movement artefacts rather than EMG; (e) leakage/split/selector/wrapper bug;
  (f) public-dataset/family familiarity and prior design selection. Controls in
  §7 target (a)–(f).

### 1.3 Requirements / Assumptions / Facts

**Requirements.**
- R1 Freeze before TEST: zip SHA-256; subject split; subset labels; channel
  derivation; fs/anti-alias resampling; window/run rule; z-score; caps; seeds;
  model; `BeaconConfig`; wrapper; donor-record definition; fixed policy;
  criteria; abort/STOP rules.
- R2 **TEST subjects are never opened, decompressed, parsed, listed by content,
  or read pre-lock.** Preflight reads central-directory *names* (metadata) and
  parses only fit/donor/val members + README.txt.
- R3 Subject-disjoint arms by subject ID; donor bank never in fit; val never in
  fit/donor; TEST never in fit/donor/val; no re-split; no TEST-derived
  threshold/feature/window/seed.
- R4 One-shot TEST: first read burns TEST permanently; no rerun/retry/
  re-split; any protocol change after lock invalidates the lock and must be
  re-signed before opening TEST.
- R5 Query target is `1 - pred` (no `explain_best_target`); policy is strictly
  pre-edit and gate-blind; unissued cards are always scored `-inf` and rank
  after every issued card.

**Assumptions (must be checked where noted; unverified ones are assumptions,
not facts).**
- A1 Zip has 36 subject folders `01`..`36`, 2 `.txt` recordings each, plus
  `README.txt` (73 members), 10 columns: Time (ms), 8 EMG channels, Class
  (0..7). API `num_instances=30000`, `num_features=0`; page says ~40–50k rows
  per file. Header presence/orientation/parse details **not verified** — see
  §3 preflight; any structural mismatch stops.
- A2 Sampling rate is ~200 Hz (MYO Thalmic bracelet; **page omits fs**). Time
  column is ms. Verified at preflight; no fs guessing.
- A3 Classes 1 and 2 are present for (almost) all subjects; class 7 is not
  performed by all (page), irrelevant to this subset. Class 1 may occur as a
  dedicated rest trial and/or as 3 s pauses; the run rule (§1.4) is
  label-driven and handles either, but run counts/lengths are unverified.
- A4 Each gesture run lasts ~3 s (300 samples at 100 Hz), giving 3 T=80
  windows per run from run start; the last 0.6 s is dropped. Windows start at
  run onset and may include a movement-onset transient.
- A5 The 8 MYO channels have unknown channel-to-muscle mapping and unknown
  rotation between subjects; therefore mean absolute across all 8 channels
  (after per-file per-channel median centering) is the pre-specified univariate
  derivation. A single fixed channel is **not** used (placement-dependent).
- A6 Per-window z-score removes amplitude; rest vs fist remains distinguishable
  only through shape/spectrum/autocorrelation (and 3 of 12 features are
  constant after z-score). This is an assumption, not verified.
- A7 Windows from one run share a label; non-overlapping windows within a run
  are not independent conditional on subject. Subject is the bootstrap cluster.
- A8 Class labels are taken as given (provided by dataset authors); we do not
  clean rest/transition windows or filter by activity (would use signal).
- A9 `pooled_transport_m8_k4_v2` wrapper is used unchanged (SHA below); only
  the supplied `donor_records` vector changes by dataset: here it is the
  **donor subject numeric ID**, so the wrapper's `>= 2 distinct records` check
  becomes `>= 2 distinct donor subjects`.

**Facts (from artifacts/public metadata; no UCI 481 signal read).**
- F1 UCI page/API (checked 2026-12-25): DOI `10.24432/C5ZP5C`, CC BY 4.0;
  static zip URL `https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip`
  returns HTTP 200 on HEAD (no Content-Length; page shows 16.9 MB); page file
  list has 73 files: `EMG_data_for_gestures-master/<01..36>/1_raw_data_*.txt`,
  `.../2_raw_data_*.txt`, and `README.txt`. Example members:
  `EMG_data_for_gestures-master/30/1_raw_data_09-49_21.03.16.txt`.
  Description: MYO Thalmic bracelet, 8 sensors equally spaced around forearm,
  36 subjects, two series each, six (seven) basic static gestures, each 3 s
  with 3 s pause; class 0 unmarked, 1 rest, 2 fist, 3 wrist flexion, 4 wrist
  extension, 5 radial deviation, 6 ulnar deviation, 7 extended palm (not all
  subjects).
- F2 No official subject split; our split is constructed label-blind from
  subject IDs only (hash rule, §1.5). Subject IDs are the only split input.
- F3 Dataset unburned: 0 rows for 481 / DOI in `artifacts/burned_tests.md` and
  `.research/` claims/state; only scout mention
  `.research/EXTERNAL_DATA_SCOUT_3.md`. Family overlap: `SemgHandMovementCh2`
  (TRAIN-only exploratory; prior blocks reported weak L3+) and UCI 313
  (different cohort; `artifacts/external_uci313_2026_12_26/REPORT.md`: val acc
  0.5083, G1 FAIL, STOP, TEST unread). Neither contributes UCI 481 outcomes.
- F4 Frozen standard T=80 `BeaconConfig` (used unchanged across protocols):
  `lengths=(4,5,6,7,9,12,13,16,18,20,24)`, `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
  `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
  `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`,
  `selector="ranked_cal"`, `candidate_selection="length_balanced"`,
  `seed=20261219`.
- F5 Pooled wrapper `pool_transport_wrapper.py`
  (`GATE_VERSION="pooled_transport_m8_k4_v2"`, `M_DONORS=8`,
  `K_THRESHOLD=4`) is the exact PTB-XL fold-10 wrapper, file SHA-256
  `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`; a copy
  is locked here and SHA-checked before use.
- F6 `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300,
  seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12
  features per single-channel window). `logreg_flat` = standardized logistic
  regression `C=1.0` on flattened window, descriptive val baseline only.
- F7 Prior gate/policy outcomes used for design, not for tuning on 481:
  PTB-XL fold 10 (criterion 1 52.5%, criterion 2 6.0%, `-1.0` unissued bug,
  burned); CinC 2017 (criterion 1 51.5%, criterion 2 66.0%, failed); UCI 313
  (stopped at val, acc 0.508, TEST unread). PTB-XL fold 10 is burned and not
  reopened; UCI 313 is not reused here.

**Facts that still require preflight verification (TRAIN-only):** zip SHA/size;
member list exact (36 folders, 2 files each, README); file header/column count;
time unit/Δ; sampling uniformity; class set and run lengths; availability of
classes 1/2 per arm/class; flatline counts; fit/donor/val class availability
and donor eligibility (>= 10 eligible target-class donor windows per class);
wrapper SHA; subject-ID/split match.

### 1.4 Mathematical object (definition; implementation link)

- **Subjects.** `S = {01,...,36}`, disjoint partition
  `S_fit (18) ⊔ S_donor (6) ⊔ S_val (6) ⊔ S_TEST (6)` by the hash rule in
  §1.5; TEST = `{04, 10, 11, 26, 30, 33}` (metadata IDs only).
- **Raw file.** Subject `s`, series `r in {1,2}`: `X^{(s,r)} in R^{N x 8}`,
  time `t in R^N` (ms), class `c in {0,...,7}^N`, `N ~ 40–50k`.
- **Derived univariate signal (label-blind, per file).**
  `b_c = median_i X_{i,c}` over all rows of that file (all classes included);
  `u_i = (1/8) sum_{c=1}^8 |X_{i,c} - b_c| >= 0`. Then resample:
  linearly interpolate `u` onto a uniform 200 Hz grid `t0 + 5 ms * k`
  (verified fs ~200 Hz), then `resample_poly(u, up=1, down=2)` ->
  `u^{100} in R^{K}` at 100 Hz (anti-aliased; Nyquist 50 Hz). *Counterexample:*
  if one channel is noisy/railed, `u` is dominated by it; no channel exclusion
  rule is allowed pre-TEST (would be signal selection); report per-channel
  ranges at preflight.
- **Labels at 100 Hz.** `l_k` = class of the last raw sample with
  `t_i <= t0 + 10 ms * k` (forward fill). Runs = maximal intervals `[a,b)` with
  constant `l = g`, `g in {1,2}`. Only label runs 1 and 2 are used; labels
  0,3,...,7 are excluded.
- **Windows.** For each run of class `g` with `L = b-a >= 80`:
  `w = 0..floor(L/80)-1`, window `v = u^{100}[a+80w : a+80w+80] in R^{80}`
  (no window crosses a label boundary; tail `< 80` dropped). `y_i = 0` for
  `g=1` (rest), `y_i = 1` for `g=2` (fist). A **run** is the lower-level
  cluster; a **subject** is the split/bootstrap cluster.
- **Per-window z-score.** `x = (v - mean(v)) / max(std_pop(v), 1e-8) in R^{80}`;
  case input `X_i = x[None] in R^{80 x 1}`. Excluded window iff raw
  `std_pop(v) <= 1e-12` or non-finite (count reported).
- **Availability and caps.** For subject `s`, class `g`, availability
  `A_{s,g} = sum_r sum_runs floor(L/80)` (expected 6: 2 series x 3 windows).
  Caps per class: **fit 108, donor 36, val 36, TEST 36**. Sample
  `min(cap, A_{arm,g})` windows uniformly without replacement from all arm
  windows of class `g` (`rng = np.random.default_rng(seed_arm + g)`), then
  sort selected cases by `(y_i, subject_id, series, run_start, window_start)`
  to assign `case_index 0..n_arm-1`. Expected `n_arm = 216/72/72/72`;
  `n_TEST = 72` (36/class).
- **Features and model.** `phi(x) = time_series_window_features(X_i,
  n_fft_bands=4) in R^{12}`: `[mean, std, min, max, rms, mad, q25, q75,
  log1p band power x 4]` on the z-scored window. After z-score `mean=0`,
  `std=1`, `rms=1`: 3 of 12 features are constant; 9 vary. Model
  `f_theta: R^{80 x 1} -> [0,1]^2`, `theta` fit on fit arm only
  (`ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
  min_samples_leaf=1, random_state=20261219)` on `phi`). Prediction
  `pred = argmax f_theta(x)`, target `tau = 1 - pred`.
- **Donor bank and pooled gate.** Donor bank = donor-arm sampled windows
  `(X_donor, y_donor)`, with `donor_records[i] = integer donor subject ID`.
  For a query with target `tau`, `_donor_indices(tau, x)` orders correctly
  predicted target-class donor windows by MSE; first two are working donors;
  pooled held-out donors are the first `m=8` eligible donors after excluding
  working donors, enforcing >= 2 distinct `donor_records` (i.e. >= 2 donor
  subjects) by the wrapper's last-slot replacement. Flip iff
  `argmax f_theta(splice(x, donor, mask)) = tau`; **pooled transport pass iff
  `flip_count >= k = 4` of 8**.
- **Card and endpoint.** Standard `BeaconExplainer` semantics unchanged:
  candidate masks over `lengths`; `issued` = a working interval/mask selected;
  `specificity_calibrated` = flip rate over 100 random same-length intervals
  `<= 0.10`; `minimal`, `seam_pass`, `noise_stable`, `delay_pass_unchanged`
  as in `beaconxai/explainer.py`; seam/delay held-out donors remain base
  `pool[2:4]` (wrapper unchanged).
  **`L3+^pool = issued & pooled_transport_pass & specificity_calibrated`**
  (NOT original BEACON L3+). `L4+^pool` adds minimal/seam/noise;
  `L5+^pool` adds delay unchanged. Report L4/L5 descriptively.
- **Fixed policy score.** Pre-edit probabilities `p = f_theta(x)` before any
  edit; `M = p_(1) - p_(2) = |p_1 - p_0| in [0,1]` (binary collinearity:
  `M = |p1-p0|`, `p_target_before = (1-M)/2`; ranking by M descending =
  most-confident base prediction). `s_i = M_i` if issued, **`s_i = -inf` if
  unissued**. Rank by `s_i` descending, ties by `case_index` ascending; every
  finite issued score (>= 0) ranks before `-inf`. Select `K = ceil(0.25 n)`.
  `coverage = |Q ∩ issued|/n`, `precision = |Q ∩ L3+^pool|/K`.
- **Estimands and decision.** `theta_hat = (1/n) sum_i 1[L3+^pool_i]`,
  `pi_hat = |Q ∩ L3+^pool|/K`, coverage as above; criteria in §6.
- **Extremes and exclusions.** Non-finite raw value or parse/shape error ->
  STOP (pre-lock) or ABORT (post-lock), no partial substitution. Flatline
  window excluded; run `< 80` dropped; if a class has `< 5` sampled TEST
  windows -> ABORT; if donor arm has `< 10` eligible target-class windows per
  class (needed for 2 working + 8 pooled) -> preflight STOP. If all val/TEST
  cards are unissued -> criterion 2 coverage 0 (fail), no fallback. If all K
  selected are issued, coverage = K/n >= 0.25 automatically; if any selected
  is unissued, coverage < 0.25 at K=ceil(n/4) and criterion 2 fails.

### 1.5 Subject split (explicit, label-blind, hash-based)

Rule: `h_s = sha256("2026122602|" + two_digit_subject_id)` hex; sort all 36
subjects by `h_s` ascending; ranks 0–17 = fit, 18–23 = donor, 24–29 = val,
30–35 = TEST. This was computed from subject IDs/folder names only (public
metadata; no signals). `subject_split_manifest.json` contains full hashes and
arms.

| arm | n | subject IDs |
|---|---|---|
| fit | 18 | 02, 03, 07, 08, 12, 13, 14, 15, 18, 19, 25, 27, 28, 29, 31, 34, 35, 36 |
| donor | 6 | 05, 09, 21, 22, 24, 32 |
| val | 6 | 01, 06, 16, 17, 20, 23 |
| **TEST** | **6** | **04, 10, 11, 26, 30, 33** |

Preflight must verify: archive contains exactly folders `01`..`36`; each has
exactly 2 series files; arms disjoint and union = `{01..36}`; TEST folders
exist (name listing only); no re-split. No official UCI 481 split exists.

---

## 2. Dataset acquisition, parsing, preprocessing protocol

1. **Download (pre-lock, human-authorized).** Fetch the static zip URL above
   into `/tmp/opencode/uci481/` (outside repo); retry with backoff on transient
   network errors; record bytes and SHA-256; no alternate URL/mirror without
   STOP. 16.9 MB zip, 73 members expected; ~325 MB unpacked equivalent (only
   fit/donor/val members + README are parsed pre-lock).
2. **Member enumeration (metadata only).** Read the zip central directory;
   verify exact member set: 36 folders x 2 files matching
   `EMG_data_for_gestures-master/(0[1-9]|[12][0-9]|3[0-6])/[12]_raw_data_.*\.txt`
   plus `EMG_data_for_gestures-master/README.txt`. Ignore `__MACOSX`/`.DS_Store`
   only if present and reported; any other extra file -> STOP.
3. **Pre-lock reading.** Parse README.txt and the 30 files of
   fit/donor/val subjects only (`{02,03,07,08,12,13,14,15,18,19,25,27,28,29,
   31,34,35,36}`, `{05,09,21,22,24,32}`, `{01,06,16,17,20,23}`). TEST subject
   members (`04,10,11,26,30,33`) must never be decompressed/opened; loader
   raises a guard error on any TEST member pre-lock. Record SHA-256 of each
   loaded member.
4. **Parse rule.** File = plain text; skip exactly one leading non-numeric
   header line if present (record whether header existed); require 10 numeric
   columns; time in ms non-decreasing; channels finite; class integer in
   `{0..7}`. Any violation -> STOP. Record per-file N, time span, class
   counts, per-channel min/max/median and clipped/missing counts.
5. **Sampling-rate guard.** Compute Δt per file from time column. Require
   median Δt in `[4.9, 5.1] ms` and >= 99% of `|Δt - median| <= 1.0 ms`;
   otherwise STOP (page omits fs; no guess, no alternate resampling factor).
   Interpolate to uniform 200 Hz grid then `resample_poly(up=1, down=2)` ->
   100 Hz; verify output length `~ floor(span*100)+1`.
6. **Signal/label derivation** exactly as §1.4: per-file per-channel median
   centering, mean absolute across 8 channels, resample, forward-fill labels
   to 100 Hz, maximal runs of labels 1 and 2, non-overlapping T=80 windows
   from run start, tail < 80 dropped, flatline excluded (std <= 1e-12), per
   window z-score.
7. **Availability report (fit/donor/val only).** Per subject/series/class run
   counts and lengths; per arm/class available windows; sampled `n_arm`;
   excluded windows; label-run histogram; if fit/donor/val class 1 or 2 has
   `< 5` windows in any arm -> STOP; if donor arm has `< 10` windows per class
   -> STOP; if donor arm has `< 2` subjects -> impossible by split but assert.
8. **Model fit (pre-lock, fit only).** Fit `extra_trees_current12` on fit arm
   (cap 108/class; expected 216 windows). Donor bank = donor arm (expected
   72 windows). Val = val arm (expected 72 windows). No test/holdout use.
9. **Val scoring (pre-lock, val only).** Run standard cards with the pooled
   wrapper on all val windows (expected 72), compute G1–G5 (§3). Val result is
   a no-burn gate, not a tuning set; val policy diagnostic is descriptive.
   If gate fails -> STOP (TEST never opened, dataset remains unburned). If gate
   passes -> freeze config/val report/SHA manifest, human sign-off, append
   one-shot TEST burn row, then open TEST once.
10. **TEST (one-shot, after lock only).** Open the 12 TEST files
    (`{04,10,11,26,30,33}` x 2 series) once; apply the frozen parser,
    preprocessing, sampling (seed), model, donor bank, wrapper, and policy
    unchanged. Score all TEST windows; write report with all §6 quantities;
    append final burn/result row. Any execution failure after first TEST open
    -> ABORT (burned); no retry.

---

## 3. Preflight abort/stop conditions and no-burn gate (val)

**STOP (pre-TEST; TEST unread, dataset remains unburned, no retry/re-split):**
zip/member structural mismatch; subject ID/split mismatch; fs guard fail;
non-finite/parse failure; missing class 1/2 or `< 5` available windows in
fit/donor/val; `< 10` donor windows per class or `< 2` donor subjects;
donor eligibility `< 10` correct target-class windows for some val card;
wrapper SHA mismatch; split overlap; guard test failure; val no-burn gate
failure.

**No-burn gate on val only (all required; thresholds frozen from prior
protocols for comparability; no relaxation after seeing val):**
- G1 val accuracy `>= 0.75` (>= 54/72 expected).
- G2 val `L3+^pool >= 0.35` (>= 26/72 expected).
- G3 pooled transport among issued `>= 0.65`.
- G4 specificity among issued `>= 0.80`.
- G5 issued `>= 20` and issued fraction `>= 0.50` (>= 36/72 expected).
If any G fails -> STOP. Val-threshold rates computed against actual n_val.

**ABORT (after first TEST read; TEST burned; 0 confirmatory cards reported):**
`< 5` sampled TEST windows in either class; subject overlap or guard/lock/SHA
violation; TEST member inconsistent with preflight structure; wrapper raises
(e.g., `< 8` eligible pooled donors); any execution failure before all TEST
cards are scored. No partial/retry/alternative.

---

## 4. Model, standard card config, pooled gate v2

- **Primary model:** `extra_trees_current12` as F6, fit on fit-arm windows
  only (expected 216, cap 108/class). `logreg_flat` on flattened 80-dim
  windows is a val-only descriptive baseline; not run on TEST and does not
  select the model. Rationale: continuity with frozen pooled-gate v2 pipeline
  and prior protocols; EMG-family prior is weak (F3/F7).
- **Card config:** exact F4 standard T=80 `BeaconConfig`; `target=1-pred`;
  per-case seed `CASE_SEED_BASE + case_index` (`2026122607 + i`).
  `selector="ranked_cal"` and `candidate_selection="length_balanced"` are
  gate-conditioned selection heuristics inherited from the frozen config
  (disclosed); they do not use the final pooled gate and are not the fixed
  policy.
- **Pooled gate:** exact `PooledTransportExplainer` from the locked
  `pool_transport_wrapper.py` (`m=8`, `k=4`), `donor_records` = donor subject
  numeric ID aligned to donor rows. Working donors first 2; pooled held-out =
  next 8 eligible after excluding working, with wrapper's `>= 2 distinct
  donor_records` rule; seam/delay donors remain `pool[2:4]`. Report per card:
  pooled flip count, distinct donor subjects among 8, and share of cards with
  all 8 donors from <= 2 subjects (descriptive diagnostic).
- **Donor-bank risk check:** report distinct donor subjects per card and
  counts; if most cards have 7–8 of 8 donors from one subject, transport is
  effectively one-subject and must be stated as such.
- **Issued definition:** issued iff card has a selected interval/mask; no
  working interval -> unissued. L3+/L4+/L5+ definitions in §1.4.

---

## 5. Fixed gate-blind selective policy (criterion 2; no fit)

- For each TEST card, compute strictly pre-edit `margin_top1_top2_before =
  M = p_(1) - p_(2)` from the model probabilities before any edit. It uses no
  post-edit probability, no gate boolean, no target, no donor outcome, no W.
- Score `s_i = M_i` if issued, `s_i = -inf` if unissued; sort all n TEST
  cards by `s_i` descending, ties by `case_index` ascending; select
  `K = ceil(0.25 n)`. Every issued card ranks before every unissued card;
  `-inf` never outranks an issued score. This is the pre-registered fix for
  the burned PTB-XL `-1.0` unissued scoring bug.
- Criterion 2 passes iff `coverage = |Q ∩ issued|/n >= 0.25` and
  `precision = |Q ∩ L3+^pool|/K >= 0.80`. At expected n=72, K=18: all 18
  selected must be issued and >= 15 must be `L3+^pool` (83.3%; Wilson 95% CI
  for 15/18 [60.8%, 94.2%]).
- No logistic fit, no fallback, no threshold/sign tuning. Val-only policy
  diagnostic (K=18 of 72) is reported but is **not** a gate and must not change
  the rule; random top-25% comparator in §7.
- Collinearity disclosure: in binary, `M=|p1-p0|` and
  `p_target_before=(1-M)/2`; ranking by M descending equals ranking by lowest
  target-before probability. Direction is pre-registered, not learned.

---

## 6. TEST criteria, decision rule, and analysis

- **Criterion 1 (absolute validity, co-primary):** `k/n >= 0.30` AND one-sided
  exact binomial p `< 0.05` vs `p0=0.20`
  (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`). At expected
  n=72: minimum k=22 (30.56%, exact p=0.0221; Wilson 95% CI [21.1%, 42.0%]);
  k=21 gives 29.17% (< 30%). If actual n differs (only if availability < cap),
  use actual n: minimum k with `k/n>=0.30` and exact p<0.05; report thresholds.
- **Criterion 2 (selective validity, co-primary):** fixed policy selects
  K=ceil(0.25n); coverage `>= 0.25` (all K issued at expected n=72) and
  precision `>= 0.80`. At n=72, K=18: require 18 issued and >= 15 L3+^pool.
- **Decision rule:** `PASS` = C1 AND C2; `PARTIAL` = C1 only; `FAIL` = C2
  only or neither; `ABORT` (burned, 0 cards) = < 5 sampled TEST windows per
  class, subject overlap, SHA/lock/guard/loader violation, or execution
  failure before all TEST cases are scored; `STOP` (pre-TEST, unburned) = any
  §3 preflight/gate failure. No retry, no re-split, no threshold/policy/model/
  subset change after first TEST read.
- **Pre-specified descriptive analysis:** per-class, per-subject, per-series
  `L3+^pool`; failure reasons (no working interval, transport_failed,
  non_specific, minimal/seam/noise/delay); issued fraction; pooled transport
  among issued; specificity among issued; pooled flip-count histogram
  (0..8); distinct donor subjects per card; selected set indices/scores;
  random top-25% control distribution; TEST base accuracy; subset label/run
  provenance counts.
- **Subject-clustered bootstrap (pre-specified).** Clusters = the 6 TEST
  subject IDs. Resample 6 subjects with replacement B=10,000 times (seed
  2026122610). For each resample: (i) pooled `theta_b` over all sampled TEST
  windows of resampled subjects (with multiplicity); (ii) `precision_b` =
  `L3+^pool` count among the original selected set Q (fixed selection from the
  TEST run) divided by the number of Q cases belonging to resampled subjects
  (if denominator 0, skip). Report percentile 95% CIs. Also report per-subject
  L3+ counts/rates, share of hits from the top subject, and number of
  subjects contributing any hit. With 6 clusters the bootstrap is coarse and
  exact binomial treats cases as independent (anti-conservative); the decision
  remains on the pre-registered criteria.
- No post-TEST analysis can upgrade FAIL/PARTIAL to confirmatory PASS.

---

## 7. Baselines, controls, fairness, evidence levels, novelty

- **Baselines:** (i) all TEST cases (criterion 1 base rate and class
  composition); (ii) random top-25% selection (10,000 uniform K-subsets, seed
  2026122608; null distribution for policy precision); (iii) `logreg_flat`
  val accuracy (descriptive, val only); (iv) built-in specificity control
  (100 random same-length intervals; expected flip rate <= 0.10); (v)
  label-permutation fit on fit arm (shuffle fit labels, seed 2026122609, same
  ET; val accuracy expected ~0.50); (vi) synthetic fixture positive control
  (known class-dependent envelope/spectrum) run through the full model+card
  path to check the pipeline can issue `L3+^pool` cards at all (fixture-level
  only, not evidence on UCI 481).
- **Guard/unit tests before lock:** loader raises on any TEST/future subject
  member pre-lock (synthetic + real central directory names only); split
  subject-disjointness and expected TEST IDs; scoring test with issued
  positive high margin, issued lower margin, unissued (-inf) — assert unissued
  always ranks last, never `-1.0`; all-unissued returns coverage 0 and
  criterion 2 false; tie handling; run/window rule (no cross-label windows);
  deterministic sampling seeds; T=80 and `BeaconConfig` round-trip; wrapper
  m=8/k=4 and >= 2 donor-record rule; exact `L3+^pool`/`L4+^pool`/`L5+^pool`
  definitions; per-file month/day in filename irrelevant to order.
- **Fairness/leakage:** fit/donor/val/TEST subject-disjoint by ID; donor bank
  never in fit; val never fit/donor; TEST never opened pre-lock; no
  TEST-derived feature/window/threshold/seed; policy pre-edit and gate-blind;
  one primary model; one subset; no multiple policy comparisons; per-file
  median baseline is label-blind; labels only used for windows/targets;
  no use of the official UCI page's public label distribution beyond metadata;
  all preprocessing deterministic.
- **Evidence levels distinguished:** (1) synthetic fixture/unit tests;
  (2) fit/donor TRAIN; (3) val (6 subjects); (4) frozen one-shot TEST (6
  subjects, 72 windows); (5) deployment/generalisation = not tested. A TEST
  PASS is level 4 for rest-vs-fist, mean-abs 8-ch, 100 Hz, T=80, this
  acquisition only — not EMG generalisation, not a new method.
- **What is NOT novelty:** UCI 481 dataset, mean-abs of 8 MYO channels,
  100 Hz/T=80 windows, per-window z-score, subject hash split, ET current12,
  pooled gate v2 (selected on PTB-XL fold 9), fixed margin policy (fixed after
  PTB-XL/CinC), subject-clustered bootstrap, or another external test. At most
  this is the first frozen one-shot test of pooled gate v2 + fixed gate-blind
  `-inf` policy on an unburned 36-subject EMG source with 6 donor and 6 TEST
  subjects; the result (PASS/PARTIAL/FAIL/STOP), positive or negative, is the
  contribution.

---

## 8. Resources, SHA-lock, risks/counterexamples, honest prior, human decisions

**Download/compute (after human approval only).** One zip (16.9 MB, 73
members); parse 30 fit/donor/val files pre-lock, 12 TEST files post-lock;
expected sampled windows 216 fit + 72 donor + 72 val + 72 TEST; val cards 72
pre-lock; TEST cards 72 post-lock. Budget <= 1 CPU-h, < 1 GB RAM, no GPU, no
`aeon`; cache under `/tmp/opencode/uci481/` outside repo.

**SHA-lock checklist before any TEST read:** freeze this protocol; config JSON
(split salt/assignment, class mapping 1->0/2->1, mean-abs derivation, fs
guard, resample 200->100 Hz, run/window rule, T=80, z-score, caps 108/36/36/36,
seeds, model, `BeaconConfig`, gate `m=8/k=4`, donor_records=subject ID, policy
rule, criteria, abort/STOP); `subject_split_manifest.json`; zip bytes/SHA-256;
hashes of the 30 loaded fit/donor/val members + README; wrapper copy SHA
(assert `adf0d511...e321f61`); runner and guard-test SHAs; `beaconxai/explainer.py`
SHA; val preflight report (G1–G5 outcome, val policy diagnostic, donor
diagnostics); burn manifest; git clean commit; human sign-off. Then append the
one-shot TEST burn row **before** opening any TEST member. Any TEST open burns
it permanently.

**Risks / counterexamples / what can go wrong.**
1. **z-score removes amplitude (dominant risk).** Rest vs fist is trivially
   separable by amplitude; after per-window z-score, rest noise is scaled to
   unit variance just like a fist burst. Val accuracy may fail G1 (UCI 313
   preflight acc 0.508; SemgHand ET weak). STOP at val is the most likely
   outcome; no tuning to rescue it.
2. **Mean-abs collapses spatial pattern.** 8-ch mean absolute is
   placement-robust but discards which muscle group is active; a noisy/railed
   channel can dominate; movement artefacts can mimic bursts. Single-channel
   choice is worse because MYO electrode-to-muscle mapping/rotation is
   unknown.
3. **Bandwidth/window loss.** 100 Hz Nyquist 50 Hz discards 50–150 Hz EMG
   band (most EMG power; only low-frequency/low-band content remains); T=80
   with 3 windows/run drops the last 0.6 s of each 3 s gesture; windows start
   at run onset and may include transient; runs may be shorter than 240
   samples, reducing n below 72 (abort only at < 5/class).
4. **Class 1 semantics/caps.** Whether class 1 occurs as dedicated rest trials
   or as 3 s pauses is unverified; if pauses dominate, rest has many runs and
   is subsampled to 36/arm, while fist has exactly 6 windows/subject (all
   used). Rest windows may include residual post-gesture activity (label
   noise). Caps equal fist availability, so n=72 expected only if each run
   gives >= 3 windows.
5. **Donor transport is mostly one-subject.** Donor arm has 6 subjects, but
   `_donor_indices` is nearest-neighbour MSE; 8 pooled donors likely come from
   1–2 subjects (wrapper replaces only the last slot if all one subject).
   Report distinct donor subjects per card; transport may be within-subject
   trial transfer for most donors.
6. **Subject clustering / power.** Test has 6 subjects, 72 windows; effective
   n ~ 6 clusters; hits may concentrate in 1–2 subjects. Exact binomial is
   anti-conservative; cluster bootstrap with 6 clusters is coarse. Criterion 2
   needs 15/18 (true pi=0.80 -> ~50% power; pi=0.85 -> ~72%); a true 0.80
   policy often fails. Criterion 1 at true theta=0.30 has ~50% power, at 0.35
   ~82%. Report CIs and per-subject rates, not only the binary decision.
7. **Design selection / family prior.** m=8/k=4 and the policy were selected on
   prior data; EMG family (SemgHand, UCI 313) is already used; dataset choice
   came from a metadata scout; design optimism remains. No gate search on 481.
8. **Public labels / pre-lock blindness.** Labels are public in the dataset;
   confirmatory integrity rests on signal blindness before lock, frozen code,
   SHA lock, and one-shot scoring. Never read TEST files/rows pre-lock; only
   metadata names and README.
9. **Implementation.** `_donor_indices` requires `>= 10` eligible correct
   target-class donors/class (2 working + 8 pooled); if donor accuracy is low,
   wrapper raises -> ABORT (no m/k relaxation). `.txt` header/column/ms/time
   unit, label-run mapping, and resample alignment can differ from metadata;
   structural mismatch stops; no silent remap. Scoring bug regression must be
   unit-tested (`-inf`, never `-1.0`).
10. **Compute/download.** Zip HTTP HEAD 200 but no Content-Length; page shows
    16.9 MB; download may differ/fail; no mirror without STOP; ensure cache
    outside repo and SHA-locked.

**Honest prior (judgment, not data).** UCI 481 gives the best subject pool of
the metadata-scout candidates (36 subjects, 6 donor + 6 TEST possible), which
fixes the thin-split weakness of UCI 313. But the 12-feature ET at 100 Hz/T=80
was weak on the EMG family (UCI 313 val acc 0.508, G1 fail; SemgHand ET weak),
and z-scoring removes the amplitude cue that makes rest vs fist easy. I
estimate `P(no-burn gate passes, mostly G1/G2) ~ 0.15–0.30`;
conditional on gate, `P(criterion 1) ~ 0.35–0.50`; conditional on gate+C1,
`P(criterion 2) ~ 0.15–0.25`. Overall `P(PASS both) ~ 0.02–0.05`,
`P(PARTIAL) ~ 0.07–0.12`; most likely outcome is STOP at val or
PARTIAL/FAIL. A negative/STOP is a valid result and should be recorded.

**Human decisions / data needed before lock.**
1. Accept or reject the EMG-family overlap (SemgHand/UCI 313 different
   cohort; no UCI 481 outcomes used) and the low prior; decide whether a
   fresh 36-subject EMG test is worth the run given the weak family prior.
2. Approve subset **rest (1) vs fist (2)** (metadata-only choice; amplitude
   cue removed by z-score), mean-abs 8-ch with per-file median centering,
   200->100 Hz resampling, T=80, non-overlapping windows from run start; no
   alternative channel/subset tested.
3. Approve split salt/rule and arms (fit 18 / donor 6 / val 6 / TEST 6; TEST
   `{04,10,11,26,30,33}`); approve caps 108/36/36/36 per class (expected
   n_TEST=72, K=18) and abort `<5/class`.
4. Approve `donor_records` = donor subject ID (wrapper unchanged; enforces
   `>= 2` donor subjects), `m=8/k=4`, ET current12 primary, F4 config,
   per-case seeds, G1–G5 no-burn gate, and no-tuning/no-retry rule.
5. Approve fixed policy (`margin_top1_top2_before` desc, unissued `-inf`,
   K=ceil(25%)), co-primary criteria, subject-clustered bootstrap, and the
   reporting of L4+/L5+/failure reasons.
6. Authorize zip download (16.9 MB) and compute; name Data Steward (zip/SHA
   and config lock), Reviewer (guard/leakage check), Hookkeeper (tests);
   authorize one-shot TEST burn row only after gate PASS; confirm CC BY 4.0
   attribution (Krilova et al., DOI 10.24432/C5ZP5C), no `aeon`, and that no
   TEST member is opened pre-lock.

---

## 9. Pre-freeze Amendments 1–3 (2026-12-25, after TRAIN-only preflight STOP)

**Status: DRAFT, pre-freeze, no TEST read.** The original TRAIN-only preflight
(2026-12-25) stopped before window build/model/val on three TRAIN-only findings
(B1 sampling rate ~1000 Hz vs assumed 200 Hz; B2 one 9-column line in subject
34/1; B3 run lengths ~1.72 s vs assumed ~3 s). The original STOP is retained
verbatim in `artifacts/external_uci481_2026_12_26/prior_stop_report.json`
(and `REPORT_prior_stop.md` / `BLOCKERS_prior_stop.md`). It was based on the 60
fit/donor/val files only; TEST subjects `{04,10,11,26,30,33}` were never
opened. The following amendments are pre-freeze clarifications based only on
those TRAIN-only facts; they do not change the subject split, toggles, model,
wrapper, gate (`m=8`, `k=4`), fixed policy, or cap maxima, and they were fixed
before any TEST read.

### Amendment 1 — sampling rate and resampling (~1000 Hz → 100 Hz)

Observed in all 60 fit/donor/val files: median Δt = 1.0 ms (implied ~1000 Hz),
with ~98.6–99.9% of Δt within 1.0 ms of the median (1 ms ticks, occasional
2–4 ms gaps). The prior 200 Hz assumption (A2) and guard (`median Δt in
[4.9, 5.1] ms`, §§1.4/2.5) are hereby superseded for preflight/lock:

- **fs guard:** per file, require **median Δt in [0.9, 1.1] ms** and at least
  **95%** of `|Δt − median| <= 1.0 ms`; record median/min/max Δt, fraction and
  implied fs. Any failure -> STOP pre-lock (or ABORT post-lock).
- **Resampling:** linear interpolation of `u` onto a uniform **1000 Hz** grid
  `t0 + 1.0 ms * k`, then `resample_poly(up=1, down=10)` → **100 Hz**
  (anti-aliased, Nyquist 50 Hz). Verify output length ≈
  `ceil((floor(span_ms/1.0)+1)/10)` and align with labels below.
- **Labels:** unchanged forward fill at 100 Hz:
  `l_k` = class of the last raw sample with `t_i <= t0 + 10 ms * k`.
- **T=80** at 100 Hz = 0.8 s; per-window z-score (population std floor 1e-8;
  exclude raw window if `std <= 1e-12` or non-finite) unchanged.

### Amendment 2 — run/window acceptance and counts (multiple windows/run)

Raw label runs 1 (rest) and 2 (fist) occur ~2 times per class per file; median
run duration ~1721.5 ms (class 1) and ~1738.5 ms (class 2), range ~1.1–4.1 s.
The A4 ~3 s / 3-window-per-run expectation is withdrawn:

- At 100 Hz, for each maximal constant-label run `[a,b)` of class `g in {1,2}`
  with `L = b-a >= 80`, take `w = 0..floor(L/80)-1`, window
  `v = u100[a+80w : a+80w+80]` (non-overlapping, fully inside the same-label
  run, tail `<80` dropped). **Multiple windows per run are allowed**;
  `y=0` for `g=1` (rest), `y=1` for `g=2` (fist). Runs with `L<80` yield 0
  windows.
- Availability `A_{s,g}` is the actual count over runs/series at 100 Hz.
  **Caps max values are unchanged:** fit 108, donor 36, val 36, TEST 36 per
  class; sample `min(cap, A_{arm,g})` uniformly without replacement
  (`rng = default_rng(seed_arm + g)`), then canonical sort by
  `(y, subject, series, run_start, window_start)`. Expected `n_arm` is
  `2 * min(cap, A_{arm,g})` measured at preflight (not assumed 216/72/72);
  report actual availability and sampled n.
- **Explicit `seed_arm` (clarifying missing numeric values in §1.4):**
  fit `2026122603`, donor `2026122604`, val `2026122605`, TEST `2026122606`
  (sequence between split salt `2026122602` and case seed base `2026122607`).
- Preflight STOP if any fit/donor/val class has `<5` available windows, or
  donor has `<10` windows per class or `<2` donor subjects. Subject split
  (`fit 18 / donor 6 / val 6 / TEST 6`, TEST `{04,10,11,26,30,33}`) is
  unchanged.

### Amendment 3 — deterministic malformed-line rule

Subject `34` series `1` (`1_raw_data_10-51_07.04.16.txt`, fit arm, file line
79766) has 9 columns (missing class); all other 59 allowed files parse with
10 numeric columns. The strict "any column-count violation -> STOP" rule in
§2 step 4 is amended for pre-freeze/lock:

- **Drop** any data line that is not parseable as **exactly 10 numeric
  columns** (wrong field count or non-numeric token); **count and disclose**
  per file (file line, field count, preview) in the preflight report. **Do not
  drop the subject** solely for such lines.
- Retain hard STOP checks on remaining rows: all 8 channels finite, class
  integer in `{0..7}`, time non-decreasing, header optional (≤1 leading
  non-numeric line skipped). Any hard violation -> STOP pre-lock, ABORT
  post-lock.
- **Apply identically at TEST** (same parser code, guarded read only after
  lock). Record dropped-line counts/rows for every loaded file.

**Pre-freeze record.** Amendments 1–3 were written 2026-12-25 after the
TRAIN-only STOP, before any model fit, val scoring, freeze, lock, or TEST
read. The prior STOP remains documented; this section does not claim a passed
gate. Any later protocol change invalidates a lock and requires re-signing.
