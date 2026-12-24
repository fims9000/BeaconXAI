# DRAFT pre-registered protocol (not frozen): external UCI 313 sEMG DB1 test of pooled-transport v2 + FIXED gate-blind policy

**Status: DRAFT, not frozen, no dataset/signal downloaded or read.** Only this
new file was written; no other file edited; no commit; no `aeon`; no model fit
or card computed. Public UCI metadata/page only (checked 2026-12-24). UCI 313
is unburned (no UCI-313/DOI row in `artifacts/burned_tests.md`; the only hit in
the repo is the metadata scout `.research/EXTERNAL_DATA_SCOUT_2.md`). PTB-XL
fold 10 is **burned** and is not reopened or used for tuning here.

**Honest bottom line up front.** This is a **thin, low-prior mechanics test**,
not a strong subject-generalisation test. DB1 has only five subjects; the
proposed split leaves **one donor subject and one TEST subject**. A PASS would
be evidence for this one subject/acquisition/subset only. If subject-level
external confirmation is required, UCI 313 DB1 is not the right dataset; the
human should decide whether to stop or accept a narrow mechanics-only test.
DB2 is excluded from the primary test (one subject over three day files; no
subject ID establishing independence from DB1).

**Scoring-bug fix under test.** The burned PTB-XL fold-10 test met criterion 1
(`L3+^pool` 105/200 = 52.5%, p = 2.3e-24) but failed criterion 2 (selective
3/50 = 6.0%) because unissued cards scored `-1.0` outranked negative issued
logits. This protocol fixes the policy to a **fixed, pre-edit, gate-blind
`margin_top1_top2_before` ranking with unissued cards assigned `-inf`**, and
uses a fresh unburned dataset. The policy is not fitted and not tuned on UCI
313.

## 1. PLAN

### 1.1 Question, unit, estimands, reason

**Question.** On DB1 of UCI 313 (two selected hand grasps, Tip vs Hook), do
standard BEACON cards with pooled-transport v2 (`m=8, k=4`) reach (1)
`L3+^pool >= 30%` of one-shot TEST windows with one-sided exact binomial
`p < 0.05` vs `p0 = 0.20`, and (2) selective `L3+^pool >= 80%` at coverage
`>= 25%` using the fixed pre-edit margin policy?

**Unit of analysis.** One non-overlapping 0.8 s window (`T=80` samples at
100 Hz, `C=1`, per-window z-scored) is a **case**; the subject is the cluster
(and trial is a lower-level cluster). A TEST trial contributes up to 7
windows. Primary analysis is case-level; clustering is reported (§6.5).

**Target quantities.** `theta = P(L3+^pool | TEST)` over n sampled cases
(cap 30/class; expected n=60). `pi = P(L3+^pool | selected top
ceil(0.25 n) cards)` with coverage `ceil(0.25 n)/n`. Report Wilson 95% CIs,
one-sided exact binomial p, trial-clustered bootstrap CI, per-class/per-trial
breakdowns and failure reasons.

**Reason.** The pooled-transport v2 gate was selected on PTB-XL fold 9 and
met criterion 1 on the one-shot fold-10 test, but the co-primary selective
claim failed for an implementation/scoring reason. A fresh unburned source
dataset is needed to test the **fixed** policy + gate without reusing burned
data. UCI 313 adds a new source dataset and a different physical signal (raw
forearm sEMG) but is **in the same EMG family** as previously used SemgHand
datasets; it is not a new modality and not a new method.

### 1.2 Hypotheses, mechanism, alternatives, refutation

- **H1 (criterion 1).** `L3+^pool >= 0.30` and exact one-sided p `< 0.05` vs
  `p0 = 0.20`. *Mechanism:* 40-240 ms local edits (mask lengths 4-24 samples)
  within 0.8 s sEMG bursts produce target-class flips that survive majority
  transport over 8 held-out donor windows and the specificity gate.
  *Refuted by:* rate `< 0.30`, or p `>= 0.05`; also, descriptively, if
  failures are dominated by `transport_failed`/`non_specific` or if >50% of
  L3+ hits come from <=2 TEST trials / a single grip.
- **H2 (criterion 2).** Fixed margin top-`ceil(0.25 n)` selection has
  precision `>= 0.80` at coverage `>= 0.25`. *Mechanism:* higher pre-edit
  top1-top2 margin means a clearer class-specific sEMG pattern, so an edit
  that flips the class is more likely to be specific and transportable.
  *Alternative:* high-margin windows are harder to flip or edits are
  less specific; low-margin windows are more fragile. *Refuted by:* precision
  `< 0.80`, selected set containing unissued cards (coverage `< 0.25`), or
  random top-25% selection matching/exceeding policy precision.
- **Alternative explanations:** (a) single-subject/idiosyncratic trial effect
  (TEST one subject); (b) donor windows from one donor subject/trial (only
  within-subject transport); (c) rest/transition windows inflated by
  per-window z-score; (d) arbitrary metadata-only channel/grip choice; (e)
  public-dataset/family familiarity; (f) leakage or split/selector error.
  Controls in §7 target (a)-(f).

### 1.3 Requirements / Assumptions / Facts

**Requirements.**
- R1 Freeze: dataset/access, file hashes, label/subset/channel, downsampling,
  T, windowing, z-score, subject split, caps, seeds, model, `BeaconConfig`,
  pooled wrapper, fixed policy, gates, criteria, abort rule.
- R2 TEST subject file is never opened/read/listed before SHA lock; preflight
  reads only fit/donor/val subject files.
- R3 Subject-disjoint arms; no re-split; no TEST-derived threshold, feature,
  or score; no tuning after first TEST read.
- R4 One-shot TEST: any open burns it permanently; no rerun/retry.
- R5 Query target is `1 - pred`; no `explain_best_target`; policy is strictly
  pre-edit and gate-blind; unissued cards are always ranked after issued.

**Assumptions.**
- A1 Metadata is accurate: DB1 5 `.mat` files, each 12 matrices (6 grips x 2
  channels), each DB1 matrix 30 trials x 3000 samples at 500 Hz; six grips
  are repeatedly performed over 6 s trials. Actual matrix orientation/keys
  must be verified at preflight; shape mismatch stops (no silent transpose
  beyond exact `(3000,30)` to `(30,3000)`).
- A2 The two selected grips (`Tip`, `Hook`) contain localized sEMG bursts
  with distinct activation patterns. **This is not verifiable from metadata
  and no signal was inspected to choose them**; it is an assumption.
- A3 `*_ch1` is the same physical electrode channel across subjects and
  informative for both grips; UCI metadata does not state which is flexor vs
  extensor. `ch2` is unused (disclosed limitation).
- A4 Per-window z-score removes gain/amplitude; classification uses shape.
- A5 DB2 is one subject across three day files with different trial length
  (5 s); no subject ID proves distinctness from the five DB1 subjects.
  Therefore DB2 is excluded from the primary test.
- A6 Windows from one trial share a label; some may contain rest/transition,
  not the grasp burst. All non-overlapping windows are kept (no activity
  filtering) to avoid signal-based selection; flatline only is excluded.
- A7 Exact binomial treats cases as independent; subject/trial clustering
  violates this, so p is anti-conservative; bootstrap and trial breakdown are
  reported, decision stays on pre-registered criteria.

**Facts.**
- F1 UCI 313 page/API (2026-12-24): DOI `10.24432/C5TK53`, CC BY 4.0,
  static zip URL returns HTTP 200 (HEAD), 26.9 MB, no registration; 9 files:
  `Database 1/{female_1,female_2,female_3,male_1,male_2}.mat` and
  `Database 2/male_day_{1,2,3}.mat`. API `num_instances=3000`,
  `num_features=2500` are effectively dataset-level and do not match the
  matrix description; the page's variable description is used for shapes.
- F2 No official split; our subject split is constructed and disclosed.
- F3 UCI 313 has 0 prior TEST/protocol rows in this repo; EMG family overlap
  with `SemgHandMovementCh2`/`SemgHandSubjectCh2` is disclosed. Prior
  TRAIN-only exploratory SemgHand blocks (T=1500, old gate) had weak L3+
  (ET 25%, logreg 38.3%) and poor selective precision; this lowers the prior.
- F4 Frozen `BeaconConfig` standard T=80 card settings:
  `lengths=(4,5,6,7,9,12,13,16,18,20,24)`, `budget=25`, `n_random=100`,
  `specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
  `noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
  `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`,
  `selector="ranked_cal"`, `candidate_selection="length_balanced"`.
- F5 Pooled wrapper `pool_transport_wrapper.py` (`gate_version =
  pooled_transport_m8_k4_v2`) is the exact PTB-XL fold-10 wrapper (existing
  file SHA-256 `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`);
  a copy is locked here.
- F6 `extra_trees_current12` = `FeatureExtraTrees(n_estimators=300,
  seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)` (12
  features per single-channel window); `logreg_flat` = standardized logistic
  regression `C=1.0` on flattened window, descriptive baseline only.
- F7 PTB-XL fold 10 is burned with criterion 1 met and criterion 2 failed due
  to the `-1.0` unissued scoring bug; no fold-10 rows are reused here.

### 1.4 Mathematical object

- Subjects `S_DB1 = {female_1, female_2, female_3, male_1, male_2}`,
  disjoint partition `S_fit ⊔ S_donor ⊔ S_val ⊔ S_TEST` with sizes
  `2/1/1/1` (§3.2).
- For subject `s`, grip `g in {Tip, Hook}`, trial `r in {0..29}`, channel
  `ch1`: raw `x_{s,g,r} in R^3000` at 500 Hz. Downsample operator
  `D: R^3000 -> R^600` (`resample_poly(up=1, down=5)` at 100 Hz). Windows
  `w=0..6`: `u_{s,g,r,w} = D(x)[80w:80w+80] in R^80`; tail 40 samples
  (0.4 s) dropped. Case `X_i in R^{80×1}`; label `y_i in {0,1}` with
  `0=Tip, 1=Hook`.
- Per-window z-score: `X_i <- (u - mean(u)) / max(std(u), 1e-8)` (population
  std). For every z-scored window `mean=0`, `std=1`, `rms=1`; hence 3 of the
  12 `time_series_window_features` values are constant and at most 9 vary.
  Counterexample/limit: a rest/noise window is scaled to unit variance just
  like a burst window; no amplitude information remains.
- Available windows: per subject per class `30 trials × 7 = 210`; per subject
  total 420. Caps: fit 300/class (600), donor 150/class (300), val 60/class
  (120), TEST 30/class (60).
- Model `f_theta: R^80 -> [0,1]^2`; prediction `pred=argmax f_theta(X)`;
  target `tau=1-pred`. Pre-edit probabilities `p`, sorted `p_(1)>=p_(2)`;
  margin `M = p_(1)-p_(2)`. In binary, `M=|p_1-p_0|` and
  `p_target_before=(1-M)/2`; they are deterministically collinear.
- Card: candidate masks `(a,a+L)` over standard lengths; working donors are
  two nearest target-class correctly-predicted donors; pooled held-out donors
  are `m=8` eligible target-class donors after excluding working donors, from
  `>=2` distinct trial records; donor record = `(grip, trial)` id (30 trials
  per grip), never subject-overlapping with fit/val/TEST. Flip if
  `argmax f_theta(splice(X, donor, mask)) = tau`.
- Gates: `issued`; `pooled_transport_pass` iff `>=4` of 8 pooled donors
  flip; `specificity_calibrated` (unchanged 100 random same-length intervals,
  flip rate `<=0.10`); `L3+^pool = issued & pooled_transport_pass &
  specificity_calibrated`; `L4+^pool` adds minimal/seam/noise; `L5+^pool`
  adds delay unchanged. `L3+^pool` is not original BEACON L3+.
- Fixed policy score: `s_i = M_i` if issued, else `s_i = -inf`. Rank all TEST
  cases by `s_i` descending, ties by `case_index` ascending. `K=ceil(0.25 n)`;
  select first `K`. `coverage=|Q∩issued|/n`, `precision=|Q∩L3+^pool|/K`.
- Extremes/exclusions: non-finite trial or shape error -> stop; raw window
  std `<=1e-12` -> exclude window; if a class has `<5` available or sampled
  TEST windows -> ABORT. Donor pool `<4` target donors or `<2` distinct donor
  trials -> preflight stop; wrapper error during TEST -> ABORT, no partial
  substitute. All-issued vs none: none => criterion 2 cannot fill issued
  coverage.

## 2. Dataset, metadata verification, and burn status

- Source: UCI Machine Learning Repository id 313, "sEMG for Basic Hand
  movements", https://archive.ics.uci.edu/dataset/313/semg+for+basic+hand+movements ,
  DOI 10.24432/C5TK53, CC BY 4.0, Sapsanis/Tzes/Georgoulas (2013).
- Metadata read 2026-12-24 from `https://archive.ics.uci.edu/api/dataset?id=313`
  and the dataset page (public metadata only; no zip download, no `.mat`
  read). Static archive: `https://archive.ics.uci.edu/static/public/313/semg+for+basic+hand+movements.zip`
  (HEAD 200; 26.9 MB). If the static URL fails, do not silently switch to a
  different source; record blocker for human.
- Metadata: 500 Hz, two differential forearm EMG channels, 6 grasps, already
  band-pass filtered 15-500 Hz with 50 Hz notch. DB1: 5 healthy subjects,
  6 grasps x 30 trials, 6 s (3000 samples), one `.mat` per subject. DB2: one
  healthy male, 6 grasps x 100 trials x 3 days, 5 s (2500 samples), one
  `.mat` per day. No official split. **DB2 excluded** (same subject over days;
  no independent subject ID; different trial length/domain).
- UCI 313 is unburned for TEST in this repo as of 2026-12-24. Burned PTB-XL
  fold 10 is not used. The EMG family overlap with SemgHand is disclosed; this
  is a source-dataset extension, not new modality or new method.
- Preflight hashes: hash the downloaded zip file as a whole and record its
  SHA-256; list member names from the zip central directory only; parse and
  hash only the fit/donor/val `.mat` members pre-lock. Do **not** open or parse
  the TEST member before lock; the locked zip SHA covers it without reading
  its contents. After lock, parse the TEST member once for the one-shot test.

## 3. Data preprocessing, split, caps

### 3.1 Subset, channel, downsampling, windows, normalization

- **Grips:** class 0 = `Tip` (tip: holding small tools), class 1 = `Hook`
  (hook: supporting a heavy load), chosen from metadata only as a
  high-contrast gross-vs-precision pair. Do not inspect signals to change the
  pair. Other four grips excluded.
- **Channel:** `*_ch1` only (first differential channel); `ch2` unused.
- **Downsample:** per trial/channel `scipy.signal.resample_poly(x, up=1,
  down=5)` -> 600 samples at 100 Hz; no extra filter, no per-trial
  normalization. Rationale: 100 Hz retains 15-50 Hz sEMG burst energy and
  matches the frozen T=80/card config; 20 Hz would alias/lose most 15-50 Hz
  EMG and make an 80-sample window 4 s; 500 Hz would make T=80 only 0.16 s.
- **T=80, 0.8 s:** non-overlapping windows `[0,80),...,[480,560)`, 7 per
  trial; discard last 40 samples (0.4 s). Rationale: covers 5.6/6 s (93%),
  matches frozen `T=80` pooled-gate validation and 4-24 sample (40-240 ms)
  mask lengths. T=160 would cover only 4.8/6 s and halve available windows.
- **Per-window z-score:** subtract window mean, divide by population std
  floored at `1e-8`; single channel. Exclude only non-finite windows or raw
  window `std <=1e-12` (flatline). Count exclusions per arm; no activity/rest
  filtering and no imputation.
- Input tensor `[N,80,1]`.

### 3.2 Subject-disjoint split (fixed, label-blind)

Hash rule over the five DB1 basenames (including `.mat`):
`h(name)=int(sha256("2026122701:"+name).hexdigest()[:8],16)%100`; sort
ascending; ranks 1-2 = fit, rank 3 = donor, rank 4 = val, rank 5 = TEST.
Verified names give:

| rank | file | hash | arm |
|---:|---|---:|---|
| 1 | `male_2.mat` | 18 | fit |
| 2 | `female_1.mat` | 62 | fit |
| 3 | `female_3.mat` | 65 | donor |
| 4 | `female_2.mat` | 88 | val |
| 5 | `male_1.mat` | 99 | TEST |

If preflight file names differ, apply the same rule to sorted actual DB1
basenames and record before reading arrays; **no re-split** even if sex/arm
balance is unfavourable. All arms are subject-disjoint; a subject's file is
read only for its role. TEST file is never opened until lock. One donor and
one TEST subject is a declared thin design.

### 3.3 Sampling caps and seeds

Per class, sort candidate windows by `(subject_basename, grip, trial_index,
window_index)`, sample without replacement `min(cap, len)` with
`numpy.random.default_rng(SEED_BASE + class_index)`, then reorder by the same
key and assign `case_index` 0..n-1.

- fit: 300/class (600; seed 2026122702); donor: 150/class (300; seed
  2026122703); val: 60/class (120; seed 2026122704); TEST: 30/class (60; seed
  2026122705). Label permutation seed 2026122708; random-policy control seed
  2026122707; bootstrap seed 2026122710; per-case card seed
  `2026122706 + case_index`.
- Preflight checks (blocking): all five files present; selected matrices
  finite and shape `(30,3000)` (or exact transpose `(3000,30)` accepted);
  at least 5 available windows/class in fit, donor, val; no subject overlap;
  donor target pool has `>=4` correctly predicted target windows and `>=2`
  distinct trial records per class. Any fail -> STOP, TEST unread, no re-split.

## 4. Model, standard card config, pooled gate

- **Primary model:** `extra_trees_current12` (`FeatureExtraTrees(300,
  seed=20261219)` on `time_series_window_features(x, n_fft_bands=4)`) fit on
  fit arm only (600 windows). Donor bank = 300 donor windows (150/class).
  `logreg_flat` is a descriptive val-only baseline; it is not run on TEST and
  does not select the model. Rationale for ET: continuity with the frozen
  pooled-gate v2 pipeline (model-agnostic gate); prior EMG family ET was weak
  (val acc 0.689), so the no-burn gate is expected to stop often.
- **No-burn gate on TRAIN val only (all required; fail => STOP, TEST unread,
  no retry):**
  - G1 val accuracy `>= 0.75` (120 val windows).
  - G2 val `L3+^pool >= 0.35` (>=42/120).
  - G3 pooled transport among issued `>= 0.65`.
  - G4 specificity among issued `>= 0.80`.
  - G5 issued `>=20` and issued fraction `>= 0.50` (>=60/120).
- **Card construction:** exact standard T=80 config in F4; `target=1-pred`;
  per-case seed above. `selector="ranked_cal"` and
  `candidate_selection="length_balanced"` are gate-conditioned selection
  heuristics (disclosed); they do not use the final pooled transport gate and
  are not used for criterion 2. `ranked_cal`/`length_balanced` may affect
  criterion 1 as in prior protocol; unchanged for comparability.
- **Pooled gate v2:** exact `PooledTransportExplainer` wrapper from
  `pool_transport_wrapper.py`; `m=8`, `k=4` (majority), target-class donor
  pool = `_donor_indices(target,x)` ordering; working donors first 2;
  pooled held-out = next 8 eligible, excluding working, **must span >=2
  distinct trial records** (replace last with nearest eligible from another
  trial if needed); no wrong-class/working donor. `donor_records` is the
  trial id `(grip_index*30 + trial_index)`, not subject id: with one donor
  subject this makes the gate legal but means transport is **within-subject
  across held-out trials**, not cross-subject. `m=8/k=4` is retained
  (rather than `4/2`) because the donor window pool is 150/class (not small)
  and this is the gate version being confirmed; downgrading would change the
  gate. Disclose donor-subject thinness.
- Endpoint definitions: `L3+^pool`; `L4+^pool` adds minimal/seam/noise;
  `L5+^pool` adds delay. L4/L5 and per-level failure reasons are descriptive.
  `issued` includes cards with mask selected; no-working-interval => unissued.
- **Donor-bank risk check:** report distinct donor trials among the 8 per
  card and counts; if most cards have all 8 from <=2 trials, transport is
  effectively trial-memorisation and must be stated.

## 5. FIXED selective policy (criterion 2; no fit)

- For each TEST card, use strictly pre-edit `margin_top1_top2_before = M`
  from the model probabilities before any edit (`p_(1)-p_(2)`). It is
  gate-blind and target-blind; no post-edit probability, gate boolean, target
  class, donor outcome, or W is used.
- Score `s_i = M_i` if issued; `s_i = -inf` if unissued. Sort all n TEST
  cards by `s_i` descending; ties by `case_index` ascending. Because issued
  margins are finite in `[0,1]`, **every issued card ranks before every
  unissued card**; `-inf` never outranks a negative issued score. This is the
  explicit fix for the burned PTB-XL bug (old `-1.0` outranked negative
  issued logits).
- Select `K = ceil(0.25 n)` (expected 15/60). Criterion 2 passes iff
  `coverage = |Q ∩ issued|/n >= 0.25` (all K selected must be issued) and
  `precision = |Q ∩ L3+^pool|/K >= 0.80` (expected >=12/15 hits).
- No logistic fit, no fallback model, no threshold tuning. Report val-only
  diagnostic (K=30/120) and random top-25% comparator; val result is **not**
  a gate and must not change the rule.
- Note collinearity: in binary, `M=|p1-p0|` and
  `p_target_before=(1-M)/2`; ranking by margin descending equals ranking by
  lowest target-before probability. High-margin = most confident base
  prediction. The direction is pre-registered, not learned.

## 6. TEST criteria, decision, and analysis

- **Criterion 1 (absolute validity, co-primary):** `L3+^pool` count `k/n >=
  0.30` AND one-sided exact binomial p `< 0.05` vs `p0=0.20`
  (`scipy.stats.binomtest(k,n,0.20,alternative="greater")`). At expected
  n=60, k>=18 gives p=0.0427; report Wilson 95% CI (18/60: 30.0%, CI
  19.9-42.5%). If actual n differs, use actual n and report thresholds.
- **Criterion 2 (selective validity, co-primary):** fixed policy selects
  K=ceil(0.25n) cards, coverage >=0.25 (all K issued), precision >=0.80. At
  n=60 K=15: require 15 issued and >=12 `L3+^pool`.
- **Decision rule:** `PASS` = criterion 1 AND criterion 2; `PARTIAL` =
  criterion 1 only; `FAIL` = criterion 2 only or neither; `ABORT` (burned, 0
  cards) = <5 available or sampled TEST windows per class, any subject
  overlap, SHA/lock/guard/loader violation, or execution failure before all
  TEST cases are scored. No retry, no threshold/policy/model/subset change.
- **Analysis (pre-specified descriptive):** per-class and per-trial
  `L3+^pool`; failure reasons (no_working_interval, transport_failed,
  non_specific, minimal/seam/noise/delay); issued fraction; pooled transport
  among issued; specificity among issued; selected set indices/scores; random
  top-25% control (seed 2026122707, 10,000 uniform K-subsets; report policy
  precision vs random distribution/95th percentile); label-permutation val
  accuracy (seed 2026122708; expected ~0.50).
- **Clustered uncertainty.** With one TEST subject, a subject-cluster
  bootstrap is degenerate (one cluster) and is reported as such, not as
  evidence of precision. Pre-specify trial-clustered bootstrap: clusters are
  represented TEST trial ids; resample clusters with replacement 10,000 times
  (seed 2026122710), including all selected TEST windows of each resampled
  trial, and compute weighted `theta`; report percentile 95% CI. Also report
  per-trial hit counts (any concentration in <=2 trials). Exact binomial is
  anti-conservative under this clustering; the decision remains on the
  pre-registered criterion.
- No post-TEST analysis can upgrade a FAIL/PARTIAL to confirmatory PASS.

## 7. Baselines, controls, fairness, evidence levels

- **Baselines:** (i) all TEST cards (criterion 1 base rate); (ii) random
  top-25% selection (negative control for policy); (iii) `logreg_flat` val
  accuracy and donor-bank accuracy (model baseline, val only); (iv) random
  same-length interval specificity control (positive control built into the
  gate, expected flip <=0.10); (v) label-permutation fit (leakage control,
  val accuracy ~0.50).
- **Guard/unit tests before lock:** loader rejects TEST-subject path/row
  pre-lock (synthetic); split subject-disjointness; score test with issued
  positive high margin, issued negative low margin, and unissued card: assert
  unissued always last and `-inf` used, never `-1.0`; all-unissued case
  returns coverage 0 and criterion 2 false; tie handling; card config and
  T=80 shape; exact `L3+^pool` definitions. Test file unread is asserted.
- **Fairness / leakage:** fit and donor subject-disjoint; val subject
  disjoint; TEST subject never opened pre-lock; donor bank never in fit; val
  never fit/donor; policy pre-edit; gate outcomes never used in policy;
  no TEST-derived feature/window/threshold; one model on TEST; no multiple
  policy comparisons.
- **Evidence levels distinguished:** (1) synthetic fixture/unit tests;
  (2) TRAIN fit/donor fit; (3) val one subject; (4) frozen one-shot TEST one
  subject; (5) deployment/generalisation = not tested. A TEST PASS is level 4
  for this subset/acquisition only, not subject-level EMG generalisation.
- **Novelty is not:** UCI 313, DB1, Tip/Hook subset, downsampling/windowing,
  hash split, z-score, ET/logreg, pooled gate v2 (already selected on PTB-XL
  fold 9), margin ranking, selective policy, bootstrap. At most this is the
  first frozen one-shot test of gate v2 + fixed gate-blind margin policy on
  unburned UCI 313 DB1, and a clean test of the scoring-bug fix; the result
  (positive or negative) is the contribution, not a new method.

## 8. Resources, SHA lock, risks, prior, human decisions

**Download/compute (after human approval only).** One UCI zip (26.9 MB);
parse 5 DB1 `.mat`; available selected windows 2100; sampled 600 fit + 300
donor + 120 val + 60 TEST = 1080 windows; 120 val cards pre-lock + 60 TEST
cards. Budget <=2 CPU-h, <2 GB RAM, no GPU, no `aeon`. Preflight reads only
fit/donor/val files; TEST file never opened. Keep cache under
`/tmp/opencode/uci313/` outside repo.

**SHA-lock checklist before any TEST read:** freeze this protocol; config JSON
(grips, channel, fs/T/window/z-score, split salt/assignment, caps/seeds,
model, `BeaconConfig`, gate `m=8/k=4`, margin policy, criteria/abort); copy and
hash `pool_transport_wrapper.py`; runner and guard tests; val preflight report
(including G1-G5 outcome and val policy diagnostic); zip SHA-256 and locked
cache manifest; burn-log row authorization; git-clean commit. Human sign-off
required. Then append the one-shot burn row **before** opening the TEST
member; any open burns it permanently.

**Risks / counterexamples / what can go wrong.**
1. **One TEST subject**: no subject-level inference; cluster bootstrap
   subject-level degenerate; trial-clustered CI only; hits may be trial- or
   window-specific. A PASS is very weak external evidence.
2. **One donor subject**: m=8/k=4 tests donor-trial transport, not
   cross-subject transport; correlated donor windows may inflate pass rates.
3. **Per-window z-score**: removes amplitude; rest windows become unit
   variance; 3/12 features constant; label noise from rest/transition
   windows; could yield high issued but low specificity/L3+ or low accuracy.
4. **Metadata-only subset/channel**: Tip/Hook and ch1 are unverified choices;
   channel may be extensor; strong bursts assumed.
5. **Downsampling/T**: 15-50 Hz only; 0.8 s may miss onset/offset; masks
   40-240 ms; 7 windows/trial share data.
6. **Thin split**: hash split gives 2 fit/1 donor/1 val/1 TEST; no re-split;
   sex/arm imbalance possible; DB2 excluded; family SemgHand prior weak.
7. **Power**: n=60 exact criterion 1 has ~55% power if true rate is exactly
   0.30 and ~83% at 0.35; criterion 2 requires 12/15 (even true 0.80 gives
   ~65% chance), so a true 0.80 policy often fails; report CIs, not only
   binary decision.
8. **Implementation**: `.mat` variable names/orientation; donor trial-id
   uniqueness; wrapper's >=2 trial fallback; scoring bug regression; SHA/guard
   failure; no silent URL switch.

**Honest prior (judgment, not from UCI 313 data).** P(no-burn gate passes)
~0.25-0.40. Conditional on gate pass, P(criterion 1 passes) ~0.35-0.45;
P(criterion 2 passes | gate + criterion 1) ~0.10-0.20 (margin policy likely
weak; n=15 strict). Overall P(PASS) ~0.01-0.04; P(PARTIAL, criterion 1 only)
~0.07-0.10; most likely outcome is STOP at val or FAIL. This is a low-cost
mechanics test, not a high-prior confirmation.

**Human decisions / data needed.**
1. Accept or reject the **single TEST subject / single donor subject**
   limitation; decide whether this is mechanics-only or not worth burning.
2. Approve DB1-only and DB2 exclusion, Tip vs Hook, ch1, 500->100 Hz, T=80,
   ET current12 primary (vs logreg_flat); approve the hash split or provide a
   different pre-registered subject allocation.
3. Approve `m=8/k=4` (recommended) versus `m=4/k=2`; accept that donor
   transport is within-subject across trials either way.
4. Approve fixed margin policy, unissued `-inf`, criteria, no-burn gate
   G1-G5, and no-tuning/no-retry rule.
5. Authorize zip download + compute; name Data Steward for SHA lock and
   Reviewer; authorize one-shot TEST burn row and confirm no re-split/retry.
