# Pre-registered protocol DRAFT (not frozen): external InsectSound fold-0 test of gate-blind BEACON cards on Aedes_female vs Aedes_male

Status: **DRAFT, not frozen, no signal or TEST data read.** Only this new file
was written. Only public HuggingFace metadata/API (models card, file listing,
classmap, index file heads) and arXiv 2502.15122 were inspected. No
`InsectSound_X.npy`, `InsectSound_X.csv`, `InsectSound_y.npy`, label array, or
signal array was downloaded or read. No `aeon`; no model fitted; no card
computed. All numbers below are either metadata/design choices or facts
already in repository artifacts. Nothing below is a result.

**Burn notice.** This is a **new external dataset search after two burned
external negatives** (MIT-BIH DS2: L3+ 9/80 = 11.25%; Apnea-ECG TEST: L3+
7/60 = 11.67%) and the burned PTB-XL fold-9 diagnostics (L3+ ~11-15%). Those
TESTs are burned and are not reopened or tuned here. InsectSound is currently
unburned (0 hits for array use in `artifacts/burned_tests.md`; fresh search 6
failed only at the absent `tsc_zenodo` loader key and loaded no arrays).
**One-shot rule: fold 0 TEST indices are opened once; opening any fold-0 TEST
signal row burns it permanently, whether PASS, PARTIAL, FAIL, or ABORT.**

---

## 1. PLAN

### 1.1 Narrow question, unit of analysis, target quantities, reason

**Question.** On one metadata-defined binary external audio task
(InsectSound, univariate 6 kHz, T = 600, Aedes_female vs Aedes_male), do
BEACON counterfactual cards built with a **gate-blind target rule** and a
**geometry-only candidate ordering/selector** (no W, no gate outcomes, no
post-edit probability/margin in construction) reach (1) **L3+ >= 30%** of all
TEST cases, and (2) **selective L3+ >= 80% at coverage >= 25%** using a
gate-blind, pre-edit-feature policy fitted on TRAIN validation only?

**Unit of analysis.** One window (600 samples, 1 channel, 6 kHz, i.e. 0.1 s;
z-scored) is a *case*. No recording/individual ID is published; the analysis
is at case level with index-block-clustered sensitivity (§6.4) and an explicit
recording-leakage disclaimer (§2.7).

**Target quantities.** theta = P(L3+ | frozen fold-0 TEST case), n <= 60 (cap
30/class); pi = P(L3+ | top-`ceil(0.25 n)` selected issued TEST cards) at
coverage `ceil(0.25 n)/n >= 0.25`. Both with Wilson 95% CI, one-sided exact
binomial p vs p0 = 0.20, index-block bootstrap CI, and leave-one-block-out
range.

**Practical / theoretical reason.** External domain failures were attributed
mainly to mask scale vs T/model receptive field and model features
(`.research/ROOT_CAUSE_TRANSPORT.md`): positives used short T windows, strong
class signal, ET-current12/logreg models and masks ~9-25%T; MIT-BIH/Apnea/
PTB-XL failed transport/specificity with short masks or long T. InsectSound is
short (T = 600), univariate, unburned, and offers a strong metadata-defined
class contrast. The scientific stake is whether a **gate-blind** card
construction can transport at all on a short-T, strong-signal domain; a
negative would close the external line with a clean scope result (short T and
strong class signal are not sufficient under gate-blind construction).

### 1.2 Hypotheses (pre-specified, before any fold-0 TEST read)

- **H1 (criterion 1, validity).** Primary gate-blind cards yield L3+ >= 30%
  of fold-0 TEST cases (k/n >= 0.30, one-sided exact binomial p < 0.05 vs
  p0 = 0.20). *Mechanism:* T = 600 with 60-150-sample masks (10-25%T) matches
  the model's global spectral receptive field and the length scale of
  positive BEACON results, so working-donor flips survive held-out-donor
  transport and exceed the 10% random same-length interval rate.
- **H2 (criterion 2, selectivity).** Strictly pre-edit, gate-free features
  (probabilities before the edit, donor-distance features; no after-edit
  probabilities, no W, no gates, no post-edit geometry) rank L3+ cards above
  the base rate: top-25% precision >= 80% at coverage >= 25%.
- **Alternative explanations.** (a) Any gain is a class-signal/label/leakage
  effect rather than card transport (hence official fold split, disjoint
  fit/donor/val, class subset fixed from metadata only, no signal inspection);
  (b) near-duplicate windows from the same unrecorded recording inflate TEST
  accuracy and invisibly leak across the official random fold; (c) chance or
  in-distribution val optimism (random top-25% comparator and cluster
  sensitivity); (d) model/feature effect (reported val/donor accuracies and
  logreg diagnostic, not used for selection).
- **Observation that would refute H1:** L3+ <= 11.7% (best prior external
  observed) or failure reasons dominated by `transport_failed` /
  `non_specific` despite all selected masks being >= 60 samples (10%T).
- **Observation that would refute H2:** the frozen gate-blind policy's
  top-25% precision is not above the random top-25% comparator, or its
  precision is < 80% / coverage < 25%.

### 1.3 Requirements / Assumptions / Facts

**Requirements (R).**
- R1 Freeze all of: dataset revision/SHA, class subset, label rule,
  fold-0 Train/Test index roles, caps/seeds, z-score preprocessing, model and
  hyperparameters, accuracy gate, `BeaconConfig`, gate-blind target/candidate
  rules, policy features/fit, criteria, abort rule, no-tuning rule.
- R2 No fold-0 TEST row (signal or label) is read before protocol, runner,
  loader/guard tests, TRAIN-only preflight, policy artifact and SHA manifest
  are locked. Only TRAIN indices are materialized before lock.
- R3 Official fold-0 TRAIN indices (40,000) are used for fit/donor/val; the
  official fold-0 TEST indices (10,000) are the single one-shot TEST; folds
  1-4 are not used for any decision.
- R4 No tuning, retry, threshold/feature/selector change, or alternate class
  subset after TEST open; post-TEST exploratory work is burned-data
  exploratory only.

**Assumptions (A).**
- A1 Licence: card text states Public Domain; HF metadata `license: other`;
  source Chen et al. 2014 data page says Public Domain. Written Data Steward
  sign-off is required before lock (§10). The README narrative erroneously
  describes FruitFlies; classmap/actual metadata match InsectSound.
- A2 Class subset (raw labels 0 = Aedes_female, 1 = Aedes_male) is selected
  from the public classmap only, before any signal/label inspection; both
  belong to the same named taxon and differ by sex, a metadata-level contrast
  expected to carry acoustic wingbeat signal. No class-performance selection.
- A3 Official fold-0 split is stratified random over windows; no recording/
  subject IDs exist, so folds are **not** recording-disjoint in a verifiable
  way. Accepted with explicit leakage disclaimer and cluster sensitivity.
- A4 Per-window z-scoring removes DC/amplitude and makes ET12 mean/std/rms
  constant (9 informative features); class signal is expected in spectral
  bands/quantiles, disclosed as a preprocessing choice.
- A5 `extra_trees_current12` on 12 features is strong enough for val accuracy
  >= 0.75; if not, the accuracy gate stops before TEST (no burn).
- A6 Gate-blind geometry-only construction can transport on short T; this is
  the hypothesis under test, not an assumption of success.
- A7 Exact binomial p assumes independent cases; clustering is reported as
  sensitivity only (§6.4).
- A8 HF files are LFS; `InsectSound_X.npy` contains all 50,000 rows (TRAIN and
  TEST). Pre-lock access is enforced by a hard index guard + `mmap` mode; the
  archive bytes may be on disk, but only TRAIN indices may be materialized.

**Facts already in repository artifacts / inspected public metadata (cited).**
- F1 HF dataset `monster-monash/InsectSound`, commit
  `97ccc9d64a96dc757eefe6d2b76d99bda4a7fe03` (lastModified 2025-04-14), card:
  50,000 examples, 1 channel, length 600, 6 kHz, 10 classes, License Public
  Domain (HF field `other`); arXiv 2502.15122 MONSTER; LFS oids:
  X.npy `fe964f72...` (240,000,128 B), y.npy `ffbe90aa...` (400,128 B).
  `InsectSound_TrainIndices.csv` has 40,000 rows x 5 fold columns;
  `InsectSound_TestIndices.csv` has 10,000 rows x 5 fold columns;
  `test_indices_fold_0.txt` has 10,000 lines and matches TestIndices column 0
  at the inspected head (complementarity to be verified at preflight).
- F2 Classmap: `0 Aedes_female, 1 Aedes_male, 2 Fruit_flies, 3 House_flies,
  4 Quinx_female, 5 Quinx_male, 6 Stigma_female, 7 Stigma_male,
  8 Tarsalis_female, 9 Tarsalis_male`; `metadata/InsectSound_metadata.txt`:
  `n_instances 50000, n_dim 1, series_length 600`.
- F3 Repo burn status: InsectSound absent from `burned_tests.md`; fresh search
  6 attempted only aeon metadata load and failed because absent from
  `tsc_zenodo`; no InsectSound array was loaded. Benchmark is a public
  MONSTER dataset, not a new dataset or method.
- F4 `beaconxai/explainer.py` semantics (read 2026-12-23): `BeaconConfig`
  fields as in `BeaconConfig` dataclass; `selector in {ranked_cal,
  first_fit, pre_edit_saliency}`; `candidate_selection in {length_balanced,
  margin_top, gate_blind_length}`; `ranked_cal` ranks candidates using gate
  outcomes (specificity/seam/minimal/noise) and post-edit working margin;
  `length_balanced` rounds-robin over length signatures but orders within a
  group by post-edit working margin; `gate_blind_length` orders by
  `(total_samples, intervals)` and `first_fit` picks minimum geometry only;
  `explain_best_target` uses W (`working`) or gates (`verified`) and is
  forbidden; `_wrong_groups` returns no groups in a binary task; working
  donors = first 2, held-out = next 2 nearest correct-target donors; refusal if
  < 2 working or < 2 held-out; masks are filtered by definitional working
  flip and `min_mask_fraction`.
- F5 Model exact code: `extra_trees_current12` = `FeatureExtraTrees(300,
  20261219)` (`ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
  min_samples_leaf=1, random_state=20261219, n_jobs=-1)`) on
  `time_series_window_features(x, n_fft_bands=4)` (12 features/channel);
  `logreg_flat` = `SklearnWindowAdapter(LogisticRegression(C=1.0,
  max_iter=500, random_state=0), scale=True)` on flattened `T*C`.
- F6 Prior evidence (`.research/ROOT_CAUSE_TRANSPORT.md`): external L3+
  11.25% (MIT-BIH) and 11.67% (Apnea-ECG); PTB-XL fold-9 standard/first_fit
  15%/11%; no gate-blind selective policy has transferred; positives used
  masks ~9-25%T and ET12/logreg on shorter T.
- F7 Explainability policy feature definitions are as in
  `artifacts/next_clean_candidate_2026_12_19/run_dev.py` and the MIT-BIH
  protocol (`p_target_before`, `margin_top1_top2_before`,
  `dist_work_ratio_target_pool`, `donor_p_target_work_mean`).

---

## 2. Data: licence, class subset, split, preprocessing, caps, abort

### 2.1 Dataset and revision
- `monster-monash/InsectSound` at pinned commit
  `97ccc9d64a96dc757eefe6d2b76d99bda4a7fe03`; files:
  `InsectSound_X.npy` (240,000,128 B; use this, **not** the 284 MB CSV),
  `InsectSound_y.npy` (400,128 B), `InsectSound_classmap.txt`,
  `InsectSound_TrainIndices.csv`, `test_indices_fold_0.txt` (or
  `InsectSound_TestIndices.csv` column 0; verify equality at preflight).
  No `aeon` import; no resampling; no CSV signal load.
- Licence caveat: card says Public Domain, HF metadata `other`, source archive
  Public Domain; Data Steward written sign-off required before lock (§10).

### 2.2 Class subset (fixed from metadata only, no performance inspection)
- **Binary subset raw labels {0, 1}: 0 = Aedes_female, 1 = Aedes_male.**
  Remap to model classes `y in {0,1}` exactly (0 and 1 unchanged; all other
  eight classes excluded before sampling).
- Justification from metadata: same named taxon (Aedes), sex contrast, both
  listed as distinct classes in the official classmap; expected strong
  wingbeat/spectral contrast from the dataset's stated insect-audio task.
  Chosen a priori from classmap only; **no signal, label distribution, model
  or card performance was inspected**. No fallback class pair: if preflight
  TRAIN counts are insufficient, stop before lock (no TEST read).
- Class counts on TRAIN are recomputed at preflight (TRAIN indices only) and
  reported; TEST counts are unknown until open.

### 2.3 Official split roles
- **TEST:** official fold 0 test indices, 10,000 rows (`test_indices_fold_0.txt`,
  equal to `InsectSound_TestIndices.csv` column 0), opened once after lock.
  Deterministic first fold; choice made from file naming only, not outcomes.
- **TRAIN arm:** official fold 0 train indices, 40,000 rows
  (`InsectSound_TrainIndices.csv` column 0). Fold 0 train/test disjointness and
  union = 0..49,999 are asserted at preflight. Folds 1-4 are not used.
- **Fit / val / donor isolation (all from fold-0 TRAIN, pairwise disjoint):**
  - fit: up to **400/class** (<=800) sampled uniformly without replacement from
    sorted TRAIN indices of class c with `numpy.random.default_rng(2026122601
    + c)`; model fitted on fit only.
  - val: up to **100/class** (<=200) sampled with rng `2026122603 + c` from
    TRAIN indices of class c **excluding fit**; used only for accuracy gate,
    val card diagnostics and selective-policy fitting.
  - donor: up to **150/class** (<=300) sampled with rng `2026122604 + c` from
    TRAIN indices of class c **excluding fit and val**; donor bank only, model
    is never fitted on donor windows, and no val/TEST window is ever in the
    donor bank.
  - TEST: up to **30/class** (<=60) sampled from fold-0 TEST indices with rng
    `2026122602 + c` after lock; sample `min(30, available_c)` per class,
    sorted by index within class; no TEST index ever used as donor/fit/val.
- Disjointness assertions: `fit ∩ val = fit ∩ donor = val ∩ donor = ∅`,
  `(fit ∪ val ∪ donor) ∩ TEST = ∅`; any violation aborts.

### 2.4 Preprocessing (frozen)
- Load only selected rows through a guarded loader: accepts only indices in
  the allowed role set; before lock, any TEST index raises before array
  access. Use `np.load(..., mmap_mode="r")` and materialize only the allowed
  rows; `InsectSound_X.npy` is expected `[N,600]` (accept `[N,1,600]` only if
  shape check passes and squeeze axis 1); convert to float64; shape per case
  `(600,1)`.
- Univariate: channel 0 only; `T = 600`; no crop, pad, resample, filter,
  alignment, or augmentation.
- Per-window z-score: `x = (raw - raw.mean()) / raw.std()` with population
  std (`ddof=0`); if `raw.std() == 0`, abort; if any selected window has
  NaN/Inf, abort (no imputation/exclusion). No global dataset normalization.
- Labels: raw classmap labels; filter and remap to {0,1}; assert exact class
  set {0,1}; any other label in selected rows aborts.
- Repeat determinism: preprocessing and sampling must be bit-reproducible from
  the frozen seeds; record array SHA-256 of the sampled TRAIN fit/val/donor
  matrices (sorted indices) before lock.

### 2.5 Abort rules (pre-specified, burned abort where TEST opened)
- Preflight TRAIN dissolve/stop (no TEST read): any chosen class has < 650
  available TRAIN indices (required 400 fit + 100 val + 150 donor), or
  non-finite/constant selected windows, or index/split/SHA mismatch, or
  loader-guard test failure. Report TRAIN-only negative; InsectSound stays
  unburned; no substitution/retry.
- After opening TEST: if any class has < **5** available TEST indices before
  sampling, or selected < **5** per class, or fewer than 2 classes present, or
  selected windows non-finite/constant, abort as burned with 0 cards; no
  resampling, no threshold/criteria change, no retry. If a class has 5-29
  available, sample `min(30, available)` per class and report actual n; criteria
  formulas use actual n.

### 2.6 Sample sizes, seeds summary
- Sampling seeds: fit `2026122601+c`, TEST `2026122602+c`, val `2026122603+c`,
  donor `2026122604+c`; per-case explainer seed `2026122606 + case_index`
  (case order: sampled indices sorted by class then original index); random
  comparator `2026122607`; block bootstrap `2026122608`. All seeds fixed in the
  config JSON.

### 2.7 Clustering / leakage disclaimer
- No recording/subject/sensor-session ID is published; the official fold-0
  split is stratified random over windows. Windows from the same original
  recording could be adjacent/near-duplicate and split across train/test.
  This cannot be excluded from metadata and is a primary limitation; no
  claim of recording-disjoint generalization. Report index-block sensitivity
  (§6.4) and, on TRAIN only, adjacent-index label agreement as descriptive
  evidence about ordering; never use it for tuning.

---

## 3. Base model and accuracy gate (frozen before TEST)

- **Primary and only confirmatory model:** `extra_trees_current12` exactly as
  F5 (`FeatureExtraTrees(300, 20261219)`; 300 ExtraTrees on 12 features from
  `time_series_window_features(x, n_fft_bands=4)`; `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`, `n_jobs=-1`). Fit on `fit`
  windows/labels only. Assert `classes_ == [0,1]`.
- **Accuracy gate G1 (no-burn):** accuracy on the frozen `val` sample (<=200)
  **>= 0.75**. Report val accuracy, per-class accuracy and donor-bank accuracy
  (donor accuracy descriptive only). If < 0.75: STOP, report TRAIN-only
  negative, do not open fold-0 TEST, no retry with another model or features.
- **Secondary model diagnostic (descriptive only, never selects model or
  cards):** `logreg_flat` exact F5, fitted on the same `fit` windows, accuracy
  reported on `val` and donor bank. No hyperparameter, feature, class-weight
  or adapter changes are allowed.
- Per-case explainer seed `2026122606 + ci`; no model refit during cards.

---

## 4. Card construction

### 4.1 Primary confirmatory arm A: gate-blind construction (frozen)
`BeaconConfig`:
`lengths=(5,7,9,12,16,20,24,30,45,60,90,120,150)` (= standard BEACON grid
scaled to T=600), **`min_mask_fraction=0.10`** (min 60 samples = 10%T; shorter
grid entries 5-45 are filtered out, effective lengths 60,90,120,150 =
10%,15%,20%,25%T), `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
`noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
`max_intervals=1`, `beam_width=15`, `selector="first_fit"`,
`candidate_selection="gate_blind_length"`, `seed=20261219` (per-case explainer
seed §2.6).

- **Target rule (gate-blind, frozen):** compute pre-edit
  `p = model.predict_proba(x[None])[0]`, `pred = argmax(p)`; binary
  `target = 1 - pred` (the only alternative class; ties cannot occur).
  Call `explain(x, target=target, source_id=ci)` explicitly.
  **`explain_best_target` is forbidden** (its `"working"`/`"verified"` keys
  use W/gates). Target choice uses only pre-edit probabilities.
- **Candidate mask ordering/selection (gate-blind, geometry only):** candidates
  are generated by the existing explainer, filtered by definitional working-
  donor flip and `min_mask_fraction=0.10`; `candidate_selection=
  "gate_blind_length"` orders the working-flip-feasible pool by
  `(total_samples, intervals)` and truncates to `budget=25`;
  `selector="first_fit"` selects the minimum `(total_samples, intervals)`
  geometry. **No W, no held-out gate outcome, no post-edit probability or
  margin enters target, mask, length, position, ordering, or selection.**
  Definitional working-flip feasibility is allowed (it defines a candidate
  counterfactual); it is not a gate.
- **Gates are outcomes only:** L3+ = `issued and transport_pass and
  specificity_calibrated`; L4+ = `strong_except_delay`; L5+ =
  `strong_with_delay`; W, refusals and failure reasons are recorded and never
  feed construction or policy features.
- No library patch is required if current `explainer.py` already exposes
  `gate_blind_length`; if a patch is needed, it must be minimal, unit-tested
  for invariance under gate permutation, and SHA-locked before TEST.

### 4.2 Secondary descriptive arm S: standard BEACON selector (NOT a criterion)
- Same target rule, lengths, min_mask_fraction=0.10, budget 25, n_random 100,
  and all other config fields, but `selector="ranked_cal"` and
  `candidate_selection="length_balanced"` (the positive-matched standard
  BEACON config). **This arm uses gate outcomes and post-edit working margins
  in candidate ordering/selection, so it violates the "no W/gates/post-edit in
  selection" constraint; it is therefore pre-declared secondary/descriptive
  only, run on the same TEST cases, and never used for H1/H2 criteria.** It is
  included because the task brief names `ranked_cal`/`length_balanced`; the
  conflict is flagged for Director resolution before lock (§10).
- Report arm S L3+/L4+/L5+, issuance and failure reasons descriptively; do not
  evaluate criterion 2 on arm S.

---

## 5. Gate-blind selective policy (fitted on TRAIN val only) and comparators

**Features (strictly pre-edit, gate-free; full definitions as in
`artifacts/next_clean_candidate_2026_12_19/run_dev.py`):**
`f1 = p_target_before`, `f2 = margin_top1_top2_before`,
`f3 = dist_work_ratio_target_pool`, `f4 = donor_p_target_work_mean`.
No after-edit probability, no interval geometry, no candidate count/W, no
gate boolean. Binary note: `f1 = 1 - p_max_before` and `f2 = 2 p_max_before
- 1` are collinear; both are kept for cross-protocol comparability and L2
regularization handles collinearity.

- **Training rows:** all frozen `val` cases (<=200, 100/class) run through the
  exact primary arm-A pipeline; label `L3+`; drop rows with any missing
  feature. Fit `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000,
  solver="lbfgs", class_weight="balanced", random_state=0)`; artifact
  (coefficients, scaler, feature order, row count, SHA) locked before TEST.
  Val in-sample use is disclosed (val cards also feed G1 descriptive), and is
  not a gate; criterion 2 is evaluated out-of-sample on TEST.
- **Pre-specified fallback:** if < 40 finite rows, or < 10 positives, or < 10
  negatives on val, use fixed rank-average
  `mean_c searchsorted(sorted_ref_f, value, side="right")/len(sorted_ref_f)`
  over `f1, f3, f4` with signs `(+,+,+)`, reference = sorted val values of the
  same feature; missing/refused score = -1.
- **Selection on TEST:** score every TEST case (unissued/refused score -1);
  select top `ceil(0.25 n)` cases by score descending, ties by case index,
  restricted to issued cards; if fewer than `ceil(0.25 n)` cards are issued,
  select all issued and criterion 2 fails coverage.
- **Comparator arms (same TEST cases, no reselection; secondary/descriptive):**
  1. fixed rank-average over `f1,f3,f4` (val reference; fitted-free);
  2. random top-25% negative control (rng `2026122607`, select first
     `ceil(0.25 n)` issued cards);
  3. top-25% by W (gate-conditioned ceiling; diagnostic only);
  4. base: L3+ among all issued cards; top-25% by `verification_level`
     (outcome-based reference only);
  5. secondary standard arm S (§4.2), descriptive only.
  W/gate-conditioned policies (PV4/SC6-like) are prior repo evidence, not
  comparators here.

---

## 6. Co-primary criteria, decision rule, secondary endpoints, clustering

### 6.1 Criteria (both required for a positive confirmatory claim)
1. **Criterion 1 (absolute validity):** L3+ count / n >= 0.30 AND one-sided
   exact binomial p < 0.05 against p0 = 0.20 (`scipy.stats.binomtest(k, n,
   0.20, alternative="greater")`). Report Wilson 95% CI. For n = 60, need
   k >= 18 (18/60 = 30%, p = 0.0427); n = 50 needs k >= 16 (32%, p = 0.0308).
2. **Criterion 2 (selective validity):** frozen gate-blind policy selects at
   least `ceil(0.25 n)` issued TEST cards at coverage `selected/n >= 0.25`,
   and its L3+ precision `hits/selected >= 0.80`. For n = 60: select 15,
   need >= 12 hits.

### 6.2 Decision rule
- **PASS:** criterion 1 AND criterion 2 both met.
- **PARTIAL / criterion 1 only:** criterion 1 met, criterion 2 not met.
- **FAIL:** otherwise.
- **ABORT (burned):** §2.5 abort, preflight/loader mismatch, or execution
  failure before all TEST cards are scored; report aborted with 0 cards; no
  retry with altered settings.
- **No-tuning rule after TEST:** no change to indices, exclusions, class
  subset, T, z-score, caps, seeds, model, lengths, min_mask_fraction, budget,
  selectors, features, policy fit, threshold/coverage, or criteria after any
  fold-0 TEST row is read. Any post-TEST analysis is exploratory on burned
  data and cannot support the confirmatory claim.

### 6.3 Secondary endpoints (descriptive)
L4+/L5+ rates; transport among issued; failure/refusal counts; issued rate;
per-class L3+ and selective precision; mean model calls/wall time; feature
distributions; secondary arm S results; logreg_flat val/donor accuracy;
selected mask length/position histograms (primary `first_fit` length bias
disclosure).

### 6.4 Clustered sensitivity (descriptive, not a criterion)
With no recording IDs, pre-specify a pseudo-cluster `block = floor(original
index / 10)` for selected TEST cases. Report: block-resampled bootstrap 95%
CI (10,000 reps, seed 2026122608) for theta and selective precision; ICC of
L3+ within block if >= 2 non-singleton blocks; leave-one-block-out range;
number of blocks and singleton fraction; flag if L3+ hits fall in <= 2 blocks.
Also report the fraction of adjacent original TRAIN indices sharing a label
(descriptive leakage signal, TRAIN only). If blocks are nearly all singleton,
state that clustered CIs reduce to binomial and recording leakage remains
uncontrolled.

### 6.5 Levels of evidence distinguished
TRAIN-only fixture/unit checks != in-distribution TRAIN val (same source,
probably same unrecorded recordings) != frozen official fold-0 TEST (external
confirmatory, but random-window split) != deployment/entomological utility.
Only the frozen fold-0 run can support a clean external TEST claim; nothing
here establishes a method, dataset, or practical deployment contribution.

---

## 7. Pre-declared controls, fairness and leakage

- **Positive/negative controls:** (a) loader guard test rejects TEST indices
  before lock and synthetic fixture confirms rejection; (b) pre-lock check that
  only TRAIN roles can be requested; (c) seam/specificity/noise/delay gates
  computed by `explainer.py` from held-out donors and random intervals; (d) on
  TRAIN val, random-interval flip rate near `specificity_threshold=0.10`;
  (e) random top-25% comparator must not reach criterion 2 (if it does, flag
  selection-inflation/pipeline anomaly, not positive); (f) unit test that
  primary arm A selected target/interval is invariant to permuting gate
  booleans and to deleting W/post-edit fields; (g) no TEST-derived feature,
  label, threshold or policy.
- **Fairness/leakage:** fold-0 train/test disjoint by official index files;
  fit/val/donor pairwise disjoint; model fit on fit only; donor bank disjoint
  from fit/val/TEST; no TEST donor; class subset metadata-only; target and
  candidate selection gate-blind; no TEST read before lock; standard arm S is
  clearly separated as descriptive only; audio-domain family and random-fold
  leakage limitation disclosed.

---

## 8. Feasibility, compute, download, SHA-lock checklist

- **Download (future preflight, not now):** `InsectSound_X.npy` 240,000,128 B
  (~240 MB), `InsectSound_y.npy` 400,128 B, classmap + index files (~2 MB);
  skip X.csv/y.csv. Total ~243 MB from HF at pinned commit; compute SHA-256
  and compare to HF LFS oids (X `fe964f72...`; y `ffbe90aa...`) if available;
  mismatch aborts. Full X.npy contains TEST rows; pre-lock guard + `mmap`
  prevents indexing any TEST row; if Data Steward requires no TEST bytes on
  disk, use audited HTTP range extraction of TRAIN rows instead (decision §10).
- **Compute estimate:** fit ET12 <= 800 windows (<1 min); primary val <= 200
  cards + TEST <= 60 cards + standard arm <= 60 cards + policy fit; each card
  budget 25 / n_random 100 / T=600; estimate ~4-8 CPU-hours, <4 GB RAM, no
  GPU; operational budget <= 8 CPU-h and 6 h wall; if exceeded, emit partial/
  aborted report (still burned if TEST was opened). No GPU/deep models.
- **Pre-lock sequence:** (1) download archive/indices, verify SHAs and fold-0
  disjointness; (2) TRAIN-only counts for classes 0/1 and seed cap; (3) fit
  ET12; eval G1 on val >= 0.75; if fail STOP; (4) run primary arm on val
  cards; fit policy artifact (or fallback); (5) write config JSON + policy
  artifact + manifest and commit; (6) Data Steward/Reviewer sign-off; (7) open
  fold-0 TEST once; append burn row regardless of outcome.
- **SHA-lock checklist (all before TEST open):**
  - [ ] Protocol file SHA-256 and freeze commit/tag
  - [ ] Runner script SHA-256 (TRAIN preflight + one-shot TEST, hard guard)
  - [ ] Loader/guard test SHA-256; synthetic rejection test output
  - [ ] Frozen config JSON SHA-256 (pinned HF commit, classmap subset {0,1},
    fold-0 index file hashes, split seeds/caps, T/z-score, model and
    hyperparameters, BeaconConfig fields, lengths/min_mask_fraction, target,
    selectors, policy features, criteria, abort rules)
  - [ ] Data archive LFS SHA-256: X.npy, y.npy, TrainIndices.csv/TestIndices or
    fold-0 file; sampled fit/val/donor matrix hashes
  - [ ] `beaconxai/explainer.py` SHA-256 (and `concept_adapters.py`,
    `scripts/build_counterfactual_card.py` adapter reference) — no patch, or
    patched SHA + test if needed
  - [ ] Val accuracy report (G1 >= 0.75) and val card diagnostics SHA-256
  - [ ] Selective policy artifact SHA-256 (coefficients, scaler, feature order,
    fallback reference quantiles)
  - [ ] LOCK_MANIFEST.json SHA-256; git clean check and sign-offs
  - [ ] Burn-log row prepared for `InsectSound` (append immediately after
    TEST open; Data Steward updates `.research/config_locked.*`)

---

## 9. Risks, counterexamples, what can go wrong

1. **Gate-blind `first_fit` external prior is negative:** MIT-BIH/Apnea/PTB
   gate-blind arms failed; no gate-blind selective policy transferred (LODO
   0/7-0/8; PV4 60%; SC6 78.6%). Honest prior for criteria is low.
2. **Gate-blind ordering loses length/position diversity:** `gate_blind_length`
   sorts shortest first; with `min_mask_fraction=0.10` and `first_fit` the 25
   audited masks are likely length-60 masks near the first working positions
   (leftmost). Position bias is disclosed; standard arm S provides a
   length-balanced comparator; no post-hoc selector change allowed.
3. **Random official folds / hidden recording leakage:** no recording IDs;
   adjacent windows from one recording may be in train and TEST, inflating
   both val and TEST and violating independence. Even a PASS cannot claim
   recording-disjoint generalization.
4. **Class signal vs counterfactual transport trade-off:** strong sex-class
   spectral signal may make val accuracy high yet ET12 decisions stable to
   10-25%T splices (low issuance/transport), or flips may be too easy (low
   specificity). Both outcome failure modes are informative.
5. **Binary collinearity in policy features:** `f1` and `f2` are collinear;
   fallback uses `f1,f3,f4` only. Val in-sample policy fit may be optimistic.
6. **Licence ambiguity:** Public Domain per card vs HF `other`; README text
   copy error (FruitFlies). Written sign-off needed before lock.
7. **Full archive contains TEST bytes:** without range extraction, TEST rows
   exist on disk; guard + mmap must be tested; a silent row-index shift or
   different X layout would burn TEST for nothing.
8. **Label noise / species-sex ambiguity:** classmap names only; no per-window
   metadata/quality flags; wrong or weak labels reduce ceiling. Preflight
   counts and val accuracy gate catch gross trouble only.
9. **Criterion-2 power:** n=60 selects 15, needs >=12 (80%); at true precision
   0.5 P(>=12/15) ~ 0.02, intentionally hard; fail does not distinguish bad
   policy from insufficient signal.
10. **Compute/time and implementation drift:** 320 cards on T=600 with ET300
    could approach the 8 CPU-h budget; estimate, monitor, abort partial if
    exceeded. Version/SHA drift in sklearn/HF files aborts preflight.
11. **Abort surprise:** if TEST class counts <5 (unlikely but unverified
    without reading), abort burned with 0 cards; no substitute class pair.
12. **No retry/no tuning:** any post-TEST change invalidates confirmatory
    status; fold 0 becomes burned even on failure.

---

## 10. Honest prior, novelty, human decisions

**Honest prior (subjective, before data; no burn yet).**
- P(G1 val accuracy >= 0.75) ~ **0.65-0.75** (metadata-strong sex contrast and
  short T; not verified).
- Conditional on reaching TEST: P(criterion 1 PASS) ~ **0.20-0.30** (short T and
  long-enough masks help, but gate-blind first_fit has never transported);
  P(criterion 2 PASS) ~ **0.10-0.20**; P(both PASS) ~ **0.05-0.12**.
- Overall from today: P(clean external positive from this protocol) ~
  **0.04-0.09**; P(TEST opened) ~ 0.65-0.75. Two prior external one-shots gave
  L3+ 11.25% and 11.67% (both FAIL). This is a low-prior, negative-leaning
  confirmatory test; finalizing the audit paper instead remains a legitimate
  alternative.

**What is NOT novelty.** InsectSound/MONSTER/Chen et al. 2014 data; the
Aedes_female vs Aedes_male binary derivation; per-window z-score;
ET-current12/logreg; BEACON cards and gates; gate-blind target selection;
conformal/selective policy framing; any claim of new method, new benchmark,
new dataset, SOTA, or deployment utility. The at-most contribution is a
pre-registered one-shot external test of gate-blind BEACON cards on a
short-T, strong-class-signal audio domain and the resulting evidence
(positive or negative). No new method or dataset contribution is claimed.

**Decisions / data needed from a human (Lab Director / Data Steward /
Sponsor).**
1. **Authorize or refuse a new external attempt** after two burned external
   negatives (Analyst default: STOP/finalize). Decide whether any submission
   timeline depends on an InsectSound result.
2. **Licence sign-off:** accept "Public Domain per card" with HF `license:
   other` and source Public Domain (Chen 2014), or refute/shelve; record
   attribution and README description error.
3. **Approve class subset {0,1} Aedes_female vs Aedes_male and fold 0 as
   TEST**, chosen from metadata/file naming only; or order a different
   pair/fold **before any signal read** (not after outcomes).
4. **Resolve the selector conflict before lock:** primary arm A is gate-blind
   (`first_fit` + `gate_blind_length`) to honor "no W/gates/post-edit in
   selection"; standard `ranked_cal`/`length_balanced` is descriptive arm S
   only. If the Director intends the standard selector as primary, that
   contradicts the gate-blind constraint; decide explicitly before lock.
5. **Approve the mask floor** (`min_mask_fraction=0.10`, effective 60-150
   samples = 10-25%T), lengths grid, budget 25, n_random 100, target rule,
   and secondary arm S; or change before lock only.
6. **Approve model plan:** ET12 only for cards + accuracy gate G1 >= 0.75;
   logreg_flat val/donor diagnostic only; no model switch after failure.
7. **Approve download path:** ~243 MB full `InsectSound_X.npy` (mmap + index
   guard; TEST bytes on disk) vs audited HTTP range extraction of TRAIN rows;
   name Data Steward and Reviewer; approve <= 8 CPU-h, 6 h wall, no GPU.
8. **Confirm abort/no-retry/burn rules** (`>=5/class`, SHA mismatch, non-finite
   windows, execution failure) and that `InsectSound` is appended to
   `artifacts/burned_tests.md` immediately on TEST open.
