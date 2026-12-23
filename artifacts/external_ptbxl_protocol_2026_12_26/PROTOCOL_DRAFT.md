# Pre-registered protocol DRAFT (not frozen): external PTB-XL fold-10 test of gate-blind CC-CARD BEACON cards

Status: **DRAFT, not frozen, no data read.** Only this new file was written.
No PTB-XL file (metadata CSV, scp_statements, signal) was downloaded or read;
fold-10 metadata rows (`strat_fold == 10`) were **not** read, not even to count
labels. No `aeon`; no model fitted; no card computed. All numbers below are
either from `.research/EXTERNAL_DATA_SCOUT.md` (marked PARTIAL where the scout
marked them PARTIAL) or are design choices. Nothing below is a result.

**Burn notice (stated up front).** This is a **new external dataset search
after two burned external negatives** (MIT-BIH DS2: L3+ 9/80 = 11.25%;
Apnea-ECG TEST: L3+ 7/60 = 11.67%). Those TESTs are burned and are not
reopened or used for tuning here. PTB-XL is currently unburned (0 hits in
`artifacts/burned_tests.md`, protocols, runners, reports; grep 2026-12-23).
**Folder/real-money rule: fold 10 is one-shot — opening it (reading any fold-10
signal, label, or metadata row) burns it permanently, whether the result is
PASS, PARTIAL, FAIL, or ABORT.** Opening is permitted only after the protocol,
code, config, policy artifact and manifest have SHA-256 hashes committed
(§8.4) and after the no-burn gate (§6.2) has **passed on fold 9 only**.

---

## 1. PLAN

### 1.1 Narrow question, unit of analysis, target quantities, reason

**Question.** On one derived external binary ECG task (PTB-XL 1.0.3, single
lead, 10 s windows, NORM vs abnormal), do BEACON counterfactual cards built
with a gate-blind **class-contrastive interval proposal (CC-CARD, scoped:
proposal only; donors, target, gates unchanged)** and a frozen minimum mask
fraction reach (1) **L3+ >= 30%** of all TEST cases, and (2) **selective
L3+ >= 80% at coverage >= 25%** using a gate-blind, pre-edit-feature policy
fitted on fold 9 only?

**Unit of analysis.** One record window (one PTB-XL record, 10 s, 100 Hz,
one lead z-scored, T = 1000) is a *case*. A **patient** (`patient_id`) is the
cluster; `ecg_id` (record) is the secondary cluster. Analysis is at case
level with patient-clustered sensitivity (§6.5).

**Target quantities.** theta = P(L3+ | frozen fold-10 TEST case), n <= 60
(cap 30/class); pi = P(L3+ | top-`ceil(0.25 n)` selected issued TEST cards) at
coverage `ceil(0.25 n)/n = 0.25`. Both reported with Wilson 95% CI, one-sided
exact binomial p vs p0 = 0.20, patient-clustered bootstrap CI, and
leave-one-patient-out ranges.

**Practical / theoretical reason.** The two external negatives were
attributed (post-mortem, exploratory, on burned data) to card construction:
MIT-BIH `first_fit` masks had length <= 5 samples in 54/80 cards and failed
mostly by `transport_failed` (40/80) and `non_specific` (28/80); Apnea-ECG's
base classifier had val accuracy 0.530. PTB-XL is the only unburned candidate
with an **official patient-respecting** split (folds 1-8 / 9 / 10), abundant
labelled records, and a localized morphological class signal. The scientific
stake is whether a gate-blind class-contrastive proposal plus a non-trivial
edit length can produce externally transportable verified cards at all; a
negative would close the external line with a clean construction-level scope
result, not another audit.

### 1.2 Hypotheses (pre-specified, before any fold-10 read)

- **H1 (criterion 1, validity).** Gate-blind CC-CARD cards (proposals from
  class-contrastive statistics on fit windows only; mask length >= 0.5 s;
  geometry-only selector; gates as outcomes) yield L3+ >= 30% of fold-10
  cases (k/n >= 0.30, one-sided exact binomial p < 0.05 vs p0 = 0.20).
  *Mechanism:* restricting candidate edits to 0.5-3 s intervals that separate
  class-conditional ECG morphology on fit patients removes 5-sample local
  flips, so working-donor flips are more likely to survive held-out-donor
  transport and to exceed the 10% random same-length interval rate.
- **H2 (criterion 2, selectivity).** Strictly pre-edit, gate-free features
  (probabilities before the edit, donor-distance features, geometry of the
  gate-blind selected mask, gate-blind search counts) rank L3+ cards above
  the base rate: top-25% precision >= 80%.
- **Alternative explanations (each must be excluded or disclosed).** (a) Any
  gain is a base-model/label/lead effect, not a card-construction effect
  (hence the fold-9 accuracy and no-burn gates, and a declared benchmark
  baseline arm on fold 9 only); (b) apparent validity is patient
  heterogeneity or hits concentrated in few patients; (c) public familiarity
  with PTB-XL fold 10; (d) selection on fold 9 (two pre-registered model
  candidates, one pre-registered construction, one policy family — all
  frozen before fold 10).
- **Observation that would refute H1:** L3+-rate <= 11.25% (the MIT-BIH
  observed rate) or failure reasons dominated by `transport_failed` /
  `non_specific` among cards whose masks are all >= 50 samples. That refutes
  the construction hypothesis in the direction opposite to the post-mortem
  diagnosis.
- **Observation that would refute H2:** the frozen gate-blind policy's
  top-25% precision is not above the random top-25% comparator (negative
  control), or its AUROC-style separation (reported descriptively as
  precision-at-coverage) is at chance.

### 1.3 Requirements / Assumptions / Facts

**Requirements (R).**
- R1 Freeze all of: label rule, exclusions, lead, T, normalisation, official
  fold roles, patient split inside folds 1-8, caps and seeds, the two model
  candidates and the fold-9 accuracy selection rule, CC-CARD proposals,
  `BeaconConfig`, the `explainer.py` patch + tests, policy features/fit,
  no-burn gate, co-primary criteria, abort rule.
- R2 No fold-10 row (signal, label, or metadata) is read before the protocol,
  runner, patched `explainer.py`, tests, TRAIN/fold-9-fitted policy artifact
  and SHA manifest are committed and locked (§8.4).
- R3 Folds 1-8 are used for fit/donor model and proposal construction only;
  fold 9 is validation only (model selection, no-burn gate, policy fit);
  fold 10 is the single confirmatory TEST, read once.
- R4 Patient-disjoint and record-disjoint everywhere: fit/donor patients
  inside folds 1-8 disjoint; fold 9 and fold 10 patients disjoint from those
  and from each other (official `strat_fold` is patient-respecting; asserted
  on folds 1-9 metadata before lock and re-asserted on fold 10 at open).
- R5 Target, mask proposal, mask length, position and candidate ordering are
  **gate-blind**: no W, no gate boolean, no held-out-donor outcome, no
  post-edit probability/margin in any of them. Policy features are strictly
  pre-edit plus gate-blind geometry/search counts.
- R6 No tuning after the first fold-10 read; fold 10 is one-shot and burned.
- R7 Human approvals for download, patch, compute budget, SHA lock and the
  burn-log row (§10).

**Assumptions (A; each has a preflight check or is explicitly disclosed).**
- A1 Dataset PTB-XL v1.0.3 (PhysioNet, DOI 10.13026/kfzx-aw45, CC BY 4.0):
  21,799 records / 18,869 patients; official folds 1-8 train 17,418, fold 9
  val 2,183, fold 10 test 2,198; `strat_fold` is patient-respecting; 100 Hz
  release `records100` has 1000 samples per lead per record (10 s). Scout
  metadata VERIFIED; fold sizes and class counts are PARTIAL — they will be
  recomputed from `ptbxl_database.csv` **restricted to folds 1-9** at
  preflight.
- A2 Label superclasses: `scp_statements.csv` with `diagnostic == 1` maps
  codes to `diagnostic_class` in {NORM, MI, STTC, CD, HYP}; `scp_codes` in
  `ptbxl_database.csv` is a Python-dict string. Both files are in the v1.0.3
  root (verify names at preflight).
- A3 A single lead (Lead II) of a 12-lead ECG retains enough morphology for
  a non-neural model to reach fold-9 accuracy >= 0.75 on NORM vs abnormal
  (NOT verified; this is the main risk and the reason for the no-burn gate).
- A4 Per-window z-scoring removes absolute voltage, so amplitude criteria
  (QRS voltage for HYP, ST level in mV) are degraded; the task then relies on
  morphology/rhythm shape. Disclosed; frozen a priori (no amplitude features
  added).
- A5 10 s windows are not R-peak aligned (phase differs across records).
  Disclosed as a known difficulty for donor-fragment splices; no alignment
  is introduced (alignment would be an untested preprocessing choice and a
  tuning surface).
- A6 `logreg_flat` (LogisticRegression on 1000 z-scored samples) and
  `extra_trees_current12` (ExtraTrees on `time_series_window_features`, 12
  features per channel; under z-scoring mean/std/rms are constants, i.e. 9
  informative features) are both runnable and non-neural. Both are frozen
  candidates; neither is tuned.
- A7 Exact binomial p assumes independent cases; violated by patient
  clustering — accepted by BEACON convention, with patient-clustered
  bootstrap, ICC and LOO-by-patient sensitivity reported (§6.5) as honesty
  checks, not criteria.
- A8 Per-file HTTPS access to PhysioNet `ptb-xl/1.0.3` is available without
  credentials (to verify at preflight); otherwise the selective-download path
  is replaced by the `records100` archive under the same guards, and the
  change is documented before lock (no fold-10 file opened).

**Facts already in repository artifacts (read-only, cited).**
- F1 MIT-BIH burned TEST: L3+ 9/80 = 11.25%; transport pass 37/80;
  specificity pass 34/80; 54/80 masks length <= 5; `transport_failed` 40,
  `non_specific` 28; classifier val accuracy 0.746; target==true 28/80.
- F2 Apnea-ECG burned TEST: L3+ 7/60 = 11.67%; selective 3/15 = 20.0%;
  classifier val accuracy 0.530; val L3+ 14%; transport among issued 17/50.
- F3 Prior repo evidence: no gate-blind selective policy has transferred;
  saved-artifact LODO audits failed because the L3+ label is gate-derived.
- F4 `explainer.py` semantics (read 2026-12-23): `BeaconConfig` fields
  `lengths, budget, n_random, specificity_threshold, seed, taper,
  noise_std_fraction, noise_repeats, delay_fraction, selector,
  max_changed_fraction, max_intervals, beam_width, min_mask_fraction,
  candidate_selection`; `selector in {ranked_cal, first_fit,
  pre_edit_saliency}`; `candidate_selection in {length_balanced, margin_top,
  gate_blind_length}`; `length_balanced` orders by working post-edit margin
  (NOT gate-blind); `gate_blind_length` orders by `(total_samples,
  intervals)` (gate-blind); `first_fit` = minimum `(total_samples,
  intervals)` (geometry only); mask candidates are generated as all
  `(a, a+L)` over `lengths` with `2 <= L <= max(2, int(max_changed_fraction
  * T))`, then filtered by working-donor flip (definitional) and by
  `min_len = ceil(min_mask_fraction * T)`; the audit pool is truncated to
  `budget`; working donors = first 2, held-out = next 2 of
  `_donor_indices(target, x)` (nearest correct-target donors); refusal if
  `< 2` working or `< 2` held-out; `_wrong_groups` yields no groups in a
  binary task; `explain_best_target` uses W (`"working"`) or gates
  (`"verified"`) and is forbidden here.
- F5 `run_dev.make_model`: `logreg_flat` =
  `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)` (same-fit `StandardScaler` on flattened
  `T*C`); `extra_trees_current12` = `FeatureExtraTrees(300, SEED=20261219)`
  on `time_series_window_features(x, n_fft_bands=4)`.
- F6 PTB-XL: unburned (0 hits in burned log, protocols, runners, reports; only
  scout/idea text mentions it). `burned_tests.md` has MIT-BIH and Apnea rows
  only. ECG family already burned (ECG5000, MIT-BIH, Apnea) — this is a
  source-dataset extension, **not** a new modality.

---

## 2. Data: label rule, lead and preprocessing, folds, patient split, caps

### 2.1 Dataset
PhysioNet PTB-XL v1.0.3, https://physionet.org/content/ptb-xl/1.0.3/,
DOI 10.13026/kfzx-aw45, CC BY 4.0 (attribution recorded). Files used:
`ptbxl_database.csv`, `scp_statements.csv`, and for each sampled record the
two 100 Hz files `records100/{filename_lr}.hea` and `.dat` (12 leads, int16,
1000 samples/lead). The 500 Hz release is not downloaded.

### 2.2 Label rule (fixed before any fold-10 read; frozen)
- Parse `scp_codes` of a record with `ast.literal_eval` (dict code ->
  likelihood). Use **all keys** of the dict regardless of the likelihood
  value (likelihood is not used; a descriptive folds-1-9-only sensitivity
  with "likelihood >= 50" is reported, never used for the task).
- Map each key to its superclass through `scp_statements.csv` rows with
  `diagnostic == 1`; superclasses are `diagnostic_class` in
  {NORM, MI, STTC, CD, HYP}. Ignore codes whose `diagnostic` is 0 or absent
  (form/rhythm statements such as SR, AFIB, PVC).
- Let S be the set of diagnostic superclasses of the record.
  - **Exclusion E1:** S contains none of the five superclasses (no
    diagnostic statement) -> record excluded from all arms.
  - **y = 0 (NORM):** NORM in S and S ∩ {MI, STTC, CD, HYP} = empty.
  - **y = 1 (abnormal):** S ∩ {MI, STTC, CD, HYP} non-empty and NORM not in S.
  - **Exclusion E2 (mixed):** NORM in S and S ∩ {MI, STTC, CD, HYP}
    non-empty -> excluded (ambiguous multi-label record; do not assign it to
    either side).
  This yields a disjoint binary task: NORM-only vs abnormal-only. Counts of
  E1 and E2 among folds 1-9 are reported at preflight; they are not tuned.
  Fold-10 counts remain unknown until open.
- Multi-label handling: the task is binary by construction; a card on an
  abnormal record targets the NORM class (and vice versa), never a specific
  superclass. Disclosed simplification.

### 2.3 Lead choice (fixed a priori), T, normalisation
- **Lead II** (channel index 1 in PTB-XL lead order: I, II, III, aVR, aVL,
  aVF, V1-V6; verify order from the `.hea` signal line at preflight, do not
  assume silently). Why Lead II: standard single-lead rhythm strip; largest
  limb-lead R amplitude roughly aligned with the mean electrical axis; P
  waves best seen in II; continuity with the single-lead ECG arm used in the
  Apnea protocol; no derived or precordial lead is chosen after looking at
  validation outcomes.
- **T = 1000 samples at 100 Hz = 10 s**, the whole record: no cropping, no
  resampling, no filtering, no R-peak alignment, no augmentation. Justified
  because the 10 s window contains ~8-12 beats and the P/QRS/T morphology
  that carries MI/STTC/CD/HYP; 100 Hz halves the Nyquist headroom vs 500 Hz
  but reduces dimension 5x (logreg on 5000 dims is not the registered model)
  and keeps T inside the existing T_cap.
- **Normalisation:** per-window z-score `(x - mean(x)) / max(std(x), 1e-8)`
  (population std) over the 1000 samples, one channel; no clipping; no other
  transform.
- **Exclusion E3 (signal):** non-finite value in the lead-II window, missing
  `.hea`/`.dat`, wrong length != 1000, or `std <= 1e-12` (flatline) ->
  record excluded before any sampling. Count per arm reported.
- Input window shape `[1000, 1]`.

### 2.4 Official fold roles and patient split (fixed, explicit)
- Fold 1-8 (`strat_fold in 1..8`): source of **fit** and **donor** records.
- Fold 9 (`strat_fold == 9`): **validation only** — model selection by
  accuracy, CC-CARD no-burn gate cards, selective-policy fit. Never fit, never
  donor.
- Fold 10 (`strat_fold == 10`): **TEST**, untouched until §8.4 is complete.

Within folds 1-8, after exclusions E1-E3, patients are assigned **label-blind
and deterministically** to fit or donor:
`h(p) = int(sha256(f"2026122601:{p}".encode()).hexdigest()[:8], 16) % 100`;
fit if `h(p) < 65`, donor otherwise. Patients (not records) are the unit, so
fit and donor are patient-disjoint and record-disjoint by construction.
The hash uses only `patient_id`, never labels or signals.
Preflight checks (blocking, **no re-split**: fail => stop without reading
fold 10): fit and donor arms each contain >= 2 patients, >= 5 eligible
records in each class, and an abnormal share in [0.20, 0.80]; patient sets of
fit, donor, fold 9 are pairwise disjoint; no patient of folds 1-8/9 appears
in two folds (official-fold property asserted).

**Disclosure:** PTB-XL fold sizes and class counts are known only from the
scout (PARTIAL) until recomputed on folds 1-9; fold-10 class counts are
unknown before open (no fold-10 metadata row is read). Fold-10 patient
disjointness from folds 1-9 cannot be verified before open; it is asserted at
open from the `patient_id` column of the rows actually loaded (the fold-10
demographic columns are read at that moment, after the lock, and the guard
reads only the fold-10 fields needed: `ecg_id, patient_id, scp_codes,
strat_fold, filename_lr`).

### 2.5 Sampling caps and seeds (frozen)
Eligible records are sorted by `(patient_id, ecg_id)` ascending; per class
`c in {0, 1}` sample without replacement with
`numpy.random.default_rng(seed + c)`:
- **fit:** at most **3000/class** from fit patients, rng `2026122601 + c`
  (<= 6000 fit windows; covers the cap and keeps logreg training minutes).
- **donor bank:** at most **500/class** from donor patients,
  rng `2026122602 + c` (<= 1000 donor windows; far above the >= 4 donors the
  explainer needs per target class).
- **val (fold 9):** at most **100/class**, rng `2026122603 + c` (<= 200
  cases). Used for both models' accuracy, the no-burn gate cards and the
  policy fit.
- **TEST (fold 10):** at most **30/class**, rng `2026122604 + c`
  (n <= 60). Sampled after the lock from fold-10 rows with `filename_lr`
  present and eligible (E1-E3).
- per-case explainer seed: `CASE_SEED + ci = 2026122606 + ci` (ci = 0-based
  index of the case in the frozen arm list sorted by `(patient_id, ecg_id)`);
  models and the propose/audit random streams inherit that seed.
- random top-25% comparator rng `2026122607`; patient-clustered bootstrap rng
  `2026122610`, 10,000 reps; proposal NMS is deterministic (no rng).
**Class balance:** caps guarantee 100/class val and 30/class TEST when the
eligible fold-10 supply allows it; since fold-10 counts are unread, the
pre-registered abort rule (§6.4) applies. Balanced-by-cap val accuracy equals
balanced accuracy; disclosed.

---

## 3. Base model and model selection (frozen before fold 9 scoring)

Two non-neural candidates, both built with the existing adapters
(`run_dev.make_model` semantics, `sklearn` versions locked):
- **M1 `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(C=1.0,
  max_iter=500, random_state=0), scale=True)` on flattened `[1000, 1]`
  aligned z-scored windows; trained on the fit cap (`fit`, <= 6000).
- **M2 `extra_trees_current12`:** `FeatureExtraTrees(300, 20261219)` on
  `time_series_window_features(x, n_fft_bands=4)` (12 features/channel,
  degenerate mean/std/rms under z-scoring disclosed); trained on the same
  `fit` windows.

**Selection rule (only fold-9 accuracy is consulted).** Fit both on `fit`;
compute accuracy on the frozen fold-9 sample (<= 200 cases). Select the model
with the higher accuracy; **exact ties -> `extra_trees_current12`** (fewer
parameters). Report both accuracies, donor-bank accuracy and per-class
accuracies descriptively. No other model, no hyper-parameter change, no
feature change, no class weighting change is allowed.

**Gate G1 (no-burn).** Selected model fold-9 accuracy (on the frozen val
sample, 100/class) **>= 0.75**; otherwise stop, report a fold-1-9-only
negative, and **do not read fold 10** (PTB-XL stays unburned; no retry with
another model).

---

## 4. Card construction: CC-CARD scoped proposal (gate-blind)

Primary and only confirmatory construction. Donors, target rule, gate
definitions (L0-L5), severity, seam/noise/delay are **not** modified.
Class-contrastive interval proposals are not new as a primitive (shapelets,
ROCKET); what is pre-registered here is their use as a gate-blind *proposal*
stage for BEACON cards on a new external task. The medoid-real-donor variant,
CV-transport, REV-CARD and two-segment cards are **not** part of this
protocol.

### 4.1 Proposal statistic D(a, L) (computed once from fit windows only)
For each fit window `i` (the frozen fit cap) and each `(a, L)`:
`m_i(a, L) = (1/L) * sum_{t=a}^{a+L-1} x_i[t]`.
For class `c in {0, 1}` (fit true label): `mu_c(a,L) = mean_{i: y_i=c}
m_i(a,L)`, `v_c(a,L) = population variance_{i: y_i=c} m_i(a,L)`. Then
`D(a, L) = |mu_1(a,L) - mu_0(a,L)| / sqrt(v_1(a,L) + v_0(a,L) + 1e-8)`.
- Length grid (frozen, relative to T = 1000): `L in (50, 100, 150, 200,
  300)` = {0.05, 0.10, 0.15, 0.20, 0.30} * T. Starts: all `a in
  {0, ..., 1000 - L}` (step 1). No rng.
- `D` is symmetric in the two classes' labels (same numerator and
  denominator for either direction); the proposal set is therefore
  **direction-free** and identical for every case and every predicted class.
  This is a design fact of the binary task, not leakage: no case signal,
  no held-out donor and no gate enters `D`.
- **NMS:** sort all `(a, L)` by `(-D, L, a)`; accept `[a, a+L)` if it shares
  no sample with an already accepted proposal; stop at **K = 8**. Ties are
  broken by `(L, a)`.
- Result: a fixed tuple `PROPOSALS = ((a_1, b_1), ..., (a_K, b_K))` written
  into the frozen config JSON and hashed. It is computed **before** any card
  on fold 9 or fold 10 (on `fit` windows only) and is not recomputed per
  case, per split, or after seeing any gate outcome.

### 4.2 Frozen BeaconConfig
`lengths=(50, 100, 150, 200, 300)`, `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
`noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
`max_intervals=1`, `beam_width=15`, `selector="first_fit"`,
`candidate_selection="gate_blind_length"`, `min_mask_fraction=0.05`,
`proposal_intervals=PROPOSALS`. (Removing 5-24-sample lengths and adding a
0.05 min-length floor are motivated by the exploratory MIT-BIH post-mortem
on burned data; that motivation is disclosed as post-hoc relative to MIT-BIH
and pre-registered relative to PTB-XL. 50 samples = 0.5 s at 100 Hz.)

- **Target rule (gate-blind, frozen):** compute pre-edit
  `p = model.predict_proba(x[None])[0]`, `pred = argmax(p)`; in the binary
  task `target = 1 - pred` (the only alternative class; ties cannot occur
  with two classes). Call `explain(x, target=target, source_id=ci)`
  explicitly. **`explain_best_target` is forbidden** (its `"working"` and
  `"verified"` keys use W / gates). Note: in a binary task `target == true
  label` iff the model's prediction is wrong; L3+ is reported stratified by
  `pred == true` as a descriptive secondary, never as a criterion.
- **Candidate masks:** all `(a', a'+L')` with `L'` in `lengths`, contained in
  some proposal `[pa, pb)` (i.e. `pa <= a'` and `a'+L' <= pb`), filtered by
  the definitional two-working-donor flip (unchanged) and by
  `min_mask_fraction = 0.05` (50 samples). Ordering for the audit pool is
  `gate_blind_length` = `(total_samples, intervals)` (geometry only);
  `selector="first_fit"` picks the audited candidate minimizing
  `(total_samples, intervals)` (geometry only). No post-edit probability, no
  margin, no W, no gate boolean is used anywhere in target, proposal, mask,
  length, position or ordering.
- **Gates unchanged as outcomes only:** L3+ = `issued and transport_pass and
  specificity_calibrated`; L4+ = `strong_except_delay`; L5+ =
  `strong_with_delay`; `W`, refusal reasons, failure reasons are recorded
  and never feed construction or policy features.

### 4.3 Exact minimal code patch (in `beaconxai/explainer.py` only)
No other library file changes. Default `None` must reproduce pre-patch
behaviour bit-for-bit.

```python
# 1) BeaconConfig: new field after candidate_selection
proposal_intervals: tuple[tuple[int, int], ...] | None = None

# 2) BeaconConfig.validate: append
if self.proposal_intervals is not None:
    if len(self.proposal_intervals) == 0:
        raise ValueError("proposal_intervals must be non-empty or None")
    for iv in self.proposal_intervals:
        if (len(iv) != 2
                or not all(isinstance(v, (int, np.integer)) for v in iv)
                or int(iv[0]) < 0 or int(iv[1]) <= int(iv[0])):
            raise ValueError("proposal_intervals must be (a, b), 0 <= a < b")

# 3) BeaconExplainer.explain: replace the `masks = [...]` block (currently
#    lines 766-771, the comprehension over self.config.lengths) with:
if self.config.proposal_intervals is None:
    masks = [
        ((a, a + int(L)),)
        for L in self.config.lengths
        if 2 <= int(L) <= max_len
        for a in range(0, self.T - int(L) + 1)
    ]
else:
    for pa, pb in self.config.proposal_intervals:
        if not (0 <= int(pa) < int(pb) <= self.T):
            raise ValueError("proposal interval outside [0, T]")
    masks = sorted({
        ((a, a + int(L)),)
        for (pa, pb) in self.config.proposal_intervals
        for L in self.config.lengths
        if 2 <= int(L) <= min(max_len, int(pb) - int(pa))
        for a in range(int(pa), int(pb) - int(L) + 1)
    })

# 4) BeaconExplainer._config_dict: include (provenance only)
"proposal_intervals": (
    [[int(a), int(b)] for a, b in c.proposal_intervals]
    if c.proposal_intervals is not None else None
),
```
`selector="first_fit"`, `candidate_selection="gate_blind_length"` and
`min_mask_fraction` already exist and need no patch.

**Blocking tests before lock (test file SHA locked).**
(a) Containment: every card interval returned with `proposal_intervals` set is
contained in some proposal; (b) brute-force equality: the patch's mask set
equals an independent enumeration; (c) invariance: permuting gate booleans /
held-out donor labels in a saved audit record leaves the selected interval
unchanged; (d) proposal independence: `PROPOSALS` computed from fit arrays is
unchanged when held-out donor rows are dropped/permuted or when fold-9/10
data are absent; (e) default `None` reproduces a saved pre-patch fixture
bit-for-bit; (f) loader guards: any path/row with `strat_fold == 10` or an
`ecg_id` not in the frozen fold-1-9 list is rejected **before** any file
access, and a synthetic fixture confirms the rejection. If the patch or any
test is not committed before the lock, the protocol is **not opened** (no
substitution of saliency/first_fit-without-proposal; PTB-XL stays unburned).

---

## 5. Selective policy (fold-9-fitted, gate-blind) and comparators

**Features (strictly pre-edit or gate-blind geometry/search counts; no
after-edit probabilities, no W, no gates; definitions as in `run_dev.py`):**
`p_target_before`, `margin_top1_top2_before`, `log1p_n_working_candidates`,
`interval_len_frac`, `dist_work_ratio_bank`, `dist_work_ratio_target_pool`,
`donor_p_target_work_mean`, `target_pool_frac_correct`. Binary note:
`p_target_before = 1 - p_max_before` and `margin_top1_top2_before =
2 p_max_before - 1` (collinear with `p_target_before`); kept for
cross-protocol comparability; L2 regularisation handles it. The geometry
feature `interval_len_frac` is allowed because the selected mask is
gate-blind.

**Training rows.** All frozen fold-9 val cases (<= 200, cap 100/class) with
the exact frozen card pipeline; label `L3+`; drop rows with any missing
feature. Fit `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000,
solver="lbfgs", class_weight="balanced", random_state=0)`; artifact
(coefficients, scaler, feature order, row count, SHA) locked before fold 10.
The policy is fitted on the same fold-9 cards whose L3+ rate feeds gate G2;
this in-sample use is disclosed and is **not** a gate: gate G2 is over all
val cases, not over the selected 25%.

**Pre-specified fallback.** If < 40 finite rows, or < 10 positives, or < 10
negatives: fixed rank-average `mean_c searchsorted(sorted_ref_f, value,
side="right")/len(sorted_ref_f)` over `p_target_before`,
`dist_work_ratio_target_pool`, `donor_p_target_work_mean` with signs
`(+, +, +)`, reference = sorted fold-9 val values of the same feature; score
missing/refused = -1. (After gate G2 passes, >= 70 positives exist among
<= 200 val cases, so the fallback is expected to be dormant; it is declared
for completeness.)

**Selection on TEST.** Score every TEST case (unissued/refused score -1);
select the top `ceil(0.25 n)` cases by score descending, ties by case index,
restricted to issued cards; if fewer than `ceil(0.25 n)` cards are issued,
select all issued and criterion 2 fails on coverage.

**Comparator arms (same TEST cases, no reselection; secondary/descriptive):**
1. fixed rank-average over `p_target_before, dist_work_ratio_target_pool,
   donor_p_target_work_mean` (fold-9 reference; fitted-free comparator);
2. **random top-25%** (negative control, rng `2026122607`, first
   `ceil(0.25 n)` issued cards);
3. top-25% by `W` (gate-conditioned ceiling; diagnostic only, never a
   criterion);
4. base/descriptive: L3+ among all issued cards; top-25% by
   `verification_level` (outcome-based reference only).
W/gate-conditioned policies (PV4/SC6-like) are prior repo evidence, not
comparators here; they would require W/post-edit/gate features.

---

## 6. No-burn gate, criteria, decision rule, abort, endpoints

### 6.1 Sequence (all before the lock unless stated)
1. Folds 1-8 and fold 9 only: parse labels, apply E1-E3, build patient split,
   sample caps, build windows; assert R4 checks on folds 1-9.
2. Fit M1 and M2 on `fit`; accuracy on the frozen fold-9 sample; select by
   the §3 rule; check G1 (>= 0.75). Fail -> STOP, no fold-10 read.
3. Compute `PROPOSALS` from `fit` windows (§4.1) and freeze them.
4. Run the frozen CC-CARD pipeline on all frozen fold-9 val cases (<= 200).
   Compute val accuracy (already G1), val L3+ rate = L3+ count / n_val,
   transport pass among issued, issued count and fraction.
5. Check the no-burn gate (§6.2). Fail -> STOP, no fold-10 read, PTB-XL
   unburned, fold-1-9 report only.
6. Fit the selective policy on the fold-9 val cards (§5); write and hash it.
7. Write SHA-lock manifest (§8.4), commit, obtain sign-offs, then open fold
   10 once (§6.3).

### 6.2 No-burn gate on fold 9 (all conditions required; any fail = STOP)
- **G1:** selected model fold-9 accuracy >= 0.75 (frozen 100/class sample).
- **G2:** val L3+ rate (L3+ count / n_val, n_val <= 200) >= 0.35.
- **G3:** transport pass among issued cards >= 0.65 **and** val issued
  count >= 20 **and** val issued fraction >= 0.50. (The last two are
  pre-registered additions to the scout/Ideas gate: a transport rate on a
  handful of issued cards is not a gate.)
- Additional blocking preflight checks: both classes present in every arm
  (>= 5/class in fit, donor, val); patient sets pairwise disjoint; proposal
  containment tests pass; no NaN in samples; loader guard tests pass.
If any fails: report the fold-9 numbers as **exploratory TRAIN/validation
only**, label the outcome NEGATIVE/underpowered, do not read fold 10, do not
re-run with changed settings. (Ideas v3 quotes gate-clear ~0.20-0.30; the
Analyst expects the >= 0.35 L3+ bar to reject most simple pipelines. That is
the protective intent.)

### 6.3 Co-primary criteria (fold 10, one-shot, n = number of frozen TEST cases)
1. **Criterion 1 (absolute validity):** L3+ count / n >= 0.30 **and**
   one-sided exact binomial p < 0.05 vs p0 = 0.20
   (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`). With
   n = 60: need k >= 18 (18/60 p = 0.0427; 17/60 p = 0.077). Report Wilson
   95% CI.
2. **Criterion 2 (selective validity):** the frozen gate-blind policy selects
   at least `ceil(0.25 n)` issued TEST cards (coverage `selected/n >= 0.25`;
   15/60) and its L3+ precision `hits/selected >= 0.80` (>= 12/15 at n = 60).
`n` is the number of cases actually sampled (cap 30/class); if fold-10
eligible supply gives fewer than 60, the actual `n` is used and the shortfall
is disclosed as underpowered; sampling caps are never raised.

### 6.4 Decision rule (pre-specified)
- **PASS:** criterion 1 AND criterion 2 both met (strong positive).
- **PARTIAL / criterion 1 only:** criterion 1 met, criterion 2 not met
  (honest partial external positive; no retry, no post-hoc policy change).
- **FAIL:** otherwise (NEGATIVE; no retry, no second external TEST from this
  line without a new Director decision).
- **ABORT (burned, 0 cards):** either class < 5 eligible fold-10 records;
  patient overlap between fold 10 and folds 1-9; any loader/guard violation;
  protocol/config/runner/policy/model SHA mismatch; git-clean violation;
  execution failure before all TEST cases are scored; or the per-fold
  download/parse contract fails (§8). No retry with altered settings.
- **No-tuning rule:** after the first fold-10 read, no change to record
  selection, exclusions, lead, T, normalisation, caps, seeds, model,
  `lengths`, `budget`, `min_mask_fraction`, `proposal_intervals`, selectors,
  features, policy fit, threshold/coverage, or criteria. Any post-TEST
  analysis is exploratory on burned data and cannot support the confirmatory
  claim.

### 6.5 How outcomes falsify the claims
- Criterion 1 fail (L3+ < 30% or p >= 0.05) falsifies H1 for this protocol.
- L3+ <= 11.25% (MIT-BIH rate) => the CC-CARD/min-length construction is no
  better than the failed pipeline; if failures are dominated by
  `transport_failed` / `non_specific` with all masks >= 50 samples, the
  construction diagnosis is refuted in the opposite direction.
- Hits concentrated in <= 2 patients => patient-level generalisation is
  falsified regardless of pooled criterion 1 (report explicitly).
- Criterion 2 fail, or random top-25% comparator >= frozen policy => H2
  (pre-edit features rank L3+) is falsified.
- G1/G2/G3 fail on fold 9 => no external evidence exists; the line closes
  without burning PTB-XL. PASS on both would be a clean external positive
  but still not deployment evidence.

### 6.6 Secondary endpoints (descriptive only; no multiplicity claims)
L4+/L5+ rates; failure-reason counts; gate pass rates (transport,
specificity, minimal, seam, noise, delay); refusal/issued rates; mask-length
distribution (expect min 50); per-class and per-patient L3+; L3+ stratified
by `pred == true`; comparator arm results; val accuracy (both models);
donor-bank accuracy; proposals list with D values; design effect (ICC of L3+
within patient). **Clustered sensitivity (honesty check, not a criterion):**
patient-clustered bootstrap 95% CI (patients resampled with replacement,
10,000 reps, rng 2026122610) for criterion 1 and criterion 2 quantities;
record-level (`ecg_id`) cluster sensitivity; leave-one-patient-out ranges of
L3+ rate and selective precision; the exact binomial p is acknowledged
anti-conservative under clustering. The protocol-level decision remains the
pre-registered criteria on n cases, as in prior external protocols.

---

## 7. Controls, fairness, leakage, evidence levels

**Pre-declared controls.**
- **Loader guard self-test before any file access:** reject (i) any row with
  `strat_fold == 10` in the folds-1-9 path, (ii) any `ecg_id`/path/filename
  not in the frozen folds-1-9 list, (iii) any `records500` path, (iv) any
  request tagged TEST before the freeze commit. The folds-1-9 loader filters
  `ptbxl_database.csv` to `strat_fold in 1..9` before any other column is
  used and asserts no fold-10 `ecg_id` is present downstream.
- **Positive control (fold 1-9 only):** on the fold-9 val cards,
  random-interval flip rate near `specificity_threshold = 0.10`; wrong-class
  control is **not available in a binary task** (`_wrong_groups` empty) —
  disclosed; specificity rests on `n_random = 100` same-length random
  intervals (noisy gate: a true 0.10 rate passes ~half the time).
- **Label-permutation sanity control (fold 1-8/9 only, descriptive):** train
  the selected model on permuted fit labels (rng 2026122605) and measure
  fold-9 accuracy (~0.50 expected); if it is near 0.75 the pipeline leaks
  labels and the protocol stops before lock.
- **Negative control:** random top-25% comparator must NOT reach criterion 2
  (~base rate); if it does, flag selection inflation as a pipeline anomaly,
  not as positive.
- **Invariance tests:** permuting gate booleans/post-edit fields leaves target
  and selected intervals unchanged; all issued intervals length >= 50 and
  contained in a proposal; `PROPOSALS` unchanged if fold-9/10 arrays are
  absent.
- **No fold-10-derived feature or label** is computed before the lock.

**Fairness / leakage.** Patient-disjoint fit/donor/val/TEST (official
`strat_fold`, asserted on folds 1-9 before lock and on fold 10 at open);
donor bank never fit; fold 9 never fit or donor; target, proposals, mask,
length, position, ordering gate-blind; policy features strictly pre-edit or
gate-blind geometry/counts; TEST never used for tuning; only two model
candidates and one construction are pre-registered; class balance by frozen
caps; label rule, exclusions, lead, T and normalisation fixed a priori and
not selected on fold 9. Single-lead derivation and binary simplification of
multi-label 12-lead ECG are disclosed; PTB-XL fold 10 is publicly known and
reviewers may judge familiarity/benchmark-correlation; ECG family overlap
with burned ECG5000/MIT-BIH/Apnea (new source dataset, not new modality) is
disclosed.

**Evidence levels distinguished.** Synthetic fixture/unit test !=
fold-1-8 in-distribution fit/donor checks != fold-9 validation (model
selection, no-burn gate, policy fit; same data, in-sample for the policy) !=
frozen fold-10 external TEST (single confirmatory level) != clinical
deployment or diagnostic utility. Only the frozen fold-10 run can support a
clean external TEST claim; nothing here is a submission or clinical claim.

---

## 8. Feasibility: download, compute, blockers, SHA-lock checklist

### 8.1 Download
Only metadata (`ptbxl_database.csv`, `scp_statements.csv`) and the two 100 Hz
files per sampled record (`records100/{filename_lr}.hea`, `.dat`) for the
frozen caps: fit <= 6000, donor <= 1000, val <= 200 records from folds 1-9;
at TEST open, <= 60 fold-10 records. Estimated data volume: `ptbxl_database.csv`
~20-25 MB (to verify), `scp_statements.csv` small, and ~24 kB `.dat` + ~1 kB
`.hea` per record => folds 1-9 sampled records ~ 7200 records * ~25 kB
~= 180 MB (upper bound if caps fill; typically less), TEST ~ 60 * 25 kB
~= 1.5 MB. Scout's 1.7-2.9 GB is the full-archive upper bound; **we do not
download the archive if per-file access works** (a full `records100` would be
~0.5-0.6 GB and would put fold-10 files on disk; prefer per-file to keep
"never opened" literal). CC BY 4.0 attribution recorded; no credentials; no
`aeon`; no script for `wfdb`. If per-file access fails (A8), the fallback is
the `records100` archive under the same loader guards, with pre-lock
documentation; the figures are estimates to verify at preflight.

### 8.2 Compute estimate
- Label/preprocessing parse: CSV + <= 7260 records, minutes.
- Models: logreg on <= 6000 x 1000 (lbfgs, max_iter 500) ~ minutes; ExtraTrees
  300 x <= 6000 x 12 ~ seconds.
- Proposals: fit means/vars for 5 lengths over <= 6000 fit windows: reversed
  cumulative sums, seconds.
- Cards: proposal-contained masks per case: for a proposal of length `l',
  masks = sum over `L' <= l'` in `lengths` of `(l' - L' + 1)`; the eight
  proposals (NMS, non-overlapping, total <= 1000) give roughly 1-3k masks per
  case; working-donor search evaluates 2 x masks predictions; audit of 25
  candidates includes `n_random = 100` random intervals, noise 5x, delay, 4
  donors => ~10k-20k window predictions/card. At 260 cards (<= 260 val+test)
  ~50k-100k mask evaluations: logreg dot products 1000-dim and ExtraTrees
  traversals are both fast => estimate 1-4 CPU-h, < 4 GB RAM, 6 h operational
  wall-clock cap (partial/aborted report if exceeded; no post-hoc resampling).
  Hard operational cap 8 CPU-h (Ideas v3).

### 8.3 Blockers (must be resolved before any fold-10 read)
1. Director/Scientist must decide whether a new external dataset search is
   authorised at all after two burned externals (Analyst's default is
   STOP/finalize; Ideas v3 says only after Phase 0; this draft is the
   pre-registerable plan if the Director overrides).
2. `explainer.py` patch (§4.3) + blocking tests (a)-(f), Reviewer read-only
   audit, SHA locked. If not done: no open.
3. Loader/runner implementing §2-§6 with a folds-1-9 preflight mode and a
   one-shot TEST mode (protocol checksum, git-clean, burn-log pattern of
   `scripts/run_confirmatory_asphalt_pv4_test.py`), including the
   `strat_fold == 10` guard and the `patient_id` disjointness assertion.
4. Per-file HTTPS access to PhysioNet v1.0.3 and a download directory
   approval (e.g. `/tmp/opencode/ptbxl_train`); record-level SHA-256 for
   every downloaded file; folds-1-9 metadata filter tested before lock.
5. Confirmation that `ptbxl_database.csv` may be downloaded at all given that
   it contains fold-10 metadata rows, with the contract that the loader drops
   `strat_fold == 10` before any other use (or, stricter, a pre-download
   script strips fold-10 rows and only the stripped CSV is stored; pick one
   before lock).
6. Confirm `scikit-learn`, `numpy`, `scipy` versions and `.venv` state are
   locked with the existing adapters (`SklearnWindowAdapter`,
   `FeatureExtraTrees`); no `wfdb` needed (PTB-XL `.dat` is format 16; a
   pure numpy reader validated on folds 1-9 only, or `wfdb` if installed —
   decide).
7. SHA-lock manifest (§8.4) written before any fold-10 read; at open,
   append PTB-XL row to `artifacts/burned_tests.md` (by the responsible
   role, not by this draft); Data Steward updates
   `.research/config_locked.json/.sha256`; Librarian updates STATE/CLAIMS/
   SOURCES.

### 8.4 SHA-lock checklist (all before any fold-10 read)
- [ ] this `PROTOCOL_DRAFT.md` final frozen copy SHA-256
- [ ] `beaconxai/explainer.py` patched SHA-256 + test file SHA-256
- [ ] adapter/model source hashes (`beaconxai/adapters.py`,
      `scripts/build_counterfactual_card.py` FeatureExtraTrees,
      `beaconxai/concept_adapters.py`)
- [ ] runner + loader + guard scripts SHA-256
- [ ] frozen config JSON hash (label rule, exclusions, lead index, T,
      normalisation, fold roles, patient-hash split seed, caps, seeds,
      lengths, budget, n_random, specificity_threshold, taper, noise,
      delay, max_changed_fraction, max_intervals, beam_width, selector,
      candidate_selection, min_mask_fraction, `PROPOSALS` and their D
      values, model selection rule, policy features/coefficients or fallback
      reference, criteria)
- [ ] fitted model artifacts (M1 and M2) SHA-256 and the selected model id;
      `PROPOSALS` SHA-256
- [ ] fold-9-fitted policy artifact SHA-256
- [ ] folds-1-9 metadata extract SHA-256 (and raw CSV SHA if stored)
- [ ] downloaded folds-1-9 record file SHA-256 manifest + record list SHA
- [ ] fold-9 preflight + val report SHA-256 (gate G1-G3 outcomes)
- [ ] pre-committed burn-log row text and TEST-open command
- [ ] git clean tree + commit id recorded in manifest

---

## 9. Risks, counterexamples, what can go wrong

1. **Gate probability is low.** Fold-9 L3+ >= 0.35 with a patient-disjoint split
   is a high bar: the best optimistic external TRAIN val L3+ in this line was
   25% (window-split MIT-BIH) and Apnea val was 14%. Most likely outcome of
   this protocol is **stop at the gate without burning fold 10** (gate-clear
   ~0.20-0.30). That is a feature, not a failure; report it as a
   fold-1-9-only negative and close.
2. **Single-lead, z-scored, non-aligned 10 s windows.** Amplitude criteria
   are removed by z-scoring; MI/STTC signals may be lateral/precordial and
   weak in Lead II; beat phase varies across records, so donor-fragment
   splices may misalign and fail `transport_failed`. A different lead (e.g.
   V2/V5) or beat alignment could do better, but choosing either after
   looking at fold 9 would be tuning; both are pre-declared limitations.
3. **Model adequacy.** `logreg_flat` on 1000 z-scored samples may be < 0.75;
   `extra_trees_current12` on 9 informative features may also be near the
   bar on a binary abnormal task. Gate G1 protects the test; if both fail,
   no fold-10 read.
4. **Binary target coupling.** In a binary task `target = 1 - pred`, so
   `target == true` iff the model errs; with fold-9 accuracy >= 0.75, >= 75%
   of cards target a class that is not the record's true label (by design of
   BEACON cards). L3+ does not require target correctness; this is reported
   stratified, not gated. Prior MIT-BIH evidence found target correctness not
   positively associated with L3+.
5. **Longer masks raise the random-interval flip rate.** A 0.5-3 s edit is
   more likely to be reproduced by random same-length intervals, which can
   fail `specificity_calibrated` (`non_specific`). The min-length/proposal
   design trades `transport_failed` against `non_specific`; this protocol
   tests that trade, it does not assume it.
6. **Proposal set may be class-direction ambiguous/too narrow.** Top-8
   non-overlapping intervals from a coarse 5-length grid may all be in one
   region or capture rhythm rather than morphology; working flips may be
   impossible inside them (refusals `no_working_interval`), lowering issued
   coverage (G3 guard). K=8 and NMS are frozen, not tuned.
7. **Val in-sample use.** The policy is fitted on the same fold-9 cards whose
   L3+ rate is gated (G2); G2 is over all val cases, not the selected 25%,
   and criterion 2 on fold 10 is out-of-sample. The val selective precision
   is in-sample and is not a gate.
8. **Label noise and simplification.** Multi-label PTB-XL is reduced to
   NORM-only vs abnormal-only with mixed and non-diagnostic records excluded;
   exclusions may shift prevalence and drop ambiguous records. Fold-10 counts
   unknown until open (no metadata read) — a pre-registered abort handles
   too-small classes but not an unexpected class skew; disclosed.
9. **Patient clustering.** 60 cases from <= 30 patients (fold 10 capped
   30/class); exact binomial p is anti-conservative if L3+ clusters within
   patient; clustered bootstrap, ICC and LOO-by-patient are reported, and
   hits in <= 2 patients falsify patient-level generalisation regardless of
   criterion 1.
10. **Criterion-2 power.** n = 60, selected 15; >= 12/15 is required. Even at
    a true selective precision 0.5, P(>= 12/15) ~ 0.02; this is intentionally
    hard, and no gate-blind policy has transferred in this line (PV4 failed
    at 60%; SC6 at 78.6% on 14 selected; saved-artifact LODO 0/7-0/8).
11. **Dataset familiarity / novelty.** PTB-XL fold 10 is a well-known public
    benchmark; reviewers may treat fold-10 familiarity and ECG-family overlap
    as reasons to discount a positive. This is a source-dataset extension
    with a frozen protocol, not a new modality, benchmark, or method.
12. **Implementation risk.** The `proposal_intervals` patch must not change
    default behaviour, must keep `min_margin` index alignment through the
    min-length filter, and must not accidentally use fold-9/10 arrays in
    `D`. The guard tests (a)-(f) are blocking; a silent patch bug would burn
    fold 10 for nothing.
13. **Abort/resource.** Download/parse mismatch, SHA mismatch, 8 CPU-h cap
    exceeded, or < 5 TEST records in a class -> burned abort report with 0
    cards; no retry.

---

## 10. Honest prior, novelty, human decisions

**Honest prior (subjective, before data; no burn yet).**
- P(no-burn gate G1-G3 passes on fold 9) ~ **0.20-0.30** (Ideas v3 / Analyst
  range; the >= 0.35 val L3+ bar is the binding condition).
- Conditional on reaching fold 10: P(criterion 1 PASS) ~ **0.30**;
  P(criterion 2 PASS) ~ **0.15-0.25**; P(both criteria PASS) ~ **0.10-0.18**
  (Dreamer 0.18, Analyst 0.05-0.10; user-requested range 0.10-0.18).
- Overall from today (no gate cleared yet): P(clean external positive from
  this protocol) ~ **0.03-0.05**; P(fold 10 opened at all) ~ 0.20-0.30.
- This is a low-prior, negative-leaning confirmatory test. "Finalise the
  current audit paper instead of a new external TEST" remains a legitimate
  and recommended-by-Analyst alternative; the protocol is only worth
  freezing if the Director overrides that default. Baseline comparison: two
  prior external one-shots gave L3+ 11.25% and 11.67% (both FAIL).

**What is NOT novelty.** PTB-XL itself (established PhysioNet benchmark, CC BY
4.0); single-lead derivation and binary label simplification; class-
contrastive/shapelet interval statistics (Ye & Keogh 2009; ROCKET/Dempster et
al. 2020); interval counterfactuals via real training donors (Native Guide,
DiscoX, CF Bake-Off); saliency/occlusion attribution; conformal/CRC selective
guarantees; the BEACON card/gate protocol itself; SOTA/deep ECG models;
"first external replication" claims before the frozen run. The at-most
contribution is: a pre-registered external-protocol test of a gate-blind
class-contrastive proposal + minimum-length mask rule for BEACON cards on an
official patient-disjoint external fold, and the resulting evidence (positive
or negative). No new method claim is made before the frozen fold-10 run.

**Decisions / data needed from a human (Lab Director / Data Steward /
Sponsor).**
1. **Authorise or refuse a new external dataset search** after two burned
   external negatives (Analyst default: STOP/finalize; this draft assumes a
   deliberate override). Decide whether any submission timeline depends on a
   PTB-XL result.
2. Approve the **label rule** (NORM-only vs abnormal-only; mixed and
   no-diagnostic excluded; all `scp_codes` keys; likelihood not used) and the
   **Lead II / T = 1000 / z-score / no alignment** preprocessing, or order a
   different lead/rule **before** lock (not after fold-9 outcomes).
3. Approve the **two model candidates and the fold-9 accuracy selection rule**
   (tie -> `extra_trees_current12`), the gate G1-G3 incl. the added issued
   count/fraction conditions, and the fold-9 single-val use (accuracy, cards,
   policy fit in-sample; disclosed).
4. Approve the `explainer.py` patch (§4.3) + blocking tests (a)-(f) and
   Reviewer audit; if the patch is not implementable before lock, order the
   protocol shelved (no substitution).
5. Approve download: per-file HTTPS of sampled folds-1-9 records (~180 MB
   upper bound) vs the `records100` archive (~0.5-0.6 GB, puts fold-10 files
   on disk); decide whether `ptbxl_database.csv` may be downloaded and how
   fold-10 rows are stripped before use (loader filter vs pre-stripped CSV).
   Record CC BY 4.0 attribution; provide download directory approval.
6. Approve compute/operational budget (<= 8 CPU-h, 6 h wall clock, no GPU) and
   the SHA-lock manifest; name Data Steward for the lock and Reviewer for the
   read-only audit; schedule the one-shot TEST-open run and the burn-log row.
7. Confirm abort conditions (>= 5/class, patient overlap, SHA mismatch,
   execution failure) and the "no retry, no second external TEST from this
   line without a new decision" rule.
