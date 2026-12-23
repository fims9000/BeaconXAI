# Pre-registered protocol (FROZEN): external Apnea-ECG test of gate-blind BEACON cards

Status: **FROZEN — pre-freeze TRAIN-only clarifications folded 2026-12-23.**
TRAIN-only preflight was run on the 20 TRAIN records; no TEST record
(a13–a20, b04–b05, c06–c10) and no hidden x01–x35 record was downloaded or
read. Nothing below is a result.

**Pre-freeze TRAIN clarifications (folded without changing design):**
1. `.apn` annotations at the start of a partial tail minute (sample beyond the
   last full minute) are ignored; missing minute labels are dropped.
2. `scipy.signal.resample_poly(x, up=1, down=4)` is applied per record before
   windowing; record-edge transients are accepted.
3. Zero-variance windows are detected numerically (`std <= 1e-12`); flatline
   minutes are dropped.
4. The 3-class wrong-class specificity check yields no groups in the binary
   task; specificity is the random-interval check only (disclosed in F4).

---

## 1. PLAN

### 1.1 Narrow question, unit, target quantities, reason

**Question.** On a fresh external binary ECG task (PhysioNet Apnea-ECG,
per-minute apnea A/N labels), do BEACON counterfactual cards built with a
gate-blind target and a gate-blind **non-trivial** mask mechanism
(pre-specified minimum mask fraction 10% of T + pre-edit occlusion-saliency
position selector) reach (1) L3+ >= 30% on held-out records and (2) selective
L3+ >= 80% at coverage >= 25%?

**Unit of analysis.** One 1-min window (decimated to T=1500 samples at 25 Hz,
single lead, z-scored) is a *case*; a record is a *cluster* (subject-level
dependence). Analysis is at case level with record-clustered sensitivity.

**Target quantities.** theta = P(L3+ | frozen TEST case), n <= 60; pi =
P(L3+ | top-15 selected TEST cards), coverage 15/60; both with Wilson 95% CI
and record-clustered bootstrap CI (descriptive).

**Why now / practical reason.** The MIT-BIH one-shot TEST failed both criteria
and the post-mortem diagnosed *card construction* (first_fit picked
5-sample masks; 54/80 cards had length <=5) as a major failure mechanism, not
only the classifier. That diagnosis is exploratory on burned data. A fresh
domain with a pre-registered mechanism is the only way to test whether it
generalises. Practical stake: apnea screening from single-lead ECG needs
per-minute explanations whose minimal edits are transportable across patients,
not single-case artefacts.

**Hypotheses (pre-specified).**
- H1 (validity, criterion 1): gate-blind, min-length + pre-edit-saliency cards
  yield L3+ >= 30% on held-out records (p<0.05 vs p0=0.20). Mechanism: masks
  of >=10% of the window (6 s) change more than a few samples, so working
  flips survive held-out-donor transport and are not reproduced by random
  same-length intervals at >10% rate.
- H2 (selectivity, criterion 2): strictly pre-edit, gate-free features
  (p_target_before, margin, donor-distance features) rank L3+ cards above the
  base rate: top 25% precision >= 80%.
- Alternative explanation: any gain is a classifier/domain effect, not the
  mechanism; or apparent validity is driven by within-record dependence,
  minute-boundary label ambiguity, or concentration in 1-2 records.

### 1.2 Requirements / Assumptions / Facts

**Requirements (R).**
- R1 Freeze all of: records split, preprocessing/T, model + hyperparameters,
  fit/donor/val allocation, card config + patch, policy fit, seeds, criteria.
- R2 No TEST data, labels, or features are read before the protocol, runner,
  patched `explainer.py`, TRAIN-fitted policy artifact and SHA manifest are
  committed/locked (checklist §8.4).
- R3 Only the 35 labelled records (a01-a20, b01-b05, c01-c10) are downloaded;
  the 35 unlabelled hidden records are never downloaded or opened.
- R4 Record-disjoint TRAIN/TEST; record-disjoint fit/donor/val; donor windows
  never used for fitting; TEST never used for tuning.
- R5 All target / mask / position / policy decisions gate-blind (no W, no
  gate outcomes, no post-edit probabilities/statistics).
- R6 No-tuning rule after TEST open; TEST is one-shot and burned.
- R7 Download, code, compute and SHA-lock approvals by human (§10).

**Assumptions (A; each has a preflight check or is explicitly disclosed).**
- A1 ODC-BY 1.0, DOI 10.13026/C23W2R; 35 labelled records, 100 Hz single lead,
  401-587 min/record, ~16.7k labelled minutes, apnea ~38.5% (metadata, not
  recomputed here).
- A2 `.apn` annotations give one A/N label per minute at minute start
  (documented label noise at minute boundaries; accepted, not corrected).
- A3 25 Hz decimation (4x) retains apnea-relevant ECG/HRV/EDR information
  (untested; a design choice, not an empirical fact).
- A4 Records are distinct subjects; if header comments reveal shared subject
  info, disclose; no re-split after TEST open.
- A5 `wfdb` is installable into `.venv` (or an audited pure numpy/scipy
  format-16 + .apn reader is validated on TRAIN only). Currently `wfdb` is
  not installed.
- A6 `logreg_flat` on 1500-dim decimated windows is a workable adapter; val
  accuracy is reported but never used to tune.
- A7 Exact binomial p assumes independent cases; violated (record clustering)
  — accepted by BEACON convention, reported with clustered sensitivity §6.4.

**Facts already in repo artifacts (read-only).**
- F1 MIT-BIH external one-shot TEST: FAIL both criteria. Criterion 1 L3+
  9/80 = 11.25% (p=0.987); criterion 2 selective 5/20 = 25% at 25% coverage;
  issued 77/80, L1=40, L2=28, L3=9, L0=3; failures `transport_failed` 40,
  `non_specific` 28, `noise_failed` 8, `no_working_interval` 3,
  `seam_failed` 1; gate pass transport 37/80, specificity 34/80, minimal
  77/80, seam 70/80, noise 21/80, delay 16/80; hits in 4/16 records.
- F2 MIT-BIH `selector="first_fit"` masks: 54/80 length <=5; length<=5 cards
  L3+ 6/54, transport 28/54, specificity 17/54; post-edit features ~zero
  correlation with L3+.
- F3 Prior repo evidence: no gate-blind selective policy has transferred
  (LODO 0/7-0/8); all prior positive selective results were gate-conditioned;
  PV4 failed external TEST (60%); 9/10 prior protocols passed criterion 1.
- F4 Repo code facts: `explainer.py` has `selector in {ranked_cal, first_fit}`,
  `candidate_selection in {length_balanced, margin_top, gate_blind_length}`;
  `length_balanced` orders by working post-edit margin (NOT gate-blind);
  `first_fit` = `min(total_samples, intervals)` (geometry only, picks
  shortest); no `min_mask_fraction` field; `_select_candidate` has no saliency
  option; `_wrong_groups` yields no groups in a binary task.
- F5 `run_dev.py` defines `logreg_flat` as
  `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)` with same-fit scaler; no apnea preprocessing
  or loader exists in the repo.
- F6 Scout: Apnea-ECG has no public official TEST; 35 withheld records are
  unlabelled; own record-level split required; ~290 MB labelled; 36/37 prior
  TEST names and 35 TRAIN-only aeon names burned (Apnea-ECG not among them;
  0 hits); ECG family already burned (ECG5000), so this is source-domain
  extension, not new modality.

---

## 2. Data and fixed record split, preprocessing, sampling

### 2.1 Dataset
PhysioNet Apnea-ECG v1.0.0, https://physionet.org/content/apnea-ecg/1.0.0/,
DOI 10.13026/C23W2R, ODC-BY 1.0. Only the 35 labelled records:
a01-a20, b01-b05, c01-c10. The 35 unlabelled hidden records (listed by
PhysioNet as x01-x35; confirm names in preflight, never access) are excluded
by a hard loader guard.

### 2.2 Record-level split (fixed, explicit)

**TRAIN (20 records):** a01, a02, a03, a04, a05, a06, a07, a08, a09, a10,
a11, a12, b01, b02, b03, c01, c02, c03, c04, c05.

**TEST (15 records):** a13, a14, a15, a16, a17, a18, a19, a20, b04, b05,
c06, c07, c08, c09, c10.

Family composition: TRAIN a/b/c = 12/3/5 (60/15/25%); TEST = 8/2/5
(53.3/13.3/33.3%). The split is stratified by record family so every family
is in both arms. **Disclosure:** per-record apnea burden (minutes A vs N) is
not known without reading labels; exact burden balance cannot be guaranteed
before TEST and is reported at TEST open as descriptive only (no re-split, no
exclusion). This is the honest reading of "balance classes": family-stratified
at record level; class balance at window level is guaranteed by the 30/class
cap on each arm (30 A / 30 N in TEST).

No record is excluded from TEST after opening; if a record fails to parse the
protocol aborts (burned, 0 cards).

### 2.3 Machine split inside TRAIN (record-disjoint; fixed, explicit)
- **fit records (14):** a01-a08 (8), b01-b02 (2), c01-c04 (4).
- **donor records (3):** a09, a10, c05.
- **val records (3):** a11, a12, b03.
Pairwise record-disjoint; asserted (no record appears in two roles; no window
overlap). Donor windows are never used to fit; fit windows are never donors;
val windows are used only for the gate-blind policy fit (not fitting, not
donors, not TEST).

### 2.4 Preprocessing (frozen)
- Signal: single lead, channel 0, physical units via WFDB header gain/baseline.
- Resample/decimate 100 Hz -> 25 Hz with
  `scipy.signal.resample_poly(x, up=1, down=4)` (FIR anti-alias, zero-phase,
  applied per record before windowing). T = 1500 samples = 60 s (<= 2000 repo
  cap).
- Why T=1500 @ 25 Hz (justification, fixed): keeps the whole labelled minute
  (the A/N label refers to that minute; a crop to 2000 samples at 100 Hz =
  20 s would discard 40 s of the labelled event and mis-align the unit);
  25 Hz (Nyquist 12.5 Hz) preserves QRS/HRV/ECG-derived respiration (below
  1 Hz); only 4x decimation; 10% of T = 150 samples = 6 s is a meaningful
  minimum mask length.
- Windowing: minute m (0-based) = samples [6000 m, 6000 (m+1)) at 100 Hz;
  require full window; L = floor(n_samples / 6000) minutes per record. Label
  from the `.apn` annotation at minute start (m*60 s): `A` -> y=1 (apnea),
  `N` -> y=0; any other symbol (e.g. `?`) dropped; windows with non-finite
  values or zero variance dropped.
- Normalisation: per-window z-score `(x - mean(x)) / max(std(x), 1e-8)`
  (population std), over the 1500 samples, single channel; no clipping; no
  other filtering; no augmentation. Input shape [1500, 1].
- Label noise: minute-start convention; events crossing minutes are not
  corrected; disclosed.

### 2.5 Sampling caps and seeds (frozen)
Uniform without replacement over eligible minutes sorted by (record id,
minute index); `numpy.random.default_rng(seed)` per class (class 0 = N,
class 1 = A):
- fit: at most **300/class** from fit records, rng `2026122601 + class`.
- donor bank: at most **100/class** from donor records, rng `2026122603 + class`.
- val (policy cards): at most **100/class** from val records, rng
  `2026122605 + class`.
- TEST: at most **30/class** from TEST records, rng `2026122602 + class`
  (n_TEST <= 60).
- per-case explainer seed: `CASE_SEED + ci = 2026122606 + ci` (ci = case
  index in the frozen TEST case list).
- random top-25% comparator: rng `2026122607`; record-clustered bootstrap:
  rng `2026122608`.

**TEST abort rule.** After opening TEST: if either class has <5 eligible
minutes pre-sampling, or <5 selected TEST cases, or the two classes cannot
both be present, abort and report as burned with 0 cards; no substitution.
If a class has <30 eligible minutes, n = min(30, available) per class and the
actual n is reported and used in criterion 1 (no rescaling of n).

**TRAIN preflight (TRAIN-only, no TEST access).** Verify for the 20 TRAIN
records: file presence, parse of `.hea/.dat/.apn`, per-class minute counts,
record lengths, presence of both classes in fit/donor/val arms, issuance of
cards on val. Only if the TRAIN preflight is healthy may the protocol be
frozen; any pre-freeze amendment must use TRAIN-only evidence, be dated,
written in this file before the SHA lock, and must not touch TEST records.

---

## 3. Model, TRAIN splits, donor isolation

- Model: **`logreg_flat`** exactly as `make_model` in
  `artifacts/next_clean_candidate_2026_12_19/run_dev.py`:
  `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)`; StandardScaler fitted on the same fit
  windows; inputs flattened [N, 1500, 1]; binary classes {0,1}; abort if
  `model.classes_` is not exactly {0,1}.
- Fit: model fitted on fit windows/labels only (fit records only).
- Donor bank: `BeaconExplainer(model, windows[donor_idx], y[donor_idx])` with
  donor records only (<=100/class). Explainer calibration quantities
  (`train_prob`, `train_std`, `train_min`, `train_max`, `q99`) are computed
  from the donor bank only by the existing constructor.
- Validation: val records only; used for (a) policy training rows and
  (b) positive-control diagnostics; never in fit or donor bank.
- Donor selection per case: existing `_donor_indices` (correct-target donors
  if >=4, else all target donors; nearest by mean squared distance); working
  donors = first 2, held-out donors = next 2. Donor isolation is an assertion
  test, not an assumption.

---

## 4. Counterfactual card mechanism (gate-blind)

### 4.1 Frozen BeaconConfig
`lengths=(150, 225, 330, 450)` (= 0.10, 0.15, 0.22, 0.30 of T=1500),
`budget=25`, `n_random=100`, `specificity_threshold=0.10`, `taper=2`,
`noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`,
`max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`,
`min_mask_fraction=0.10`, `candidate_selection="gate_blind_length"`,
`selector="pre_edit_saliency"`, `seed=CASE_SEED+ci`.
All lengths are <= 0.35*T = 525 and >= ceil(0.10*T) = 150.

### 4.2 Target rule (gate-blind, fresh)
For each case window x: `p = model.predict_proba(x[None])[0]`,
`pred = argmax(p)`, `t = 1 - pred` (binary task: the only alternative class;
identical to "second-most-probable", ties impossible). Call
`explain(x, target=t, source_id=ci)`. `explain_best_target` is forbidden
(both `"working"` and `"verified"`). Target choice uses only pre-edit
probabilities; no W, no gate outcome, no post-edit statistic.

### 4.3 Mask rule (informed by MIT-BIH post-mortem; gate-blind)
1. **Minimum mask fraction >= 10% of T** (pre-specified): masks with
   `sum(b-a) < ceil(0.10*T) = 150` are removed from `working_success` before
   auditing. This directly blocks the trivial 5-sample `first_fit` masks
   (MIT-BIH: 54/80 cards <=5 samples). No mask under 150 samples can be
   issued.
2. **Ordering** `candidate_selection="gate_blind_length"` (existing branch,
   geometry only): `(total_samples, intervals)`; first `budget=25` audited.
3. **Position / final choice** `selector="pre_edit_saliency"` (new, gate-blind):
   pre-edit occlusion saliency on the original window only — K=12 contiguous
   segments of T/12 = 125 samples; for each segment j replace it with the
   window per-channel mean, compute the drop in the **predicted-class**
   probability `probs_before[pred] - p_occ[pred]`; saliency per sample =
   its segment's drop. Candidate score = mean saliency over the covered
   samples. Among audited candidates with the minimal `total_samples`, choose
   the one with the highest score; ties by lexicographically smallest
   intervals. Saliency uses only x and the pre-edit model call; it uses no
   W, no gates, no donor, no post-edit probability. It replaces the
   start-biased lexicographic tie-break of `first_fit` (which with
   `gate_blind_length` would pick the earliest-position working mask).

Verification gates (`transport_pass`, `specificity_calibrated`, `minimal`,
`seam_pass`, `noise_stable`, `delay_pass_unchanged`) are computed on the
selected card and produce L3+ (`issued and transport_pass and
specificity_calibrated`), L4+ (`strong_except_delay`), L5+ (`strong_with_delay`),
W and failure reasons, but are **outcomes only** and never feed target,
mask filtering, ordering, position choice or policy features.

### 4.4 Exact minimal code patch (in `beaconxai/explainer.py` only)
The current file already contains `gate_blind_length`; only `min_mask_fraction`
and the `pre_edit_saliency` selector are new. Default values preserve all
existing behaviour.

```python
# 1) BeaconConfig: new field after max_intervals / beam_width
min_mask_fraction: float = 0.0

# 2) BeaconConfig.validate
if not (0.0 <= self.min_mask_fraction < 0.5):
    raise ValueError("min_mask_fraction must be in [0, 0.5)")
if self.selector not in {"ranked_cal", "first_fit", "pre_edit_saliency"}:
    raise ValueError("selector must be 'ranked_cal', 'first_fit' or 'pre_edit_saliency'")

# 3) BeaconExplainer.explain, right AFTER the beam-expansion block and
#    BEFORE `if self.config.candidate_selection == "length_balanced":`
min_len = int(np.ceil(self.config.min_mask_fraction * self.T))
if min_len > 0:
    keep = [i for i, m in enumerate(working_success)
            if sum(int(b) - int(a) for a, b in m) >= min_len]
    working_success = [working_success[i] for i in keep]
    min_margin = min_margin[keep]          # keep index alignment for line 865
    if not working_success:
        return refusal_card("no_working_interval_min_length")

# 4) BeaconExplainer.explain, right after `probs = ...` and `pred = ...`
saliency = None
if self.config.selector == "pre_edit_saliency":
    saliency = np.zeros(self.T, dtype=float)
    for seg in np.array_split(np.arange(self.T), 12):
        xo = x.copy()
        xo[seg] = x.mean(axis=0)
        p_occ = self._probs(xo[None])[0]
        saliency[seg] = float(probs[pred] - p_occ[pred])

# 5) call site
selected = self._select_candidate(candidates, saliency=saliency)

# 6) _select_candidate
def _select_candidate(self, candidates, saliency=None):
    ...
    if self.config.selector == "pre_edit_saliency":
        min_total = min(c["total_samples"] for c in candidates)
        pool = [c for c in candidates if c["total_samples"] == min_total]
        def _key(c):
            score = float(np.mean([
                saliency[int(a):int(b)].mean() for a, b in c["intervals"]
            ]))
            return (-score, tuple((int(a), int(b)) for a, b in c["intervals"]))
        return min(pool, key=_key)
```
Notes: step 4 adds 12 model calls per case (counted in `model_calls`);
`probs`/`pred` are already defined at line ~656. Step 3 must be placed after
the beam block because `min_margin` is concatenated there and is indexed by
`order_idx` later; the unit test (a) below catches any mis-alignment.

**Required audit/tests before TEST (must pass or protocol may not open TEST):**
(a) with `min_mask_fraction=0.0` and `selector` in `{first_fit, ranked_cal}`,
cards on synthetic fixtures are identical to the pre-patch implementation;
(b) with new config every issued interval has `total_samples >= ceil(0.10*T)`;
(c) invariance: monkeypatching `_audit_selected` to permute all gate booleans
and post-edit probabilities leaves target, selected intervals and `target_*`
unchanged; (d) saliency batch never receives donor windows (model-call spy);
(e) refusal reason `no_working_interval_min_length` is handled in the runner;
(f) SHA-256 of patched `explainer.py` and test file locked in manifest.

---

## 5. Selective policy (TRAIN-fitted, gate-blind) and comparators

**Features (same definitions as the MIT-BIH protocol; strictly pre-edit,
gate-free):** `f1 = p_target_before`; `f2 = margin_top1_top2_before`;
`f3 = dist_work_ratio_target_pool`; `f4 = donor_p_target_work_mean`
(donor features use only pre-edit model probabilities and deterministic
nearest-correct-target working donors; no after-edit probabilities, no
interval geometry, no candidate counts, no W, no gates). Binary note: `f1`
and `f2` are collinear (`margin = p_max - p_target`); both are kept for
cross-protocol comparability; L2 regularisation handles it.

**Training rows.** From val records sample <=100/class (rng `2026122605 +
class`, <=200 rows); run the exact frozen card pipeline; label `L3+`; drop
rows with any missing feature. Fit `StandardScaler` + `LogisticRegression(
C=0.03, max_iter=1000, solver="lbfgs", class_weight="balanced",
random_state=0)`.

**Pre-specified fallback.** If <40 finite rows, or <10 positives, or <10
negatives, use the fixed rank-average
`mean_c searchsorted(sorted_ref_f, value, side="right")/len(sorted_ref_f)`
over `f1, f3, f4` with signs `(+, +, +)`; reference = sorted TRAIN-val values
of the same feature; score missing/refused = -1.

**Selection on TEST.** Score every TEST case (unissued/refused score -1);
select the top `ceil(0.25*n)` cases by score descending, ties by case index,
restricted to issued cards. If fewer than `ceil(0.25*n)` cards are issued,
select all issued cards and criterion 2 fails on coverage.

**Comparator arms (same TEST cases, no reselection; secondary/descriptive):**
1. fixed rank-average over `f1, f3, f4` (same fallback formula; built on
   TRAIN-val reference; a fitted-free comparator);
2. random top-25%: random permutation with rng `2026122607`, first
   `ceil(0.25*n)` issued cards (negative control);
3. top-25% by W (gate-conditioned ceiling; W uses working gate components;
   diagnostic only, never a criterion);
4. base/descriptive: L3+ among all issued cards, and top-25% by
   `verification_level` (uses outcome; reference only).

W/gate-conditioned policies (H4/SC6-like) are not computed under the fresh
pipeline; they are prior repo evidence only, not comparators here.

---

## 6. Falsification, decision rule, endpoints

### 6.1 Co-primary criteria (both required; n = number of selected TEST cases)
1. **Criterion 1 (absolute validity):** L3+ count / n >= 0.30 AND one-sided
   exact binomial p < 0.05 against p0 = 0.20
   (`scipy.stats.binomtest(k, n, 0.20, alternative="greater")`).
   With n=60: need k >= 18 (18/60 p = 0.0427; 17/60 p = 0.077). Report
   Wilson 95% CI.
2. **Criterion 2 (selective validity):** primary gate-blind policy selects
   at least `ceil(0.25*n)` issued TEST cards (coverage >= 0.25; 15/60), and
   its L3+ precision `hits/selected >= 0.80` (>=12/15 at n=60).

### 6.2 Decision rule (pre-specified)
- **PASS:** criterion 1 AND criterion 2 met.
- **PARTIAL / criterion 1 only:** criterion 1 met, criterion 2 not met.
- **FAIL:** otherwise.
- **ABORT (burned, 0 cards):** §2.5 abort rule; TRAIN preflight/loader
  mismatch; execution failure before all TEST cases are scored; any
  protocol-checksum or git-clean violation. No retry with altered settings.
- **No-tuning rule:** after any TEST file is read, no change to records,
  exclusions, family allocation, decimation/T, normalisation, caps, seeds,
  model, lengths, budget, min_mask_fraction, selectors, features, policy fit,
  threshold/coverage, or criteria. Post-TEST analyses are exploratory on
  burned data and cannot support the confirmatory claim.

### 6.3 How each outcome would falsify the claims
- Criterion 1 fail (L3+ < 30% or p >= 0.05) => the claim "gate-blind
  min-length + pre-edit-saliency BEACON cards give externally valid L3+
  counterfactuals on single-lead apnea-ECG minutes above the 20% baseline"
  is falsified for this protocol.
- L3+ <= 9/80 (~11.25%, the MIT-BIH observed rate) => the mechanism fix is
  refuted (no better than the failed pipeline); if failures are dominated by
  `non_specific` or `transport_failed`, the min-length hypothesis is rejected
  in the direction opposite to the post-mortem diagnosis.
- Hits concentrated in <=2 of 15 records => record-level generalisation is
  falsified regardless of the pooled criterion 1 (report explicitly).
- Criterion 2 fail, or random top-25% comparator >= primary policy => the
  claim that pre-edit gate-blind features rank L3+ above base rate is
  falsified (selection is not informative).
- Val accuracy near chance or all cards refusal => the model-adapter
  assumption A6 is falsified; report as pipeline failure, not as card
  mechanism evidence.
- PASS on both would be the first clean external replication of a
  gate-blind card pipeline; it would still not be deployment evidence.

### 6.4 Secondary endpoints (descriptive only)
L4+/L5+ rates; failure-reason counts; gate pass rates (transport,
specificity, minimal, seam, noise, delay); refusal rate; issuance rate;
mean model calls and wall time; per-class and per-record L3+; mask length
distribution (expect min 150); comparator arm results; record-clustered
bootstrap 95% CI (records resampled, 10,000 reps, seed 2026122608) for L3+
and selective precision; LOO-by-record sensitivity of criterion 2;
selected-case set composition by record/class; val accuracy; design-effect
report (ICC of L3+ within record). The exact binomial p-values assume
independent cases and are acknowledged anti-conservative under record
clustering; the clustered CI is the honesty check, not a criterion.

---

## 7. Controls, fairness, leakage, evidence levels

**Pre-declared controls.**
- Loader guard self-test **before any download/file access**: it must reject
  (a) any record id not in the frozen 35 labelled list, (b) any hidden record
  id/pattern (`x*`), (c) any request tagged TEST before the freeze commit.
- TRAIN-only preflight: label parse, per-class minutes per record, both
  classes in fit/donor/val, card issuance on val; all before freeze.
- Positive control: on TRAIN val, random-interval flip rate should be near
  `specificity_threshold=0.10`; wrong-class control is **not available in a
  binary task** (`_wrong_groups` empty) — disclosed; specificity then rests
  on `n_random=100` same-length random intervals only (a noisy gate; see
  risks).
- Negative control: random top-25% comparator must NOT reach criterion 2
  (~base rate); if it does, flag selection-inflation as a pipeline anomaly,
  not as positive.
- Invariance test: gate/post-edit permutation leaves chosen target and
  intervals unchanged; all issued intervals length >=150.
- No TEST-derived feature or label is computed before freeze.

**Fairness / leakage.** TRAIN/TEST record-disjoint; fit/donor/val
record-disjoint; donor bank never fit; target/mask/position/policy gate-blind;
TEST not used for tuning; family/label balance limitations disclosed (§2.2);
ECG-family overlap with burned ECG5000 disclosed (new source domain, not a
new modality).

**Evidence levels distinguished.** synthetic fixture/unit test != TRAIN val
in-distribution != frozen 15-record external TEST != clinical deployment or
screening utility. Only the frozen TEST run can support a clean external
TEST claim; nothing here is a submission or deployment decision.

---

## 8. Feasibility, compute, blockers, SHA-lock checklist

### 8.1 Download
Only the 35 labelled records: for each record r in the frozen list, files
`r.hea`, `r.dat`, `r.apn` from
`https://physionet.org/files/apnea-ecg/1.0.0/` (confirm exact file naming in
TRAIN preflight). Estimated total ~<=290 MB (scout; verify). Hidden 35
records never downloaded. ODC-BY 1.0 attribution recorded. SHA-256 per file.

### 8.2 Compute estimate
T=1500, lengths (150,225,330,450): ~4.85k candidate masks/card; p0 batch
4.85k, first-pass subset, audit 25 candidates with `n_random=100` (up to 2.5k
unique random intervals), noise 5x, delay: ~10k window predictions/card.
60 TEST + <=200 TRAIN val policy cards + preflight: ~2.6M predictions; LR
predict_proba on 1500 features; estimate 1-3 h CPU, <4 GB RAM; operational
wall-clock budget 6 h (partial/aborted report if exceeded before completion;
no post-hoc resampling).

### 8.3 Blockers (must be resolved before TEST)
1. `wfdb` not installed in `.venv`: either `pip install wfdb` (version and
   SHA-256 locked) or an audited pure numpy/scipy format-16 + `.apn` parser
   validated on TRAIN only.
2. Loader with hard split guard (35 labelled only; hidden rejected before
   file access); download-only-TRAIN path verified by test.
3. Decimation/windowing/label-extraction implementation + unit tests on
   synthetic fixtures (no TEST).
4. `explainer.py` patch (§4.4) + tests (a)-(f); SHA locked.
5. Runner script implementing §2-§6 with TRAIN-only preflight mode and
   one-shot TEST mode (protocol checksum, git-clean, burn-log pattern of
   `scripts/run_confirmatory_asphalt_pv4_test.py`).
6. SHA-lock manifest written before any TEST read.
7. After TEST open: append Apnea-ECG row to `artifacts/burned_tests.md`
   (`labelled_test_opened: true`, `hidden_records_read: false`), Data Steward
   updates `.research/config_locked.json/.sha256`, Librarian updates
   STATE/CLAIMS/SOURCES (edits by responsible roles, not by this draft).

### 8.4 SHA-lock checklist (all before any TEST read)
- [ ] this `PROTOCOL_DRAFT.md` (final frozen copy) SHA-256
- [ ] runner script SHA-256
- [ ] patched `beaconxai/explainer.py` SHA-256 + test file SHA-256
- [ ] raw file SHA-256 for all 35 records (.hea/.dat/.apn) + record list SHA
- [ ] frozen config JSON hash (records, family roles, caps, seeds, lengths,
      min_mask_fraction, selectors, policy, criteria)
- [ ] TRAIN-fitted policy artifact SHA (coefficients or fallback reference
      quantiles)
- [ ] reference `run_dev.make_model`/adapter source hash; wfdb version
- [ ] TRAIN preflight report SHA
- [ ] pre-committed burn-log row text

---

## 9. Risks, counterexamples, what can go wrong

1. **Min-length trade-off (main counterexample to the diagnosis).** Longer
   masks make *random same-length intervals* more likely to flip the model
   too, raising the random flip rate and failing `specificity_calibrated`
   (MIT-BIH: 28/80 `non_specific`). The min-length rule may convert trivial
   weak flips into non-specific cards. The post-mortem diagnosis is
   exploratory; this protocol tests it, not assumes it.
2. **Pre-edit saliency may prefer high-morphology regions** that produce
   larger seam jumps at interval boundaries (`seam_failed`) or range-out
   values; saliency is a hypothesis, not a validated position rule.
3. **Weak classifier.** `logreg_flat` on 1500-dim decimated windows may have
   low val accuracy; flat probabilities make target selection (binary) and
   features nearly uninformative; cards may be refused or `transport_failed`.
4. **Binary specificity control.** No wrong-class control (`_wrong_groups`
   empty); specificity rests on 100 random intervals at threshold 0.10 — a
   noisy gate (a true rate of 0.10 passes roughly half the time). n_random
   is frozen; do not change after seeing results.
5. **Criterion 2 power.** n=60, selected 15; >=12/15 hits is required. Even
   at a true selective precision 0.5, P(>=12/15) ~0.02; the criterion is
   intentionally hard. Both criteria prior is low.
6. **Dependence.** 60 cases from 15 records; exact binomial p is
   anti-conservative if L3+ clusters within records; cluster bootstrap and
   ICC reported; hits in <=2 records are a pre-declared warning.
7. **Record-level balance unknown.** Per-record apnea burden cannot be
   verified without labels; family-stratified split may be imbalanced in
   burden. No re-split after TEST open.
8. **Label noise.** Minute-start annotations; transitions and mixed minutes
   are ambiguous. No label smoothing or exclusion beyond `?`.
9. **Implementation risk.** The min-length filter must keep `min_margin`
   index alignment; the saliency selector must use only pre-edit `probs`;
   tests (a)-(e) are blocking. `resample_poly` edge effects are negligible
   but fixed.
10. **Abort/resource.** Download/parse mismatch, `wfdb` absence, 6 h budget
    exceeded, or fewer than 5 TEST cases in a class -> burned report with
    0 cards; no retry with altered settings.
11. **Contamination/novelty.** Apnea-ECG is a known benchmark; the split is
    ours, not official. Reviewers may say "same ECG family as ECG5000"; this
    is a source-domain extension, not a new modality or new benchmark.

---

## 10. Honest prior, novelty, human decisions

**Honest prior (subjective, before data).** Criterion 1 ~0.35-0.50
(9/10 prior protocols passed criterion 1, but a new domain, a 25-Hz
decimation, an untested min-length/saliency mechanism and the
specificity trade-off); criterion 2 ~0.05-0.15 (no gate-blind policy has
transferred; all prior positives were gate-conditioned; PV4 failed external
TEST); both criteria PASS ~0.05-0.10. This is a low-prior, negative-leaning
confirmatory test; "finalise instead of running a new external TEST" remains
a legitimate alternative for the Lab Director.

**What is NOT novelty.** Apnea-ECG itself (established PhysioNet benchmark,
ODC-BY, 2000); the BEACON counterfactual card pipeline; gate-blind selective
policies; MIT-BIH results; the per-minute A/N task. The at-most contribution
would be: a pre-registered independent-domain replication of the
card-construction hypothesis (min mask fraction + pre-edit saliency, binary
single-lead ECG) and evidence (positive or negative) on external validity;
no new method claim is made before the frozen TEST. The split is our own
pre-registration, not an official test.

**Decisions / data needed from a human (Lab Director / Data Steward).**
1. Approve or reject the record split (TRAIN/TEST lists, family-stratified;
   unknown burden balance disclosed) and the record-disjoint fit/donor/val
   allocation.
2. Approve downloading only the 35 labelled records (~290 MB) and confirm no
   hidden `x*` record is fetched; confirm ODC-BY attribution.
3. Approve `pip install wfdb` into `.venv` (version locked) or a pure
   numpy/scipy parser.
4. Approve the `explainer.py` patch (§4.4) + blocking tests (a)-(e) and the
   SHA-lock manifest, or order a different mask mechanism.
5. Approve ~6 h compute budget (1-3 h expected).
6. Given the 5-10% prior of a both-criteria PASS, decide whether to run this
   new external TEST at all, or finalise the negative/exploratory MIT-BIH
   finding instead. If approved, freeze the final protocol first and burn
   the 15 TEST records once (one shot).
