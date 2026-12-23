# Pre-registered protocol: external univariate TSC domain MIT-BIH Arrhythmia (AAMI DS1/DS2)

Status: **FROZEN — pre-freeze DS1 amendment 2026-12-23 (see Amendment 1)**.
Nothing in this file is a result. DS1 preflight has been run; DS2 is the
future TEST split and must not be downloaded or opened until this protocol,
the runner script, the preprocessing manifest, and the TRAIN-fitted policy
artifact are committed and SHA-256-locked (checklist in §8; evidence in
`artifacts/external_mitbih_2026_12_25/TRAIN_PREFLIGHT_REPORT.md`).

### Amendment 1 (dated 2026-12-23 UTC, pre-freeze, DS1-only evidence)

- The original draft required MLII as fixed channel 0 for every record and
  instructed preflight to abort otherwise.
- A strict DS1-only preflight check of the downloaded 22 DS1 records found
  record 114 header channel names `['V5', 'MLII']`: MLII is channel 1, not
  channel 0. The other 21 DS1 records have MLII as channel 0. The strict
  channel-0 check aborted preflight on record 114; no DS2/TEST file, signal,
  annotation, or array was downloaded or read at any time.
- Amendment (before freezing, using only DS1 header/preflight evidence, with
  no TEST data or labels): select the MLII lead **by header channel name**
  (not fixed index 0) for every record. Preflight must verify that every DS1
  record's header contains `MLII` by name and abort if any record lacks it.
  Record 114 remains included; the 22-record DS1 list, beat window,
  normalisation, AAMI mapping, caps, seeds, splits, model, card pipeline,
  gates, policy, criteria, and TEST rules are otherwise unchanged.

## 1. Choice of dataset and justification

Choose **MIT-BIH Arrhythmia Database v1.0.0** (PhysioNet
https://physionet.org/content/mitdb/1.0.0/, DOI 10.13026/C2F305, licence
ODC-BY 1.0), single-lead MLII beat-classification task under the AAMI / de
Chazal et al. (2004) 4-class mapping and literature-standard DS1/DS2 split.

Justification among the three scout candidates (`.research/EXTERNAL_DATA_SCOUT.md`):
- MIT-BIH has a standard record-disjoint literature split (22 TRAIN records
  DS1 / 22 TEST records DS2), fixed 360 Hz short beats (~260 samples) that fit
  the existing BeaconConfig length grid, and a large minority-class supply
  (DS2 F ≈ 388 beats from metadata), so a frozen 20/class TEST cap (n=80)
  meets per-class ≥5 with high confidence.
- CinC 2017 AF: no public official TEST, variable 9–61 s records, unknown
  patient/duplicate-user overlap; higher preprocessing and leakage risk.
- Apnea-ECG: only 35 labelled records, 1-min windows (T=6000 needing
  resampling/cropping), documented minute-boundary label noise, strong
  within-record dependence, binary task only.

Honest caveats: MIT-BIH DS2 is a literature-standard split, **not** an
"official withheld test"; beats from one record are dependent; and the repo
already burned ECG-family data (`ECG5000`, BIDMC chf07), so this extends the
source domain to MIT-BIH ECG beats, not a new modality. Records 102, 104, 107,
217 (paced) are not in the standard 44-record DS1/DS2 lists; relative timing
of the 201/202 same-subject pair is resolved by excluding record 202 from DS2
(§2).

### Records (fixed, explicit)

- TRAIN DS1 (22 records): 101, 106, 108, 109, 112, 114, 115, 116, 118, 119,
  122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230.
- TEST DS2 (22 records): 100, 103, 105, 111, 113, 117, 121, 123, 200, 202,
  210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234.
  **Pre-registered exclusion: record 202 is dropped from DS2** (same subject
  as TRAIN record 201), leaving 21 TEST records. This is a deliberate,
  disclosed departure from de Chazal DS2 for subject-disjointness.

Citation: Moody & Mark, Computers in Biology and Medicine 31(4):239–259,
2001; de Chazal, O'Dwyer & Reilly, IEEE TBME 51(7):1196–1206, 2004.

## 2. Preprocessing (frozen)

- Signal/lead: MLII selected **by header channel name** (not fixed index 0;
  see Amendment 1). Preflight must verify that every DS1 record header
  contains `MLII` by name and abort if any record lacks it; record 114 is
  included (its MLII is header channel 1). Sampling rate 360 Hz. Physical
  units converted to mV via WFDB header gain/baseline.
- Beat extraction: use reference R-peak positions from each record's `.atr`
  annotation file. Beat window = fixed 260 samples `[r-130, r+130)` with the
  R-peak at local index 130. Beats with any window sample outside the record
  are discarded. No resampling, no filtering, no augmentation.
- Normalisation: per-beat z-score over the 260 samples:
  `(x - mean(x)) / max(std(x), 1e-8)` (population std). No clipping.
- Class mapping (AAMI, class indices fixed): `N=0` = {N, L, R, e, j};
  `S=1` = {A, a, J, S}; `V=2` = {V, E}; `F=3` = {F}. All other annotation
  symbols (`/`, `f`, `Q`, `?` and all non-beat annotations) are excluded at
  beat level. All 4 classes are required.
- TRAIN cap: sample at most **500 beats per class** across DS1 (uniform
  without replacement over all eligible beats, sorted candidate order by
  (record id, peak sample), `numpy.random.default_rng(2026122501 + class)`).
  Abort preflight if any class has <100 eligible DS1 beats (not expected).
- TEST cap: sample at most **20 beats per class** across the 21 DS2 records
  (uniform without replacement, sorted candidate order by (record id, peak
  sample), `numpy.random.default_rng(2026122502 + class)`). n_TEST ≤ 80.
- TEST abort rule: after opening TEST, if any of the 4 classes has fewer than
  **5** available (pre-sampling) or selected TEST windows, or if fewer than 2
  classes are present, abort and report as burned with 0 cards evaluated.
  No substitution of n, no retry, no threshold change.
- Dependence disclosure: beat windows are not independent. The primary
  exact binomial test follows the BEACON convention (independent cases
  assumed); a record-clustered bootstrap (records resampled, 10,000 reps,
  seed 2026122508) for the L3+ rate is reported as a descriptive sensitivity
  analysis, not as a criterion.

## 3. Model and TRAIN splits

- Model: **`logreg_flat`** exactly as `make_model` in
  `artifacts/next_clean_candidate_2026_12_19/run_dev.py`:
  `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)` with StandardScaler fitted on the same
  fit windows; inputs are flattened 260-sample windows `[N, 260, 1]`.
- Splits (all on TRAIN DS1 sampled beats only):
  - `TRAIN_SPLIT_SEED = 2026122503`: 70/30 stratified into `tr` and `va`.
  - `DONOR_SPLIT_SEED = 2026122504`: `tr` split 70/30 stratified into
    `fit_idx` and `donor_idx`.
  - Disjointness asserted: fit, donor, val pairwise disjoint.
- Fit: model fitted on `windows[fit_idx], y[fit_idx]` only. Donor bank for
  `BeaconExplainer` is `windows[donor_idx], y[donor_idx]` only; model is
  never fitted on donor windows and donor windows are hidden from `fit`/`va`.
  Validation `va` windows are never in the donor bank.
- Per-case explainer seed: `CASE_SEED + case_index = 2026122506 + ci`.
- Any model with classes not exactly {0,1,2,3} causes abort.

## 4. Counterfactual card pipeline (gate-blind target/candidate selection)

Base config frozen as `BeaconConfig`:
`lengths=(5,7,9,12,13,16,20,21,24,29,42,57,78)` (= `mixed_b25` for T=260 =
SHORT7 ∪ adaptive_lengths(260)), `budget=25`, `n_random=100`,
`specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`,
`noise_repeats=5`, `delay_fraction=0.10`, `max_changed_fraction=0.35`,
`max_intervals=1`, `beam_width=15`, `selector="first_fit"`,
`candidate_selection="gate_blind_length"` (new option, §5).

- **Target class rule (fresh, gate-blind):** for each window `x`, compute
  pre-edit model probabilities `p = model.predict_proba(x[None])[0]`, let
  `pred = argmax(p)`, and choose `t = argmax_{c != pred} p[c]` (the
  second-most-probable class; ties broken by smallest class index). Then call
  `explain(x, target=t, source_id=ci)` explicitly. **`explain_best_target` is
  forbidden** (both its `"working"` key, which uses W, and `"verified"`).
  Target choice uses only pre-edit probabilities (`p_target_before` family);
  no W, no gate outcome, no post-edit statistic.
- **Candidate selection rule (fresh, gate-blind):** among the audited
  candidate masks, `selector="first_fit"` returns the mask minimizing
  `(total_samples, intervals)` — geometry only; no gate outcomes, no W, no
  margins. Candidate pool order/truncation to `budget=25` uses the new
  `candidate_selection="gate_blind_length"`: `working_success` masks are
  ordered deterministically by `(total_samples, intervals)` and the first
  `budget` are audited. The only remaining filter is the definitional
  working-donor flip that defines a counterfactual candidate; no post-edit
  probability/margin is used in ranking or selection.
- Verification gates are still computed on the selected card and produce
  L3+ (`issued and transport_pass and specificity_calibrated`), L4+
  (`strong_except_delay`), L5+ (`strong_with_delay`), W and failure reasons,
  but are **outcomes only** and never feed target/candidate selection.

### Exact minimal code change required before TEST (must be implemented/audited)

In `beaconxai/explainer.py` only:
1. `BeaconConfig.validate`: allow `candidate_selection` value
   `"gate_blind_length"` (add to the accepted set, line ~48).
2. In `BeaconExplainer.explain`, add a branch next to `length_balanced`
   (~line 816):
```python
elif self.config.candidate_selection == "gate_blind_length":
    order_idx = np.asarray(sorted(
        range(len(working_success)),
        key=lambda i: (
            sum(int(b) - int(a) for a, b in working_success[i]),
            working_success[i],
        ),
    ), dtype=int)
```
No other library change is required: `selector="first_fit"` already exists
and ignores gate outcomes. Required audit before TEST: (a) unit test that
selected intervals/cards are invariant when gate booleans are permuted, and
depend only on geometry and working-flip feasibility; (b) SHA-256 of the
patched `explainer.py`, runner, and tests locked in the manifest. If this
patch is not implemented and audited before commit, the protocol must not
open TEST (do not substitute `ranked_cal`/`working` silently).

## 5. Selective policy (gate-blind, fitted on TRAIN only) and comparators

Primary selective policy: L2 logistic regression on 4 strictly pre-edit,
gate-free features, all computed before any splice on the chosen target `t`:
`f1 = p_target_before`, `f2 = margin_top1_top2_before`,
`f3 = dist_work_ratio_target_pool`, `f4 = donor_p_target_work_mean`
(donor features use only pre-edit model probabilities and deterministic
nearest-correct-target working donors; no after-edit probabilities, no
interval geometry, no candidate counts, no W, no gates).

- Training set: from `va`, sample up to 50 windows/class (≤200) with rng
  `2026122505`, run the exact frozen card pipeline, label `L3+`; drop rows
  with any missing feature. Fit `StandardScaler` + `LogisticRegression(
  C=0.03, max_iter=1000, solver="lbfgs", class_weight="balanced",
  random_state=0)`.
- Fallback (pre-specified): if <40 finite rows or <10 positives or <10
  negatives, use fixed rank-average `mean_c searchsorted(sorted_ref_f,
  value, side="right")/len(sorted_ref_f)` over `f1,f3,f4` with signs
  `(+,+,+)`, reference = sorted TRAIN `va` values of the same feature; score
  missing/refused = -1.
- Selection rule on TEST: score every TEST case (unissued/refused score
  -1); select the top `ceil(0.25*n)` cases by score descending, ties by case
  index, restricted to issued cards; if fewer than `ceil(0.25*n)` cards are
  issued, select all issued cards and criterion 2 fails on coverage.
- Comparator arms (all pre-specified, secondary/descriptive, same TEST cases,
  no reselection):
  1. fixed rank-average over `f1,f3,f4` (same fallback formula; if the
     logistic fit succeeds, this is a fitted-free comparator built on TRAIN
     `va` reference);
  2. random top-25%: random permutation with rng `2026122507`, select first
     `ceil(0.25*n)` issued cards (negative control);
  3. top-25% by W (gate-conditioned ceiling, diagnostic only; W uses working
     gate components);
  4. oracle descriptive ceiling: L3+ precision among all issued cards and,
     for reference only, top-25% by `verification_level` (uses outcome; never
     used for selection or criteria).
  H4/SC6-like policies require W/post-edit/gate-conditioned features and are
  not computed under the fresh pipeline; they are reported only as prior
  repo evidence, not as comparators here.

## 6. Co-primary criteria, decision rule, secondary endpoints

Both criteria are required for a positive confirmatory claim; n = number of
selected TEST cases after the frozen sampling.

1. **Criterion 1 (absolute validity):** L3+ count / n ≥ 0.30 AND one-sided
   exact binomial p < 0.05 against p0 = 0.20 (`scipy.stats.binomtest(k, n,
   0.20, alternative="greater")`). Report Wilson 95% CI.
2. **Criterion 2 (selective validity):** primary gate-blind logistic policy
   selects at least `ceil(0.25*n)` issued TEST cards at coverage
   `selected/n ≥ 0.25`, and its L3+ precision `hits/selected ≥ 0.80`.

Decision rule (pre-specified):
- **PASS**: criterion 1 AND criterion 2 both met.
- **PARTIAL / criterion 1 only**: criterion 1 met, criterion 2 not met.
- **FAIL**: otherwise.
- **ABORT (burned)**: §2 abort rule, or preflight/loader mismatch, or
  execution failure before all TEST cards are scored. Report `aborted_report`
  with 0 cards; no retry with altered settings.
- **No-tuning rule after TEST:** no change to records, exclusions, lead,
  window length/centering, normalization, caps, seeds, model, lengths,
  budget, selectors, features, policy fit, threshold/coverage, or criteria
  after any DS2 file is read. Any post-TEST exploratory analysis is labelled
  exploratory on burned data and cannot support the confirmatory claim.
- Secondary endpoints (descriptive only): L4+/L5+ rates; transport among
  issued; failure-reason counts; per-class L3+ and per-class selected
  precision; refusal rate; issued rate; mean model calls and wall time;
  record-clustered bootstrap 95% CI for L3+ and selective precision; LOO-by-
  record sensitivity of criterion 2; comparator arm results.

## 7. Pre-declared controls and fairness/leakage

- Positive/negative controls: (a) guard test that the loader rejects any DS2
  record path/split and that no DS2 file is present before commit; (b) seam
  and specificity gates are computed from held-out donors and random
  intervals as in `explainer.py`; (c) on TRAIN `va`, verify random-interval
  flip rate is near `specificity_threshold=0.10` and wrong-class controls
  behave as expected; (d) random top-25% comparator must not reach criterion
  2 (expected ~base L3+ rate) — if it does, flag selection-inflation and
  report as pipeline anomaly, not as positive;
  (e) model accuracy on `va` is reported but never used to select policy or
  tune.
- Fairness/leakage: DS1/DS2 record-disjoint; model fit / donor bank / val
  disjoint; target and candidate selection gate-blind; no TEST data or labels
  before freeze; no test-label-derived feature; ECG5000/other ECG-family use
  disclosed as family overlap.
- Levels of evidence distinguished: TRAIN-only preflight/fixture checks ≠
  in-distribution DS1 validation ≠ frozen DS2 external TEST ≠ clinical
  deployment/utility. Only the frozen DS2 run can support a clean external
  TEST claim; nothing here is a submission decision.

## 8. Feasibility, compute, blockers, and SHA-lock checklist

Feasibility/compute:
- Data: ~50 MB DS1 and ~45 MB DS2 from PhysioNet; open ODC-BY, no
  credentials. DS1 (22 records) has been downloaded and SHA-256-manifested
  for TRAIN-only preflight/freeze preparation; DS2 has **not** been
  downloaded or read. The checklist below was written in the pre-freeze
  draft; completion evidence is in
  `artifacts/external_mitbih_2026_12_25/TRAIN_PREFLIGHT_REPORT.md`.
- Compute estimate: 80 TEST cases + ~200 TRAIN policy cards + preflight;
  `logreg_flat` on 260 samples with budget 25 / n_random 100: estimated
  ~20k–40k window predictions per card, ~1–3 h total CPU, <4 GB RAM;
  operational wall-clock budget 6 h (partial/aborted reporting if exceeded
  before completion; no post-hoc resampling).
- Blockers / implementation needed before any TEST:
  1. `wfdb` is **not installed** in `.venv` (checked via `find_spec`; `.venv`
     has numpy/scipy/sklearn). Either `pip install wfdb` into `.venv` (to be
     approved/recorded with version and SHA lock) or an audited pure
     numpy/scipy MIT-BIH format-212 `.dat` + `.atr` parser validated on
     TRAIN records only. Prefer wfdb.
  2. Loader with hard split guard: only DS1 record ids may be requested
     before TEST commit; any DS2 id/path is rejected before file access.
     Download-only-TRAIN path must be verified by test.
  3. Beat extractor + AAMI mapping + window/normalisation implementation and
     unit tests on synthetic fixtures (no DS2).
  4. Gate-blind `gate_blind_length` patch in `beaconxai/explainer.py` (§4)
     plus unit test; SHA of patched file locked.
  5. Runner script (new file, e.g. `scripts/run_confirmatory_mitbih_*_test.py`)
     implementing §2–§6, with TRAIN-only preflight mode and one-shot TEST mode
     mirroring the strict protocol-checksum/git-clean/burn-log pattern of
     `scripts/run_confirmatory_asphalt_pv4_test.py`.
  6. SHA-lock manifest (new file) recording: protocol SHA-256; runner SHA;
     patched `explainer.py` SHA; DS1 raw file checksums and record list;
     split/cap/seed config hash; TRAIN-fitted selective policy artifact
     (coefficients or fallback reference quantiles) SHA; reference version of
     `run_dev.make_model`/adapter. All written before any DS2 read.
  7. After TEST open: immediately append MIT-BIH row to
     `artifacts/burned_tests.md`, record `official_test_arrays_read: true`,
     `official_test_burned: true`, and do not reuse TEST for tuning. Data
     Steward updates `.research/config_locked.json/.sha256`; Librarian updates
     STATE/CLAIMS/SOURCES. (These edits are by the responsible roles, not by
     this draft author; no existing file modified here.)
- Risks / what can go wrong:
  - Gate-blind `first_fit` + second-class target has no observed BEACON
    performance in this repo or this domain; prior TRAIN-only audits found
    no viable gate-blind selective policy (LODO 0/7–0/8 datasets) and PV4
    failed external TEST (60%). Criterion 2 is the main failure risk.
  - Exact binomial p-values ignore within-record correlation; clustered
    sensitivity may be wider; report honestly.
  - F class in DS2 excluding record 202 is metadata-estimated (~388 before
    exclusion, exact post-exclusion count unverified without opening TEST);
    abort rule covers a <5 surprise.
  - `logreg_flat` on 4-class ECG beats may have accuracy/probability
    calibration limits; no TRAIN tuning is allowed once frozen, so expected
    card issuance/validity is unknown.
  - Download/parser mismatch, WFDB version drift, or record/annotation
    formatting issues must be resolved on DS1 preflight before commit.
- Honest prior probability (subjective, before any data): criterion 1
  ~0.45–0.55 (9/10 prior protocols passed criterion 1, but new domain and
  untested gate-blind pipeline); criterion 2 ~0.05–0.15 (no gate-blind policy
  has transferred; all 4 positives were gate-conditioned); both criteria
  PASS ~0.05–0.10. This is a low-prior, negative-leaning confirmatory test;
  the Idea Analyst v2 recommendation to finalize instead of running new
  external TEST remains compatible with this draft.
