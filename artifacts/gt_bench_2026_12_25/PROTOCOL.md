# GT-BEACON minimal synthetic bench — PROTOCOL DRAFT (pre-registerable)

Status: **FROZEN 23 Dec 2026, NOT YET RUN.** Frozen by the Engineer from
`PROTOCOL_DRAFT.md` (verbatim design preserved) before any card was scored; the
freeze record and minimal ambiguity resolutions (written before scoring) are in
§12. No dataset/TEST/aeon was touched, no existing file was modified. Freezing =
copy to `PROTOCOL.md`, set `Status: FROZEN`, record SHA-256 in
`protocol_sha256.txt`; the runner refuses to start unless that hash matches.

**Scope label (binding):** every outcome of this bench is **bench-validity only**.
A positive result is *not* real-data evidence, does not validate BEACON on any
dataset, does not change any `CLAIMS.md` status, and is not a submission decision.
Synthetic positives cannot rescue external validity (Idea Analyst v2 §4.1).

---

## 1. Question, unit, target, reason

- Narrow question: *in a controlled generator with a known class-defining interval
  `I*(x)`, does BEACON's gate-conditioned card construction (and its verification
  level) track recovery of `I*`, and does gate-conditioned mask selection recover
  `I*` better than a pre-registered gate-blind selection from the same candidate pool?*
- Unit of analysis: one query window (subject-disjoint splits; one window = one
  cluster for the bootstrap; see §7).
- Target quantities: `recovery(x) = 1{IoU(M(x), I*(x)) >= 0.5}` where `M` is the union
  of the card's declared intervals (the card mask; taper is NOT applied to `M`);
  `IoU(x)`; `issued(x)`; `verification_level(x)`; `W(x)=working_confidence`.
- Reason: Idea Analyst v2 §4.2–4.5 found (i) no gate-blind target selector in
  `explain_best_target`, (ii) `explain()` mask selection is working-gate-conditioned,
  (iii) H2 had two PASS branches, (iv) generator triviality/leakage/ceiling not
  pre-registered. This draft fixes those four points and nothing else.
- Theory/practice payoff: decides whether gates certify "the flip is carried by the
  class-defining interval" or only "the flip reproduces under donor/noise edits";
  either answer is a scope statement for the audit paper, not a new method.

Hypothesis (all directional, one-sided):
- H1: higher verification level (and W, secondary) is positively associated with true
  `I*` recovery: Spearman rho >= 0.30 with 95% CI lower > 0 in >= 2/3 families, and
  L4+ recovery >= 0.60 in those families.
- H2: gate-conditioned mask selection improves true recovery over gate-blind selection
  from the same candidate pool: Delta_true = mean[recovery_official - recovery_blind]
  >= +0.10 with 95% CI lower > 0 in >= 2/3 families.
- Mechanism under H1/H2: gates/W summarise flip robustness which correlates with
  overlap with the signal region.
- Alternative explanation: gates/W only summarise robustness to donor/noise edits
  unrelated to `I*`; then H1/H2 fail (Delta ~ 0 or negative).
- Observation that refutes H1: rho < 0.30 or CI includes 0 in >= 2/3 families, or
  L4+ recovery < 0.60. Refutes H2: Delta < +0.10 or CI includes 0 in >= 2/3 families.
  Refutes bench usability: §4 bench-valid gate fails.

Explicitly **not** tested here: target-selection circularity beyond binary triviality
(from a predicted class there is exactly one alternative target, so
`explain_best_target(selection="working"|"verified")` cannot differ); H4/SC6/PV4
feature policies (frozen real-data reference quantiles are out-of-distribution on
synthetic data — refitting them would be a new policy; they are **not** computed);
LODO/selective coverage; causal or human validity.

## 2. PLAN — Requirements / Assumptions / Facts

**Requirements.** (R1) New files only under `artifacts/gt_bench_2026_12_25/`; no edit
to `beaconxai/*`, `scripts/*`, `.research/*`; (R2) no `aeon`, no dataset loader, no
TEST; (R3) deterministic seeds; (R4) gate-blind target/mask rule implemented and
code-audited **before** any card is scored; (R5) protocol + generator + runner
SHA-locked before scoring; (R6) CPU <= 1.5 h, wall-clock <= 2 working days, else STOP;
(R7) all families and strata reported, no stratum dropped; (R8) results labelled
bench-validity only.

**Assumptions (to be checked by a separate, read-only audit before freezing).**
(A1) `BeaconExplainer(model, X_donor, y_donor, classes=[0,1], config=cfg)` accepts
finite `[N,96,1]` numpy and a `predict_proba` model (config: lengths, budgets, etc.).
(A2) `explain(x, target=t)` performs the working-donor search + audit and calls
`_select_candidate` once; `card.candidates` stores every audited candidate with
`total_samples`, `intervals`, and all gate fields (`explainer.py:583-612`).
(A3) `_select_candidate` differs between `ranked_cal` and `first_fit` **only** in the
selection key; `selector` is used nowhere else (`grep` shows only lines 621-637).
(A4) `explain` returns a refusal card (`issued=False`, `candidates=[]`) instead of
raising when the working search is empty.
(A5) The existing adapters `SklearnWindowAdapter(LogisticRegression(...), scale=True)`
and `FeatureExtraTrees(300, 20261219)` can be fitted on synthetic `[N,96,1]`.

**Facts (verified read-only).**
- F1. `explain_best_target(selection="working")` ranks targets by
  `(issued, W, target_probability_after, target_probability_before, -target_class)`
  (`explainer.py:1077-1090`); `selection="verified"` uses `verification_level`
  (`:1092-1100`). Both are gate/post-edit conditioned → not used here.
- F2. `explain()` with `target=None` picks the second-most-probable class
  (`:657-664`); with explicit `target=` it uses that class.
- F3. `_select_candidate` `ranked_cal` key = `(specificity_calibrated_ranking,
  seam_working_pass, minimal, noise_ranking_both_flip, min_target_margin_working,
  -total_samples)` (`:627-635`) — working-gate-conditioned.
- F4. `_select_candidate` `first_fit` key = `min((total_samples, intervals))`
  (`:621-625`) — uses only candidate geometry, **no** W, no gate, no post-edit
  statistic. `first_fit` is an existing policy, not the official card pipeline.
- F5. Candidate search itself is **not** gate-free: candidates must flip two working
  donors (nearest class-target donors to `x`, `:343-351`), and the 25 audited
  candidates are chosen by `length_balanced` ordering on working-donor margins
  (`:816-843`). "Gate-blind" below therefore means: *no gate/W/post-edit statistic in
  target or final-mask selection*; the search is declared, unavoidable and shared by
  both variants.
- F6. With two classes and a predicted class `pred`, the only valid target is
  `1-pred`; pre-registered query windows are class-1 windows predicted as class 1, so
  `target=0` is fixed by the model output alone (p_before), gate-blind by construction.
- F7. Config/hyperparameters of record (from `scripts/run_confirmatory_asphalt_pv4_test.py`
  and `artifacts/next_clean_candidate_2026_12_19/run_dev.py`): `BeaconConfig(lengths=(5,7,9,12,16,20,24),
  budget=25, n_random=100, specificity_threshold=0.10, taper=2, noise_std_fraction=0.10,
  noise_repeats=5, delay_fraction=0.10, selector="ranked_cal", max_changed_fraction=0.35,
  max_intervals=1, beam_width=15, candidate_selection="length_balanced")`;
  `logreg_flat = SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500,
  random_state=0), scale=True)`; `extra_trees_current12 = FeatureExtraTrees(300,
  SEED=20261219)`.
- F8. `time_series_window_features` (12 features) is location-invariant (mean, std,
  min, max, rms, mad, q25, q75, 4 log FFT bands).
- F9. No directory `artifacts/gt_bench_2026_12_25/` existed before this draft.

**Needs checking before freeze.** A1–A5 by an Engineer read-only smoke test on
synthetic arrays (fit + 1 `explain` call, no scoring); timing of one card (§9);
that `first_fit` post-hoc re-selection from `card.candidates` equals a fresh call with
`selector="first_fit"` (30/30 windows, code audit, §5).

## 3. Data generator (3 pre-specified families, 3 SNR strata)

Common: `T=96`, `C=1`, binary class `y in {0,1}`, float64. Background is stationary
AR(1): `x_t = 0.5 x_{t-1} + eps_t`, `eps_t ~ N(0,1)`, `x_0 ~ N(0, 4/3)`.
**Normalization: none** (raw units, sigma_bg = 1; no per-window z-scoring — it would
erase level shifts; the model adapter scales features on the fit split only).
Class-defining interval length `L* = 24`; start `s ~ Uniform{8,...,64}` (57 positions,
8-sample margin both sides); `I*(x) = [s, s+24)`.
Class 1 always has the signal in `I*`; class 0 never does (generator invariant).
Sub-bump structure: three sub-bumps of length 4 at relative offsets 0–4, 10–14,
20–24 (deterministic). Non-triviality: a single sub-bump must not flip the model
(guard I3, §4) — this replaces single-point separability, which is impossible with
4-sample sub-bumps.

| Family | Class-1 signal in `I*` | Strata (amplitude `a`) | Model |
|---|---|---|---|
| F1 localized mean shift | `+a` on each of the 3 sub-bumps (12 samples) | 0.9 / 1.3 / 1.8 | `logreg_flat` |
| F2 segment scale | `x_t <- (1+a) x_t` for `t in I*` (variance inflation) | 0.5 / 0.8 / 1.2 | `extra_trees_current12` |
| F3 mean shift + distractors | F1 signal at `I*` + up to 2 nuisance intervals (length 24, same 3-sub-bump shape, amplitude `b=a`, starts uniform with >=4-sample gap from `I*`, each other and borders); each nuisance interval present independently with P=0.60 in class 1 and P=0.45 in class 0 | 0.9 / 1.3 / 1.8 | `logreg_flat` |

F3 nuisance intervals are label-weakly-predictive by construction (60% vs 45%), so
the model may partially latch on them; `I*` remains the only 100%-class-defining
interval. A mask on a distractor has `IoU(M, I*) < 0.5` and counts as spurious.

Train/donor/val/query counts, **per family** (identical across families, no overlap):
- fit: 240 = 120 class 0 + 120 class 1 (40 class-1 per stratum);
- donor bank (passed as `X_train` to `BeaconExplainer`): 180 = 90 class 0 + 90 class 1
  (30 class-1 per stratum);
- val (identifiability guards only): 160 = 100 class 0 + 60 class 1 (20 per stratum);
- query pool: 200 class-1 windows per stratum (600 per family), generated at that
  stratum's amplitude; query set = first 80 (by pool index) that the fitted model
  predicts as class 1 (p_before only, no gates, no cards). If fewer than 80 are
  predicted 1, use all available; if fewer than 50 → family bench-invalid. Expected
  N = 80 x 3 = 240/family, 720 total. Pool windows not used as queries are discarded.
- Class-1 fit/donor/val strata: round-robin 40/40/40, 30/30/30, 20/20/20.

Seeds: `BASE = 20261225`. Every window `i` of role `r` (fit=1, donor=2, val=3,
pool=4), family `f in {0,1,2}`, stratum `k in {0,1,2}` (class-0 windows use `k=9`)
is drawn from `default_rng(SeedSequence([BASE, f, r, k, i]))` — order-independent and
reproducible. Card seed per query window: `ex.config.seed = BASE + 100000*f + 1000*k + slot`
(slot = 0..79). Each card is independent (no shared mutable state).

Generator leakage / donor contamination: donor fragments come from the donor split;
class-0 donors contain no class-defining signal by the invariant; F3 class-0 donors
may contain nuisance bursts (label-weakly predictive, never 100% class 1). A donor
fragment can therefore not inject the class-1-defining pattern; this is asserted by
a generator invariant test (`assert no class-0 window contains a sub-bump triple`).

## 4. Bench-validity guards (computed on validation windows, NO cards, before scoring)

Per family, on the fitted model and donor bank only:
- I1 model learns: balanced validation accuracy >= 0.65 (mean of class-0 and class-1
  recall on the 160 val windows).
- I2 model uses the region: replace `I*` of each of the 60 val class-1 windows by the
  nearest class-0 donor fragment (MSE over the window, `taper=2` splice as in
  `_splice_intervals`); prediction becomes class 0 in >= 60%.
- I3 non-triviality: replace only the first sub-bump (F1/F3: 4 samples; F2: first
  8-sample third of `I*`) the same way; prediction flips in < 40% of val class-1
  windows.
- (b) difficulty: at least one of the 3 strata has official (`ranked_cal`) L1 recovery
  `IoU>=0.5` in [0.20, 0.70] AND issued rate >= 0.30 on the 80 query windows.
  (This is simultaneously the ceiling guard: no stratum >= 0.71 passes; and the floor
  guard: no stratum <= 0.19 passes.)
- Bench-valid = I1 ∧ I2 ∧ I3 ∧ (b) in **all 3** families. Any failure → `BENCH_UNUSABLE`,
  report, no hypothesis claim, STOP.

## 5. Fresh gate-blind card construction (rule + audit)

Two variants on the same query windows, same model, same candidate pool:
- **Official (gate-conditioned):** `card = ex.explain(x, target=0, source_id=slot)` with
  `BeaconConfig.selector="ranked_cal"` (the official column). Selected mask = F3 key.
- **Gate-blind:** from the same call's recorded `card.candidates`, take
  `argmin_c (c["total_samples"], tuple(c["intervals"]))` — identical to the existing
  `first_fit` key (F4). No W, no `*_after`, no gate fields, no `issued` in the key.
  For the blind variant, `issued_blind = True` iff `card.candidates` is non-empty;
  `recovery_blind`, `IoU_blind` from that mask; no level is defined for it.
  This is declared a **new variant of the pipeline**, not the official card pipeline.

Why valid: `selector` affects only `_select_candidate` (F3/F4), and the candidate
list is stored verbatim (A2). Primary implementation = single `explain` call per
window with `selector="ranked_cal"` and post-hoc `first_fit` re-selection (halves
cost). The gate-blind rule must be **implemented as a small function in
`run_gt_bench.py` and code-audited before scoring**:
1. static AST/regex check that the function reads only `total_samples` and
   `intervals` from candidate dicts;
2. 30-window equivalence check (first 10 query slots x 3 families): fresh
   `BeaconConfig(selector="first_fit")` call vs post-hoc selection → identical
   `intervals` 30/30, else abort;
3. call-log check: `explain_best_target` is never called; `explain` is called with
   explicit `target=0`; no gate/W field is passed into any selector;
4. audit result written to `audit.json` with `pass:true`; runner refuses to start
   scoring otherwise.

## 6. Models and splits

- Primary model per family: F1/F3 = `SklearnWindowAdapter(LogisticRegression(C=1.0,
  max_iter=500, random_state=0), scale=True)`; F2 = `FeatureExtraTrees(300,
  SEED=20261219)` (12 features, `max_features="sqrt"`, `min_samples_leaf=1`).
  Fitted on the 240 fit windows only; never refit.
- Donor bank isolation: explainer `X_train` = the 180 donor windows only (no fit, no
  val, no query, no pool). Query windows and their labels never enter the explainer.
- Val split used only for I1–I3; query set only for scoring. Assertions: index sets
  pairwise disjoint; query window hashes not in donor hashes.
- No H4/SC6/PV4 recomputation, no frozen real-data references (F9/A: out-of-distribution).
- Seed control: per-window `ex.config.seed` as in §3; explainer `random_state` n/a
  (numpy default_rng in explainer uses `cfg.seed`).

## 7. Endpoints, baselines, statistics

Endpoints per query window: `IoU`, `recovery`, `issued`, `verification_level`,
`W`, `spurious = issued & ~recovery`, and the same for the blind variant
(`IoU_blind`, `recovery_blind`).

Baselines (descriptive, no PASS rule): B1 geometry-matched random interval (same
length as the card mask, start uniform over `T-L+1`, 20000 draws, seed 20261225);
B2 uniform random candidate from the same 25-candidate pool (fixed seed per window);
B3 oracle mask `= I*` (recovery 1.0, assertion); B4 unissued/refusal treated as
recovery 0 (by definition).

Statistics: family-level, all 240 query windows pooled across strata (no stratum
selected by outcome); per-stratum values always reported. Spearman rho(level, IoU)
(level 0 for non-issued, IoU 0); 95% CI = stratified percentile bootstrap within
stratum, 2000 resamples, seed 20261225; cluster = window (windows are i.i.d. given
family/stratum; no shared latent parameter). Delta_true = paired mean difference,
same bootstrap. No multiplicity adjustment across 3 families (pre-registered
"≥ 2/3 families" rule); per-family CIs reported unadjusted, labelled as such.

PASS/FAIL/PARTIAL (fixed, one-shot, single-directional):
- Bench-valid gate (§4) must pass, else `BENCH_UNUSABLE` → STOP.
- H1-PASS: in >= 2/3 families {rho >= 0.30 AND CI lower > 0 AND n(L4+) >= 20 AND
  recovery(L4+) >= 0.60}. H1-FAIL: in >= 2/3 families {rho < 0.30 OR CI lower <= 0}.
  H1-PARTIAL: otherwise (rho clause met in >= 2/3 but L4+ clause not met in >= 2).
- H2-PASS: in >= 2/3 families {Delta_true >= +0.10 AND CI lower > 0}. H2-FAIL:
  otherwise. **No PASS-CIRCULAR branch.**
- Overall `BENCH_POSITIVE` = bench-valid AND (H1-PASS OR H2-PASS);
  `BENCH_NEGATIVE` = bench-valid AND H1 not PASS AND H2 FAIL;
  `BENCH_UNUSABLE` = bench-valid gate fails. Only `BENCH_POSITIVE`/`BENCH_NEGATIVE`
  are reportable outcomes; both remain bench-validity only.
- One-shot kill rule: after scoring, no re-tuning of generator, strata, thresholds,
  model, selector, or strata pooling; any bug → new freeze with new seeds and label
  `EXPLORATORY_RERUN`; any cap breach (§9) → STOP; kill = STOP experiments and
  finalize the audit paper.
- Descriptive (no decision): spurious rate among L4+ cards; L4+ - L1 recovery
  reduction; per-stratum recovery, IoU, issued, level counts; blind-vs-official
  disagreement table; failure_reason counts.

## 8. Implementation checklist

1. Engineer read-only smoke (A1–A5) on synthetic arrays; report timings.
2. `generator.py`: exact parameters above, invariants (shapes, finite, no class-0
   `I*`, disjoint index sets), data SHA-256 per family/role → `data_sha256.json`.
3. `run_gt_bench.py`: one `explain(x, target=0, source_id=slot)` per query window;
   record `card` (to_dict), `intervals`, `candidates`, level, W, gates, issued,
   model_calls, seconds. Assert `explain_best_target` not called; assert no `aeon`
   import in either new file (static).
4. `audit_selector.py`: §5 audit items 1–4 → `audit.json`.
5. Freeze order: `PROTOCOL.md` → `protocol_sha256.txt` → `generator.py`,
   `run_gt_bench.py`, `audit_selector.py` hashes → `audit.json` pass → run.
6. Outputs: `report.json` (all rows + endpoints + rule evaluation), `summary.md`,
   `run.log`. Runner computes the verdict mechanically; no manual override.
7. Reviewer: independent leakage/consistency pass on generated data hashes and call
   log before the report is cited anywhere.

SHA-lock: `protocol_sha256.txt` = SHA-256 of `PROTOCOL.md`; `code_sha256.json` =
SHA-256 of generator/runner/audit; `data_sha256.json` = SHA-256 of every generated
split array; runner aborts on any mismatch.

## 9. Compute, wall-clock, stop

Budget pre-estimate: 720 query windows x 1 card each. Existing real-data runs cost
~3.5 s/card (extra-trees, 1500 samples); synthetic 96-sample logreg/extra-trees is
expected faster, but **no pilot was run** (no run allowed in this task). Cap: <= 1.5
CPU-hours total (process CPU time, `resource.getrusage`), wall-clock <= 2 working
days. Over-running cap or any unhandled exception rate > 5% of query windows →
STOP. No GPU, no aeon, no external data.

## 10. Honest prior, risks, what is NOT novelty

- Prior: P(BENCH_POSITIVE) ~ 0.30 (range 0.25–0.35), consistent with Idea Analyst v2.
  Main drivers: H1 power with n=240/family and coarse levels is low (~0.5–0.7 per
  family for rho=0.30); H2 is a selection-rule-only contrast on the same pool and
  may be ~0; F2 strata may be too weak (I1 fail) or too easy (bench-valid fail).
- Triviality/ceiling: mitigated by 3 strata, sub-bump design, I3, bench-valid range
  [0.20,0.70]; residual risk remains because the generator and analyst share an
  author.
- Generator leakage/donor contamination: mitigated by class-0 invariant and F3
  nuisance design; residual: F3 class-0 donors may carry nuisance bursts and class-0
  prevalence 45% makes the model's distractor use weak.
- Location-invariance: F2's model uses global statistics; I2 ensures the model
  actually relies on `I*`; recovery means "mask overlaps the signal region", not that
  the model localises it.
- Novelty (weak): synthetic GT XAI benchmarks exist (XTSC-Bench, xaitimesynth,
  XAI-Bench, TimeClaimBench); interval CF exists. Only the application to BEACON's
  donor-isolated counterfactual cards and their verification gates is new, and only
  as a bench-validity calibration. NOT novelty: a new explainer, a gate, a guarantee,
  SOTA, real-data validity, causal/human validity, "first".
- Result interpretation is bound by §Scope label; no submission decisions here.

## 11. Decisions/data needed from humans

1. Director/Sponsor: authorize <= 1.5 CPU-h + <= 2 working days for a separate protocol
   despite Idea Analyst v2's STOP recommendation; confirm it stays out of the current
   submission (parked as future protocol).
2. Engineer: implement `generator.py`, `run_gt_bench.py`, `audit_selector.py`; run
   A1–A5 smoke; produce `audit.json`.
3. Reviewer/Librarian: read-only leakage/consistency pass and SHA-lock verification
   before any report is cited.
4. No submission/authorship/external-communication decision is made here.

---

## 12. Freeze record and minimal ambiguity resolutions (written BEFORE scoring)

Frozen 23 Dec 2026 by the Engineer from `PROTOCOL_DRAFT.md`; sections 1–11 are
preserved verbatim. Every item below resolves a detail the draft left partial or
implicit, in the pre-registered direction; none was chosen after seeing a scored
metric. After this freeze: no re-tuning of generator, strata, thresholds, model,
selector or pooling (one-shot kill rule, §7).

1. **F3 class-0 invariant (§3 conflict).** The §3 table explicitly assigns F3
   nuisance intervals to class 0 (independent P=0.45 each, same 3-sub-bump
   shape), while the §3 leakage sentence says "no class-0 window contains a
   sub-bump triple". Resolution: the invariant means *no class-0 window contains
   the class-1-defining signal interval*: F1/F2 class-0 windows have zero
   injected sub-bumps (generator asserts injected-interval list is empty); F3
   class-0 windows contain only their ≤2 nuisance triples and never a labelled
   `I*`. Class-0 windows never carry an `I*` label.
2. **F3 nuisance placement.** Starts uniform over `{4,...,68}` (≥4-sample
   margin to both borders, interval `[start, start+24)`), rejection-sampled with
   a ≥4-sample gap from `I*`, from each other, and from already placed nuisance
   intervals; up to 2000 attempts per slot (if a slot cannot be placed, fewer
   nuisance intervals are used and the actual count is recorded). Presence is
   two independent Bernoulli draws (P=0.60 class 1 / P=0.45 class 0).
   Class-0 F3 nuisance amplitude: drawn uniformly from that family's 3
   pre-specified strata amplitudes via the window RNG (class-0 windows are not
   stratified); recorded per window.
3. **Query windows per stratum.** Pool has 200 class-1 windows per stratum
   (`i=0..199`). For each stratum independently, the first 80 by pool index
   predicted class 1 (`argmax predict_proba`) are the query windows, slots
   `0..79` ordered by pool index. If any stratum has <50 predicted class 1, the
   family is bench-invalid (guard failure) and the bench is `BENCH_UNUSABLE`.
4. **`FeatureExtraTrees` replication.** `scripts/build_counterfactual_card.py`
   imports `aeon` at module top, which would violate R2. The runner contains a
   local, semantics-identical adapter: `ExtraTreesClassifier(n_estimators=300,
   max_features="sqrt", min_samples_leaf=1, random_state=20261219)` on
   `beaconxai.concept_adapters.time_series_window_features(windows,
   n_fft_bands=4)` (12 features), fitted on the 240 fit windows only.
   `logreg_flat` is exactly as in F7.
5. **Guard ordering.** I1–I3 and query availability depend only on the fitted
   model, donor bank and validation/query windows; they are computed before a
   single card is produced. Guard (b) requires official `ranked_cal` cards on
   the query windows, so it is evaluated mechanically from the single
   pre-registered card pass (no tuning). If the bench-valid gate fails, the
   verdict is `BENCH_UNUSABLE`, hypotheses are not claimed, and scoring STOPS.
6. **I2/I3 donor and splice.** Nearest class-0 donor = donor-bank class-0 window
   with minimum MSE over the full window vs the val class-1 window. Splice uses
   `beaconxai.explainer._splice_intervals(x, donor, [interval], taper=2)`;
   I2 interval = `I*` (`[s, s+24)`); I3 interval = `[s, s+4)` for F1/F3 and
   `[s, s+8)` for F2. "Prediction flips" = argmax becomes class 0.
7. **Guard (b) "L1 recovery".** Interpreted as official recovery
   (`IoU>=0.5` over the family's declared mask) on all 80 query windows of the
   stratum with non-issued cards counted as non-recovery (consistent with §7);
   stratum also needs issued rate ≥0.30. Conditional-on-issued recovery is
   reported descriptively only.
8. **IoU / mask.** `M` is the union of the card's declared intervals as a
   boolean length-96 mask (`intervals` half-open); taper is not applied.
   `IoU = |M ∩ I*| / |M ∪ I*|`, empty `M` → 0. `recovery = 1{IoU>=0.5}`.
   Non-issued → `level=0`, `IoU=0`, `recovery=0`. Blind variant: empty
   `card.candidates` → `issued_blind=False`, `IoU_blind=0`,
   `recovery_blind=0`; no level defined.
9. **Bootstrap CI.** Within each family, stratified percentile bootstrap: in
   each of 2000 resamples draw `n_k` windows with replacement inside each
   stratum k and concatenate (fixed stratum sizes). `rng =
   default_rng(20261225)` fresh per family. 95% CI = 2.5/97.5 percentiles.
   Spearman rho(level, IoU) with level 0 / IoU 0 for non-issued; if a resample
   has zero variance in level or IoU (rho undefined), that resample's rho is set
   to 0.0 (conservative), and the count of such resamples is reported. Delta
   CI uses the same resamples: mean over resampled windows of
   `recovery_official - recovery_blind`.
10. **Baselines.** B1: for each query window, mask length L = total samples of
    the official card mask (0 if non-issued → B1 recovery 0); 20000 uniform
    starts from `default_rng(20261225)` over `0..T-L` (fresh RNG per window;
    mean of `1{IoU>=0.5}`). B2: if `card.candidates` non-empty, one candidate
    chosen uniformly with `default_rng(20261225 + 100000*f + 1000*k + slot)`,
    else 0. B3 oracle mask `I*` asserts recovery 1.0. B4 non-issued = recovery
    0 (by construction). All baselines pooled per family (mean over 80 per
    stratum).
11. **Error handling.** Any per-window exception is caught and recorded as an
    error row (treated like non-issued for descriptive endpoints, with
    `error` field set); if exceptions exceed 5% of query windows the runner
    stops and reports honestly. Process CPU cap = 1.5 CPU-hours
    (`resource.getrusage`), checked after each family; wall cap 2 days.
12. **Selectors.** Official column = `BeaconConfig(selector="ranked_cal")`
    with all F7 values and per-window `config.seed = BASE + 100000*f + 1000*k
    + slot`. Gate-blind function `blind_select(candidates)` in
    `run_gt_bench.py` uses only `total_samples` and `intervals` via
    `min(key=(total_samples, tuple(intervals)))`; it is static-AST audited,
    checked by 30-window equivalence to a fresh `selector="first_fit"` call,
    and unit-tested for invariance to all W/gate/post-edit fields before any
    scoring. `explain_best_target` is never called; `explain` is called with
    explicit `target=0`. Audit result in `audit.json`; runner refuses to start
    without `pass: true`.

**SHA-lock.** `protocol_sha256.txt` = SHA-256 of this `PROTOCOL.md`;
`code_sha256.json` = SHA-256 of `generator.py`, `run_gt_bench.py`,
`audit_selector.py`; `data_sha256.json` = SHA-256 of every generated split
array. The runner aborts on any mismatch.
