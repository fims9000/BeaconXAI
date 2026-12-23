# Independent review: MiddlePhalanxTW H4 clean confirmatory TEST (22 Dec 2026)

**Verdict: CONDITIONAL PASS** — the frozen artifacts, hashes, sampling counts,
model reproduction, report arithmetic and burn record check out; the confirmatory
claim is valid **only with required documentation corrections** on (a) the
post-verification circularity of the H4 `W` component and candidate selection,
and (b) an erroneous TRAIN class-count line copied from ProximalPhalanxTW.

Scope: read-only audit of protocol, script, model, report, dev feature files,
burn registry, Russian doc, README, OVERVIEW and audit benchmark. No aeon data
or TEST arrays were loaded; the runner was not executed; no existing file was
modified.

## 1. Verified evidence

### Frozen hashes / chronology
- Current SHA-256 values all match the report, model, protocol, burn row and
  Russian doc: protocol `d3244ce7…e213`, script `90c98002…1af8`, model
  `cc37a7d0…a7c`, primary feature `cadca0d0…f843` (+ `514e3f24…c513`,
  `c6978219…d445`), report `c4c099a1…b48d`.
- Commit `3f53037` (2026-12-22 12:21:26 UTC) contains the protocol, script,
  model and feature files with exactly the current hashes; `git diff
  3f53037..HEAD` is empty for those paths. Report `git_head_before_test` is
  `3f530378…b962`; `test_opened_utc` is 12:22:07 UTC (~41 s later). Working
  tree was clean (checked by script at `scripts/run_confirmatory_mtw_h4_test.py:737-744`).
- Report protocol/script/model/source hashes match current files; burn row
  protocol SHA matches.

### Model / dev provenance
- Reproduced the frozen logistic model from the three committed
  `extra_trees_current12`/`mixed_b25`/`length_balanced` feature files exactly:
  360 rows, 318 issued; labels `gates.transport_pass`; median/mean/sd and
  standardized coefficients/intercept equal the JSON to machine precision
  (max diff 0.0). Target is `gates.transport_pass`, matching model note.
- Dev totals match protocol: issued 318/360 (88.3%), L3+ 231/360 (64.2%),
  L4+ 178/360 (49.4%), L5+ 59/360 (16.4%); 4 cards/class/seed verified.
- Cross-seed transfer JSON matches doc: frozen model gives 30/30, 29/30,
  30/30; six directed fits give 29–30/30. The protocol's honest cross-fit
  89/90 (30/30, 29/30, 30/30 in both LOSO and WG; W 73/90) was independently
  reproduced from the feature files using the `selective_v3` cross-fit logic.

### Report arithmetic and sampling
- Report has 128 rows; issued 115 (89.8%); L3+ 83/128 = 64.8%; L4+ 56/128 =
  43.8%; L5+ 20/128 = 15.6%; levels `{0:13,1:27,2:5,3:27,4:36,5:20}`; failure
  reasons sum to 128 and match doc. Per-class sums L3 83, L4 56, L5 20 match;
  per-class table matches doc (class5 7/30 L3+, 17/30 issued).
- L3 flag equals `issued and transport_pass and specificity_calibrated` for
  every row; L4/L5 flags equal card fields; L3 count = levels 3–5.
- Wilson L3 [0.56250, 0.72573], exact one-sided binomial p vs 0.20 =
  3.970855e-28; selective Wilson [0.89282, 1.0]. All match report/doc.
- H4 score recomputed exactly from `average_rank01(P(T)) +
  average_rank01(W)` over all 128 rows (unissued `W=-1`); top-25% = ceil(32)
  = 32; selected L3 32, L4 32, L5 14; W top-25% secondary 26/32 = 81.3%;
  all indices and `h4_W` rule match. Score boundary 1.31496 vs next 1.31102
  (no tie issue).
- Sampling rule in script (`default_rng(20261222+c)`, cap 30, per-class sort)
  matches protocol. Report counts: TEST 25/44/23/11/9/42 = 154; selected
  25/30/23/11/9/30 = 128; each selected class block sorted; unique indices.
  (Exact membership cannot be recomputed without opening TEST; expected.)
- Preflight: 24 rows checked, 0 mismatches, val 0.5917, donor 0.6310,
  source feature/H4 feature check true, guard logged only `train`. Report
  `official_test_arrays_read=true`, `official_test_burned=true`.
- Burn registry has a complete MiddlePhalanxTW row with correct hashes,
  protocol commit, selected/public class counts and metrics.

## 2. Findings

### F1 (Major, interpretation): criterion 2 is post-verification, gate-composite selection, not billing-only
- `W` is not an observational confidence: `beaconxai/explainer.py:901-906`
  computes it as the mean of four audit gate outputs:
  `specificity_calibrated_ranking`, `seam_working_pass`, `minimal`, and
  `min(noise_ranking_both_flip/4, 1)`. These include the ranking version of
  the L3 specificity gate and three of the four L4 gates (minimal, seam,
  noise); `W=1` is structurally aligned with L4+.
- Candidate selection itself maximizes the same gate tuple:
  `_select_candidate` keys on `(specificity_calibrated_ranking,
  seam_working_pass, minimal, noise_ranking_both_flip, min_target_margin_working,
  -total_samples)` at `explainer.py:627-637` (used at line 857 with
  `selector="ranked_cal"`). Thus the reported card's gates/level are already
  conditioned on post-verification gates, and `selected_min_target_margin_working`,
  `margin_top1_top2_after` and `p_target_after` (computed on the selected mask)
  are partly gate-conditioned too. Only `cand_margin_std` and
  `dist_work_ratio_target_pool` are clearly pre-audit.
- H4 score combines this `W` with the learned transport probability
  (`scripts/run_confirmatory_mtw_h4_test.py:360-362, 417-425, 428-438`), so
  the top-25% selection uses each TEST card's own post-verification gates.
  Criteria/outcome labels L3+/L4+/L5+ are also post-verification gates. This
  is **not** TEST-label leakage into model fit or protocol choice (logistic
  coefficients were fit on TRAIN-dev rows only), and criterion 1 (absolute
  validity 64.8%) is unaffected. But criterion 2's 32/32 L3+ and 32/32 L4+
  precision at 25% coverage must be described as **post-verification
  gate-composite selection**, not prospective pre-verification triage.
- The Russian doc (`docs/beacon_2026/confirmatory_mtw_h4_test_ru.md:88-91`)
  says only "частичная цикличность с L3-гейтами"; that understates the issue:
  W encodes 3/4 L4 gates and candidate selection already maximizes them.
  README:45/107 calls the row "clean leak-free" and only generally notes
  `W` is a working-gate composite (README:107); OVERVIEW:315 says
  "W/transport partial circularity"; audit benchmark:38-40 similarly vague.
- Required correction: explicitly define W's four components, state that
  candidate selection and H4 scoring are post-verification, that top-25%
  L3+/L4+ precision is partly by construction, and qualify "leak-free" as
  "no TEST-label leakage / no tuning on TEST", not "pre-verification
  selection". Do not edit the frozen protocol; add an erratum/clarification
  in the Russian doc, report note and README/OVERVIEW/audit benchmark.

### F2 (Medium, factual error in frozen protocol/doc): TRAIN class counts copied from ProximalPhalanxTW
- Protocol line 9-10 and Russian doc line 15-16 state MiddlePhalanxTW
  TRAIN class counts in order 3..8 are **16/109/58/20/17/180**. They sum to
  **400**, while TrainSize is stated as 399 in the same sentence. Those are
  ProximalPhalanxTW's TRAIN counts (Proximal features: `16/109/58/20/17/180`,
  n_train=400).
- Committed MiddlePhalanxTW TRAIN-only features give actual counts
  `57/84/43/30/25/160` = 399 in class order 3..8
  (`artifacts/mtw_candidate_2026_12_22/features/middle_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json:58-65`;
  confirmed by both `expanded_fresh_search_2026_12_22` dev/screen files with
  keys `"3".."8"`).
- Impact: no effect on executed sampling or metrics (script reads actual `y`,
  checks 399/6 classes and uses actual TEST counts), but it is a false fact
  in the frozen protocol and Russian doc. Required correction: add an erratum
  note in the Russian doc (and report/burn note if desired) with the true
  counts, explaining the copy-paste from ProximalPhalanxTW; do not silently
  rewrite the frozen protocol.

### F3 (Low, process): script never appends to `burned_tests.md`
- Protocol lines 104-106 require MiddlePhalanxTW to be appended to
  `artifacts/burned_tests.md` immediately after opening regardless of
  outcome. The script only reads/checks the registry (`scripts/…:734-736`);
  it never writes it, and `_aborted_report` (`:693-713`) also does not.
- The current burn row is present and correct, so this run is fine, but a
  crash after TEST opening before manual editing could leave the TEST
  unregistered. Future protocols should make burn append automatic/mandatory
  in the guarded loader path; record as residual process risk here.

### F4 (Low, robustness): protocol hash is not hard-coded/verified
- `run_test` computes `protocol_sha` (`scripts/…:729`) and only checks the
  substring `"Status: **FROZEN"` (`:727`); unlike model/source hashes
  (`REFERENCE_SHA_EXPECTED`, `SOURCE_FEATURE_SHA_EXPECTED`, lines 34-44,
  259-262, 730-733), there is no expected protocol SHA check. Here evidence
  is sound because git was clean, HEAD was `3f53037`, and the committed
  protocol content hash equals the current/report hash; future runs could not
  detect an amended protocol automatically. Add a hard-coded protocol SHA in
  future frozen scripts.

## 3. Consistency with docs/README/OVERVIEW/audit benchmark
All reported numbers checked (83/128, 32/32, 56, 20, Wilson, p, levels,
failure reasons, per-class, W baseline 26/32, issued 115/128, accuracy 0.500,
TEST/selected class counts) are internally consistent and match the Russian
doc, README table, OVERVIEW, audit benchmark, burned registry and manuscript
audit, except F1's understated circularity wording and F2's wrong TRAIN class
counts.

## 4. Remaining unverified / risks
- Exact TEST subset membership and `selected_test_windows_sha256` cannot be
  recomputed without opening official TEST arrays (forbidden); verification
  relies on the frozen script matching the protocol sampling rule plus
  report-internal counts/indices.
- Report generation was not rerun (forbidden without burning); confidence is
  from hash consistency, exact model/cross-fit reproduction and full
  row-level recomputation from `report.json`.
- The post-hoc TRAIN selection of dataset/model/H4 remains a real optimism
  risk; the one-shot TEST result is valid for the frozen policy but does not
  establish universal transportability, and the gate-composite circularity
  (F1) limits the selective-validity interpretation.
