# Independent read-only audit: FloodModeling3_disc SC6 one-shot TEST (22 Dec 2026)

Verdict: **PASS** for the confirmatory result and both frozen co-primary criteria.
No result-invalidating or protocol-integrity failure found. Non-blocking
disclosure/erratum/process findings are listed below. No aeon data (TRAIN or
TEST) was loaded during this audit; the only file written is this review.

Severity scale used below: **F1** result-invalidating / **F2** material but
non-blocking / **F3** minor / **F4** nit.

## Evidence verified

### 1. Hashes, chronology, frozen-before-TEST, preflight, source/reference match
- Working-tree hashes match protocol/report constants exactly:
  - protocol `f142d04bfc356aee894842447a8b268f46a7897f9c11e71715653b590887b4f0`
  - script `b6d8a4fcefa40d34d29b4327d7ca9bf718d1d41cb97f2867a1adae9096b8db8b`
  - reference `b96f2253402a326cc80e6b4140a3fa0ee3b8dc3e7d31487a42d5e9dd683913ca`
  - source features `7fcedb16...` (primary), `45afcd23...` (20262106 set),
    `181c1e32...` (20262111 set). All match protocol `:56-61`, report
    `frozen_artifacts`, and script `SOURCE_FEATURES`.
- Chronology (UTC): protocol/script/reference/source commit `4314c70`
  `2026-12-22 19:59:43Z`; `report.git_head_before_test` = `b9bb85f`
  `2026-12-22 20:15:33Z`; `run_started_utc` 20:15:38Z; `test_opened_utc`
  20:15:48Z; `run_finished_utc` 20:16:50Z; result/burn commit `87c3710`
  20:22:48Z. `git diff 4314c70 b9bb85f` shows no change to protocol, script,
  reference, or source files; `87c3710` adds only `report.json` and the
  `burned_tests.md` row. Commit `4314c70` precedes TEST opening.
- Script enforces output-dir empty, FROZEN marker, reference/source SHA,
  burn-log absence, and clean `git status` before TEST (`script:688-721`).
  `_load_official_test_once` is called exactly once (`script:731`).
- Preflight: 12 selected validation positions, 0 mismatches, val accuracy
  `0.8992248`, donor accuracy `0.9444444`, guard calls only `train`
  (`report.json:train_preflight`; protocol `:91-97`). I did not re-execute
  preflight (would require loading TRAIN), but the reported row count,
  selected positions, source `model_info`, and reference consistency are
  internally consistent.
- Independent recomputation from the three TRAIN-only dev files: 60 rows each,
  56 issued each = **168 issued** (56+56+56). All six sorted reference arrays
  match `reference_sorted_values` exactly; independent SC6 score recomputation
  on all 80 TEST rows matches `report.json` to 0 difference; top-20 selection
  (ties by case index) matches `selected_case_indices` exactly.

### 2. Leakage / unburned status / family and deviation disclosure
- `FloodModeling3_disc` was unburned at freeze: `audit_108.json` row has
  `in_test_usage_audit:false`, `in_burned_tests_md:false`,
  `pre_existing_hit_lines:0`; present in `remaining_unburned.json`; absent
  from `test_usage_audit_2026_12_22.md`; no FloodModeling3 row existed in
  `burned_tests.md` at `4314c70`. Repo-wide grep finds no prior FloodModeling3
  use outside the new 22 Dec screen/dev/confirmatory artifacts and scripts.
- All three source dev feature files: `official_test_arrays_read:false`,
  `loader_rejects_non_train:true`, `target_selection:"working"`,
  `n_train_official:429`, `class_counts_train:{0:329,1:100}`; 60 cards each,
  balanced 30/30, seeds 20262101-20262115. Reference builder asserts TRAIN-only
  status and pools issued rows only (`build_confirmatory_flood3_sc6_reference.py:21-34`).
  No TEST labels enter the model/explainer/reference; features are TRAIN
  donor-bank / working-splice quantities.
- Family disclosure is explicit in protocol `:9-16`: sibling variant of
  `FloodModeling1_disc` (already burned positive TEST) and `FloodModeling2_disc`
  (TRAIN-only dev), framed as within-family replication, not independent-family
  evidence. Exploratory path deviation is explicit (`:17-22`): 1-seed unbalanced
  screen failed pre-set strong rule (ET 2/12 L3, 2/12 L4; logreg 3/12 L3;
  9 class0 / 3 class1 selected), balanced 3-set ET dev run as exploratory
  sensitivity check; all choices post-hoc on TRAIN only. Matches `summary.md`
  and screen/dev artifacts.

### 3. Circularity disclosure
- Protocol `:32-38` explicitly discloses that SC6 uses post-edit /
  gate-conditioned features (`p_target_after`, `margin_top1_top2_after`,
  selected-mask `interval_len_frac` and geometry), that `ranked_cal` maximizes
  the working audit-gate tuple, that "leak-free" means no TEST-label leakage /
  no tuning on TEST (not prospective pre-verification selection), that
  criterion 2 is gate-conditioned composite selection partly by construction,
  and that criterion 1 is unaffected. Adequate and candid.
- Code confirms criterion 1 (`_evaluate` / `crit1`, `script:421-543,772-777`)
  is computed over all 80 TEST cards with no SC6 input; SC6 affects only the
  top-25 selection. The disclosure is present in protocol and burn row; a
  reader of `report.json` alone sees the reduced policy caveat only via
  protocol/burn row, not as a dedicated report field (same minor gap as the
  FloodModeling1 review).

### 4. Report arithmetic (all recomputed exactly)
- n=80; selected per class 40/40; public TEST counts 126/58 sum to
  `n_official_test` 184 (`report.json:split`). Counts are report-internal only;
  TEST was not reopened to independently verify 126/58.
- `selected_test_indices` 80 unique, 0..183, per-class blocks sorted and
  concatenated; primary rows are 40 class0 followed by 40 class1.
- Issued 72/80 (90.0%); L3+ 38/80 = 47.5%; L4+ 34/80 = 42.5%; L5+ 2/80 =
  2.5%. Level counts 8+31+3+4+32+2 = 80; L3+ = levels 3/4/5 = 4+32+2 = 38;
  L4+ = levels 4/5 = 34; L5+ = 2.
- Row-level checks: L3+ equals `issued & transport_pass &
  specificity_calibrated` on all 80 rows; L4+/L5+ equal `strong_except_delay` /
  `strong_with_delay`; L5+ subset L4+ subset L3+ on all rows.
- Per-class sums: class0 8/40 L3+ (issued 33, L4 7, L5 0); class1 30/40 L3+
  (issued 39, L4 27, L5 2); totals 80/38/34/2 match `report.json:per_true_class`.
- Criterion 1: exact one-sided binomial p vs 0.20 = **3.097427e-8** (matches
  `report.json:primary_criteria` and `3.10e-8` in burn row); rate 0.475 >= 0.30;
  Wilson 95% [0.36925, 0.58304] matches independent calculation. p vs 0.30 =
  7.398e-4 correct.
- Criterion 2: selected 20/80 = 25.0% coverage (required ceil(0.25*80)=20),
  all selected issued; L3 hits 19/20 = 95.0%, Wilson [0.76387, 0.99112];
  L4 hits 16/20 = 80%; L5 hits 1/20 = 5%; W-baseline top-20 L3 hits 7/20 =
  35.0%. All match independent recomputation.
- Failure-reason counts: delay_failed 32, transport_failed 31,
  no_working_interval 8, seam_failed 4, non_specific 3, full_verified 2 = 80;
  gate pass counts among issued recomputed and match `report.json`.
- Both frozen co-primary criteria PASS: criterion 1 (47.5% >= 30%, p<0.05 vs
  0.20) and criterion 2 (coverage >=25%, precision 95% >=80%).

## Findings (ordered by severity; none blocks the co-primary result)

1. **F2 (material non-blocking) — SC6 top-25 class composition undisclosed.**
   The selected 20 cards are **20/20 true class 1, 0/40 true class 0**
   (recomputed from `primary_rows` / `selected_case_indices`; all selected L3
   hits are class 1: 19/20). Class1 overall L3+ is 30/40 = 75.0%, class0 is
   8/40 = 20.0%, so the 95% top-25 precision partly reflects class-1
   enrichment in addition to SC6 ranking; within class1 the lift is 19/20 vs
   30/40 = 75%, but class0 selective coverage/precision is entirely
   unverified. Protocol `:88-89` promises per-class descriptive rates, and
   `report.json:per_true_class` gives overall per-class outcomes, but neither
   protocol, report, nor burn row states the selected-class breakdown. This is
   more pronounced than FloodModeling1 (18/20 class1, 2/20 class0), where an
   erratum E3 was added.
   Fix: add a non-destructive erratum/addendum (and burn-row/README note, not
   an edit to the frozen protocol/report) disclosing 20/20 class1 selection,
   class0 zero coverage, and class1/class0 base rates; do not alter frozen
   hashes.

2. **F3 (minor, descriptive typo) — protocol dev val-accuracy range wrong.**
   Protocol `:26-27` says `val accuracy 0.899-0.953`. The 15 saved dev
   `model_info.val_accuracy` values in the three source files span
   **0.8992248 to 0.9689922**; set means are 0.9349, 0.9380, 0.9519 (summary
   rounds to 0.935/0.938/0.952). The `0.953` upper bound matches neither the
   per-seed maximum nor the set-mean maximum. Descriptive only; does not enter
   preflight, reference, selection, or TEST criteria.
   Fix: correct in an addendum/erratum for the record; future protocols should
   quote the actual min/max or set means directly from `model_info`.

3. **F3 (minor process/anti-leakage robustness gaps).**
   - Protocol `:73-74` says official TEST was opened "via guarded loader", but
     `_load_official_test_once` calls `_ORIG_LOAD_CLASSIFICATION` directly the
     guard is intentionally bypassed for the one TEST open (`script:118-120,
     194-208`). The real safeguards are the `--confirm-burn-flood3-test`
     flag, burn-log check, tree-clean check, and single call site, not the
     TRAIN guard. Wording should be corrected/clarified.
   - The script records `protocol_sha` in the report but does not hard-code or
     verify an expected protocol SHA before TEST (only the FROZEN marker and
     clean tree). FloodModeling1 erratum E2 recommended hard-coding it for
     future runs; not followed here. Tree-clean + commit history preserve the
     evidence, so this is robustness, not observed tampering.
   - The burn row was added in commit `87c3710` at 20:22:48Z, after the report
     finished at 20:16:50Z (TEST opened 20:15:48Z); the script only checks the
     burn log and does not auto-append the row. Protocol `:102-103` says
     appended "immediately after opening regardless of outcome"; a crash
     before manual edit would leave an unmarked burned TEST. Outcome is
     correctly burned, no retry occurred.
   Fix: auto-append burn row in the guarded TEST path, hard-code the expected
   protocol SHA (or a hash committed before TEST), and reword "guarded loader".

4. **F4 (nit) — per-set SC6 WG counts not shown.**
   Protocol `:27-28` gives `14/15, 15/15, 13/15 = 42/45` in LOSO and `41/45`
   in WG without showing that the WG difference is set3 `12/15` (per
   `summary.md`). Totals are correct; adding the WG per-set counts in future
   summaries would avoid apparent arithmetic ambiguity.

## Strengths / residual uncertainty

- Genuine strengths: hashes and frozen-before-TEST chronology are clean;
  168-issued reference matches all three sources exactly; SC6 scores/selection
  and all report arithmetic reproduce exactly; both criteria pass under the
  frozen definitions; family, exploratory deviation, and SC6 circularity are
  all explicitly disclosed; no TEST leakage or prior FloodModeling3 use found.
- Unverified by this audit (by design, to avoid opening aeon data/TEST):
  public TEST counts 126/58 were not independently re-derived; preflight 12/0
  was not re-executed; no independent re-run of the explainer/model was done.
  These are report/source-consistency checks only.
- `report.json:train_preflight.guard_calls` captures only the first preflight
  train load (the later `_load_train_data` call is also train, so no leakage);
  guard-call logging is therefore not a complete call ledger, minor
  transparency note.
