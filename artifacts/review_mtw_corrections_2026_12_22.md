# Read-only verification of MiddlePhalanxTW H4 review corrections (22 Dec 2026)

**Verdict: NEEDS_FIX** — F1–F4 corrections are correctly applied in the erratum
and the main Russian/English summaries, frozen artifacts are untouched and all
relevant tests pass. Residual fixes are needed in
`docs/beacon_2026/practitioner_guide_ru.md`: it is missing three required F1
qualifications and still contains multiple stale “MPAG is the only clean
positive” statements that contradict the MTW result.

## Verified (passes)

### F1 circularity (6 of 7 required docs are complete)
All required elements (four `W` components, `ranked_cal` gate-tuple
maximization, post-verification gate-composite selection, `leak-free` = no
TEST-label leakage/tuning, criterion 1 unaffected) are explicitly present in:
- `docs/beacon_2026/confirmatory_mtw_h4_test_ru.md:100-116`
- `README.md:61-72`
- `docs/beacon_2026/OVERVIEW_ru.md:313-326`
- `docs/beacon_2026/audit_benchmark_ru.md:39-50`
- `docs/beacon_2026/manuscript_reliability_audit_ru.md:356-369`
- `docs/beacon_2026/clean_positive_results_en.md:36`
- `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md:26-41`

### F2 class-count erratum
- `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`
  exists; E1 (`:11-24`) gives actual counts `57/84/43/30/25/160` (sum 399),
  explains the ProximalPhalanxTW copy-paste, and states the frozen protocol is
  intentionally left byte-identical (`:5-9`).
- Russian doc body corrected to `57/84/43/30/25/160` (sum 399) at
  `docs/beacon_2026/confirmatory_mtw_h4_test_ru.md:15-16`, with an erratum note
  at `:20-27`.
- Exhaustive grep for `16/109/58/20/17/180` finds it only in acceptable
  contexts: frozen protocol (`artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md:10`),
  review (`artifacts/review_mtw_positive_2026_12_22.md:108,110`), erratum
  (`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md:15`),
  and docs explicitly quoting it as the erroneous copied value
  (`docs/beacon_2026/audit_benchmark_ru.md:49`,
  `docs/beacon_2026/manuscript_reliability_audit_ru.md:368`,
  `docs/beacon_2026/confirmatory_mtw_h4_test_ru.md:21`,
  `docs/beacon_2026/clean_positive_results_en.md:36`). No uncorrected factual
  claim remains.

### F3/F4 process notes and frozen integrity
- Erratum E3 (`:43-53`) records both the manual burn-row append and the
  absence of a hard-coded protocol SHA, with the git-commit/integrity
  substitute stated.
- `git diff 3f53037..HEAD` for the frozen protocol, script, model, report and
  feature files is empty (only report/burn files were added after that commit).
- SHA-256 values match `tests/test_confirmatory_mtw_h4_integrity.py` expected
  values: protocol `d3244ce7…e213`, script `90c98002…1af8`, model
  `cc37a7d0…a7c`, report `c4c099a1…b48d`; burn row present.
- Ran `.venv/bin/python -m pytest -q tests/test_confirmatory_mtw_h4_integrity.py tests/test_confirmatory_2026_12_22_reports.py`:
  **14 passed in 0.83s**.

## Residual issues (must fix)

### R1 (Medium): stale “MPAG is the only clean positive” claims in practitioner guide
`docs/beacon_2026/practitioner_guide_ru.md` still contradicts the MTW positive:
- `:238` — MPAG listed as “единственный clean positive по обоим co-primary критериям”.
- `:577` — section 8.1 heading “один clean positive, два selective-провала”;
  table `:579-583` omits the MiddlePhalanxTW row.
- `:590` — “**MPAG (единственный clean positive):**”.
- `:653` — “MPAG остаётся единственным clean положительным кейсом”.
- `:781` — “один clean positive из трёх clean TEST-протоколов”.
- `:792` — FAQ response “MPAG остаётся единичным clean positive”.
- `:799` — same FAQ row repeats “MPAG остаётся единичным clean positive”.
- `:859-860` — English abstract: “the only clean leak-free confirmatory TEST
  passing both frozen co-primary criteria is MiddlePhalanxOutlineAgeGroup”.

Related stale claims outside the seven core docs:
`docs/beacon_2026/README.md:42` and
`docs/beacon_2026/replication_negative_ru.md:52` (“MPAG остаётся единственным
clean positive”). These should be updated or dated as pre-MTW statements.

**Fix:** update the guide to “два clean positive (MPAG и MiddlePhalanxTW)”,
add the MTW row to §8.1, and qualify the MTW entry with the post-verification
gate-composite caveat; update the two related docs likewise.

### R2 (Medium): practitioner guide does not explicitly carry all required F1 qualifications
`docs/beacon_2026/practitioner_guide_ru.md:336-341` states the four `W`
components and that MTW criterion 2 is post-verification gate-composite
selection, but omits:
- that `selector="ranked_cal"` already maximizes the same gate tuple;
- that “leak-free” means no TEST-label leakage / no tuning on TEST (not
  prospective pre-verification selection);
- that criterion 1 (L3+ 64.8%) is unaffected.

**Fix:** add these three points to §4.5, matching the wording in
`confirmatory_mtw_h4_test_ru.md:100-113`.

## Minor / non-blocking
- `README.md:64-66` and `OVERVIEW_ru.md:317` list the fourth `W` component as
  `noise_ranking_both_flip` rather than `min(noise_ranking_both_flip/4, 1)`;
  the exact formula appears in the erratum, audit benchmark, manuscript audit
  and Russian protocol doc. Optional normalisation.

## Not re-verified (by design)
- No aeon data or TEST arrays loaded; exact TEST membership and
  `selected_test_windows_sha256` were not recomputed.
- Frozen files were not modified; only this new report was written.
