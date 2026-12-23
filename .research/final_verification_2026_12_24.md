# Final independent verification — 2026-12-24 (read-only)

Scope: repo sources unchanged; no TEST arrays/datasets opened; untracked EN reliability audit not judged.

## Results

1. **PASS — full test suite.**
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q`
   tail: `643 passed, 21 warnings in 17.67s`.

2. **PASS — harness ledger validation.**
   `.venv/bin/python scripts/harness_squared.py validate --ledger artifacts/harness_squared_2026_12_22/ledger.json`
   => `{"ok": true, "issues": []}`.

3. **PASS — config lock hash.**
   `.venv/bin/python -m pytest -q tests/test_research_governance.py` => `1 passed in 0.02s`.
   Test recomputes SHA-256 of every `files[]` entry in `.research/config_locked.json` and checks
   `.research/config_locked.sha256` (`d4d1f2ac...a8b8  .research/config_locked.json`); all match.

4. **PASS — git state.**
   `git status --short` => empty (clean, no untracked).
   `git log --oneline -3`:
   `7926084 Add v2 triage STOP recommendation and parked future work to final handoff`
   `dd2f511 Integrate Dreamer v2 ideas, Idea Analyst STOP verdict, and parked external-data scout into STATE`
   `a965a7c Add external univariate TSC data scout (top candidates; metadata only, no TEST)`

5. **PASS — burned TEST registry unchanged.**
   `artifacts/burned_tests.md`: 15 data rows (+header/separator), same 15 datasets as before
   (incl. ProximalPhalanxTW aborted, FloodModeling2_disc last); SHA-256
   `f4a3dcc4590d1febac3d8389d27de75cd774ba65ff125c0f855f5abd663f8dca` matches lock manifest.
   Only audit dirs + ledger changed since lock commit `9d8c196`; no new TEST row/artifact added.

6. **PASS (with key-shape note) — audit reports TRAIN-only + protocol-before-report.**
   - `artifacts/prospective_triage_audit_2026_12_24/report.json`: top-level
     `"official_test_arrays_read": false`; `"generated_at_utc": "2026-12-23T13:00:36Z"`.
     protocol mtime `2026-12-23T12:13:42Z` < report mtime `13:00:36Z`.
   - `artifacts/presearch_triage_audit_2026_12_24/report.json`: top-level
     `"official_test_arrays_read": false`; `"generated_at_utc": "2026-12-23T13:51:57Z"`.
     protocol mtime `13:17:33Z` < report `13:51:57Z`.
   - `artifacts/confidence_tier_audit_2026_12_24/report.json`: no top-level flag; instead
     `meta.block_loader_meta_summary.official_test_arrays_read: false`,
     `data_audit.blocks.official_test_arrays_read_all_false: true`,
     `data_audit.dev.official_test_arrays_read_all_false: true`,
     `meta.scope` says no aeon/datasets/TEST. protocol mtime `13:23:11Z` < report `13:29:21Z`;
     `meta.protocol_sha256` = `61b045b5...c252` matches actual protocol.
     NOTE: protocol headers/folder say "24 Dec 2026" while UTC mtimes are 23 Dec 2026 (naming/timezone
     mismatch only; ordering protocol<report holds, and git commits preserve order).
   All three protocols have no pre-computation timestamps in JSON, but mtimes and commit order
   (`e2036dd`, `a1fad8b`, `1cb8960`) confirm protocol written before report.

7. **PASS — ledger evidence SHA-256.**
   Re-hashed all 9 evidence files for claims `gate_blind_audit`, `confidence_tier_audit`,
   `presearch_triage_audit` against `artifacts/harness_squared_2026_12_22/ledger.json` => 9/9 match
   (e.g. prospective report `a622e26d...b41b`, confidence report `cf1acf13...547c`, presearch report
   `51f99726...3ee8`; protocols/summaries also match).

8. **PASS — docs path references.**
   Scanned 12 `docs/beacon_2026/*.md` touched in last 15 commits, 167 repo-path tokens.
   11 non-existing matches are all glob/pattern examples (`artifacts/confirmatory_*_2026_12_*/report.json`,
   `artifacts/expanded_fresh_search{4,5,6}_...`, `artifacts/new_cycle` template, `scripts/run_confirmatory_*`);
   all concrete paths exist.

9. **PASS — frozen artifacts intact after finalization/lock.**
   `git log` for `.research/config_locked.json`/`.sha256` => only `9d8c196` (12:48:16+03:00).
   `git diff --stat 9d8c196..HEAD -- artifacts/` touches only the 3 new audit dirs + ledger.json;
   no confirmatory report/protocol modified after `9d8c196`; lock test hashes all pass.

## Remaining unverified
- Correctness of scientific numbers inside audit reports was not recomputed (scope/lightweight rule);
  only schema flags, timestamps, hashes and ledger validation checked.
- EN reliability audit (parallel editor) intentionally excluded.
