# SOURCES (Librarian registry, 23 Dec 2026)

## Data / licenses
- All datasets are public UCR/UEA time-series classification sets loaded via `aeon==1.5.0` (`load_classification`) from Zenodo records; no raw data files are committed. Splits/checksums are recorded in each protocol/feature JSON and in `artifacts/burned_tests.md`.
- Trained-model/data licences remain those of the original dataset repositories; BEACON-XAI does not redistribute raw series.

## Frozen artifact manifests
- `.research/config_locked.json` — canonical paths + SHA-256 for frozen protocols, reports, references, and burn registry.
- `.research/config_locked.sha256` — SHA-256 of config_locked.json.
- `artifacts/harness_squared_2026_12_22/ledger.json` — machine-readable claims/assumptions/evidence (validate via `scripts/harness_squared.py`).
- `artifacts/test_usage_audit_2026_12_22.md` — pre-existing official TEST access audit (36 datasets).
- `artifacts/burned_tests.md` — complete burned TEST registry (15 rows).

## Evidence hierarchy
1. Clean leak-free one-shot TEST reports: `artifacts/confirmatory_*_2026_12_*` (10 completed + 1 aborted).
2. Audit benchmark: `artifacts/audit_benchmark_2026_12_19/report.json` (82 rows).
3. TRAIN-only development: `artifacts/{next_clean_candidate,replication_candidate,expanded_fresh_search*,tsc_missing_metadata_screen*,preverification_*}_2026_12_*`.
4. Reviews: `.research/reviews/` (also mirrored original paths under `artifacts/review_*`).
5. Documentation: `docs/beacon_2026/` (manuscript RU/PDF, paper_draft_en, practitioner guide, audit benchmark, confirmatory docs).
