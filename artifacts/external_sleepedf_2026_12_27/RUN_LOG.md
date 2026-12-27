# RUN_LOG — Sleep-EDF preflight (2026-12-27)

- Source metadata: `artifacts/external_sleepedf_protocol_2026_12_27/` (PROTOCOL_DRAFT SHA `d6a99d...`, SELECTED_RECORDS TSV SHA `947680...`).
- Guard: self-test arm/record_code/subject/psg_file/hyp_file/psg_sha256/hyp_sha256/url all rejected (`all_rejected=true`).
- Cache verify: 34 pairs / 68 files / 1,695,916,618 bytes SHA-256 matched; TEST files read 0.
- Extraction (`build_dataset.py`): fit 63,139 epochs available -> 1,600 sampled (800/800); donor 16,509 -> 400 (200/200); val 13,057 -> 200 (100/100); 15.4 s. Dataset arrays saved in `dataset/`.
- Preflight runner (`run_sleepedf_arch4.py --jobs 4`): 170.8 s; 200 val cards; no wrapper exceptions; fallback_used_count 0.
- Result: val balanced acc 0.75; issued 173/200; L3+^pool 134/200 = 0.67; transport 154/173 = 0.890; specificity 153/173 = 0.884; fixed policy top25 36/50 = 0.72; random all-val mean 0.670 / issued-only mean 0.775; label-permutation val acc 0.52; determinism 2/2 identical.
- Gate: G1 true (0.75>=0.75), G2 true (0.67>=0.35), G3 true (0.890>=0.50), G4 true (0.884>=0.85), G5 true (173>=20, 0.865>=0.50) -> PREFLIGHT_GATE_PASS.
- TEST: never fetched/parsed/read; no burn row.
- Deviations: PREFLIGHT_LOCK.json not sealed before preflight (documented in summary); server restart deleted `/tmp/opencode/sleepedf_subset_2026_12_27` after extraction (arrays and verify record persisted; no re-fetch).
