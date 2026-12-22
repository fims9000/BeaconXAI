# Erratum 1 for the frozen FloodModeling1_disc SC6 TEST protocol (22 Dec 2026)

Added after the one-shot TEST was opened and burned. The frozen protocol
(`artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md`, SHA-256
`930ad4abe5cd0320d416b4039183f4040c512e1587d0f889518d7d688c538b80`), frozen
script, reference and report are left byte-identical to preserve the
pre-registered evidence; this erratum corrects one non-executed descriptive
number and adds a process note.

## E1. TRAIN-dev comparator typo (descriptive only)

The frozen protocol's dev comparator sentence lists `W 24/45`. That is W's
**L4+** hit count; W's L3+ top-25% hits are **27/45 = 60.0%** (L4+ 24/45 =
53.3%), per `artifacts/tsc_missing_metadata_screen_2026_12_22/flood_dev_policy_extra.json`.
The executed primary SC6 policy, the TEST criteria, sampling and all reported
TEST numbers are unaffected (confirmed in `docs/beacon_2026/confirmatory_flood_sc6_test_ru.md`).

## E2. Process notes for future protocols (no effect on this result)

- The frozen script reads/checks `artifacts/burned_tests.md` and does not
  write the burn row; the FloodModeling1_disc row was appended manually before
  committing the result. Future runners should auto-append burn rows in the
  guarded TEST-opening path.
- The frozen script does not hard-code the expected protocol SHA-256 (it is
  recorded in the report and verified by commit `c2615a1` / clean tree and
  tests). Future scripts should hard-code it.
- SC6 uses post-edit/gate-conditioned features (`p_target_after`,
  `margin_top1_top2_after`, `interval_len_frac` and selected-mask geometry)
  and `ranked_cal` maximizes the working audit-gate tuple; "leak-free" means
  no held-out TEST-label leakage / no tuning on TEST, not prospective
  pre-verification selection. Criterion 2 is gate-conditioned composite
  selection partly by construction; criterion 1 is unaffected. This is
  disclosed in the protocol, Russian doc and burned row.
