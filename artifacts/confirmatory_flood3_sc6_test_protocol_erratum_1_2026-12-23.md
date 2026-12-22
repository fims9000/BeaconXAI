# Erratum 1 for the frozen FloodModeling3_disc SC6 TEST protocol (23 Dec 2026)

Added after the one-shot TEST was opened and burned. Frozen protocol
(`artifacts/confirmatory_flood3_sc6_test_protocol_2026-12-22.md`, SHA-256
`f142d04bfc356aee894842447a8b268f46a7897f9c11e71715653b590887b4f0`), script,
reference and report remain byte-identical; this erratum addresses independent
review findings (`artifacts/review_flood3_positive_2026_12_22.md`, verdict
PASS, non-blocking findings) and records clarifications.

## E1. Selected top-25% class composition (F2)

SC6 top-25% (20 cards) consists of **20/20 class 1 and 0/40 class 0**. Overall
TEST per-class L3+ is class0 8/40 = 20.0%, class1 30/40 = 75.0%. Thus the
19/20 = 95% L3+ precision partly reflects class-1 enrichment in addition to
gate-conditioned selection. Composition is now explicit in the Russian doc.

## E2. Protocol wording/number clarifications (F3/F4, descriptive only)

- The protocol's val-accuracy range `0.899-0.953` spans **0.899-0.969** across
  the 15 dev seeds; no other metric/decision depends on this range.
- "Official TEST opened once via guarded loader" in the protocol means the
  script's normal `_ORIG_LOAD_CLASSIFICATION` path after the TRAIN-only guard
  was installed; the TRAIN-only guard blocks non-train calls before TEST
  opening, and TEST is opened once intentionally in `run_test`.
- WG per-set SC6 L3 hits: 14/15, 15/15, and 12/15 (LOSO 14/15, 15/15, 13/15);
  pooled WG 41/45 = 91.1%.
- The frozen script reads but does not write `artifacts/burned_tests.md`; the
  FloodModeling3_disc row was appended manually before result commit. The
  protocol SHA is recorded in the report and verified by commit `4314c70` /
  tests, not hard-coded in the frozen script. Future protocols should
  auto-append burn rows and hard-code protocol SHA.
- This is a within-family sibling replication of FloodModeling1_disc (already
  burned positive) with an exploratory balanced-dev deviation; both disclosed
  in protocol and doc.
