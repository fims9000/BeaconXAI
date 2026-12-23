# STOP note — GT-BEACON synthetic bench (23 Dec 2026)

**Scope: bench-validity only.** Protocol frozen before scoring:
`PROTOCOL.md` SHA-256 `42a3172785ed0e8ca764fdb4fdd4beb2c77b37421da214bbaaf34291557fd8c6`.
Code SHA-256 lock in `code_sha256.json`; data SHA-256 lock in
`data_sha256.json`; pre-scoring selector/call-log audit `pass: true` in
`audit.json` (static AST checks, 30/30 `first_fit` vs post-hoc equivalence,
no `explain_best_target` call, explicit `target=0`, no `aeon` import;
invariance unit tests in `tests.log`, 5/5 passed).

## What happened

The runner stopped at the **pre-scoring validation guards** (PROTOCOL §4)
before generating or scoring any card, exactly as pre-registered
("Any failure -> BENCH_UNUSABLE, report, no hypothesis claim, STOP").

Per-family guards (mechanical, before any card):

| Family | Model | I1 balanced val acc (>=0.65) | I2 flip (>=0.60) | I3 flip (<0.40) | Queries (<50 invalid) | Static guards |
|---|---|---:|---:|---:|---:|---|
| F1 | logreg_flat | 0.587 FAIL | 0.500 FAIL | 0.450 FAIL | 240 (80/80/80) | FAIL |
| F2 | extra_trees_current12 | 0.917 PASS | 0.833 PASS | 0.183 PASS | 240 (80/80/80) | PASS |
| F3 | logreg_flat | 0.542 FAIL | 0.383 FAIL | 0.367 PASS | 240 (80/80/80) | FAIL |

Bench-valid gate: **FAIL** (F1 and F3 fail I1; F1 also fails I2 and I3; F3 also
fails I2). Verdict: **BENCH_UNUSABLE**. Because the gate fails, the runner did
not enter scoring: guard (b) and H1/H2 were **not evaluated** (no cards, no
IoU/recovery/rho/Delta numbers; no hypothesis claim). This is a STOP per the
protocol kill rule; no re-tuning of generator, strata, thresholds, models,
selector or pooling was performed and none may be performed under this freeze.
Any future attempt would be a new freeze with new seeds labelled
`EXPLORATORY_RERUN`.

## Commands / runtime

- Data generation + hash lock: `/home/lebedeffson/Code/venv/bin/python artifacts/gt_bench_2026_12_25/generator.py`
- Smoke (A1-A5 + 1-card timing, no scoring): `smoke.log` (fit F1/F3 ~0.04s,
  F2 ~0.19s; 1 card F1/F3 refusal ~0.01s, F2 issued ~0.56s).
- Audit (pre-scoring): `audit_selector.py` -> `audit.json`, 30/30 equivalence,
  pass=true, ~19.6s wall.
- Unit tests: `tests.log` 5/5 passed.
- Runner: `run_gt_bench.py` -> `report.json`, `summary.md`, `run.log`;
  wall 4.9s, process CPU 5.4s (cap 5400s), 0/720 cards scored (STOP before
  scoring), 0 errors.

## Files written (all new, only under artifacts/gt_bench_2026_12_25/)

`PROTOCOL.md`, `protocol_sha256.txt`, `generator.py`, `run_gt_bench.py`,
`audit_selector.py`, `test_gt_bench.py`, `code_sha256.json`,
`data_sha256.json`, `data/F1.npz`, `data/F2.npz`, `data/F3.npz`,
`audit.json`, `audit_run.log`, `smoke.log`, `tests.log`, `run.log`,
`report.json`, `summary.md`, `STOP_NOTE.md`. Existing repo files were not
modified (`beaconxai/explainer.py` untouched); no commit; no aeon/TEST/real
dataset loading.
