# RUN_LOG — UCI 313 DB1 TRAIN-only preflight (2026-12-24)

Environment: `/home/lebedeffson/Code/venv/bin/python` (scipy 1.18.1, sklearn
1.10.0, numpy 2.5.5), `PYTHONPATH=/home/lebedeffson/Code/BeaconXAI`.
No `aeon`, no GPU, no commit, no edits outside
`artifacts/external_uci313_2026_12_26/` (cache in `/tmp/opencode/uci313/`).

## Steps
1. Checked UCI 313 metadata API/page: DOI 10.24432/C5TK53, CC BY 4.0, 500 Hz
   2-ch sEMG, DB1 5 subjects × 6 grasps × 30 trials × 3000 samples.
2. Downloaded static zip (HTTP 200) → `/tmp/opencode/uci313/uci313.zip`
   (28,202,916 B, SHA-256
   `b45bcb1a9c7e7300ce6937579726437432b37f582ed8081cd5b6a82bc6db3ff1`).
   Listed central-directory names only; DB1 names match protocol table
   (`male_2`, `female_1`, `female_3`, `female_2` loaded; `male_1` = TEST,
   never read; DB2 excluded/never read).
3. Verified hash split and loaded fit/donor/val `.mat` members only:
   12 keys each, `tip_ch1`/`hook_ch1` `(30,3000)` finite.
4. Built windows/arms/model/cards on fit/donor/val only.

## Guard/unit tests
`test_uci313_guards.py` (9 tests, synthetic + constants/code checks):
all PASS. pytest not installed in venv, so invoked each `test_*` directly.

## Runs
- Run 1: FAILED before any metric — `run_cards` raised on case 9 (unissued
  card has empty candidates list; candidate lookup used a raise instead of
  `{}`). Fix: `cand = cand or {}` and raise only for issued card without
  selected candidate. No TEST read; no tuning.
- Run 2: `run_protocol.py` (60.0 s). status `TRAIN_PREFLIGHT_GATE_FAIL`;
  val_acc 0.5083; issued 92/120; L3+pool 50/120; transport/issued 0.6196;
  spec/issued 0.9022; val policy precision 0.5333 coverage 0.2500 vs random
  mean 0.4176.
- Run 3 (after adding issued-only donor-spread + per-class fields to report):
  deterministic identical metrics (62.1 s).
- Guard tests rerun after `preflight_report.json` existed: all PASS
  (asserts `test_subject_read=false` and no `male_1.mat` member hash).

## Outcome
No-burn gate FAIL under both coordinator-brief and PROTOCOL_DRAFT §4
thresholds (G1 val_acc 0.5083 < 0.75; draft G3 0.6196 < 0.65). STOP;
TEST unread; `LOCK_DRAFT.json` not frozen, `test_burn_authorized=false`.
