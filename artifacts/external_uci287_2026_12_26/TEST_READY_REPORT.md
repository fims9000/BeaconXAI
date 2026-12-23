# TEST_READY_REPORT — UCI 287 T=80 config A one-shot TEST protocol

**Status:** prepared, **NOT TEST-READY yet** (blocked only on `git_clean` / commit
and human sign-off; all SHA/burn/explainer/guard checks pass statically).
**TEST mode was NOT executed. TEST subjects `{11,14,15}` were NOT read.**

## Frozen candidate artifacts

| item | value / path |
|---|---|
| protocol | `artifacts/external_uci287_2026_12_26/protocol.md` |
| **protocol SHA-256** | `b39daf0da40f3a8d7b15c7c908910378b79f9b9604911e2eedfe3c2076ac5789` |
| runner | `artifacts/external_uci287_2026_12_26/run_protocol.py` (SHA-256 `37ac49624f559d46ed85836e7358e8129ef6f5a0c6aa474637a74c011714d187`) |
| policy artifact | `artifacts/external_uci287_2026_12_26/policy_t80_val.json` (SHA-256 `67bc223c95261c40280da0ffa437ab7bcca7debf60b41fe2dd9b5add815e020f`) |
| lock manifest | `LOCK_MANIFEST.json` (19 file SHAs; all match) |
| burn manifest | `BURN_MANIFEST.json`, `authorized: true`, `protocol_sha` matches protocol (SHA-256 `baa7271889d92322e9e39fc3c620fe186761726aab6d27ef42776de0ab32cad7`) |
| train/preflight evidence | `train_preflight_t80.json`, `val_cases_t80.json`, `t80_data_manifest.json` |
| cache | `/tmp/opencode/uci287/t80_protocol/model_extra_trees_current12_t80.pkl`, `t80_arrays.npz` (SHAs locked) |

**Config A (val-selected; disclosed):** T=80 non-overlapping windows (52 Hz,
~1.54 s), per-channel population z-score; `lengths=(4,5,6,7,9,12,13,16,20,24,30,40,52)`,
`max_changed_fraction=0.65` (effective max 52), `budget=40`, `n_random=100`,
`specificity_threshold=0.10`, `taper=2`, noise `0.10x5`, delay `0.10`,
`max_intervals=1`, `beam_width=15`, `selector=ranked_cal`,
`candidate_selection=length_balanced`, `min_mask_fraction=0.0`,
`extra_trees_current12` (300 trees, seed 20261219), `target=1-pred`.

**Val-selected evidence (TRAIN val `{7,13}` only, exact consistency match with
`uci287_t80_tweaks_2026_12_26`):** val acc 0.795 (0.78/0.81), donor acc 0.8683;
issued 148/200 = 0.740; L3+ **64/200 = 0.320**; L4+ 35; L5+ 5;
transport/issued **78/148 = 0.527**; spec/issued **129/148 = 0.872**.
Old draft no-burn gate is NOT cleared (L3+ 0.320 < 0.35; transport 0.527 < 0.65)
and this val-selected status is disclosed in protocol §0/§8 with honest prior.

**Selective policy mode:** **logistic regression** (no fallback triggered):
StandardScaler + `LogisticRegression(C=0.03, class_weight="balanced",
random_state=0)` on 7 pre-edit features, fit on val only (`n_rows=148`,
64 positive / 84 negative L3+), coefficients/scaler/intercept saved in
`policy_t80_val.json`. Val in-sample top-25% (k=50) precision 0.62 (31/50),
coverage 0.25; random control 0.30 — in-sample/overfit, descriptive only.
Fallback would be rank-average over first 3 features, signs (1,1,1), if
<40 rows or <10/class.

**Frozen TEST cap:** **100 per class** (seed base `2026122704+c`), max
**`n_test = 200`**; abort if any class has <5 available/sampled windows.
(`ceil(0.25n)=50` at n=200; criterion 1 needs L3+ rate ≥0.30 and exact binomial
one-sided p<0.05 vs p0=0.20; criterion 2 needs ≥50 issued selected and
precision ≥0.80.)

## Static guard evidence (`check-guards`; saved as `static_guard_evidence.json`)

All checks true except `git_clean`:

| guard | result |
|---|---|
| protocol exists + FROZEN marker | PASS |
| lock manifest parses + 19/19 SHAs match | PASS |
| protocol SHA matches lock | PASS |
| BURN_MANIFEST parses + authorized | PASS |
| burn `protocol_sha` matches protocol | PASS |
| burn manifest contains exact `| UCI 287 |` burn row | PASS |
| explainer unchanged/locked (current == lock == git HEAD; git diff rc=0) | PASS |
| burn log exists and lacks `| UCI 287 |` (0 matches; untouched) | PASS |
| lock test/loaded subject sets expected | PASS |
| **git tree clean** | **FAIL** — untracked dirs: `artifacts/external_uci287_2026_12_26/`, `artifacts/external_uci287_protocol_2026_12_26/`, `artifacts/uci287_config_diag_2026_12_26/`, `artifacts/uci287_t80_tweaks_2026_12_26/`, `artifacts/uci287_window_diag_2026_12_26/` |

Tests: `13 passed` (`test_uci287_protocol.py` + `test_uci287_guard.py`),
including guard-failure refusal and proof that failing guards do **not** append
burn log / read TEST.

## One-shot TEST invocation (DO NOT run until blockers cleared)

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  artifacts/external_uci287_2026_12_26/run_protocol.py test --workers 8
```

Test mode will: re-check all guards → append the exact burn row once →
load TEST `{11,14,15}` once → T=80 windows → cap 100/class → cards → frozen
policy → write `test_report.json` (`official_test_arrays_read: true`,
`official_test_burned: true`, decision PASS/PARTIAL/FAIL/ABORT).

## Blockers before TEST open

1. `git_clean` guard fails: artifacts are uncommitted/untracked (no commit was
   made per instruction). Required: review + commit all locked artifacts so
   `git status --porcelain` is clean; re-run `check-guards`.
2. Human sign-off / final freeze of `protocol.md` and independent Reviewer
   read-only audit pending.
3. Actual burn-row append and TEST load happen **only** inside the authorized
   `run_protocol.py test` run (not executed here); `artifacts/burned_tests.md`
   is untouched (0 UCI 287 rows).
4. Disclosed limitations: val-selected config, old draft stage gate not cleared,
   2 val subjects, val in-sample policy precision 0.62 < 0.80, subject
   clustering makes exact binomial anti-conservative.

**Confirmation:** TEST subjects `{11,14,15}` were never opened, hashed at CSV
level, or parsed during this preparation; only TRAIN subjects fit/donor/val
(`{1,2,3,4,5,6,7,8,9,10,12,13}`) were read for T=80 preflight/policy.
