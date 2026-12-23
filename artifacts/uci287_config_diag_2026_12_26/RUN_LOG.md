# RUN_LOG — UCI 287 config diagnostic (TRAIN/val-only, 2026-12-26)

## Scope / guards
- Goal: test pre-specified BEACON config variants A/B/C on UCI 287 val (200 windows,
  ET `extra_trees_current12`, donors {3,5,6,9}, fit {1,2,4,8,10,12}, val {7,13},
  target=1-pred, seed=CASE_SEED+case_index=2026122706+ci) to see whether extending
  mask lengths/budget clears the stage-gate.
- Reused cached preflight payload only: `/tmp/opencode/uci287/worker_payload.pkl`
  (model + donor bank + val windows; SHA-256 recorded in `results.json`).
  Model artifact SHA-256 verified = `4bd92cb2c3e3ace9f19d170d5bead6bb6dd039c27c4fd3ef611333ca7ac38e00`
  (matches frozen preflight). Zip never opened; TEST stems 11/14/15 absent from
  payload and asserted against (`recs` subjects only {'7','13'}).
- No `explainer.py` edits; no frozen artifacts/.research edits; no aeon; no commit.
- Wrote only `artifacts/uci287_config_diag_2026_12_26/`.

## Environment
- venv `.venv`; Python 3.11.15; numpy 2.3.5; scikit-learn 1.8.0; scipy 1.17.1.

## Pre-specified configs
All inherit frozen defaults (n_random=100, specificity_threshold=0.10, taper=2,
noise 0.10x5, delay 0.10, max_intervals=1, beam_width=15, selector=ranked_cal,
candidate_selection=length_balanced, min_mask_fraction=0.0, max_changed_fraction=0.35
unless stated):
- `baseline_repro`: frozen config, lengths (5,7,9,12,16,20,24), budget 25, frac 0.35.
- `A`: lengths (5,7,9,12,16,20,24,30,36), budget 40, frac 0.35 (max_len=36).
- `B`: lengths (5,7,9,12,16,20,24,30,36), budget 25, frac 0.35 (isolates lengths).
- `C`: lengths (5,7,9,12,16,20,24,30,36,44,52), budget 40, frac 0.50 (max_len=52).

## Exact command
```
.venv/bin/python artifacts/uci287_config_diag_2026_12_26/run_config_diag.py \
  --configs baseline_repro,A,B,C --workers 8
```
Total wall time 26.39s (incl. payload load + SHA + 4 configs); per-config:
baseline 5.05s, A 6.85s, B 6.40s, C 7.93s (200 cases, 8 workers).
Sanity check: `baseline_repro` reproduced preflight exactly (90/200 issued,
L3+=30, L4+=14, L5+=4, transport 41/90, specificity 77/90, same failure counts).

## Results (all 200 val windows; TEST untouched)

| config | issued/200 | L3+ | L4+ | L5+ | transport/issued | spec/issued | failures |
|---|---|---|---|---|---|---|---|
| baseline | 90 (0.45) | 30 (0.15) | 14 | 4 | 41/90 (0.456) | 77/90 (0.856) | nwi 110, transport 49, noise 16, non_spec 11, delay 10, full 4 |
| A (L36,b40) | 105 (0.525) | 38 (0.19) | 21 | 7 | 50/105 (0.476) | 92/105 (0.876) | nwi 95, transport 55, noise 17, delay 14, non_spec 12, full 7 |
| B (L36,b25) | 105 (0.525) | 38 (0.19) | 21 | 7 | 50/105 (0.476) | 92/105 (0.876) | same as A |
| C (L52,b40,f.50) | 126 (0.63) | 49 (0.245) | 31 | 13 | 63/126 (0.500) | 111/126 (0.881) | nwi 74, transport 63, noise 18, delay 18, non_spec 14, full 13 |

Mask length counts (issued):
- baseline: 5:6, 7:2, 9:6, 12:17, 16:13, 20:14, 24:32.
- A: 5:6, 7:2, 9:5, 12:13, 16:12, 20:8, 24:18, 30:23, 36:18.
- B: 5:6, 7:2, 9:6, 12:11, 16:13, 20:8, 24:18, 30:23, 36:18.
  (A vs B differ only in 3/200 selected intervals; all aggregate metrics identical.)
- C: 5:5, 7:2, 9:4, 12:10, 16:10, 20:8, 24:17, 30:15, 36:7, 44:21, 52:27.

Stage-gate (issued>=0.50, L3+>=0.35, transport>=0.50, specificity>=0.85, reported
with upper bound 0.65):
- A/B: issued pass (0.525), spec pass (0.876), transport fail (0.476 < 0.50),
  L3+ fail (0.19 < 0.35) -> **FAIL**.
- C: issued pass (0.63), transport pass (0.500), spec pass (0.881), L3+ fail
  (0.245 < 0.35) -> **FAIL**.
- Verdict: honest negative per pre-specified stage-gate. Extended lengths and
  0.50 max-change monotone-improve issuance/transport/spec/L3+ counts, but
  L3+ rate stays far below 0.35 and A/B transport below 0.50. Budget 25 vs 40
  is nearly non-binding (A/B aggregates identical). No new frozen protocol
  candidate from this grid; TEST remains burned=0.

## Artifacts (this dir only)
- `run_config_diag.py` — SHA-256 `153b79c8414d92768f0e59f01e0f5e61e7af5e28771d409330efee480a1430f3`
- `results.json` — per-config metrics, stage-gate booleans, per-case compact rows,
  config/meta/SHA-256; SHA-256 `6183a9f49c22f50602e993749c915be0a898f6ef3197b8d33aa0842113b5cc75`
- `RUN_LOG.md` — this file.
