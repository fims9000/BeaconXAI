# RUN_LOG — donor-consensus mask selection diagnostic (fold 9 only)

**Status:** EXPLORATORY fold-9 diagnostic; NOT confirmatory. Fold 10 untouched
(no fold-10 metadata/signal read or listed). No frozen artifact / `.research`
edit; `beaconxai/explainer.py` unmodified (sha256 `bd6b936e...`); no commit;
no aeon. Writes confined to `artifacts/ptbxl_donorrobust_diag_2026_12_26/`.

## Code / inputs

- Wrapper: `donor_consensus_explainer.py`
  (sha256 `de8378324d91be475269baf0ddceb79088a91db39bcfc2fe9c2b5707491b12fe`),
  subclass of frozen `BeaconExplainer`; does not modify library code.
- Runner: `run_donorrobust_diag.py`
  (sha256 `da467a53b2b8fb8534e7c94cb17700081c65b9f306ee5c7140f5bdeccf482690`).
- Data/model: cached `/tmp/opencode/ptbxl`, frozen folds-1-9 arms
  (`artifacts/external_ptbxl_2026_12_26/frozen_arms.json`), frozen
  `extra_trees_current12` model (sha256 `b44cf1fc...`), same 200 fold-9 val
  windows, target = 1-pred, seed 2026122606+ci, lengths 5..300, budget 25,
  n_random 100. All model/val SHA guards from the standard diagnostic reused.

## Selection rule (gate-blind donor consensus)

- Candidate pool identical to standard `working_success`: masks flipping BOTH
  standard working donors pool[0], pool[1].
- Fixed consensus subset W = [pool[0], pool[1]] + pool[4 : 4+(K-2)] (target
  class only), explicitly disjoint from held-out transport donors pool[2:4].
- Score(mask) = count of W donors for which spliced window predicts target
  (working-donor flips only; no margins, gate outcomes, random controls,
  noise, seam, delay or other post-edit stats).
- Select max score; tie by geometry only: shortest total length, then
  lexicographic interval tuple.
- Selected mask alone audited by unchanged standard `_audit_selected`
  gate code; issued/L3+/failure semantics identical to standard.

## Commands

Primary (K=8):
```
.venv/bin/python artifacts/ptbxl_donorrobust_diag_2026_12_26/run_donorrobust_diag.py \
  --workers 6 --time-cap-s 1800
```

K sensitivity (same final wrapper, K=20/50; saved read-only copy):
```
.venv/bin/python artifacts/ptbxl_donorrobust_diag_2026_12_26/run_donorrobust_diag.py \
  --workers 4 --configs donor_consensus_k20,donor_consensus_k50 \
  --out-dir /tmp/opencode/k2050
```
(K=20 with 6 workers hit a memory-related broken process pool; fixed by
chunking consensus eval in chunks of 256 masks, then reran with 4 workers.
K=8 was fully rerun after the chunking edit; primary report hashes match.)

## Fold-9 results (200 cases, issued=145)

| metric | baseline standard_ranked_cal | donor_consensus K=8 | K=20 (sens.) | K=50 (sens.) |
|---|---|---|---|---|
| issued | 145/200 (0.725) | 145/200 (0.725) | 145/200 | 145/200 |
| L3+ | 30/200 (0.15) | 38/200 (0.19) | 35/200 (0.175) | 32/200 (0.16) |
| L4+ | 24 | 15 | 12 | 11 |
| L5+ | 6 | 6 | 3 | 4 |
| transport among issued | 39/145 (0.269) | 50/145 (0.345) | 63/145 (0.434) | 67/145 (0.462) |
| specificity among issued | 126/145 (0.869) | 104/145 (0.717) | 85/145 (0.586) | 76/145 (0.524) |
| mask length median (issued) | 160 (mean 152.5) | see report | — | — |
| wall seconds | 58.2 | 54.3 | 102.6 | 209.8 |

K=8 failure reasons: `transport_failed` 95, `no_working_interval` 55,
`noise_failed` 23, `non_specific` 12, `delay_failed` 9, `full_verified` 6.
Mask lengths (issued): 5:33, 7:8, 9:1, 12:1, 20:1, 24:1, 50:4, 80:9,
110:8, 160:15, 220:27, 300:37.

## Verdict

Hypothesis partially supported: donor-consensus selection raises transport
among issued 0.269 -> 0.345 (K=8) and 0.434-0.462 (K=20/50), and L3+ 30 -> 38
at K=8. But specificity falls sharply (0.869 -> 0.717 at K=8; 0.586/0.524 at
K=20/50), L4+ drops, and neither recommended bar is met (transport < 0.65,
L3+ < 0.30). No new frozen protocol recommended from this gate-blind
consensus rule alone; negative/partial result retained.
Artifacts: `report_donorrobust_diag.json`, `REPORT_DONORROBUST_DIAG.md`,
`cases_donorrobust_diag.json.gz`, `run_stdout.log`, `RUN_META.json`,
`sensitivity_k20_k50_report.json`, `sensitivity_k20_k50_stdout.log`.
