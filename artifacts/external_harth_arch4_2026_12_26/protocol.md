# HARTH TRAIN/val preflight: arch4 working-panel voting (exploratory, NOT confirmatory)

Date: 2026-12-27. Artifact dir: `artifacts/external_harth_arch4_2026_12_26/`.
Writes ONLY inside this artifact dir; no commit; no edits to other artifacts,
`beaconxai/explainer.py`, `frozen/`, `.research/`; TEST subjects S012, S024,
S025, S026 and windows.npz are never downloaded/opened/parsed; no TEST run.

## Fixed base (identical to `external_harth_2026_12_26` preflight)

- Same HARTH allowed-subject cache (18 per-subject continuous Parquet files,
  SHA-256 verified against `preflight_manifest.json`), same split manifest,
  same window builder (`harth_windows.py`: T=100, non-overlapping rows,
  per-window per-channel z-score), same arm caps/seeds/sampling
  (fit 800/class seed 2026122701, donor 200/class seed 2026122702,
  val 100/class seed 2026122703), same donor codes = subject numbers
  (`S008,S009,S013,S028`), same val cases (200; subjects `S017,S022`).
- Same model `extra_trees_current12` refit on the same fit pool; verified
  against the baseline frozen model pkl predictions; model predictions,
  probabilities, margins and per-case metadata verified against
  `external_harth_2026_12_26/preflight_results.json`.
- Same BeaconConfig config, case seed `2026122706 + ci`, target rule
  `target = 1 - pred`, pooled transport gate `pooled_transport_m8_k4_v2`
  (m=8, k=4), fixed margin policy top25, and summary/gate formulas.
- Baseline reference: `external_harth_2026_12_26/report.json` and
  `preflight_results.json` (acc 0.98, issued 38/200, L3+^pool 19/200=9.5%,
  transport 23/38, specificity 33/38, policy top25 19/50).

## Architecture (exact copy of `dev_bench_arch4_2026_12_26/arch4_wrapper.py` logic)

- Variant A working-panel voting: working panel = 6 nearest target-class
  donor windows `pool[:6]`; working-success iff candidate mask flips >= 3/6
  working donors. Other gates (margins, specificity random controls, noise,
  delay, seam) use the same working panel (seam working check first two panel
  donors).
- Disjoint held-out panels: seam/delay held-out donors `pool[6:8]`; pooled
  transport m=8, k=4 on the first 8 eligible target donors disjoint from the
  working panel (`pool[6:14]`) via unchanged `select_pooled_heldout`.
- Deterministic fallback: if eligible target-donor pool < 6 + 8 = 14 OR
  distinct donor records in pool < 2, that card uses the baseline rule
  (2 working donors `pool[:2]` with 2/2 required, held-out `pool[2:4]`,
  pooled transport m=8,k=4 on `pool[2:10]`). Fallback is decided per card
  before search from `_donor_indices(target, x)` only; no threshold tuning.
- Shortage exception on sufficient support is an error, not a fallback.

## Verification (pre-registered)

- Model/pool/case alignment vs preflight artifacts (above) must match.
- Fallback predicate: every `fallback_used` case has pool < 14 or distinct
  records < 2; every non-fallback case has pool >= 14 and distinct >= 2;
  fallback cases must match baseline case outcomes exactly (issued/gates/
  failure_reason/intervals/flip counts/pooled donor codes/level).
- Panels: issued non-fallback cases use work=pool[:6], held=pool[6:8],
  pooled=select_pooled_heldout(pool, work, donor_codes, 8) disjoint from work,
  >=2 distinct donor subjects; fallback cases use baseline panels.
- Determinism rerun on selected issued/unissued/(fallback) val cases.
- Guard self-test: cache/manifest checks reject TEST subject/windows.npz
  access; no TEST files touched.

## Metrics / gate (no-burn, pre-registered, no threshold tuning)

- Report val accuracy, issued count/fraction, L3+^pool, transport among
  issued, specificity among issued, fixed margin policy top25 (K=50) and
  secondary L4+/L5+, failure reasons, fallback counts.
- No-burn gate PASS iff all: val acc >= 0.75; L3+^pool >= 0.35;
  transport among issued >= 0.50; specificity among issued >= 0.85;
  issued >= 20 AND issued fraction >= 0.50 (>=100/200).
- Exploratory TRAIN/val only. If the gate passes, note readiness for a new
  frozen HARTH protocol/TEST; do not freeze or open TEST here.
