# RUN_LOG — arch5 WVS (TRAIN/val only, exploratory)

Date: 2026-12-27. Repo HEAD: `4f10607`. Python: `.venv/bin/python`.
Artifact dir: `artifacts/dev_bench_arch5_2026_12_27/` (only directory written;
no edits to `frozen/`, `.research/`, `beaconxai/explainer.py`, prior artifact
dirs; `PYTHONDONTWRITEBYTECODE=1` used). No official TEST split requested or
read (guarded TRAIN-only loader self-test PASS).

## Code / data versions

- `protocol.md` sha256 `b68a71e7d43b0869191df85c732908872fd03cf8c4c36429bc6e44a1f3ff1888`.
- `arch5_wrapper.py` sha256 `5d81637e702bc56e6885e49a9f2ee4699f2d5360462d5e9b81c2b5fe60748ca8`.
- `run_arch5.py` sha256 `a01197b578042eada0acf1fb8f6d906b4ad3054efda975509169cb97512f1b7f`.
- `analyze_wvs.py` sha256 `6139ae7cabcee9cbd618e78948fce857de9419a10df959ac6094f9f30653e511`.
- `verify_arch5.py` sha256 `62e8cf51f42a864f0d7e95b65ea76aa44a90121ada4e2ff8e451868a3b9cc13f`.
- `make_summary.py` sha256 `838ba74c712a465f844d5ff267d29dab715963888773c73cf64a40dcf3d8207b`.
- Data: existing aeon official TRAIN cache `/tmp/opencode/dev_bench_cache`
  (94 MB, as used by arch4); same 13 datasets/splits/seeds/model/card config.
- Frozen references (unchanged): `dev_bench_arch4_2026_12_26/report.json`,
  `dev_bench_2026_12_26/report.json`, `beaconxai/explainer.py` (hashes stored
  in `report.json["code_hashes"]`).

## Runs

1. Subset smoke (13:05, ~37 s):
   `PYTHONDONTWRITEBYTECODE=1 ../../.venv/bin/python run_arch5.py --datasets PowerCons,SyntheticControl --jobs 2 --out report_subset.json`
   Status OK; 0 outcome diffs vs arch4; WVS fields populated for all 66 issued
   cases, absent for 54 unissued; PowerCons 11/12, SyntheticControl 11/19
   (margin policy, identical arch4). Used to validate wrapper before full run.

2. Full 13-dataset bench + determinism (13:10–13:20, 549.1 s wall, jobs=4):
   `PYTHONDONTWRITEBYTECODE=1 ../../.venv/bin/python run_arch5.py --jobs 4 --determinism --out report.json`
   Status OK; 13/13 datasets; 1546 cases; 1074 issued; 472 unissued.
   Arch4 parity: 0 diffs on all outcome keys and model_calls (no extra calls).
   Determinism: PowerCons 0 diffs, SyntheticControl 0 diffs.
   Per-dataset issued/L3+/margin policy identical to arch4 (232/393 micro).

3. Analysis:
   `../../.venv/bin/python analyze_wvs.py report.json > analysis_stdout.json`
   Status OK; `margin_policy_matches_arch4=True`; writes `analysis.json`.

4. Verification:
   `../../.venv/bin/python verify_arch5.py | tee verify.log`
   Status OVERALL=PASS (all checks PASS; WVS invariants 0 bad; all-K issued
   13/13 for every score; unissued WVS availability 0/472).

5. Summary:
   `../../.venv/bin/python make_summary.py` -> `summary.md`.

## Key metrics (full 13 bench, val top-25%, K=393)

- Fixed margin (arch4 reference): micro 232/393 = 0.590; macro 0.603;
  all-K issued 13/13; crit2>=0.80 4/13. Baseline: micro 0.537, macro 0.518,
  all-K 12/13.
- `vote_sel`: micro 271/393 = 0.690 (+9.9 pp vs arch4; tie-random 0.673);
  macro 0.665 (+6.2 pp); all-K issued 13/13; crit2>=0.80 5/13.
- `vote_mean`: micro 0.641 (macro 0.606); `n_vote_ge4`: 0.639 (0.606);
  `vote_sel_frac`: 0.656 (0.638); `rank_combo_sel_margin`: 0.667 (0.647);
  other rank/lex combos 0.636–0.639 micro.
- Secondary: pooled AUC among issued margin 0.545 vs vote_sel 0.656
  (Δ=+0.111); within non-fallback issued (n=929) AUC 0.532 vs 0.606;
  Spearman(vote_sel, flip_count)=0.577 (<0.90 KILL).
- Availability: issued 1074/1074 WVS available/consistent; unissued 0/472
  available (all score fields None, policy -inf; 423 `no_working_interval`
  after search, 49 `pooled_donor_shortage`); none selected in top-K.

## Negative / uncomfortable findings kept

- Heterogeneous: 9/13 datasets improve, 1 tie, 3 degrade (Yoga 10/19 vs
  14/19, GunPointAgeSpan 2/9 vs 4/9, DistalPhalanx 34/38 vs 35/38).
- Dataset-level bootstrap macro diff vote_sel - margin: +6.2 pp, 95% CI
  [-2.2, +14.4] pp (includes 0; exploratory).
- Tie-heavy raw vote_sel; tie-random micro 0.673 (still +8.2 pp).
- Fallback cards have constant vote_sel=2/2 (wpn=2); raw vote_sel ranks all
  non-fallback cards above fallback cards. Post-hoc: nonfallback-flag-only
  micro 0.613, nonfallback-then-margin 0.608, nonfallback-then-vote_sel 0.690;
  part of TwoPatterns/SharePrice gain is panel-type ordering, not vote
  magnitude.
- GO rule from `.research/IDEAS_v5.md` dev arm fails: micro 0.690 / macro
  0.665 < 0.78; +9.9/+6.2 pp < +15 pp; HARTH val not run in this artifact.
  KILL flags not triggered, but no GO; no TEST opened.

## Artifacts

`protocol.md`, `arch5_wrapper.py`, `run_arch5.py`, `analyze_wvs.py`,
`verify_arch5.py`, `make_summary.py`, `report_subset.json`, `report.json`,
`analysis.json`, `analysis_subset.json`, `analysis_stdout.json`, `summary.md`,
`run.log`, `run_subset.log`, `verify.log`, `RUN_LOG.md`.
