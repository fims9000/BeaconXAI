# Stabilized specificity-control re-audit of boundary refinement (19 Dec 2026)

Motivation: on ElectricDevices the boundary-refinement signal depended on the
10-draw random specificity control family (bin vs interval); `strong_with_delay`
and external validation also remained weak. This protocol stabilizes the
specificity control by increasing the number of random masks from 10 to 30
and evaluating both families simultaneously on the already saved local
candidate pools. Only official TRAIN arrays; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

Scope and data:
- Re-audit the saved local candidate pools of:
  1. ElectricDevices main splits (`seeds=20261219…20261223`),
  2. ElectricDevices internal replication splits (`seeds=20261224…20261228`),
  3. PhalangesOutlinesCorrect external TRAIN splits (`seeds=20261239…20261243`);
- OSULeaf and PPAG already had 0 local oracle strong candidates under both
  10-draw controls separately; since 30-draw pass is a subset of the first
  10 draws with the same RNG seed/order, their oracle remains 0 by nesting
  (they are not re-run);
- model, splits, donors, candidate interval masks, transport, minimality,
  seam, noise, wrong-class flips and delay flags are taken/reconstructed
  exactly as in the corresponding boundary reports; only specificity random
  controls are re-evaluated.

Stabilized controls:
- for each candidate with k intervals, draw random masks with the same RNG
  seeds as before but **30 attempts/draws** (final `seed+vpos`, ranking
  `seed+vpos+7000`; first 10 draws are nested in the original 10-draw
  controls);
- two families:
  - bin control: k random bins from the same 10-bin grid;
  - interval control: random non-overlapping intervals preserving number and
    exact lengths of the candidate;
- define `specificity_bin30`, `specificity_interval30`,
  `specificity_dual30` (both families pass); working-only ranking analogs
  `specificity_ranking_*30` for selector construction.

Endpoints: `strong_bin30`, `strong_interval30`, `strong_dual30` (same
transport/minimality/seam/noise gates plus corresponding specificity), and
`strong_*_with_delay` using unchanged-mask delay; `strong_with_delay` for
each endpoint requires strong endpoint + delay unchanged.

Selectors: `original_first_fit`, `original_ranked` (baseline selected masks),
`refined_first_fit` (smallest mask size/total length/intervals),
`refined_ranked_bin30`, `refined_ranked_interval30`,
`refined_ranked_dual30` (baseline working key with corresponding ranking
specificity), and local oracles. **Primary endpoint (pre-specified):**
`refined_ranked_interval30` vs `original_ranked` on `strong_interval30`
(the interval control is geometry-faithful for arbitrary-length refined
intervals and 30 draws reduce Monte Carlo variance). Secondary: bin30,
dual30, all selectors, per-split counts, local oracles, candidate tiers and
delay. Report gained/lost pairs and paired bootstrap 95% CI (2000 resamples,
seed 20261219). Because baseline masks in the saved pools were originally
selected under 10-draw bin protocol, this is a re-audit stability check, not
a full rerun of baseline mask selection under 30 draws.

Outputs: `artifacts/card_boundary_stabilized_2026_12_19/<dataset>.json`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_stabilized.py \
  --dataset electric_devices_main \
  --aeon-name ElectricDevices \
  --report artifacts/card_boundary_refinement_2026_12_18/report.json \
  --out artifacts/card_boundary_stabilized_2026_12_19/electric_devices_main.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
