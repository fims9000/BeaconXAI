# Calibrated-specificity BEACON cards protocol (19 Dec 2026)

Motivation: the original binary "any of 10 random masks flips -> non-specific"
gate is sample-size dependent; increasing to 30 or 100 zero-tolerance draws
collapses cards (e.g., ElectricDevices local strong candidates 78 -> 4) and
conflates Monte Carlo sample size with specificity. This tests a calibrated
alternative: a candidate is specific when its estimated random-mask flip rate
is at most **0.10** over **N=100** geometry-matched controls, while wrong-class
donors still must not flip. Only official TRAIN ElectricDevices; official TEST
is never loaded. Post-hoc exploratory, not confirmatory.

Setup:
- same 5 stratified 70/30 TRAIN splits (`seeds=20261219…20261223`), 12
  validation cases/split, `current12:ExtraTrees`, target `B` = second-highest
  predicted alternative, 2 working + 2 held-out target donors, 10 bins,
  175 masks, taper 2;
- for every working-success mask evaluate: held-out transport, wrong-class
  donors, minimality, seam q99/range, noise (5 seeds), delay unchanged/
  equivariant, and **100 random non-overlapping interval masks** preserving
  candidate interval count/lengths for final specificity (`seed+vpos`) and a
  disjoint 100 for working-only ranking specificity (`seed+vpos+7000`);
  bin-grid controls are also recorded for reference;
- calibrated specificity: `wrong_any == false` and
  `random_flip_rate <= 0.10` (flip count among evaluated controls; artists with
  fewer controls use actual tested count); calibrated strong_except_delay =
  transport and minimal and seam and noise and calibrated specificity;
  `strong_with_delay` adds delay_unchanged;
- selectors: `first_fit` (same first by size/lex among working-success) and
  `ranked_cal` using working-only calibrated specificity ranking, seam-
  working, minimal, noise ranking count, margin, -mask_size,
  -total_changed_samples; oracle over all candidates;
- primary endpoint: calibrated strong_except_delay rate for `ranked_cal` vs
  `first_fit` and vs the zero-tolerance 100-draw sensitivity (`random flips
  == 0`). Report issued/strong counts, candidate tiers, statuses, delay modes,
  gain/loss and paired bootstrap 95% CI (2000 pair resamples, seed 20261219).
  If positive on development splits, replication/other datasets must be
  tested separately before claims.

Output: `artifacts/card_calibrated_specificity_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --out artifacts/card_calibrated_specificity_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
