# Motif-interval counterfactual cards protocol (19 Dec 2026)

Motivation: fixed 10-bin masks have coarse boundaries and global-feature
models showed low positional specificity. This tests a new card operator:
**single contiguous motif-scale intervals with sample-level boundaries**,
chosen from a pre-specified family of event lengths, audited under the frozen
calibrated-specificity protocol (N=100, random flip rate <=0.10).

Only official TRAIN ElectricDevices; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

Method:
- model: `current12:ExtraTrees` (same as base audit), same 5 splits
  (`seeds=20261219…23`), 12 validation cases/split, target `B` second-highest
  alternative, 2 working + 2 held-out target donors;
- candidate masks: all single intervals `[a,a+L)` with lengths
  `L ∈ {5, 7, 9, 12, 16, 20, 24}` samples and all valid starts (586 masks per
  pair; taper 2; cap within 35%: max 24%);
- evaluate all candidate intervals on both working donors; keep those
  flipping both to target; rank working-success candidates by minimum target
  margin across the two working donors and keep a fixed budget of **top 25**
  per pair (all if fewer); minimality for a single interval is True;
- full audit of the 25 audited candidates: held-out transport, wrong-class
  zero-flip, seam q99/range, noise (5 seeds), delay unchanged/equivariant,
  and 100 random same-length interval controls for final specificity plus 100
  disjoint controls for working ranking specificity; calibrated specificity =
  wrong-class clear and random flip rate <=0.10; calibrated strong_except_delay
  = transport & seam & noise & calibrated specificity;
- selectors: `first_fit` (smallest length, then start among audited
  candidates) and `ranked_cal` (working calibrated ranking specificity,
  seam-working, noise ranking count, margin, shorter length); oracle over the
  25 audited candidates;
- primary endpoint: `ranked_cal` calibrated strong_except_delay vs baseline
  current12 calibrated main reference (2/60 ranked, 1/60 first_fit, 3/60
  oracle); also report `strong_with_delay`, issued coverage, candidate tiers,
  statuses, paired bootstrap 95% CI (2000 resamples, seed 20261219).
  Validate on replication/other data only if positive.

Output: `artifacts/card_motif_intervals_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_motif_intervals.py \
  --out artifacts/card_motif_intervals_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
