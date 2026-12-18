# ElectricDevices boundary-refinement internal replication protocol (19 Dec 2026)

The boundary-refinement experiment on split seeds `20261219…20261223` was
exploratory and found `refined_ranked` 4/60 vs `original_ranked` 3/60
`strong_except_delay` (gain on one pair; local oracle 5/60). This protocol
tests the frozen procedure on **new internal 70/30 stratified splits of the
official TRAIN array** with seeds `20261224…20261228`. Official TEST is never
loaded. This is an internal split-seed replication on the same dataset, not a
fresh-data or confirmatory test.

Fixed procedure:
- same `current12:ExtraTrees` model (`random_state=20261219`), 12 validation
  cases/split rule, target `B` = second-highest predicted alternative, 2
  working + 2 held-out target donors, 175 masks, taper 2;
- run the full baseline all-175-mask audit on each new split to determine
  baseline issued pairs and their `first_fit` / `ranked` masks;
- for every baseline issued pair, apply the frozen local boundary refinement
  (single-interval start/end shifts -2..+2, min length 4, non-overlap, all
  channels), filter by both fixed working donors, then run the same full
  audit: held-out transport, wrong-class + 10 random k-bin controls,
  minimality, seam q99/range, noise and delay unchanged/equivariant. Original
  masks are re-audited and must reproduce baseline gates;
- selectors: `original_first_fit`, `original_ranked`, `refined_first_fit`
  (smallest mask_size/total_changed_samples/intervals), `refined_ranked`
  (frozen key: working specificity, seam, minimality, linking noise count,
  working margin, -mask_size, -total_changed_samples), `local_oracle`.
- Primary comparison: `refined_ranked` vs `original_ranked`
  `strong_except_delay` across 60 pairs; report counts, gained/lost pair
  details, paired bootstrap 95% CI (2000 resamples, seed 20261219), status
  funnel, candidate tiers, local oracle and delay modes.

Output: `artifacts/card_boundary_replication_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_replication.py \
  --out artifacts/card_boundary_replication_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
