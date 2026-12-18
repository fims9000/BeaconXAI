# Second external TRAIN-only validation of boundary refinement: PPAG (19 Dec 2026)

First external dataset OSULeaf (see
`card_boundary_external_protocol_2026-12-19.md`) gave 0/60 strong cards at
all endpoints and 0 local oracle pairs: only 23/1099 local candidates passed
seam q99 and 39/1099 passed noise, so that dataset had no headroom for testing
refinement. This is a second **fresh dataset** validation with the same frozen
procedure and two-control design, chosen for a non-degenerate setting.

Dataset: UCR `ProximalPhalanxOutlineAgeGroup` official TRAIN only (400
windows, 1 channel, length 80, 3 classes, class sizes 72/139/189). It does
not appear in previous
BEACON-XAI experiments in this repository. The script never loads official
TEST. Dataset choice used only TRAIN shape/class balance and a quick
single-split `current12:ExtraTrees` accuracy/BA check (~0.84/0.80), not any
card-audit result or TEST data.

Pre-specified evaluation is identical to the OSULeaf protocol except dataset
and **new split seeds `20261234…20261238`**:
- 5 stratified 70/30 TRAIN splits, `current12:ExtraTrees` (300 trees,
  `max_features="sqrt"`, `min_samples_leaf=1`, `random_state=20261219`), 12
  validation cases/split, target `B` = second-highest alternative, 2 working
  + 2 held-out donors, 10 bins, 175 masks, taper 2;
- baseline all-175-mask audit on each split (bin-control protocol) to get
  baseline issued pairs and their `first_fit` / `ranked` masks;
- frozen local boundary refinement (single-interval start/end shifts −2…+2
  samples, min length 4, non-overlap, working donors must flip), full audit
  with held-out transport, wrong-class donors, minimality, seam q99/range,
  noise, delay unchanged/equivariant, and both specificity controls:
  baseline k-bin random masks and random non-overlapping intervals preserving
  candidate number/lengths;
- endpoints `strong_bin`, `strong_interval`, `strong_robust` (both controls),
  plus `strong_*_with_delay`; selectors `original_first_fit`,
  `original_ranked`, `refined_first_fit`, `refined_ranked_bin`,
  `refined_ranked_interval`, `refined_ranked_robust`, local oracles;
- **primary endpoint:** `refined_ranked_robust` vs `original_ranked` on
  `strong_robust` over 60 pairs; report gained/lost pairs, paired bootstrap
  95% CI (2000 resamples, seed 20261219), per-endpoint summaries, oracles,
  candidate tiers and delay.

Output: `artifacts/card_boundary_external_ppag_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_external.py \
  --dataset proximal_phalanx_outline_age_group \
  --aeon-name ProximalPhalanxOutlineAgeGroup \
  --protocol artifacts/card_boundary_external_ppag_protocol_2026-12-19.md \
  --seeds 20261234 20261235 20261236 20261237 20261238 \
  --out artifacts/card_boundary_external_ppag_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
