# Third external TRAIN-only validation of boundary refinement: Phalanges (19 Dec 2026)

After two fresh external datasets (OSULeaf, PPAG) produced 0/60 strong cards
and 0 local oracle strong pairs at every endpoint, a third fresh dataset is
tested with the same frozen procedure. This is a sequential external check;
report all three datasets together and treat any result as exploratory, not
confirmatory.

Dataset: UCR `PhalangesOutlinesCorrect` official TRAIN only (1800 windows,
1 channel, length 80, 2 classes, class sizes 628/1172). It does not appear in
previous BEACON-XAI experiments in this repository. Official TEST is never
loaded by the script. It was selected because its large TRAIN gives more donor
headroom than PPAG/OSULeaf and because with two classes there are no
wrong-class donor groups; a quick single-split `current12:ExtraTrees` check
gave accuracy ~0.79, BA ~0.74. No card-audit results or TEST labels were used
to choose it.

Evaluation is identical to the OSULeaf/PPAG protocol with **new seeds
`20261239…20261243`**:
- 5 stratified 70/30 TRAIN splits, `current12:ExtraTrees` (300 trees,
  `max_features="sqrt"`, `min_samples_leaf=1`, `random_state=20261219`), 12
  validation cases/split, target `B` = second-highest alternative, 2 working
  + 2 held-out donors, 10 bins, 175 masks, taper 2;
- baseline all-175-mask audit per split to obtain issued pairs and baseline
  `first_fit` / `ranked` masks;
- frozen local boundary refinement around those masks (single-interval
  start/end shifts −2…+2, length ≥4, non-overlap, working donors must flip),
  full audit with held-out transport, specificity under both baseline k-bin
  and interval-length controls, minimality, seam q99/range, noise, delay
  unchanged/equivariant;
- endpoints `strong_bin`, `strong_interval`, `strong_robust` (both controls),
  plus delay variants; selectors `original_first_fit`, `original_ranked`,
  `refined_first_fit`, `refined_ranked_bin`, `refined_ranked_interval`,
  `refined_ranked_robust`, local oracles;
- **primary endpoint:** `refined_ranked_robust` vs `original_ranked` on
  `strong_robust` across 60 pairs; report gained/lost pairs, paired bootstrap
  95% CI (2000 resamples, seed 20261219), endpoint summaries, oracles,
  candidate tiers and delay.

Output: `artifacts/card_boundary_external_phalanges_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_external.py \
  --dataset phalanges_outlines_correct \
  --aeon-name PhalangesOutlinesCorrect \
  --protocol artifacts/card_boundary_external_phalanges_protocol_2026-12-19.md \
  --seeds 20261239 20261240 20261241 20261242 20261243 \
  --out artifacts/card_boundary_external_phalanges_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
