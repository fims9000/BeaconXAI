# Executable counterfactual card pack protocol (18 Dec 2026)

Product-prototype continuation of the Epilepsy demo. This is a demonstration
on official TRAIN only; **official TEST arrays are NEVER loaded**. Dataset:
**Cricket** (UEA; 108 official TRAIN windows, 6 channels, length 1197,
12 classes), which was not used in the BEACON-R/class-description series.
Only `Cricket_TRAIN.ts` is read from the local cache.

Fixed setup:

- split: official TRAIN 70/30 stratified, `seed=20261219`;
- model: ExtraTrees (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`) on the existing 12
  statistical window features per channel;
- intervention operator: 10 equal bins, all channels, taper 2, masks of 1–3
  bins (175 masks), changed fraction cap 0.35, donor replacement on raw
  windows; donor bank from TRAIN only (nearest predicted-target-class
  training examples; 2 working + 2 held-out donors);
- deterministic scan over validation cases (index order) and candidate target
  classes (descending predicted probability, excluding predicted A). For each
  pair, search all masks on two working donors. Collect the first pair of each
  type:
  1. `full_verified`: working mask exists and both held-out donors flip;
  2. `transport_failed`: working mask exists but held-out transport fails;
  3. `refusal`: no mask flips both working donors.
- For success cards perform the same checks as the Epilepsy prototype:
  minimality by single-interval deletion on working donors; negative controls
  (wrong-class donors, 10 random same-size masks); seam jumps vs TRAIN q99;
  range check; source-noise stability (0.1 train std, 5 seeds); 10% edge-fill
  delay with unchanged mask; raw-unit channel deltas; model-window cost;
  replayable JSON and overview figure.
- For the refusal card record the counts of masks flipping donor 0/1 and both,
  the best target probability on each working donor, and cost.

This is not a confirmatory evaluation and does not claim accuracy
improvement, causality or physical plausibility. Output:
`artifacts/counterfactual_card_pack_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/build_counterfactual_card_pack.py \
  --out artifacts/counterfactual_card_pack_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
python scripts/replay_counterfactual_card.py \
  artifacts/counterfactual_card_pack_2026_12_18/cards/full_verified/card.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
