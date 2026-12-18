# Executable counterfactual card pack protocol — ElectricDevices (18 Dec 2026)

Product-prototype continuation on a **harder, larger fresh dataset**. Only
the official TRAIN array of UCR **ElectricDevices** is read from the local
cache (`ElectricDevices_TRAIN.ts`); **official TEST is never loaded**.
ElectricDevices was not used in the BEACON-R/class-description series.

Dataset: 8926 official TRAIN windows, 1 channel, length 96, 7 classes
(device groups). Fixed setup identical to the Cricket card-pack protocol:

- split: official TRAIN 70/30 stratified, `seed=20261219`;
- model: ExtraTrees (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`) on the existing 12
  statistical window features;
- intervention operator: 10 equal time bins, all channels, taper 2, masks of
  1–3 bins (175 masks), changed-fraction cap 0.35, raw-window donor
  replacement, TRAIN-only donors (nearest predicted-target-class training
  examples; 2 working + 2 held-out);
- deterministic scan over validation cases in index order and candidate target
  classes in descending predicted probability (excluding predicted A),
  collecting the first `full_verified` (working + both held-out flip), first
  `transport_failed` (working flips, held-out fails), and first `refusal`
  (no mask flips both working donors);
- same minimality, specificity controls, seam/range checks, noise/delay
  stability, channel deltas, cost and replay checks as the Cricket protocol.

This is a demonstration, not a confirmatory accuracy evaluation; no
adaptation is built. Output:
`artifacts/counterfactual_card_pack_electric_devices_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/build_counterfactual_card_pack.py \
  --dataset electric_devices \
  --out artifacts/counterfactual_card_pack_electric_devices_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
python scripts/replay_counterfactual_card.py \
  artifacts/counterfactual_card_pack_electric_devices_2026_12_18/cards/full_verified/card.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
