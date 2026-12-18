# External TRAIN-only validation of calibrated-specificity cards (19 Dec 2026)

Development on ElectricDevices and PhalangesOutlinesCorrect gave a partial
positive signal for calibrated specificity (N=100 random interval masks,
random flip rate <=0.10; `ranked_cal` 5/180 strong vs zero-tolerance 0/180).
This protocol tests the frozen method on two fresh datasets, using only
official TRAIN arrays; official TEST is never loaded by the script.

Fresh datasets (not used in previous BEACON-XAI experiments in this repo):
1. `ProximalPhalanxOutlineCorrect` (UCR, 600 TRAIN, 2 classes, length 80;
   class counts 194/406), split seeds `20261244…20261248`;
2. `RefrigerationDevices` (UCR, 375 TRAIN, 3 classes, length 720, class counts
   125/125/125), split seeds `20261249…20261253`.
Dataset choice used only TRAIN shape/class balance; no TEST or card-audit
result was inspected before fixing this protocol.

Frozen method identical to `card_calibrated_specificity_protocol_2026-12-19.md`:
- `current12:ExtraTrees` (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`), 5 stratified 70/30 TRAIN
  splits, 12 validation cases/split, target `B` = second-highest predicted
  alternative, 2 working + 2 held-out target donors, 10 bins, 175 masks;
- full audit: held-out transport, wrong-class zero-flip, minimality, seam
  q99/range, noise (5 seeds), delay unchanged/equivariant, and 100 random
  geometry-matched interval controls for final specificity plus 100 disjoint
  for ranking specificity;
- calibrated specificity = wrong-class clear and random flip rate <= 0.10;
  calibrated strong_except_delay = transport & minimal & seam & noise &
  calibrated specificity; `strong_with_delay` adds delay unchanged;
- selectors `first_fit`, `ranked_cal`, local oracle; report zero-tolerance
  100-draw sensitivity, statuses, candidate tiers, delay, paired bootstrap
  95% CI (2000 pair resamples, seed 20261219). Primary endpoint:
  `ranked_cal` calibrated strong_except_delay vs `first_fit` across 60 pairs
  per dataset, plus pooled across both fresh datasets.

Outputs:
`artifacts/card_calibrated_specificity_2026_12_19/proximal_phalanx_outline_correct.json`
and `.../refrigeration_devices.json`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --dataset proximal_phalanx_outline_correct \
  --aeon-name ProximalPhalanxOutlineCorrect \
  --protocol artifacts/card_calibrated_external_protocol_2026-12-19.md \
  --seeds 20261244 20261245 20261246 20261247 20261248 \
  --out artifacts/card_calibrated_specificity_2026_12_19/proximal_phalanx_outline_correct.json \
  --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_calibrated.py \
  --dataset refrigeration_devices \
  --aeon-name RefrigerationDevices \
  --protocol artifacts/card_calibrated_external_protocol_2026-12-19.md \
  --seeds 20261249 20261250 20261251 20261252 20261253 \
  --out artifacts/card_calibrated_specificity_2026_12_19/refrigeration_devices.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
