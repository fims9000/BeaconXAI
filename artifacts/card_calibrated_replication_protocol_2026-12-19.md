# Calibrated-specificity BEACON cards replication protocol (19 Dec 2026)

Development on ElectricDevices main splits (`seeds=20261219…20261223`) gave:
calibrated `ranked_cal` 2/60 vs `first_fit` 1/60 strong_except_delay (+1,
0 lost), oracle 3/60, while zero-tolerance 100-draw gave 0/60. This protocol
freezes the calibrated method and tests it on two independent internal split
sets with only official TRAIN arrays; official TEST is never loaded.
Exploratory, not confirmatory.

Same method exactly as
`card_calibrated_specificity_protocol_2026-12-19.md`:
- `current12:ExtraTrees`, 12 validation cases/split, 10 bins, 175 masks,
  taper 2, standard 2 working + 2 held-out target donors, target `B` =
  second-highest alternative;
- full audit with transport, wrong-class zero-flip, minimality, seam q99/
  range, noise (5 seeds), delay unchanged/equivariant, and 100 random
  geometry-matched interval masks for final and 100 disjoint-seed masks for
  working ranking specificity; calibrated specificity = wrong-class clear and
  random-flip rate <= 0.10; other gates unchanged;
- selectors `first_fit`, `ranked_cal`, local oracle; primary endpoint:
  `ranked_cal` vs `first_fit` calibrated strong_except_delay across 60 pairs.
  Report zero-100 sensitivity, statuses, candidate tiers, delay,
  gained/lost and paired bootstrap 95% CI (2000 pair resamples, seed
  20261219).

Replication sets:
1. ElectricDevices official TRAIN, new split seeds `20261224…20261228`
   (`dataset=electric_devices_replication`);
2. PhalangesOutlinesCorrect official TRAIN, seeds `20261239…20261243`
   (`dataset=phalanges_outlines_correct`).

Outputs:
`artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json`
and `.../phalanges_outlines_correct.json`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --dataset electric_devices_replication --aeon-name ElectricDevices \
  --protocol artifacts/card_calibrated_replication_protocol_2026-12-19.md \
  --seeds 20261224 20261225 20261226 20261227 20261228 \
  --out artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json \
  --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_calibrated.py \
  --dataset phalanges_outlines_correct --aeon-name PhalangesOutlinesCorrect \
  --protocol artifacts/card_calibrated_replication_protocol_2026-12-19.md \
  --seeds 20261239 20261240 20261241 20261242 20261243 \
  --out artifacts/card_calibrated_specificity_2026_12_19/phalanges_outlines_correct.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
