# Local-multiscale model cards: replication protocol (19 Dec 2026)

Development on ElectricDevices main splits (`seeds=20261219…23`) for
`local_multiscale:ExtraTrees` under the frozen calibrated-specificity protocol
(N=100, random flip rate <=0.10) gave: `first_fit` 0/60, `ranked_cal` 1/60
strong_except_delay and **1/60 strong_with_delay** — the first nonzero
delay-robust selector card in this project (`seed=20261219, pos=676`), while
oracle also 1/60. This protocol freezes the method and tests replication on
new internal splits and a fresh TRAIN dataset, with between-pair donor/model
protocol identical to `card_local_multiscale_protocol_2026-12-19.md`.

Only official TRAIN arrays; official TEST is never loaded.
Exploratory, not confirmatory.

Replication sets:
1. ElectricDevices official TRAIN, new split seeds `20261224…20261228`
   (60 pairs);
2. PhalangesOutlinesCorrect official TRAIN, seeds `20261239…20261243`
   (60 pairs, fresh dataset with headroom under earlier criteria).

Frozen method: `local_multiscale:ExtraTrees` (multiscale local features
segment_counts=(2,4,8), min_segment_length=8; ExtraTrees 300 trees,
max_features="sqrt", min_samples_leaf=1, class_weight="balanced",
random_state=20261219); splits rule 12 cases/split; target second-highest
alternative; standard 2 working + 2 held-out donors; 175 masks; full audit
with transport, wrong-class zero-flip, minimality, seam q99/range, noise,
delay unchanged/equivariant, and 100 random geometry-matched interval masks
for final and disjoint 100 for ranking; calibrated specificity wrong-class
clear & random flip rate <=0.10; selectors `first_fit`, `ranked_cal`, oracle.

Primary endpoint: `ranked_cal` calibrated strong_except_delay across 60 pairs
per dataset; secondary `strong_with_delay`, `first_fit`, oracle, statuses,
candidate tiers, gained/lost and paired bootstrap 95% CI (2000 resamples,
seed 20261219). Outputs:
`artifacts/card_local_multiscale_2026_12_19/electric_devices_replication.json`
and `.../phalanges_outlines_correct.json`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_calibrated.py \
  --model-kind local_multiscale_et \
  --dataset electric_devices_replication --aeon-name ElectricDevices \
  --protocol artifacts/card_local_multiscale_replication_protocol_2026-12-19.md \
  --seeds 20261224 20261225 20261226 20261227 20261228 \
  --out artifacts/card_local_multiscale_2026_12_19/electric_devices_replication \
  --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_calibrated.py \
  --model-kind local_multiscale_et \
  --dataset phalanges_outlines_correct --aeon-name PhalangesOutlinesCorrect \
  --protocol artifacts/card_local_multiscale_replication_protocol_2026-12-19.md \
  --seeds 20261239 20261240 20261241 20261242 20261243 \
  --out artifacts/card_local_multiscale_2026_12_19/phalanges_outlines_correct \
  --aeon-cache /tmp/opencode/aeon_cache
```
