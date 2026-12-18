# Motif-interval cards: replication protocol (19 Dec 2026)

Development on ElectricDevices main splits (`seeds=20261219…23`) for the
motif-interval method (single sample-level intervals, lengths
5/7/9/12/16/20/24, top-25 working-margin budget, calibrated specificity
N=100 rate <=0.10) gave `ranked_cal` **8/60 strong_except_delay and 1/60
strong_with_delay** (oracle 8/60), vs current12 bin method 2/60 and 0/60.
This protocol freezes the procedure and tests replication on new internal
splits and a fresh TRAIN dataset. Only official TRAIN arrays; official TEST
never loaded. Exploratory, not confirmatory.

Frozen method identical to `card_motif_intervals_protocol_2026-12-19.md`:
`current12:ExtraTrees`, 5 splits/60 pairs, target second-highest alternative,
2 working + 2 held-out donors, single intervals of the seven lengths, top-25
working min-margin budget per pair, full audit with 100 same-length interval
controls final/ranking and calibrated specificity rate <=0.10, selectors
`first_fit`/`ranked_cal`, oracle; report strong_except_delay,
strong_with_delay, issued, statuses, candidate tiers, pairs and paired
bootstrap 95% CI (2000 pair resamples, seed 20261219).

Replication sets:
1. ElectricDevices official TRAIN, seeds `20261224…20261228`;
2. PhalangesOutlinesCorrect official TRAIN, seeds `20261239…20261243`.

Outputs:
`artifacts/card_motif_intervals_2026_12_19/electric_devices_replication/`
and `.../phalanges_outlines_correct/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_motif_intervals.py \
  --dataset electric_devices_replication --aeon-name ElectricDevices \
  --protocol artifacts/card_motif_intervals_replication_protocol_2026-12-19.md \
  --seeds 20261224 20261225 20261226 20261227 20261228 \
  --out artifacts/card_motif_intervals_2026_12_19/electric_devices_replication \
  --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py \
  --dataset phalanges_outlines_correct --aeon-name PhalangesOutlinesCorrect \
  --protocol artifacts/card_motif_intervals_replication_protocol_2026-12-19.md \
  --seeds 20261239 20261240 20261241 20261242 20261243 \
  --out artifacts/card_motif_intervals_2026_12_19/phalanges_outlines_correct \
  --aeon-cache /tmp/opencode/aeon_cache
```
