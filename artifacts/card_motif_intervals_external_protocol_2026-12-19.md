# Motif-interval cards: external TRAIN-only validation (19 Dec 2026)

Motif-interval method (single sample-level intervals lengths
{5,7,9,12,16,20,24}, top-25 working-margin budget, calibrated specificity
N=100 rate <=0.10) was positive on ElectricDevices main (8/60 vs 2/60
reference), ElectricDevices replication (2/60 vs 1/60) and Phalanges (3/60
ranked, 4/60 first_fit vs 2/60 reference). This protocol tests the frozen
method externally on four other datasets, all official TRAIN only; official
TEST is never loaded. Exploratory external validation, not confirmatory.

Frozen method identical to `card_motif_intervals_protocol_2026-12-19.md`
(`current12:ExtraTrees`, standard splits/targets/donors, 100 same-length
interval controls final/ranking, calibrated specificity rate <=0.10,
selectors first_fit/ranked_cal/oracle, strong_except_delay and
strong_with_delay, top-25 margin budget per pair).

External datasets and new split seeds:
- ProximalPhalanxOutlineCorrect: seeds `20261254…20261258`;
- RefrigerationDevices: seeds `20261259…20261263`;
- OSULeaf: seeds `20261264…20261268`;
- ProximalPhalanxOutlineAgeGroup: seeds `20261269…20261273`.

Outputs under `artifacts/card_motif_intervals_2026_12_19/<dataset>/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_motif_intervals.py --dataset proximal_phalanx_outline_correct --aeon-name ProximalPhalanxOutlineCorrect --protocol artifacts/card_motif_intervals_external_protocol_2026-12-19.md --seeds 20261254 20261255 20261256 20261257 20261258 --out artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_correct --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset refrigeration_devices --aeon-name RefrigerationDevices --protocol artifacts/card_motif_intervals_external_protocol_2026-12-19.md --seeds 20261259 20261260 20261261 20261262 20261263 --out artifacts/card_motif_intervals_2026_12_19/refrigeration_devices --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset osuleaf --aeon-name OSULeaf --protocol artifacts/card_motif_intervals_external_protocol_2026-12-19.md --seeds 20261264 20261265 20261266 20261267 20261268 --out artifacts/card_motif_intervals_2026_12_19/osuleaf --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset proximal_phalanx_outline_age_group --aeon-name ProximalPhalanxOutlineAgeGroup --protocol artifacts/card_motif_intervals_external_protocol_2026-12-19.md --seeds 20261269 20261270 20261271 20261272 20261273 --out artifacts/card_motif_intervals_2026_12_19/proximal_phalanx_outline_age_group --aeon-cache /tmp/opencode/aeon_cache
```
