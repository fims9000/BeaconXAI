# Motif-interval cards: second external TRAIN-only validation (19 Dec 2026)

Frozen motif-interval method (single sample-level intervals lengths
{5,7,9,12,16,20,24}, top-25 working-margin budget, calibrated specificity
N=100 rate <=0.10, selectors first_fit/ranked_cal/oracle). This tests four
additional datasets that have not been used in any previous BEACON-XAI
experiment in this repository, using only official TRAIN arrays; official
TEST is never loaded. Exploratory external validation, not confirmatory.

Fresh datasets and new split seeds:
1. `LargeKitchenAppliances` (UCR, 375 TRAIN, 3 classes, length 720),
   seeds `20261274…20261278`;
2. `SmallKitchenAppliances` (375 TRAIN, 3 classes, length 720),
   seeds `20261279…20261283`;
3. `ScreenType` (375 TRAIN, 3 classes, length 720),
   seeds `20261284…20261288`;
4. `SemgHandMovementCh2` (450 TRAIN, 6 classes, length 1500),
   seeds `20261289…20261293`.

Only TRAIN shapes/class counts and a quick single-split
`current12:ExtraTrees` accuracy check were used before fixing this protocol
(disclosed; no card-audit/TEST results used). Method is exactly
`card_motif_intervals_protocol_2026-12-19.md`; report issued, strong_ex,
strong_with_delay, oracle, statuses, candidate tiers, pairs and paired
bootstrap 95% CI (2000 resamples, seed 20261219). Pool results across the
four new datasets and versus earlier 7 datasets.

Outputs: `artifacts/card_motif_intervals_2026_12_19/<dataset>/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_motif_intervals.py --dataset large_kitchen_appliances --aeon-name LargeKitchenAppliances --protocol artifacts/card_motif_intervals_external2_protocol_2026-12-19.md --seeds 20261274 20261275 20261276 20261277 20261278 --out artifacts/card_motif_intervals_2026_12_19/large_kitchen_appliances --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset small_kitchen_appliances --aeon-name SmallKitchenAppliances --protocol artifacts/card_motif_intervals_external2_protocol_2026-12-19.md --seeds 20261279 20261280 20261281 20261282 20261283 --out artifacts/card_motif_intervals_2026_12_19/small_kitchen_appliances --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset screen_type --aeon-name ScreenType --protocol artifacts/card_motif_intervals_external2_protocol_2026-12-19.md --seeds 20261284 20261285 20261286 20261287 20261288 --out artifacts/card_motif_intervals_2026_12_19/screen_type --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_card_motif_intervals.py --dataset semg_hand_movement_ch2 --aeon-name SemgHandMovementCh2 --protocol artifacts/card_motif_intervals_external2_protocol_2026-12-19.md --seeds 20261289 20261290 20261291 20261292 20261293 --out artifacts/card_motif_intervals_2026_12_19/semg_hand_movement_ch2 --aeon-cache /tmp/opencode/aeon_cache
```
