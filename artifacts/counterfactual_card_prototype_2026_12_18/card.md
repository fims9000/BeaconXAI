# Counterfactual intervention card — Epilepsy ExtraTrees
**Prototype demonstration.** Official TRAIN internal split only; official TEST not read. UEA Epilepsy was used in an earlier historical track, so this is not a fresh confirmatory result.
- Case: official TRAIN index 3 (validation position 2); true class: **epilepsy**
- Baseline prediction: **epilepsy** (p = 0.667)
- Target: **sawing**
- Mask intervals: `[0,20)`, `[20,41)`, `[123,144)`
- Working donors: [93, 81] → flip (p=0.353), flip (p=0.313)
- Held-out donors: [88, 87] → no (p=0.440), no (p=0.377)
## Minimality
- remove bin 0: breaks
- remove bin 1: breaks
- remove bin 6: breaks
## Specificity
- wrong-class donors (running): [3, 3] (both flip: False)
- random same-size masks flipping both working donors: 0/9
## Admissibility and stability
- seam exceeding TRAIN q99 any donor: False
- out-of-TRAIN-range edited values: 0/744
- noise (0.1 train std, 5 seeds) both-working flip fraction: 0.00
- 10% edge-fill delay unchanged mask both-working flip: False
## Channel mean changes (original units, over all 4 donor edits)
- `ch0`: mean -0.340188, mean |Δ| 1.043468 (-)
- `ch1`: mean -0.204530, mean |Δ| 1.075847 (-)
- `ch2`: mean +0.227863, mean |Δ| 0.512245 (+)
## Expert takeaway
- On the two working donors the mask is locally necessary (True single-bin deletions break it), and negative controls do not flip (wrong class: False, random masks: 0/9).
- Independent transport: FAIL on held-out donors; noise stability 0.00; delay stability FAIL.
- Interpretation: the mask identifies a real sensitivity of the model on the working donors, but the failure on held-out donors and under small noise means it must not be presented as a stable class-level explanation without further evidence.

Model window evaluations: 1713.

![Card overview](card_overview.png)

Replay: `python scripts/replay_counterfactual_card.py artifacts/counterfactual_card_prototype_2026_12_18/card.json --aeon-cache /tmp/opencode/aeon_cache`
