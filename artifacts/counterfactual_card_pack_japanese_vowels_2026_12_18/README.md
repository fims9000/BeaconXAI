# Audit pack: executable counterfactual cards (japanese_vowels_eq prototype)

Official TRAIN internal split only; **official TEST not read**. Expert-facing pack on japanese_vowels_eq (12 channels, length 25, 9 classes; ExtraTrees on 12 window features; validation balanced accuracy 0.975, accuracy 0.975).

## What the expert receives

Three executable cards produced by the same deterministic scan:

- **Full transport PASS (working + held-out donors)** — [`full_verified/card.md`](cards/full_verified/card.md) · [`full_verified/card.json`](cards/full_verified/card.json)
- **Transport FAIL (working only)** — [`transport_failed/card.md`](cards/transport_failed/card.md) · [`transport_failed/card.json`](cards/transport_failed/card.json)
- **Genuine refusal (no admissible mask)** — [`refusal/card.md`](cards/refusal/card.md) · [`refusal/card.json`](cards/refusal/card.json)

## Expert decisions this pack supports

1. **Is the model sensitivity plausible for the class transition?** Inspect intervals, channels and donor fragments in the figure; reject if it looks like an artifact.
2. **Would you trust this mask as a stable explanation?** Use the held-out transport, specificity controls (wrong-class donor, random same-size masks), minimality, seam, noise and delay checks; a card failing any core control is an audit warning, not a class rule.
3. **Should the model be accepted, retrained or constrained?** Refusal cards identify requested transitions that are not locally explainable under the intervention budget; transport-verified cards with non-specific controls show generic sensitivity that is not evidence of class-specific reasoning.

## Replay (PASS/FAIL)

```bash
python scripts/replay_counterfactual_card.py artifacts/counterfactual_card_pack_japanese_vowels_2026_12_18/cards/full_verified/card.json --aeon-cache /tmp/opencode/aeon_cache
```
