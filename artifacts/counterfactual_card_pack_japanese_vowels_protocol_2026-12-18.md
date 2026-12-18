# Executable counterfactual card pack protocol — JapaneseVowels_eq (18 Dec 2026)

Product-prototype continuation on a fresh moderate-size multivariate dataset.
Only the official TRAIN array of **JapaneseVowels_eq** (equal-length variant
shipped with `aeon` 1.5.0, derived from UEA JapaneseVowels) is loaded;
**official TEST is never accessed**. JapaneseVowels_eq was not used in the
BEACON-R/class-description series.

Dataset: 270 official TRAIN windows, 12 channels (12 LPC coefficients),
length 25, 9 speaker classes. Fixed setup identical to Cricket/ElectricDevices
card-pack protocols:

- split: official TRAIN 70/30 stratified, `seed=20261219`;
- model: ExtraTrees (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`) on the existing 12
  statistical window features;
- intervention: 10 equal bins, all channels, taper 2, masks of 1–3 bins
  (175 masks), changed-fraction cap 0.35, raw-window donor replacement,
  TRAIN-only donors (nearest predicted-target-class training examples; 2
  working + 2 held-out);
- deterministic scan over validation cases and candidate targets in order,
  first `full_verified`, `transport_failed`, and `refusal`;
- minimality, specificity controls (wrong-class donor, 10 random same-size
  masks), seam/range checks, noise (0.1 train std, 5 seeds), 10% edge-fill
  delay, channel deltas, cost, replay.

Demonstration only; no confirmatory claim, no adaptation, no TEST. Output:
`artifacts/counterfactual_card_pack_japanese_vowels_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/build_counterfactual_card_pack.py \
  --dataset japanese_vowels_eq \
  --out artifacts/counterfactual_card_pack_japanese_vowels_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
python scripts/replay_counterfactual_card.py \
  artifacts/counterfactual_card_pack_japanese_vowels_2026_12_18/cards/full_verified/card.json \
  --aeon-cache /tmp/opencode/aeon_cache
```
