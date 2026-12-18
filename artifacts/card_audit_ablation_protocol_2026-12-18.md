# ElectricDevices card-selection ablation protocol (18 Dec 2026)

Follow-up to the distributed card audit (180 pairs) focused on the only
informative benchmark dataset, **ElectricDevices**. Official TRAIN only;
official TEST is never loaded.

Fixed setup identical to card audit protocol on ElectricDevices:
- 5 stratified 70/30 splits (`seed=20261219…20261223`);
- up to 12 validation cases per split (first example of each true class, then
  fill by validation position), target B = second-highest predicted class
  (excluding A);
- model: ExtraTrees (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`) on `current12`;
- masks: 175 candidates (1–3 of 10 bins, all channels, taper 2, cap 0.35);
- TRAIN-only donors: 2 working + 2 held-out.

For each pair evaluate **all 175 masks** on the two working donors and keep
all working-success candidates. For every candidate compute:
transport on held-out; specificity against two working donors of **all** other
classes and 10 random same-size masks per size; minimality by single-bin
deletion; seam q99/range over all four donor edits; noise stability (0.1
train std, 5 seeds, >=4/5 both working); delay modes:
- `delay_unchanged`: 10% edge-fill shift of source and working donors, same
  mask;
- `delay_equivariant`: shift the clean edited working signals (source, donor
  and mask move together);
- `delay_recomputed`: search a new mask on shifted source/working donors and
  test on shifted held-out donors (one per pair).

Selectors:
1. `first_fit`: first working-success mask by (size, lexicographic) — current
   audit baseline;
2. `ranked`: uses **working-only** evidence, never held-out or delay:
   lexicographic score
   `(specificity_working_pass, seam_range_working_pass, minimal, noise_working_count,
     min_target_margin_working, -mask_size)` (ties: lexicographic);
3. `oracle_except_delay`: any candidate with `strong_except_delay`;
4. `oracle_with_delay`: any candidate with `strong_with_delay` (also requires
   `delay_unchanged`).

Definitions: `strong_except_delay` = issued and transport and minimal and
specificity-final and seam-final and noise-stable. `strong_with_delay` =
`strong_except_delay` and `delay_unchanged`. Report funnel with explicit
pass/fail/skip denominators and candidate counts.

Output: `artifacts/card_audit_ablation_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_audit_ablation.py \
  --out artifacts/card_audit_ablation_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
