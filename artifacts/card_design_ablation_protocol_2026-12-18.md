# ElectricDevices mask-space and smoothing ablation protocol (18 Dec 2026)

Follow-up to the selector/oracle and paired-model ablations. Only official
TRAIN `ElectricDevices` is used; official TEST is never loaded. This is a
post-hoc exploratory protocol designed after observing the baseline gates
(transport, specificity, noise and seam limitations); it is not confirmatory.

Fixed paired setup (same 60 pairs):
- 5 stratified 70/30 splits (`seed=20261219…20261223`);
- 12 validation cases per split as in the audit;
- model: `current12:ExtraTrees` (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`);
- target `B`: second-highest predicted class;
- 2 working + 2 held-out TRAIN target donors selected exactly as in the
  baseline ablation;
- full per-candidate audit: held-out transport, specificity (wrong-class
  donors + 10 same-size random masks), minimality, seam q99/range, noise
  (5 seeds >=4/5), and three 10% delay modes;
- selectors `first_fit`, working-only `ranked`, `oracle_except_delay`,
  `oracle_with_delay`;
- random/noise controls use the same RNG seeds as the baseline ablation
  (`seed+vpos` for final random controls, `seed+vpos+7000` for ranking random
  controls, `seed+1000+s` and `seed+20000+s` for noise). For variants with a
  different bin grid, random masks are drawn on that variant's bin grid.

Variants (chosen before the run):
1. `baseline_b10_m3_t2`: 10 bins, masks of 1–3 bins (175 masks), taper 2
   samples — exact reproduction check against `card_audit_ablation_2026_12_18`.
2. `b10_m3_t4`: same 175 masks, taper 4 samples (wider linear cross-fade at
   component boundaries).
3. `b10_m3_t6`: same 175 masks, taper 6 samples (capped at half the component
   length).
4. `b12_m3_t2`: 12 bins, masks of 1–3 bins (298 masks), taper 2; max edited
   fraction 25%.
5. `b12_m4_t2`: 12 bins, masks of 1–4 bins (793 masks), taper 2; max edited
   fraction 33.3%, matching the baseline <=35% cap.
6. `b12_m4_t4`: 12 bins, masks of 1–4 bins, taper 4.

All variants use all channels and the same cap logic. For each variant report:
issued/coverage, `first_fit` / `ranked` / oracle strong_except_delay and
strong_with_delay counts, explicit funnel, candidate tiers, gate-oracle pairs,
delay-mode rates, mean model calls and pairwise gains/losses + paired bootstrap
95% CI vs baseline (2000 pair resamples, seed 20261219). Because the number of
masks differs, oracle values are ceilings for different search budgets and
must not be treated as selector improvements. No official TEST is used.

Output: `artifacts/card_design_ablation_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_design_ablation.py \
  --out artifacts/card_design_ablation_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
