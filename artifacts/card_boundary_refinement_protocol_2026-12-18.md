# ElectricDevices boundary-refinement protocol (18 Dec 2026)

Follow-up to the negative mask-grid/smoothing/coalescing and proxy-ranking
experiments. Only official TRAIN `ElectricDevices`; official TEST is never
loaded. Post-hoc exploratory, not confirmatory.

Motivation: bin boundaries are fixed on an equal grid. This protocol asks
whether local sample-level boundary refinement of the currently selected
masks (`first_fit` and `ranked` from
`card_audit_ablation_2026_12_18`) can produce stronger cards without changing
the search procedure or model.

Setup:
- the same 60 pairs / 28 issued pairs and `current12:ExtraTrees` model, fixed
  target `B`, working donors (0,1) and held-out donors (2,3) from the baseline
  ablation;
- for each baseline issued pair take the two baseline selected masks
  (`first_fit`, `ranked`), convert bins to sample intervals [t0,t1), and form
  the local candidate pool: the original masks plus all single-interval
  perturbations shifting start and/or end by -2..+2 samples (not both zero),
  keeping length >=4 samples, inside [0,T), and non-overlapping with other
  intervals; adjacent intervals are allowed; all channels unchanged;
- evaluate every local candidate on both fixed working donors; keep only
  candidates flipping both to target;
- full audit of working-success candidates: held-out transport, specificity
  against wrong-class donors (same model-correct pools, two donors/class) and
  10 random masks drawn as k bins from the same 10-bin grid (k = candidate
  number of intervals; baseline control, Amendment A1), minimality by deleting
  each interval, seam q99/range on all four donor edits, noise (0.1 train std,
  5 seeds, >=4/5 both working), and delay unchanged/equivariant at 10%
  edge-fill shift. Delay recomputation is not part of this protocol (it is
  pair-level and already reported in baseline); `strong_with_delay` here means
  strong and unchanged-mask delay. Final/ranking random and noise RNG seeds
  match the baseline ablation (`seed+vpos`, `seed+vpos+7000`, `seed+1000+s`,
  `seed+20000+s`); see also
  `artifacts/card_boundary_refinement_amendment_A1_2026-12-19.md`;
- selectors on the local pool (working-only):
  `refined_first_fit` — smallest (mask_size, total_changed_samples,
  intervals) working-success candidate;
  `refined_ranked` — baseline-style key
  `(specificity_ranking_pass, seam_working_pass, minimal,
    noise_ranking_both_flip, min_target_margin_working, -mask_size,
    -total_changed_samples)`;
  `local_oracle` — any local candidate with strong_except_delay;
  originals (`original_first_fit`, `original_ranked`) are re-audited under the
  same interval random-control definition for paired comparison, and baseline
  report counts are also shown.

Report issued/coverage, strong counts, status/funnel, candidate tiers, local
oracle, delay rates and paired gains/losses vs re-audited originals and
baseline (2000 bootstrap pair resamples, seed 20261219). No official TEST.

Output: `artifacts/card_boundary_refinement_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_refinement.py \
  --out artifacts/card_boundary_refinement_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
