# ElectricDevices coalesced-interval ablation protocol (18 Dec 2026)

Follow-up to the negative mask-grid/smoothing ablation. Only official TRAIN
`ElectricDevices`; official TEST is never loaded. Post-hoc exploratory.

Motivation: in the existing splice, every selected bin is tapered separately,
so adjacent selected bins create an internal low-donor notch at their shared
boundary. This variant merges contiguous selected bins into one interval before
splicing (single taper at the outer interval boundaries only), keeping all
other protocol details identical to the baseline ablation: same 60 pairs,
`current12:ExtraTrees`, 10 bins, masks 1–3 bins (175 masks), 2 working + 2
held-out donors, 5 seeds, same gates/selectors/controls and RNG.

Predefined variants:
1. `baseline_b10_m3_t2` — unchanged splice (reproduction check);
2. `coalesced_b10_m3_t2` — adjacent selected bins merged into contiguous
   intervals, taper 2;
3. `coalesced_b10_m3_t4` — same with taper 4.

Report issued/coverage, `first_fit` / `ranked` / oracle strong counts, funnel,
candidate tiers, gate oracle, delay rates and paired gains/losses + bootstrap
95% CI vs baseline (2000 pair resamples, seed 20261219). Output:
`artifacts/card_coalesce_ablation_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_coalesce_ablation.py \
  --out artifacts/card_coalesce_ablation_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
