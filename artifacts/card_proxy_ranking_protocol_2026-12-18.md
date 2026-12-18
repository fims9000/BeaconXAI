# ElectricDevices transport-proxy ranking protocol (18 Dec 2026)

Follow-up to the mask-grid/smoothing ablation (which was negative). Only
official TRAIN `ElectricDevices` is used; official TEST is never loaded.
This is a post-hoc exploratory protocol designed after observing the baseline
ranked failures, not a confirmatory test.

Fixed setup: the same 60 pairs, `current12:ExtraTrees` model, 2 working donors
and 2 held-out target donors from `card_audit_ablation_2026_12_18`, and all
existing candidate audit fields (transport, specificity, minimality, seam,
noise, delay). No mask space or smoothing is changed here.

Extra TRAIN-only proxies: from the same model-correct target-donor pool, take
the 5th and 6th nearest donors to the validation source (`proxy1`, `proxy2`),
distinct from working donors 0,1 and held-out donors 2,3. For every existing
flip candidate evaluate the splice on proxy1 and proxy2 and record predicted
class and target margin. Proxies are used only for ranking/filtering; final
strong gates and heldout transport remain unchanged and untouched. Selection
therefore has access to 5–6 TRAIN target donors instead of 4; report this cost.

Selectors evaluated:
1. `baseline_first_fit`, `baseline_ranked` — exact reproduction of existing
   ablation selectors;
2. `ranked_proxy1_after` — baseline working-only key with `proxy1_transport`
   inserted after noise and before working margin;
3. `ranked_proxy1_first` — working specificity, then `proxy1_transport`, then
   seam, minimality, noise, margin, size;
4. `ranked_proxy1_margin` — replace working margin with minimum target margin
   across working 2 + proxy1;
5. `ranked_proxy2_after` / `ranked_proxy2_first` — same but proxy2 requires
   **both** extra donors to flip to target (proxy consensus);
6. `filtered_proxy1_first_fit`, `filtered_proxy1_ranked` — restrict candidates
   to those flipping proxy1, then apply baseline first-fit / ranked;
7. `filtered_proxy2_first_fit`, `filtered_proxy2_ranked` — restrict to
   candidates flipping both proxies.

Also report candidate-level proxy diagnostics: proxy pass counts, heldout
transport agreement (contingency/rates), how many strong candidates pass
proxies, oracle over proxy-filtered candidates, per-selector strong counts,
status/funnel, mean mask size, and extra proxy evaluations. Because ranking
keys are exploratory, report all variants and paired changes vs baseline
(2000 bootstrap pair resamples, seed 20261219). No official TEST.

Output: `artifacts/card_proxy_ranking_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_proxy_ranking.py \
  --out artifacts/card_proxy_ranking_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
