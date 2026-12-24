# PTB-XL beat-level pooled-transport gate diagnostic (EXPLORATORY)

**Status:** exploratory fold-9 mechanic-change diagnostic (selection on fold 9);
NOT confirmatory. Folds 1-9 only; fold 10 untouched (no fold-10 metadata,
signal, or label read/downloaded/listed). No frozen artifact, `.research`
file, or `beaconxai/explainer.py` edited; no commit; no aeon. Writes only into
`artifacts/ptbxl_pool_transport_diag_2026_12_26/`.

## Mechanic change and fixed baseline

- Only change: transport gate `2/2 held-out donors (both must flip)` ->
  **pooled transport** over `m=8` held-out target-class donors from `>=2`
  distinct donor records, disjoint from the two base working donors; pass iff
  `flip_count >= k` (`flip_rate >= k/8`), reported for every `k=2..8`.
- Pooled donor rule (same donor pool as `BeaconExplainer._donor_indices`):
  target-class donor-arm indices with model `pred==target` (fallback all
  target if `<4`), sorted by MSE to query (stable); exclude working
  `pool[:2]`; take nearest `m=8`; if all 8 came from one `ecg_id`, replace the
  last with the nearest following eligible donor from another record (never
  triggered here; all 151 issued cases naturally had 4-8 records).
- Unchanged: dataset arms (fit 6000 / donor 1000 / val 200 beats), model
  `extra_trees_current12`, featurization (T=80 per-beat z-score, Lead II,
  R-peak centered), donor bank, working donors, candidate pool,
  `ranked_cal`/`length_balanced` selection, specificity/minimal/seam/noise/
  delay gates, case seed `2026122606+ci`, target `1-pred`.
- Model/featurization fixed check: val acc **0.7500**; 200/200 predictions
  match the cached baseline; max probability difference vs cached baseline
  **0.0**; old 2/2 held-out transport recomputed from donor bank matches cache
  on 151/151 issued cases (0 mismatches).
- Time: total diagnostic wall **10.33 s** (data rebuild+hash verify 2.79 s,
  model fit 0.22 s, donor-pool + 1208 splice/flip evaluations 7.23 s; per-case
  flip evaluation mean 0.024 s, median 0.023 s, max 0.064 s).

## Threshold table (200 fold-9 val beats; 100/class)

Issued = 151/200 = **0.755**; specificity among issued = 140/151 =
**0.927** at every k (gate unchanged). L4+ = L3+ & minimal & seam & noise;
L5+ = L4+ & delay unchanged.

| gate | L3+ | L3+ rate | L4+ | L4+ rate | L5+ | L5+ rate | transport/issued | transport rate | spec/issued | spec rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline 2/2 | 57 | 0.285 | 44 | 0.220 | 5 | 0.025 | 67/151 | 0.444 | 140/151 | 0.927 |
| pooled 2/8 | 128 | 0.640 | 96 | 0.480 | 13 | 0.065 | 139/151 | 0.921 | 140/151 | 0.927 |
| pooled 3/8 | 125 | 0.625 | 93 | 0.465 | 13 | 0.065 | 136/151 | 0.901 | 140/151 | 0.927 |
| **pooled 4/8** | **111** | **0.555** | **82** | **0.410** | **10** | **0.050** | **122/151** | **0.808** | **140/151** | **0.927** |
| pooled 5/8 | 94 | 0.470 | 72 | 0.360 | 7 | 0.035 | 105/151 | 0.695 | 140/151 | 0.927 |
| pooled 6/8 | 68 | 0.340 | 51 | 0.255 | 6 | 0.030 | 78/151 | 0.517 | 140/151 | 0.927 |
| pooled 7/8 | 41 | 0.205 | 32 | 0.160 | 2 | 0.010 | 51/151 | 0.338 | 140/151 | 0.927 |
| pooled 8/8 | 20 | 0.100 | 17 | 0.085 | 1 | 0.005 | 26/151 | 0.172 | 140/151 | 0.927 |

No threshold is selected as "best" and no tuning claim is made; all k=2..8
are reported. At 4/8, L3+ by true class: class 0 60/100, class 1 51/100; by
prediction correctness: correct_pred 75/150, wrong_pred 36/50. Baseline 2/2
L3+ is 57/200, transport among issued 67/151 = 0.444, specificity 0.927.

## Donor flip-rate distribution and per-case counts (issued n=151)

- All issued cases had `m=8` pooled donors; eligible target donor pool size
  min 320, max 382, mean 338.5, median 320; distinct donor records among the
  8: `{4:1, 5:1, 6:15, 7:62, 8:72}`; no record-diversity fallback applied.
- Flip count per case (out of 8): `{0:5, 1:7, 2:3, 3:14, 4:17, 5:27, 6:27,
  7:25, 8:26}`.
- Flip rate per case: 0.000:5, 0.125:7, 0.250:3, 0.375:14, 0.500:17,
  0.625:27, 0.750:27, 0.875:25, 1.000:26.
- Flip-rate summary (issued): mean 0.665, median 0.750, std 0.266, min 0.0,
  max 1.0.
- Per-case counts: 200 total = 151 issued + 49 unissued
  (`no_working_interval`; no mask, no transport evaluation, never L3+);
  per-case m=8 for all issued. Full per-case rows (intervals, donor indices,
  records, flips, threshold passes) are in `cases_pool_transport_diag.json.gz`.

## Verdict and recommendation

Majority pooled gate **4/8** passes all screening criteria on fold 9:
L3+ 0.555 >= 0.35, specificity among issued 0.927 >= 0.85, issued fraction
0.755 >= 0.50. The criterion is therefore met; a **recommendation for a NEW
frozen protocol** (fold-10 one-shot, pre-registered pooled transport m=8 k=4,
disclosed as a new gate version) is written in
`RECOMMENDATION_NEW_PROTOCOL_POOL_M8K4.md`, with exact validated wrapper
`pool_transport_wrapper.py` (`PooledTransportExplainer`) and SHA-256 hashes.

The proposed new gate version was validated end-to-end on fold 9:
`verify_wrapper_m8k4.py` ran the full card path with
`PooledTransportExplainer` (m=8, k=4) on all 200 fold-9 beats and matched the
recomputed diagnostic exactly (`all_match=True`: issued 151, L3+ 111/200,
L4+ 82, L5+ 10, transport 122/151, specificity 140/151, per-case flip counts
and pooled donor indices all identical; wall 27.7 s with 4 workers).

**Caveat (honest):** this is exploratory selection on fold 9 (k=4 was chosen
because the task proposed majority; all k reported). It is not a confirmatory
result; fold 9 has been used for diagnostic selection, so the fold-10 test must
be one-shot under the new frozen protocol and must disclose the gate version
change. Fold 10 remains unburned.
