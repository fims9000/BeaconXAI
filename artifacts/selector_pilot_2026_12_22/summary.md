# Post-audit working-only candidate selector pilot summary (22 Dec 2026)

Protocol: `artifacts/selector_pilot_2026_12_22/protocol.md`. Bounded, read-only-data exploratory pilot on four saved report.json artifacts; official TEST and aeon data were never loaded; no existing repository file was modified; no commit/push. All new files are under `artifacts/selector_pilot_2026_12_22/`.

## Scope, input checks, and disclosure

- Accepted records per input: 60 pairs each (issued: card_motif_intervals_2026_12_19=35, card_local_multiscale_2026_12_19=28, card_raw_et_2026_12_19=24, card_boundary_external_phalanges_2026_12_19=32); all four inputs declare `official_test_arrays_read: false`.
- `ranked_cal` currently uses **working-only** gate diagnostics: `specificity_calibrated_ranking` (specificity_ranking), `seam_working_pass`, `minimal`, `noise_ranking_both_flip`, plus `min_target_margin_working` and length tie-breakers. It does not use held-out `transport_pass`, final specificity, `seam_pass`, `noise_stable`, delay fields, or `strong_*` outcomes.
- All nine proposed selector variants use only allowed working-only fields (mapped specificity_ranking, seam_working_pass, minimal, noise_ranking_both_flip, min_target_margin_working, length/mask_size geometry). No proposed selector uses held-out or final-gate fields.
- Schema caveats are explicit: motif is single-interval with top-25 working-margin budget and N=100 interval-rate controls (<=0.10); local_multiscale/raw_et are all working-success 10-bin masks where primary calibrated endpoint uses interval rate <=0.10 while stored bin30/interval30/dual30/zero100 endpoints use zero-flip criteria; Phalanges is local boundary-refinement around original masks with bin+interval zero-flip controls and only ~8-10 random draws, 2 classes (no wrong-class groups), and no single `ranked_cal` label (primary mapping is `refined_ranked_robust`).

## Inputs and reproduction

| Artifact | Dataset / model | Pairs (issued) | Candidates | Primary endpoint | Reported selections reproduced |
|---|---|---:|---:|---|---|
| card_motif_intervals_2026_12_19 | electric_devices / current12:ExtraTrees (per protocol) | 60 (35) | 807 | interval_calibrated_rate_le_0.10 | yes (17 checks, 0 mismatches) |
| card_local_multiscale_2026_12_19 | electric_devices_main / local_multiscale_et | 60 (28) | 1767 | calibrated | yes (19 checks, 0 mismatches) |
| card_raw_et_2026_12_19 | electric_devices_main / raw_et | 60 (24) | 895 | calibrated | yes (19 checks, 0 mismatches) |
| card_boundary_external_phalanges_2026_12_19 | phalanges_outlines_correct / current12:ExtraTrees | 60 (32) | 949 | robust | yes (79 checks, 0 mismatches) |

All source-reported selection/oracle counts and pair lists reproduced exactly (0 mismatches across all checks). Mapping notes: motif ranked_cal artifact key matches the BeaconExplainer common key (minimal constant True); local/raw ranked_cal artifact key selects the same candidate as the BeaconExplainer common key on all issued pairs (0 identity differences); Phalanges `refined_ranked_*` matches the translated key and stored selected masks (0 mask mismatches). The source-script `first_fit` for calibrated artifacts is `candidates[0]`, which differs in candidate identity from BeaconExplainer-style `min(total_changed_samples, intervals)` on 6/28 local_multiscale and 2/24 raw_et issued pairs; L4+ strong counts are identical, but the selected level differs on 0 local_multiscale and 1 raw_et issued pair(s) (e.g. raw_et level 1 vs level 2; L3+/L4+/L5+ counts are identical under both mappings); documented as a caveat.

## Selector counts and oracle gaps (primary endpoint)

Counts are out of 60 pairs (refusals count as not reaching any level); issued-denominator counts are in `report.json`. `ranked_cal` is the reproduced baseline; oracle = any audited candidate at level.

| Artifact | ranked_cal L3+/L4+/L5+ | first_fit L3+/L4+/L5+ | oracle L3+/L4+/L5+ | oracle gap L3+/L4+/L5+ | missed pairs L4+ |
|---|---:|---:|---:|---:|---|
| card_motif_intervals_2026_12_19 | 11/8/1 | 2/0/0 | 12/8/1 | 1/0/0 | none |
| card_local_multiscale_2026_12_19 | 5/1/1 | 0/0/0 | 5/1/1 | 0/0/0 | none |
| card_raw_et_2026_12_19 | 5/2/0 | 4/1/0 | 7/2/0 | 2/0/0 | none |
| card_boundary_external_phalanges_2026_12_19 | 3/2/0 | 4/2/0 | 9/6/0 | 6/4/0 | [[20261239, 0], [20261241, 1], [20261242, 0], [20261242, 1]] |

Selected level distributions (issued pairs) for `ranked_cal`:

- `card_motif_intervals_2026_12_19`: {'1': 13, '2': 11, '3': 3, '4': 7, '5': 1}
- `card_local_multiscale_2026_12_19`: {'1': 7, '2': 16, '3': 4, '5': 1}
- `card_raw_et_2026_12_19`: {'1': 10, '2': 9, '3': 3, '4': 2}
- `card_boundary_external_phalanges_2026_12_19`: {'1': 20, '2': 9, '3': 1, '4': 2}

## Pre-specified working-only selector variants (primary endpoint)

Each variant is a pre-specified lexicographic order over working-only fields (see protocol). Counts L3+/L4+/L5+ are out of 60; Δ and discordant (gained/lost) pairs are vs `ranked_cal` at L4+ (exact two-sided McNemar p from discordant pairs). All variants are shown; no cherry-picking.

### card_motif_intervals_2026_12_19 (primary endpoint `interval_calibrated_rate_le_0.10`)

| Variant | L3+ | L4+ | L5+ | L4+ gained/lost | L4+ Δ pp (all 60) | exact McNemar p (L4+) |
|---|---:|---:|---:|---|---:|---:|
| seam_first | 11 | 8 | 1 | 0/0 | +0.00 | 1.000 |
| margin_first | 2 | 0 | 0 | 0/8 | -13.33 | 0.008 |
| noise_first | 10 | 8 | 1 | 0/0 | +0.00 | 1.000 |
| length_first | 4 | 1 | 0 | 0/7 | -11.67 | 0.016 |
| spec_margin_first | 10 | 6 | 1 | 0/2 | -3.33 | 0.500 |
| spec_no_minimal | 11 | 8 | 1 | 0/0 | +0.00 | 1.000 |
| spec_seam_margin_noise | 10 | 6 | 1 | 0/2 | -3.33 | 0.500 |
| seam_margin_first | 2 | 0 | 0 | 0/8 | -13.33 | 0.008 |
| no_spec | 4 | 3 | 0 | 0/5 | -8.33 | 0.062 |

### card_local_multiscale_2026_12_19 (primary endpoint `calibrated`)

| Variant | L3+ | L4+ | L5+ | L4+ gained/lost | L4+ Δ pp (all 60) | exact McNemar p (L4+) |
|---|---:|---:|---:|---|---:|---:|
| seam_first | 5 | 1 | 1 | 0/0 | +0.00 | 1.000 |
| margin_first | 0 | 0 | 0 | 0/1 | -1.67 | 1.000 |
| noise_first | 5 | 1 | 1 | 0/0 | +0.00 | 1.000 |
| length_first | 0 | 0 | 0 | 0/1 | -1.67 | 1.000 |
| spec_margin_first | 5 | 1 | 1 | 0/0 | +0.00 | 1.000 |
| spec_no_minimal | 5 | 1 | 1 | 0/0 | +0.00 | 1.000 |
| spec_seam_margin_noise | 5 | 1 | 1 | 0/0 | +0.00 | 1.000 |
| seam_margin_first | 0 | 0 | 0 | 0/1 | -1.67 | 1.000 |
| no_spec | 1 | 1 | 1 | 0/0 | +0.00 | 1.000 |

### card_raw_et_2026_12_19 (primary endpoint `calibrated`)

| Variant | L3+ | L4+ | L5+ | L4+ gained/lost | L4+ Δ pp (all 60) | exact McNemar p (L4+) |
|---|---:|---:|---:|---|---:|---:|
| seam_first | 5 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| margin_first | 1 | 0 | 0 | 0/2 | -3.33 | 0.500 |
| noise_first | 5 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| length_first | 5 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| spec_margin_first | 5 | 1 | 0 | 0/1 | -1.67 | 1.000 |
| spec_no_minimal | 5 | 1 | 0 | 0/1 | -1.67 | 1.000 |
| spec_seam_margin_noise | 5 | 1 | 0 | 0/1 | -1.67 | 1.000 |
| seam_margin_first | 1 | 0 | 0 | 0/2 | -3.33 | 0.500 |
| no_spec | 3 | 1 | 0 | 0/1 | -1.67 | 1.000 |

### card_boundary_external_phalanges_2026_12_19 (primary endpoint `robust`)

| Variant | L3+ | L4+ | L5+ | L4+ gained/lost | L4+ Δ pp (all 60) | exact McNemar p (L4+) |
|---|---:|---:|---:|---|---:|---:|
| seam_first | 3 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| margin_first | 5 | 2 | 0 | 1/1 | +0.00 | 1.000 |
| noise_first | 3 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| length_first | 4 | 2 | 0 | 1/1 | +0.00 | 1.000 |
| spec_margin_first | 4 | 1 | 0 | 0/1 | -1.67 | 1.000 |
| spec_no_minimal | 3 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| spec_seam_margin_noise | 4 | 2 | 0 | 0/0 | +0.00 | 1.000 |
| seam_margin_first | 5 | 3 | 0 | 1/0 | +1.67 | 1.000 |
| no_spec | 4 | 3 | 0 | 1/0 | +1.67 | 1.000 |

Phalanges robust paired L3+/L4+ detail for the top variants: `seam_margin_first` L3+ 3 -> 5 (gained 2, lost 0, exact p=0.500, bootstrap 95% CI [0.0, 8.333333333333332] pp all pairs), L4+ 2 -> 3 (gained 1, lost 0, p=1.000, CI [0.0, 5.0] pp); `margin_first` L3+ 3 -> 5 (gained 2, lost 0, p=0.500) but L4+ 2 (gained 1, lost 1); `no_spec` L4+ 2 -> 3 (gained 1, lost 0, p=1.000, CI [0.0, 5.0] pp). No variant increases L5+ counts in any artifact (base L5+: motif 1, local 1, raw 0, phalanges 0; some variants lose L5+). L4+ discordant pair identities and L3+ details for every variant are in `report.json` (`paired_vs_ranked_cal` includes gained_pairs, lost_pairs, bootstrap 95% CI, delta_pp_issued and exact p for L3+/L4+/L5+).

## Schema endpoint sensitivity

### Calibrated (local_multiscale, raw_et)

| Artifact | Endpoint | Oracle L3+/L4+/L5+ | ranked_cal(ep) L3+/L4+/L5+ | first_fit L4+ | candidate L4+ |
|---|---|---:|---:|---:|---:|
| card_local_multiscale_2026_12_19 | calibrated | 5/1/1 | 5/1/1 | 0 | 1 |
| card_local_multiscale_2026_12_19 | bin30 | 0/0/0 | 0/0/0 | 0 | 0 |
| card_local_multiscale_2026_12_19 | interval30 | 1/0/0 | 0/0/0 | 0 | 0 |
| card_local_multiscale_2026_12_19 | dual30 | 0/0/0 | 0/0/0 | 0 | 0 |
| card_local_multiscale_2026_12_19 | zero100 | 1/0/0 | 0/0/0 | 0 | 0 |
| card_raw_et_2026_12_19 | calibrated | 7/2/0 | 5/2/0 | 1 | 2 |
| card_raw_et_2026_12_19 | bin30 | 4/2/0 | 3/1/0 | 1 | 2 |
| card_raw_et_2026_12_19 | interval30 | 1/0/0 | 1/0/0 | 0 | 0 |
| card_raw_et_2026_12_19 | dual30 | 1/0/0 | 1/0/0 | 0 | 0 |
| card_raw_et_2026_12_19 | zero100 | 1/0/0 | 1/0/0 | 0 | 0 |

`specificity_interval30` equals `specificity_zero100`; bin30/interval30/dual30 are zero-flip control definitions, not the calibrated rate<=0.10 endpoint. For local_multiscale, calibrated oracle L4+/L5+ 1/1 collapses to 0/0 under interval30/dual30/zero100; for raw_et calibrated oracle L4+ 2 collapses to 0 under interval30/dual30/zero100 while bin30 retains 2. This is a major schema caveat.

### Phalanges endpoints (bin / interval / robust)

| Endpoint | Oracle L3+/L4+/L5+ | ranked_cal(ep) L3+/L4+/L5+ | original_ff L4+ | original_ranked L4+ | refined_ff L4+ | refined_ranked_bin L4+ | refined_ranked_interval L4+ | refined_ranked_robust L4+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bin | 10/6/0 | 4/3/0 | 2 | 2 | 2 | 3 | 2 | 2 |
| interval | 11/7/0 | 6/3/0 | 2 | 2 | 2 | 3 | 3 | 3 |
| robust | 9/6/0 | 3/2/0 | 2 | 2 | 2 | 3 | 2 | 2 |

Phalanges L5+ is 0 for all endpoints/selectors (no strong_with_delay candidates). Controls are zero-flip with ~8-10 random draws, so `specificity_*_pass` and `specificity_ranking_*_pass` are noisy and not equivalent to N=100 rate<=0.10 calibrated controls.

## Pooled descriptive summary (heterogeneous; not confirmatory)

- Pairs: 240 (issued 119); candidates: 4418.
- first_fit L3+/L4+/L5+: 10/3/0; ranked_cal: 24/13/2; oracle: 33/17/2; oracle gap L3+/L4+/L5+: 9/4/0.
- Pooled L4+ count by variant: seam_first=13, margin_first=2, noise_first=13, length_first=5, spec_margin_first=9, spec_no_minimal=12, spec_seam_margin_noise=10, seam_margin_first=3, no_spec=8. No variant improves pooled L4+ above ranked_cal; all nominal L4+ gap (4 pairs) is from Phalanges robust.

## Missed-oracle / candidate-level evidence

- `card_motif_intervals_2026_12_19`: missed L3+ pairs [[20261221, 4]]; missed L4+ pairs []; missed L5+ pairs [].
- `card_local_multiscale_2026_12_19`: missed L3+ pairs []; missed L4+ pairs []; missed L5+ pairs [].
- `card_raw_et_2026_12_19`: missed L3+ pairs [[20261219, 0], [20261219, 3]]; missed L4+ pairs []; missed L5+ pairs [].
- `card_boundary_external_phalanges_2026_12_19`: missed L3+ pairs [[20261239, 7], [20261241, 1], [20261242, 0], [20261242, 1], [20261243, 1], [20261243, 6]]; missed L4+ pairs [[20261239, 0], [20261241, 1], [20261242, 0], [20261242, 1]]; missed L5+ pairs [].

Concrete failure modes in missed pairs:
- motif (20261221,4) missed L3+: `ranked_cal` selected a candidate with `seam_working_pass=True` but `transport_pass=False`; L3+ candidates have `transport_pass=True` but `seam_working_pass=False` and lower working margin. Transport is held-out; dropping seam_working loses L3+ pairs elsewhere.
- raw_et (20261219,0) and (20261219,3) missed L3+: selected candidates pass working specificity ranking/seam/minimal/noise/margin ordering but fail held-out transport; L3+ candidates either have `minimal=False` or lower margin and/or ranking-specificity False — working-only fields do not prefer them.
- Phalanges robust missed L4+ pairs (20261239,0), (20261241,1), (20261242,0), (20261242,1): missed L4+ candidates pass final seam/specificity/transport in different combinations, while selected candidates fail `seam_pass` (includes held-out edits), final specificity (`specificity_pass`/interval), or transport; several L4+ candidates have lower working margin or fail ranking specificity (different RNG control seeds than final specificity). Example: pair (20261241,1) selected candidate passes both ranking specificity gates but fails final specificity, while 13 L4+ candidates pass final gates but fail ranking specificity and have lower margin. Pair (20261242,0) is the single L4+ pair recovered by `margin_first`/`seam_margin_first`/`no_spec` because its L4+ candidate has slightly higher working margin (0.380 vs 0.360) but fails one ranking specificity pass; `ranked_cal` weights ranking specificity first and misses it. Full compact examples are in `report.json` (`missed_oracle_pair_examples`).

## Limitations

- Tiny positive counts: L4+ counts per artifact are 1-8 (base) and 1-8 (oracle; motif 8, local_multiscale 1, raw_et 2, Phalanges 6); paired differences of 1-2 pairs are statistically uninformative (wide bootstrap CIs; exact McNemar p is 1.0 or 0.5 for most variant comparisons and small only for clearly harmful reorderings, e.g. motif `margin_first`/`seam_margin_first` L4+ p=0.008 and L3+ p=0.004, `length_first` L4+ p=0.016).
- Artifacts are not a common experiment: candidate pools (top-25 budget vs all working-success vs local refinement), specificity control definitions (rate<=0.10 vs zero-flip with ~8-10 draws), model families, datasets, and endpoints differ; pooled rows are descriptive only and share ElectricDevices splits across 3 artifacts.
- No aeon data or TEST split was loaded; only stored candidate-level summaries were reanalysed. Candidate selector evaluation conditions on already-audited candidates; pre-audit candidate-budget policy is out of scope.
- The protocol was written after schema inspection/reproduction checks and before the final script run; no variant was selected by outcome counts, all are reported, and no multiple-comparison adjustment is claimed.
- `wrong_any` in motif/calibrated comes from wrong-class training donor groups, not held-out target donors; Phalanges has no wrong-class groups. Working-only here means no held-out verification target donor or delay gate, not necessarily only the two working target donors.

## Verdict

No broad post-audit selector improvement is supported by these four artifacts. ranked_cal already matches oracle L4+/L5+ on all three ElectricDevices artifacts (motif 8/8 L4+, 1/1 L5+; local_multiscale 1/1 L4+, 1/1 L5+; raw_et 2/2 L4+, 0/0 L5+); their remaining L3+ oracle gaps are motif 1 pair, local_multiscale 0, raw_et 2 pairs, and no pre-specified variant improves them. The only nominal L4+ oracle gap is Phalanges local-refinement (robust endpoint): ranked_cal L3+/L4+/L5+ = 3/2/0 vs oracle 9/6/0 (gaps 6/4/0), while the best pre-specified working-only variant reaches L4+ = 3/60 (gain 1 pair only; oracle gap remains 3); the best variant for L3+ reaches only 5/60 vs oracle 9/60. Positive counts are tiny, Phalanges specificity controls are zero-flip with only 8-10 random draws, and missed-oracle candidates mostly differ on held-out transport/final seam/final specificity outcomes that working-only selectors must not use. Candidate-level evidence supports at most a small, pre-registered, TRAIN-only follow-up on Phalanges-like local-refinement candidate pools; it does not support a broad selector redesign or any held-out gate change.

- Supports next TRAIN-only experiment: **weak_conditional_phalanges_like_local_candidates_only**.
- Pooled descriptive ranked_cal vs oracle L3+/L4+/L5+: [24, 13, 2] vs [33, 17, 2] (gap [9, 4, 0]).

