# Dev bench arch5 — WVS (working-panel vote statistics) as selective score

**Status:** exploratory TRAIN/val only, **NOT confirmatory**; no official TEST arrays requested or read. Arch4 architecture/logic unchanged; only pre-gate working-panel vote statistics recorded from already-computed candidate evaluation (no extra model calls).

## Pre-specified rules (see `protocol.md`)

- Same arch4 wrapper/data/splits/model/card config/fallback/pooled transport (`m=8,k=4`); arch5 outcomes must equal arch4 case-by-case.
- WVS fields: `vote_sel` (selected mask working votes), `vote_pool_mean` (mean working votes over <=25 audited candidates), `n_vote_ge4` (count audited candidates with >=4 working votes), plus `vote_sel_frac` (selected votes / effective panel size).
- Selective scores on val top-25%: fixed margin (reference), vote_sel, vote_mean, n_vote_ge4, vote_sel_frac, rank combinations, lexicographic. Unissued cases hard-masked to -inf after WVS; ties broken by ascending case_index (fixed policy convention); tie-random expected precision reported as sensitivity.

## Per-dataset top-25% precision (hits/K)

| Dataset | n | K | fallback issued | arch4/base margin | vote_sel (tie-random) | vote_mean | n_vote_ge4 | vote_sel_frac | rank_combo_sel_margin |
|---|---:|---:|---:|---|---|---|---|---|---|
| PhalangesOutlinesCorrect | 150 | 38 | 0 | 32/38 / 26/38 | 36/38 (0.94) | 35/38 | 35/38 | 36/38 | 38/38 |
| DistalPhalanxOutlineCorrect | 150 | 38 | 0 | 35/38 / 33/38 | 34/38 (0.92) | 34/38 | 34/38 | 34/38 | 36/38 |
| MiddlePhalanxOutlineCorrect | 150 | 38 | 0 | 32/38 / 25/38 | 33/38 (0.81) | 29/38 | 29/38 | 33/38 | 35/38 |
| TwoPatterns | 150 | 38 | 47 | 13/38 / 14/38 | 27/38 (0.64) | 26/38 | 25/38 | 17/38 | 24/38 |
| ChlorineConcentration | 117 | 30 | 0 | 15/30 / 17/30 | 19/30 (0.59) | 17/30 | 17/30 | 19/30 | 17/30 |
| Strawberry | 150 | 38 | 0 | 30/38 / 23/38 | 34/38 (0.91) | 34/38 | 34/38 | 34/38 | 34/38 |
| FordA | 150 | 38 | 0 | 20/38 / 14/38 | 25/38 (0.65) | 19/38 | 21/38 | 25/38 | 24/38 |
| ElectricDeviceDetection | 150 | 38 | 0 | 7/38 / 21/38 | 12/38 (0.29) | 13/38 | 11/38 | 12/38 | 6/38 |
| SharePriceIncrease | 150 | 38 | 65 | 8/38 / 8/38 | 16/38 (0.47) | 16/38 | 16/38 | 13/38 | 10/38 |
| Yoga | 75 | 19 | 0 | 14/19 / 10/19 | 10/19 (0.53) | 6/19 | 6/19 | 10/19 | 15/19 |
| SyntheticControl | 75 | 19 | 33 | 11/19 / 11/19 | 12/19 (0.52) | 12/19 | 12/19 | 12/19 | 11/19 |
| GunPointAgeSpan | 34 | 9 | 0 | 4/9 / 0/9 | 2/9 (0.20) | 1/9 | 2/9 | 2/9 | 1/9 |
| PowerCons | 45 | 12 | 0 | 11/12 / 9/12 | 11/12 (0.88) | 10/12 | 9/12 | 11/12 | 11/12 |

## Aggregate full 13-dataset bench (top-25% precision)

| Score | macro mean | macro median | micro hits/K | micro prec | tie-random micro | Δ micro vs arch4 margin | all-K issued ds | crit2>=0.80 ds |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| margin_fixed | 0.603 | 0.579 | 232/393 | 0.590 | 0.589 | +0.0 pp | 13/13 | 4/13 |
| vote_sel | 0.665 | 0.658 | 271/393 | 0.690 | 0.673 | +9.9 pp | 13/13 | 5/13 |
| vote_mean | 0.606 | 0.632 | 252/393 | 0.641 | 0.638 | +5.1 pp | 13/13 | 4/13 |
| n_vote_ge4 | 0.606 | 0.632 | 251/393 | 0.639 | 0.643 | +4.8 pp | 13/13 | 3/13 |
| vote_sel_frac | 0.638 | 0.633 | 258/393 | 0.656 | 0.643 | +6.6 pp | 13/13 | 5/13 |
| rank_combo_all3 | 0.598 | 0.632 | 250/393 | 0.636 | 0.635 | +4.6 pp | 13/13 | 3/13 |
| rank_combo_sel_mean | 0.604 | 0.632 | 251/393 | 0.639 | 0.637 | +4.8 pp | 13/13 | 4/13 |
| rank_combo_sel_margin | 0.647 | 0.632 | 262/393 | 0.667 | 0.667 | +7.6 pp | 13/13 | 5/13 |
| lex_sel_mean_v4 | 0.604 | 0.632 | 251/393 | 0.639 | 0.637 | +4.8 pp | 13/13 | 4/13 |

References on same 13 datasets / same K=393:

- Baseline fixed margin: macro mean 0.518, micro 211/393 = 0.537, all-K issued 12/13, crit2>=0.80 1/13.
- Arch4 fixed margin: macro mean 0.603, micro 232/393 = 0.590, all-K issued 13/13, crit2>=0.80 4/13.

All-K issued is 13/13 for arch4 and every WVS score (issue count already >=K everywhere); baseline is 12/13. Unissued cards are hard -inf and never selected.

## Robustness / secondary diagnostics (exploratory, post-hoc)

- Dataset direction for vote_sel vs arch4 margin: 9 improved, 1 tied, 3 degraded (Yoga -4/19, GunPointAgeSpan -2/9, DistalPhalanx -1/38).
- Dataset-level bootstrap of macro precision difference vote_sel - margin: +6.2 pp, 95% CI [-2.2, +14.4] pp (includes 0; n=13 datasets, exploratory).
- Tie sensitivity: vote_sel raw scores have large tie groups; tie-random micro precision 0.673 (vs deterministic case_index tie-break 0.690); still +8.2 pp over arch4 margin.
- Fallback/panel-type decomposition (post-hoc; micro precision): margin 232/393 = 0.590; vote_sel 271/393 = 0.690; nonfallback-flag-only 241/393 = 0.613; nonfallback then margin 239/393 = 0.608; nonfallback then vote_sel 271/393 = 0.690. Fallback cards have constant vote_sel=2/2 (wpn=2); raw vote_sel ranks all non-fallback cards (>=3) above fallback cards, so part of the gain in TwoPatterns/SharePrice is panel-type ordering, not vote magnitude.
- Within issued non-fallback cards only (n=929): pooled AUC vote_sel 0.606 vs margin 0.532 (vote_pool_mean 0.524, n_vote_ge4 0.536); vote magnitude has a modest within-panel signal, strongest in TwoPatterns/Phalanges/Chlorine/FordA/Strawberry, reversed in SharePrice/Yoga/GunPointAgeSpan.
- Pooled among all issued (n=1074) AUC: margin 0.545, vote_sel 0.656 (Δ=+0.111), vote_mean 0.598, n_vote_ge4 0.601.
- Spearman(vote_sel, flip_count) among issued = 0.577 (KILL threshold >0.90 not hit; post-hoc robustness check, Spearman(vote_sel, margin_before)=-0.093).

## WVS availability and unissued handling

- Issued cases: 1074/1074 have WVS (all fields consistent; 0 failures).
- Unissued (refusal/shortage) cases: 0/472 have WVS; all score fields are None and policy score is -inf. Breakdown: {'no_working_interval': 423, 'pooled_donor_shortage': 49}; 423 failed after working search (`no_working_interval`, votes searched but no selected candidate/pool, so no WVS), 49 shortage rows.
- All scores keep all-K issued = 13/13; no unissued card enters top-K.

## Verification

- `verify_arch5.py`: OVERALL=PASS (see `verify.log`).
- Outcomes match arch4 exactly on all 13 datasets (0 diffs, 1546 cases); model_calls identical (no extra calls); determinism PowerCons/SyntheticControl 0 diffs; WVS invariants 0 bad; margin policy exactly reproduces arch4.

## Verdict (exploratory dev bench only)

- WVS `vote_sel` improves top-25% precision over arch4 fixed margin: micro 0.690 vs 0.590 (+9.9 pp; tie-random 0.673); macro 0.665 vs 0.603 (+6.2 pp); vs baseline micro 0.537 / macro 0.518.
- Other WVS scores are weaker (micro 0.636–0.667); rank combinations do not beat vote_sel; all-K issued preserved (13/13).
- Robustness: mixed. 9/13 datasets improve, 3 degrade substantially (Yoga, GunPointAgeSpan, DistalPhalanx), dataset-bootstrap 95% CI of the macro gain includes 0, ties are heavy, and part of the gain is the non-fallback-vs-fallback panel-type ordering. Within non-fallback cards vote_sel AUC 0.606 vs margin 0.532 (modest, heterogeneous).
- GO rule from `.research/IDEAS_v5.md` (dev + HARTH >=0.78; >=+15 pp over arch4 margin 0.590/0.520; cluster-bootstrap lower >0.65; ΔAUC>=0.05; KILL if Spearman>0.90 or ΔAUC<0.03): dev arm fails (0.690 micro / 0.665 macro <0.78; +10.0/+6.2 pp <+15 pp); HARTH val not run in this artifact. KILL flags not hit (Spearman 0.577, ΔAUC 0.111), but **no GO**: record as exploratory partial signal, not robust enough to promote; no TEST opened.

## Provenance

- Runtime full bench: 549.07 s (jobs=4).
- Model: `extra_trees_current12`; base gate `pooled_transport_m8_k4_v2`.
- Code hashes:

  - `run_arch5_py`: `a01197b578042eada0acf1fb8f6d906b4ad3054efda975509169cb97512f1b7f`
  - `arch5_wrapper_py`: `5d81637e702bc56e6885e49a9f2ee4699f2d5360462d5e9b81c2b5fe60748ca8`
  - `arch4_run_py`: `07f8ab19828a60967422b5ad15bbe76682bf0dfe23ed90eccd1cc3bb03f1f5cd`
  - `arch4_wrapper_py`: `4692b1a782e7922185204a1ef7d3573d14e1d393652ea65d44a8d013c2b65d1c`
  - `baseline_run_dev_bench_py`: `03f922795e1ec2c7b7d3cb7da666652bc6dc7926d9b45aabec75fa6dc1faff95`
  - `baseline_pool_transport_wrapper_py`: `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
  - `explainer_py`: `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`
- Official TEST arrays read: False; requested: False.
