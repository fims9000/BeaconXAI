# Multi-donor working-consensus BEACON search — summary (21 Dec 2026)

Protocol: `artifacts/multidonor_consensus_2026_12_20/protocol.md` (including
Amendment A1). Exploratory development on official **TRAIN only**;
`official_test_arrays_read: false`; strict own loader wrapper + imported aeon
train-only guard active (self-test rejected `split="test"` twice). All new
files live under `artifacts/multidonor_consensus_2026_12_20/`; no existing
repository file was modified; no commit/push. Commands ran with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

Hypothesis tested: requiring single-interval masks to flip **k working target
donors** (k=3 or 4) before auditing/issuance raises transport pass and
selective precision at a coverage/budget cost, compared with the existing k=2
baseline under identical leak-free rules and paired cases.

## Scope, controls, screening disclosure

- Target configs (5 combos): MPAG `extra_trees_current12`/`short7_b25`;
  Computers `logreg_flat`/`mixed_b25`; Computers `mlp_flat`/`mixed_b25`;
  ProximalPhalanxTW `extra_trees_current12`/`mixed_b25`;
  DistalPhalanxOutlineAgeGroup `extra_trees_current12`/`short7_b25`.
- Seeds `20262101..20262105`, 12 cases/split = 60 pairs/combo, 300 paired
  cases per k (900 rows). Frozen splits/model factories/config lengths from
  `artifacts/replication_candidate_2026_12_19/run_dev.py`.
- **Target selection:** fixed second-best target (highest-probability
  alternative from `probs_before` only), identical across k and leak-free;
  explicitly documented alternative permitted by the task (not
  `explain_best_target(selection="working")`, which for multiclass selects
  among targets using working W). For binary Computers this equals the unique
  alternative target used by `explain_best_target`.
- **Candidate selection:** `length_balanced` over working-success masks
  (min working margin across all k donors), audit cap `config.budget=25`.
- **Consensus mechanism:** k=2 uses `work=pool[:2]`, `held=pool[2:4]` and
  exact existing controls/gates on the 2 working windows. k=3/4 use
  `work=pool[:k]`, `held=pool[k:k+2]`; sequential search requires a flip on
  every working donor; all working margins, random-specificity controls,
  seam-working, noise, delay-unchanged, and delay-equivariance use all k
  working donors; held-out donors are never used for selection/controls and
  appear only in transport and the existing `seam_pass` gate. Graceful
  refusal `insufficient_target_donors` if `len(pool)<k+2`.
- **Budget cap:** hard per-case cap 8000 windows for T<=100 configs; 30000 for
  T=720 Computers (baseline grid alone 8618 masks; historical baseline mean
  ~13.6k calls/card), same cap across k within a config. Independent
  `CountingModel`/`model_calls` counters agreed on every row; all rows within
  budget. T80 k=4 hit cap in a few cases (skips below).
- **Screening disclosure:** seed `20262101` only (60 paired cases/k,
  `screening_report.json`) preceded the final 5-seed run. Screening pooled
  k2/k3/k4: issued 45/40/37, L3+ 27/27/27, L4+ 13/15/15, L5+ 8/8/6,
  transport/issued 0.711/0.775/0.838, W top25 L3 0.667/0.800/0.867, SC6
  LOSO/WG top25 L3 0.800/0.733 vs 0.933/0.933 vs 0.933/0.933. Amendment A1
  carried both k=3 and k=4 to the final run (both met promised criterion);
  seed 20262101 remains in final 5 seeds, and excluding-screen-seed results
  are reported below.
- **k=2 validation:** on both binary Computers blocks (logreg/MLP) 120/120
  rows matched archived replication TRAIN blocks on issued, level,
  failure_reason, gates, W, classes, target_probability_after, and candidate
  counts; `model_calls` delta was exactly -1 on all 120 rows (fixed-target
  path omits `explain_best_target`'s extra pre-explain `probs_before` call).
  (`screening_report.json` was written before the comparator was refined to
  ignore pre-splice probability absent on refusal cards; the final
  `report.json` validation has 0 mismatches.)
- **SC6-like selective metric:** exact 6 working-only features
  (`p_target_after`, `margin_top1_top2_after`, `interval_len_frac`,
  `dist_work_ratio_bank`, `donor_p_target_work_mean`,
  `target_pool_frac_correct`), equal-weight oriented empirical-CDF rank
  average `SC6_rankavg` cross-fitted by LOSO and window-grouped GroupKFold,
  top-25%-pooled precision at coverage 25% (pass = precision>=0.80 and
  coverage>=0.25 per block). Pooled SC6 numbers concatenate blocks and are
  not the same as per-block cross-fit; both are shown.

## Pooled results (5 seeds, 300 paired cases/k)

| Method | Issued | Raw | L3+ | L4+ | L5+ | Transport/issued | Specificity/issued | Noise/issued | Delay/issued | mean calls | max calls | mean s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| consensus_k2 | 203/300 (67.7%) | 203 | 99 (33.0%) | 67 (22.3%) | 28 (9.3%) | 63.5% | 77.8% | 63.1% | 38.9% | 6482 | 23917 | 0.661 |
| consensus_k3 | 177/300 (59.0%) | 177 | 95 (31.7%) | 62 (20.7%) | 22 (7.3%) | 72.9% | 76.8% | 66.7% | 37.3% | 7165 | 29983 | 0.652 |
| consensus_k4 | 169/300 (56.3%) | 169 | 111 (37.0%) | 73 (24.3%) | 23 (7.7%) | 84.6% | 80.5% | 68.6% | 35.5% | 7878 | 29992 | 0.879 |

Level counts (L0..L5): k2 `{0:97,1:74,2:30,3:32,4:39,5:28}`; k3
`{0:123,1:48,2:34,3:33,4:40,5:22}`; k4 `{0:131,1:26,2:32,3:38,4:50,5:23}`.
Seam pass among issued: 98.5% / 97.7% / 95.3%; minimal 100% all (single
interval). Wrong-class-any issued rate 11.8% / 11.9% / 12.4%; mean random flip
rate 0.115 / 0.111 / 0.093.

Key pooled reading: k=4 raises transport pass among issued by +21.1 pp and
L3+/L4+ counts slightly (+12/+6 of 300) while cutting issued by 34 cases
(-16.7% relative); L5+ and delay-unchanged fall because the stricter all-k-4
delay/noise/seam controls reject more cards. k=3 is not an improvement: L3+
95 vs 99, L4+ 62 vs 67, L5+ 22 vs 28, issued 177.

### Per combo

| Combo | Method | Issued | Raw | L3+ | L4+ | L5+ | Transport/iss | Spec/iss | Noise/iss | Delay/iss | mean/max calls | mean s | audited | insuff | budget skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Computers logreg mixed | k2 | 50 | 50 | 32 | 31 | 11 | 0.660 | 0.980 | 0.960 | 0.340 | 13618/19943 | 0.395 | 19.9 | 0 | 0 |
| | k3 | 49 | 49 | 29 | 28 | 8 | 0.653 | 0.918 | 0.959 | 0.265 | 15135/24266 | 0.412 | 19.2 | 0 | 0 |
| | k4 | 47 | 47 | 37 | 33 | 10 | 0.830 | 0.957 | 0.979 | 0.234 | 16601/28367 | 0.440 | 18.8 | 0 | 0 |
| Computers MLP mixed | k2 | 51 | 51 | 28 | 27 | 13 | 0.608 | 0.863 | 0.902 | 0.392 | 13639/23917 | 0.422 | 19.9 | 0 | 0 |
| | k3 | 47 | 47 | 26 | 24 | 10 | 0.660 | 0.851 | 0.872 | 0.340 | 15216/29983 | 0.715 | 17.7 | 0 | 2396 |
| | k4 | 45 | 45 | 29 | 28 | 9 | 0.733 | 0.911 | 0.911 | 0.333 | 16331/29992 | 0.901 | 16.4 | 0 | 4194 |
| DPAG extra_trees short7 | k2 | 42 | 42 | 21 | 1 | 1 | 0.667 | 0.714 | 0.286 | 0.429 | 1537/4208 | 0.825 | 9.9 | 0 | 0 |
| | k3 | 36 | 36 | 20 | 2 | 0 | 0.778 | 0.750 | 0.333 | 0.389 | 1856/6193 | 0.737 | 8.6 | 2 | 0 |
| | k4 | 34 | 34 | 23 | 3 | 1 | 0.912 | 0.765 | 0.353 | 0.412 | 2228/7969 | 1.236 | 8.2 | 2 | 395 |
| MPAG extra_trees short7 | k2 | 42 | 42 | 16 | 7 | 3 | 0.667 | 0.643 | 0.476 | 0.333 | 1958/4092 | 1.116 | 13.8 | 0 | 0 |
| | k3 | 33 | 33 | 19 | 8 | 4 | 0.879 | 0.667 | 0.545 | 0.455 | 2346/5989 | 1.003 | 12.0 | 9 | 0 |
| | k4 | 31 | 31 | 21 | 9 | 3 | 0.935 | 0.710 | 0.548 | 0.419 | 2780/7853 | 0.969 | 11.4 | 13 | 0 |
| ProximalPhalanxTW ET mixed | k2 | 18 | 18 | 2 | 1 | 0 | 0.500 | 0.444 | 0.111 | 0.556 | 1656/5469 | 0.545 | 6.2 | 8 | 0 |
| | k3 | 12 | 12 | 1 | 0 | 0 | 0.750 | 0.167 | 0.000 | 0.667 | 1269/7580 | 0.392 | 4.4 | 42 | 0 |
| | k4 | 12 | 12 | 1 | 0 | 0 | 0.917 | 0.167 | 0.000 | 0.583 | 1451/8000 | 0.849 | 3.0 | 42 | 679 |

ProximalPhalanxTW is severely limited under fixed second-best target: many
cases have only 3-4 target-class correct donors, so k=3/4 systematically
refuse (`insufficient_target_donors` 42/60); its guiding signal is negligible.
Excluding it, k=4 improved L3+ and L4+ in 4/5 combos and transport in all 5
(Computers MLP transport +12.5 pp, L3 +1; DPAG L3 +2, transport +24.5 pp;
MPAG L3 +5, transport +26.8 pp; Computers logreg L3 +5, transport +17.0 pp).

## Selective metrics (W / top-25% / SC6-like)

Pooled over 300 pairs:

| Method | W AP L3 | W AP L4 | W>=1 L3 prec@cov | W top25 pool L3 | W top25 pool L4 | W top25 seed L3 | SC6 LOSO top25 L3 | SC6 WG top25 L3 | SC6 top25 L4 L/W |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| k2 | 0.629 | 0.644 | 65.4% @ 34.7% | 50/75=66.7% | 49/75=65.3% | 48/75=64.0% | 50/75=66.7% | 51/75=68.0% | 57.3%/57.3% |
| k3 | 0.627 | 0.626 | 63.6% @ 33.0% | 49/75=65.3% | 48/75=64.0% | 51/75=68.0% | 48/75=64.0% | 49/75=65.3% | 52.0%/52.0% |
| k4 | 0.756 | 0.737 | 76.8% @ 33.0% | 59/75=78.7% | 56/75=74.7% | 63/75=84.0% | 60/75=80.0% | 61/75=81.3% | 58.7%/58.7% |

Per-block SC6_rankavg top-25% pooled L3 precision (LOSO / WG; bold pass >=80%
at coverage 25%):

| Combo | k2 | k3 | k4 |
|---|---|---|---|
| Computers logreg mixed | 12/15 (80.0%) / 12/15 (80.0%) **PASS/PASS** | 13/15 (86.7%) / 13/15 (86.7%) **PASS/PASS** | 14/15 (93.3%) / 14/15 (93.3%) **PASS/PASS** |
| Computers MLP mixed | 9/15 (60.0%) / 9/15 (60.0%) | 6/15 (40.0%) / 7/15 (46.7%) | 9/15 (60.0%) / 8/15 (53.3%) |
| DPAG extra_trees short7 | 3/15 (20.0%) / 4/15 (26.7%) | 5/15 (33.3%) / 6/15 (40.0%) | 8/15 (53.3%) / 10/15 (66.7%) |
| MPAG extra_trees short7 | 11/15 (73.3%) / 10/15 (66.7%) | 11/15 (73.3%) / 11/15 (73.3%) | 11/15 (73.3%) / 12/15 (80.0%) **WG PASS** |
| Proximal ET mixed | 2/15 (13.3%) / 2/15 (13.3%) | 1/12 / 1/12 | 1/12 / 1/12 |

Selective reading: k=4 improves W-based precision consistently (W top25 L3
66.7→78.7 pooled, 64.0→84.0 seed-stratified; W>=1 65.4→76.8%) and improves
per-block SC6 precision in Computers logreg, DPAG, MPAG, but not Computers
MLP; L4 selective precision remains ~58.7% pooled and is not solved. The
strong pooled SC6 80.0/81.3% for k4 mixes datasets/models and should not be
read as per-block generalization (per-block passes: k2 2 modes on 1 combo;
k3 2 modes on 1 combo; k4 3 mode-combo passes across 2 combos). W is a
working gate proxy with circularity caveat; SC6 is the independent feature
score.

## Paired comparisons (same cases, ref→method; exact McNemar p descriptive)

| Contrast | Issued | L3+ | L4+ | L5+ | Transport among both-issued | mean calls |
|---|---|---|---|---|---|---|
| k3 vs k2 | 203→177 (26/0, p=3e-8) | 99→95 (17/13, p=0.585) | 67→62 (13/8, p=0.383) | 28→22 (8/2, p=0.109) | 125→129 (10/14, p=0.541) | 6482→7165 |
| k4 vs k2 | 203→169 (34/0, p=1.2e-10) | 99→111 (16/28, p=0.096) | 67→73 (14/20, p=0.392) | 28→23 (11/6, p=0.332) | 125→143 (11/29, p=0.0064) | 6482→7878 |
| k4 vs k3 | 177→169 (8/0, p=0.0078) | 95→111 (4/20, p=0.0015) | 62→73 (5/16, p=0.0266) | 22→23 (5/6, p=1.0) | 129→143 (5/19, p=0.0066) | 7165→7878 |

Gate discordance among both-issued (k4 vs k2, n=169): transport 125→143
(11/29, p=0.0064); specificity 127→136 (6/15, p=0.078); seam 167→161 (6/0,
p=0.031, worse); noise 120→116 (4/0); delay-unchanged 73→60 (15/2,
p=0.0023, worse). For k3 vs k2 among both-issued (n=177): transport 125→129
(10/14, p=0.54), specificity 134→136 (7/9), noise 122→118 (4/0), delay 74→66
(11/3, p=0.057).

Per combo paired L3/L4 (k4 vs k2): Computers logreg 32→37 (4/9) / 31→33
(6/8); Computers MLP 28→29 (7/8) / 27→28 (7/8); DPAG 21→23 (2/4) / 1→3
(0/2); MPAG 16→21 (1/6) / 7→9 (0/2); Proximal 2→1 (2/1) / 1→0 (1/0).
k3 vs k2 was ≤ in three combos and only improved MPAG/DPAG slightly.

Per-seed pooled L3/L4/L5:
- seed 20262101: k2 27/13/8; k3 27/15/8; k4 27/15/6
- seed 20262102: k2 13/13/4; k3 12/11/1; k4 17/15/4
- seed 20262103: k2 21/14/6; k3 21/12/5; k4 26/15/6
- seed 20262104: k2 22/14/5; k3 16/9/3; k4 22/13/3
- seed 20262105: k2 16/13/5; k3 19/15/5; k4 19/15/4

Excluding screening seed 20262101 (240 cases): k2 issued 158, L3/L4/L5
72/54/20, transport/issued 61.4%; k3 137, 68/47/14, 71.5%; k4 132,
84/58/17, 84.8%. Paired k4 vs k2 excluding screen: L3 72→84, L4 54→58,
issued 158→132. Thus the L3/L4/transport k4 gains are not driven only by the
screening seed.

## Budget, donor, and caveat notes

- Donor-insufficient refusals: k2 8/300, k3 53/300, k4 57/300 (mainly
  6-class ProximalPhalanxTW target pools of 3-4, plus MPAG/DPAG cases with
  4-5 target donors). This is a real coverage cost when donor banks are thin.
- Budget cap 8000 (T<=100) / 30000 (T=720): no search/grid truncation; k2
  max 23917; k3 max 29983; k4 max 29992. k4 audited fewer candidates on
  Computers MLP (mean 16.4 vs 19.9; 4194 skipped candidate attempts), DPAG
  (8.2 vs 9.9; 395 skips), Proximal (3.0 vs 6.2; 679 skips). Mean calls rise
  6482→7878 (+21.6% k4 vs k2) and mean seconds 0.661→0.879 (+33% k4, T80
  extra_trees dominating); k3 mean calls 7165.
- Fixed second-best target (not best-target) makes ProximalPhalanxTW much
  harder than archived best-target blocks (issued 18/60 vs ~58/60), so that
  combo is a weak test of consensus and is disclosed as such. Multiclass
  numbers here are not identical to archived best-target selective metrics.
- k changes the held-out donor slice too (`pool[k:k+2]` vs `pool[2:4]`, farther
  donors), so the transport increase reflects both stronger masks and a
  different donor slice; it is not a fixed-holdout causal decomposition.
- Strict all-k working controls make noise/delay/seam-working gates stricter;
  k=4 loses some L5+ cards (23 vs 28) and delay-unchanged pass.
- Exploratory reused official-TRAIN splits; Wilson/McNemar p-values are
  descriptive, no confirmatory claim. `W` is working-only but partly circular
  with working gate components; pooled SC6 mixes blocks; per-combo pass table
  is the honest selective measure.

## Decision and recommendation

- **k=3: reject (negative).** Transport pass rises (63.5→72.9%) but L3+/L4+/L5+
  and selective precision do not improve, while issued drops and 53 donor
  refusals occur.
- **k=4: conditional, precision/transport-oriented gain, not free.** It
  raises transport pass among issued from 63.5% to 84.6% (paired p=0.0064
  among both-issued), adds +12 L3+ and +6 L4+ of 300 with L3+ never lower on
  any seed and improved on 4/5 combos (negative only on sparse Proximal fixed
  target), raises W top25/SC6 precision in the stronger blocks, but costs
  34 issued cards (coverage -16.7% relative), 57 donor-insufficient refusals,
  +21.6% mean calls and budget skips on T720 MLP / some T80 cases, lowers
  L5+ by 5, and does not solve L4+ selectivity. It should not replace k=2
  by default without a use-case/coverage trade-off decision.
- **Integration:** exact algorithm/pseudocode and additive prototype path
  (no existing files modified) are in `algorithm_spec.md`; executable
  prototype is `run_multidonor_consensus.py` (`run_k_case`,
  `audit_selected_k`, `audit_call_cost_k`).
- **Draft frozen unburned TEST protocol:** provided at
  `draft_frozen_protocol_computers_test.md` with frozen TRAIN-only SC6 ECDF
  reference `frozen_sc6_reference_computers_logreg_k4_train.json`; **not
  executed**, Computers TEST remains unburned. If k=4 is to be adopted,
  confirm on that unburned TEST under the frozen two-co-primary-criteria
  protocol first.

## Files

- `protocol.md` (+ Amendment A1)
- `run_multidonor_consensus.py`
- `screening_report.json`, `screening_run.log`
- `report.json` (900 rows, summaries, paired, validation), `final_run.log`
- `summary.md`
- `algorithm_spec.md`
- `draft_frozen_protocol_computers_test.md`,
  `frozen_sc6_reference_computers_logreg_k4_train.json`
