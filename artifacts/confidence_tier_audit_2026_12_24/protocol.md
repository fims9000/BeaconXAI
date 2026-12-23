# Confidence-qualified gate certification — TRAIN-only read-only protocol (24 Dec 2026)

Status: **pre-specified before computing any certified tier or evaluation metric.**
Prior to writing this file only the saved schemas were inspected (row keys,
`gates` booleans, `labels`, `working_gate_diagnostics`, `config`, per-file row
counts/level histograms). No Clopper–Pearson tier assignment, calibration,
risk–coverage, LODO or redistribution statistic had been computed when this
protocol was frozen. All inputs are existing saved TRAIN-only JSON artifacts.
`aeon` is never imported, no dataset array is loaded, no TEST file/array is read,
no existing repository file is modified or committed. New files are written
only under `artifacts/confidence_tier_audit_2026_12_24/`.

## 1. Data

- **42 clean blocks** loaded exactly as in
  `artifacts/selective_v3_2026_12_22/analyze_v3.py::load_clean_blocks`
  (30 files `artifacts/next_clean_candidate_2026_12_19/features/` + 24 files
  `artifacts/replication_candidate_2026_12_19/features/`, 12 duplicate block
  keys collapsed; all `target_selection="working"`,
  `candidate_selection="length_balanced"`, `official_test_arrays_read=false`,
  `loader_rejects_non_train=true`). 60 cards/block, 2520 cards, 1765 issued,
  782 L3+, 427 L4+, 167 L5+. Official levels 0–5 and `labels.L3/L4/L5` are
  used unchanged as the comparator and as evaluation labels.
- **24 dev feature JSON files** listed in
  `artifacts/preverification_policy_v2_2026_12_23/protocol.md` §1.2 (8 datasets:
  middle_phalanx_tw 3, bone_prob_age_group 2, flood_modeling1_disc 4,
  flood_modeling2_disc 3, flood_modeling3_disc 3, asphalt_regularity_uni 4,
  asphalt_pavement_type_uni 4, sleep 1). All verified
  `official_test_arrays_read=false`, `target_selection="working"`,
  `candidate_selection="length_balanced"`. Each file is evaluated separately
  with `k = ceil(0.25 * n_rows)` (k=30 for 120 rows, k=23 for 90 rows, k=15 for
  60 rows); pooled dev metrics are secondary.
- Scope is TRAIN-only saved artifacts. No TEST or submission decision is made.

## 2. Stored gate evidence actually available (audit, do not fabricate counts)

Per issued row the artifacts store six `gates` booleans: `transport_pass`,
`specificity_calibrated`, `minimal`, `seam_pass`, `noise_stable`,
`delay_pass_unchanged`. Verified on all 2520 block rows and all 24 dev files:
official level is exactly the deterministic function of `issued` + these
booleans (L1 = transport fail; L2 = transport pass, specificity fail;
L3+ = issued & transport_pass & specificity_calibrated; L4+ = L3 plus
minimal & seam_pass & noise_stable; L5+ = L4 plus delay_pass_unchanged).

Available counts / evidence limits:

| Evidence | Stored | Count available? |
|---|---|---|
| Transport (held-out donors) | `transport_pass` boolean; `features.working_donors_n = 2` on all issued rows; `explainer.py` defaults held-out donors to `pool[2:4]` (2 donors) | No per-card donor pass count; on pass we conservatively take 2/2; held-out count is a code default, not stored per row. |
| Specificity (random controls) | `specificity_calibrated` boolean; config `n_random=100`, `specificity_threshold=0.10` (all block configs; dev configs have n_random=100/threshold=0.1) | No raw wrong-flip count stored (row has no `specificity`/`audit` dict and no `g_random_*` feature). Gate semantics: `wrong_any` false AND random flip rate <= 0.10, i.e. at most 10/100 wrong flips. Conservative pass evidence = 90/100 correct; optimistic sensitivity = 0/100 wrong flips (100/100). Neither is fabricated as observed count; both are bounds implied by the gate contract. |
| Noise stability | `noise_stable` boolean; `working_gate_diagnostics.g_noise_rank_count` in `{0..5}` on 42/42 blocks and 9/24 dev files (verified `noise_stable == (count >= 4)`) | Yes where present. On the 15/24 wd-empty dev files (all extra_trees 120/90-row sets: 3 MTW, 2 flood1, 3 flood2, 3 flood3, 2 asphalt_regularity, 2 asphalt_pavement) count is absent; `noise_repeats=5` is the global default (some dev config dicts omit the key). Conservative pass evidence on absent count: 4/5 (weakest count compatible with `noise_stable=true`). |
| Seam / minimal / delay | booleans `seam_pass`, `minimal`, `delay_pass_unchanged` | Single structural checks, not replicated sampling; treated as **hard deterministic constraints** (pass = Boolean true), NOT as binomial CP bounds. `minimal` is stored true for all issued rows in blocks/dev; still required as hard constraint. |

`working_gate_diagnostics.g_spec_rank` (ranking-seed specificity) is **not** the
final `specificity_calibrated` gate (they disagree on 30/1765 issued block rows)
and is not used as a count. `W`/`baseline_W` is not used to infer counts.

## 3. Exact Clopper–Pearson lower bounds and tiers

Two-sided nominal 95% Clopper–Pearson lower bound for x successes in n trials:
`CP_L(x,n) = Beta.ppf(0.025; x, n-x+1)` (0 if x=0). Values used:
| Gate | Passed evidence | CP_L (two-sided 95%) |
|---|---|---|
| Transport | 2/2 held-out donors | 0.158114 |
| Specificity (conservative) | 90/100 correct (≤10 wrong flips) | 0.823753 |
| Specificity (optimistic sensitivity) | 100/100 correct (0 wrong flips) | 0.963783 |
| Noise | k/5 repeats, k∈{0..5} | k=4: 0.283584; k=5: 0.478176 (lower k below gate) |
| Noise, count absent & stable | conservative 4/5 | 0.283584 |
| Seam/minimal/delay | Boolean hard constraints | no CP bound (not sampling counts) |

Pre-specified per-gate lower-bound thresholds: `τ_T = 0.15`, `τ_S = 0.80`,
`τ_N = 0.40`. Primary certified tiers (nested, `cp_level`):

- **L3^cp**: issued AND `transport_pass` AND `specificity_calibrated` AND
  `q_T >= τ_T` AND `q_S >= τ_S`. Nominal joint lower-bound certificate
  `B3 = τ_T * τ_S = 0.12`.
- **L4^cp**: L3^cp AND `minimal` AND `seam_pass` AND `noise_stable` AND
  `q_N >= τ_N`. This requires 5/5 stored noise evidence (4/5 has
  CP_L=0.2836 < 0.40; missing count conservatively 4/5 therefore also fails).
  `B4 = τ_T * τ_S * τ_N = 0.048`.
- **L5^cp**: L4^cp AND `delay_pass_unchanged`. `B5 = 0.048` (delay is a hard
  deterministic constraint, not a sampling bound).
- Official levels 0–2 map to `cp_level` 0/1/2 as in official definitions; any
  official L3+ card failing a certified threshold is downgraded to the highest
  tier it satisfies (so certified tiers can only demote, never promote).

Thresholds are fixed before scoring; they are anchored to the evidence values
(`τ_T` just below 2/2 CP_L, `τ_S` below conservative 90/100 CP_L, `τ_N` between
4/5 and 5/5 CP_L). Sensitivity: specificity optimistic; `τ_N=0.28` (admits
4/5 and missing-count conservative 4/5); transport donor n=1 (CP_L=0.025 kills
all tiers); one-sided 95% CP lower bounds (0.2236/0.8562/0.5493/0.3432) give
the same tier memberships at these thresholds.

## 4. Endpoints

### E1 — Calibration on the 24 dev files (primary falsifiable criterion part 1)
For each tier ℓ∈{3,4,5} and each dev file separately, certified set =
cards with `cp_level >= ℓ`; target = `labels.Lℓ` (L3 for tier3, L4 for tier4,
L5 for tier5); realized precision = fraction of certified cards that are
official Lℓ+. Compare with nominal lower bound `B_ℓ`. A file passes tier ℓ if
realized precision >= `B_ℓ` (with denominator files having >=1 certified card
at tier ℓ). Report counts and rates for non-vacuous files and for all 24 files
(empty files marked vacuous, not silently passed). Also report pooled dev
precision among certified cards per tier, coverage of certified tiers, and
calibration on the 42 blocks descriptively.

### E2 — Risk–coverage and LODO transfer vs official L0–L5 (part 2)
Rankings: `official_level` (0–5) vs `cp_level` (0–5) vs `cp_strength` =
product of the CP lower bounds of the gates required for the target tier
(`q_T*q_S` for L3 target; `q_T*q_S*q_N*I(minimal&seam&noise_stable)` for L4
target; positive only on the corresponding gate-pass set, varying within it by
noise evidence). Targets: **L3+ primary**, L4+ secondary.

- **Top-25% precision**: per block (42, k=15 of 60) and per dev file
  (k=ceil(0.25*n)), select top k by descending score with deterministic
  tie-break by row order in the saved JSON; also report tie-aware min/max
  precision among score ties at the boundary. Report mean/median precision,
  pass rate at precision >= 0.80, and paired differences certified minus
  official.
- **Precision–coverage curve / area**: threshold step curve over unique scores;
  average precision `AP = Σ (R_n - R_{n-1}) * P_n` (ties grouped at one
  threshold), pooled over 42-block cards and over dev cards, plus macro mean
  over 42 blocks / 24 files. Precision at 25% coverage is reported as above.
- **LODO transfer (42 blocks)**: leave one of the 7 datasets out. On the other
  6 datasets select the score threshold whose training coverage is closest to
  0.25 (tie-break higher precision, then higher threshold); apply that
  threshold to the held-out dataset and report held-out coverage and precision
  for official level vs cp_level/cp_strength. Report macro mean over 7
  held-out datasets and paired Δ. Also report per-held-out-dataset AP and
  threshold-free precision@25% curves. (Tiers contain no learned parameters;
  LODO here only calibrates the operating threshold, preventing in-sample
  threshold cherry-picking.)

### E3 — Redistribution of levels and changes of positives/negatives
Cross-tab official level (0–5) vs `cp_level` (0–5) on 42 blocks and on dev
(separately, and per dataset). Count official L3+/L4+/L5+ cards retained at
`cp_level>=3/4/5`, demoted positives, and negatives promoted (expected 0 since
certified tiers require official gate passes); report coverage per tier,
per-block/per-file coverage distribution, and number of blocks/files with zero
certified L4^cp/L5^cp cards (vacuity).

## 5. Decision rule (pre-specified, from IDEAS Rank 3)

Classify as a **method** only if BOTH hold:
1. E1: for every certified tier with non-vacuous dev files, realized precision
   >= nominal lower bound `B_ℓ` on **>= 90% of dev files**; and
2. E2: certified tiers improve LODO precision at 25% coverage over official
   L0–L5 by **>= +5 percentage points** on the primary L3+ target (paired
   macro over held-out datasets), with AP delta reported alongside.
Otherwise classify as **measurement caution**, not a method. All results are
reported regardless of sign; no thresholds or endpoints are changed after
scoring. Small n, discrete booleans, missing raw specificity/transport counts,
15/24 dev files without noise counts, held-out-donor count inferred from code,
and deterministic gate-defined labels (ceiling effect) are explicit limits.
