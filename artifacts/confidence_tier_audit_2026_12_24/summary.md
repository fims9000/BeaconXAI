# Confidence-qualified gate certification — TRAIN-only summary (24 Dec 2026)

Status: exploratory, TRAIN-only saved artifacts, no TEST/aeon/dataset loading, no existing files modified.

## 1. Stored evidence and CP bounds (two-sided 95%)

- Transport 2/2 held-out donors: CP lower = 0.1581 (threshold tau_T=0.15).
- Specificity conservative 90/100 (at most 10/100 wrong flips): CP lower = 0.8238; optimistic 100/100 = 0.9638 (threshold tau_S=0.8).
- Noise k/5: 4/5 = 0.2836, 5/5 = 0.4782 (threshold tau_N=0.4; missing count conservatively 4/5).
- Nominal joint certificate bounds: B3=0.120, B4=0.048, B5=0.048.
- Blocks: 42 blocks, 2520 rows; noise count available on 1765 issued rows, missing on 0; level mismatch 0; specificity-ranking gate disagreements 30.
- Dev: 24 files, 1680 rows; noise count available on 491 issued rows, missing on 1008; 15/24 files have no working_gate_diagnostics (15 expected: extra_trees 120/90-row sets).

## 2. Certified tier distribution and redistribution

- Block cp_level distribution: {'0': 755, '1': 717, '2': 266, '3': 508, '4': 165, '5': 109}
- Dev cp_level distribution: {'0': 181, '1': 518, '2': 178, '3': 649, '4': 123, '5': 31}
- Blocks official positives L3/L4/L5 = {'L3': 782, 'L4': 427, 'L5': 167}; retained = {'L3': 782, 'L4': 274, 'L5': 109}; demoted = {'L3': 0, 'L4': 153, 'L5': 58}; negatives promoted = {'L3': 0, 'L4': 0, 'L5': 0}; cp>official cards = 0.
- Blocks groups with zero certified at tier 3/4/5: {'3': 0, '4': 6, '5': 14}.
- Dev official positives L3/L4/L5 = {'L3': 803, 'L4': 678, 'L5': 133}; retained = {'L3': 803, 'L4': 154, 'L5': 31}; demoted = {'L3': 0, 'L4': 524, 'L5': 102}; negatives promoted = {'L3': 0, 'L4': 0, 'L5': 0}; cp>official cards = 0.
- Dev files with zero certified at tier 3/4/5: {'3': 0, '4': 15, '5': 16}.

## 3. Calibration on 24 dev files (E1)

| Tier | nominal B | non-vacuous files | pass non-vac | pass rate | vacuous files | pooled cert coverage | pooled realized precision |
|---|---|---|---|---|---|---|---|
| 3 | 0.120 | 24 | 24 | 100.0% | 0 | 47.8% | 100.0% |
| 4 | 0.048 | 9 | 9 | 100.0% | 15 | 9.2% | 100.0% |
| 5 | 0.048 | 8 | 8 | 100.0% | 16 | 1.8% | 100.0% |

Note: realized precision is 100% by construction because official L3+/L4+/L5+ labels are deterministic functions of the same stored gate booleans used by the certified tiers (ceiling/tautology caveat). Empty certified sets (especially L4^cp/L5^cp on dev files lacking noise counts) are vacuous, not passes.

## 4. Risk–coverage and LODO comparison (E2)

Primary target L3+; secondary L4+. Coverage denominator = all cards; top-k k=ceil(0.25*n) with stable row-order tie-break.

| Corpus/Target | Ranking | mean precision@25% | pass rate (>=0.80) | pooled precision@25% | pooled AP |
|---|---|---|---|---|---|
| 42 blocks / L3+ | official_level | 0.875 | 73.8% | 1.000 | 1.000 |
| 42 blocks / L3+ | cp_level | 0.875 | 73.8% | 1.000 | 1.000 |
| 42 blocks / L3+ | cp_strength | 0.875 | 73.8% | 1.000 | 1.000 |
| 42 blocks / L4+ | official_level | 0.594 | 35.7% | 0.678 | 1.000 |
| 42 blocks / L4+ | cp_level | 0.529 | 23.8% | 0.614 | 0.837 |
| 42 blocks / L4+ | cp_strength | 0.594 | 35.7% | 0.678 | 1.000 |
| 24 dev / L3+ | official_level | 0.986 | 100.0% | 1.000 | 1.000 |
| 24 dev / L3+ | cp_level | 0.986 | 100.0% | 1.000 | 1.000 |
| 24 dev / L3+ | cp_strength | 0.986 | 100.0% | 1.000 | 1.000 |
| 24 dev / L4+ | official_level | 0.961 | 91.7% | 1.000 | 1.000 |
| 24 dev / L4+ | cp_level | 0.861 | 79.2% | 0.871 | 0.880 |
| 24 dev / L4+ | cp_strength | 0.961 | 91.7% | 1.000 | 1.000 |

### LODO (leave-one-dataset-out threshold calibrated to 25% coverage on training datasets, 42 blocks)

| Target | Ranking | macro test precision | macro test coverage | macro AP (threshold-free) | macro precision@25% (matched, TF) | micro test precision | micro coverage |
|---|---|---|---|---|---|---|---|
| L3+ | official_level | 1.000 | 0.267 | 1.000 | 0.967 | 1.000 | 0.267 |
| L3+ | cp_level | 1.000 | 0.310 | 1.000 | 0.967 | 1.000 | 0.310 |
| L3+ | cp_strength | 1.000 | 0.310 | 1.000 | 0.967 | 1.000 | 0.310 |
| L4+ | official_level | 0.733 | 0.267 | 1.000 | 0.637 | 0.635 | 0.267 |
| L4+ | cp_level | 0.546 | 0.310 | 0.790 | 0.557 | 0.546 | 0.310 |
| L4+ | cp_strength | 1.000 | 0.169 | 1.000 | 0.637 | 1.000 | 0.169 |

Note: threshold-calibrated LODO can land at different realized coverages (e.g., L4+ cp_strength 16.9% vs official 26.7%); the matched-coverage 'macro precision@25% (TF)' column selects top 25% per held-out dataset without threshold calibration and is the apples-to-apples 25%-coverage comparison. AP deltas are 0.000 for both L3+ and L4+ (ceiling: official levels and gate-strength scores share the same gate-defined labels).

LODO deltas (certified minus official, macro precision at ~25% coverage):
- L3+: cp_level - official = 0.000; cp_strength - official = 0.000; matched@25% TF deltas: cp_level 0.000, cp_strength 0.000; AP delta cp_level = 0.000; AP delta cp_strength = 0.000.
- L4+: cp_level - official = -0.187; cp_strength - official = 0.267; matched@25% TF deltas: cp_level -0.079, cp_strength 0.000; AP delta cp_level = -0.210; AP delta cp_strength = 0.000.

### Paired per-group precision@25% differences (cp_level minus official)

- Blocks L3+: mean diff 0.000, median 0.000, better/equal/worse = 0/42/0.
- Dev L3+: mean diff 0.000, median 0.000, better/equal/worse = 0/24/0.
- Blocks L4+: mean diff -0.065, median 0.000, better/equal/worse = 0/27/15.
- Dev L4+: mean diff -0.100, median -0.099, better/equal/worse = 0/9/15.

## 5. Sensitivity

| Variant | block cp dist | dev cp dist | dev L4 nonvac | dev L4 pass rate | dev L4 pooled cov |
|---|---|---|---|---|---|
| primary_conservative | {'0': 755, '1': 717, '2': 266, '3': 508, '4': 165, '5': 109} | {'0': 181, '1': 518, '2': 178, '3': 649, '4': 123, '5': 31} | 9 | 100.0% | 9.2% |
| specificity_optimistic_0_of_100 | {'0': 755, '1': 717, '2': 266, '3': 508, '4': 165, '5': 109} | {'0': 181, '1': 518, '2': 178, '3': 649, '4': 123, '5': 31} | 9 | 100.0% | 9.2% |
| specificity_tau_0.85_conservative | {'0': 755, '1': 717, '2': 1048} | {'0': 181, '1': 518, '2': 981} | 0 | NA | 0.0% |
| noise_tau_0.28_admits_4_of_5 | {'0': 755, '1': 717, '2': 266, '3': 355, '4': 260, '5': 167} | {'0': 181, '1': 518, '2': 178, '3': 125, '4': 545, '5': 133} | 24 | 100.0% | 40.4% |
| transport_n_held_1 | {'0': 755, '1': 717, '2': 1048} | {'0': 181, '1': 518, '2': 981} | 0 | NA | 0.0% |

## 6. Decision (pre-specified falsifiable rule)

- E1 calibration criterion passed: **True** (details: {"3": {"n_nonvacuous_files": 24, "n_vacuous_files": 0, "pass_rate_nonvacuous": 1.0, "pass_rate_all24_vacuous_strict": 1.0, "pass_rate_all24_vacuous_lenient": 1.0, "ok_ge_0.90": true}, "4": {"n_nonvacuous_files": 9, "n_vacuous_files": 15, "pass_rate_nonvacuous": 1.0, "pass_rate_all24_vacuous_strict": 0.375, "pass_rate_all24_vacuous_lenient": 1.0, "ok_ge_0.90": true}, "5": {"n_nonvacuous_files": 8, "n_vacuous_files": 16, "pass_rate_nonvacuous": 1.0, "pass_rate_all24_vacuous_strict": 0.3333333333333333, "pass_rate_all24_vacuous_lenient": 1.0, "ok_ge_0.90": true}}).
- E2 LODO improvement criterion (>= +5 pp at 25% coverage, L3+): **False**; L3+ cp_level delta = 0.000; L4+ cp_level delta = -0.187.
- Verdict: **MEASUREMENT_CAUTION_NOT_A_METHOD** (measurement caution, not a method).

## 7. Limits and honesty notes

- Official L3+/L4+/L5+ labels are deterministic gate conjunctions; certified tiers are subsets of those same gate-defined sets. Realized precision >= nominal lower bound is therefore partly tautological, and no ranking can exceed 100% precision at 25% coverage on L3+ (ceiling effect). This is why cosmetic relabelling is a serious risk.
- Raw transport donor counts and specificity random-flip counts are NOT stored; only booleans are stored. Specificity uses gate-contract conservative 90/100; transport assumes held-out donor count 2 from explainer.py default (working_donors_n=2 stored). Neither is an observed raw count.
- 15/24 dev files (extra_trees 120/90-row sets) have empty working_gate_diagnostics, so noise counts are unavailable; conservative handling treats stable as 4/5, which fails tau_N=0.40, leaving L4^cp/L5^cp vacuous there. This is a metadata-availability artifact, not evidence about gate quality.
- Small n (42 blocks, 24 dev files; 2 donors), discrete booleans, arbitrary-but-pre-specified thresholds; sensitivity table shows behavior under optimistic specificity, tau_S=0.85, tau_N=0.28, n_held=1.
- No TEST, no submission decision; all findings exploratory.
