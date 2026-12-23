# BeaconXAI

Research codebase for **budgeted counter-evidence auditing** in black-box time-series models.

Repository scope: two original companion studies and an additional experimental counterfactual research track.

- **Part 1**: component localization (counter-evidence shortlisting, low budget).
- **Part 2**: risk auditing with adaptive budget (early stopping) and edge-server feasibility.

## Verified counterfactual cards: confirmatory one-shot TEST results (updated 21 December 2026)

The counterfactual-card line in `docs/beacon_2026/` now has a model-agnostic
`BeaconExplainer` API, CLI/replay/visualization, interval Shapley attribution,
donor-isolated verification and frozen one-shot confirmatory TEST runs
(protocols committed before opening TEST; all TESTs recorded in
[`artifacts/burned_tests.md`](artifacts/burned_tests.md)). The first three
legacy runs used all-target selection and are policy-level with erratum:

| Dataset (TEST) | Primary model | n | L3+ valid portable | L4+ strong_except_delay | L5+ strong_with_delay | Selective precision @ coverage |
|---|---|---:|---:|---:|---:|---|
| ElectricDevices | `mlp_flat` | 140 | **55.7%** (78/140) | **49.3%** (69/140) | 16.4% (23/140) | W=1: **84.1% @ 58.6%** |
| Wafer | `logreg_flat` | 40 | **57.5%** (23/40) | **57.5%** (23/40) | **30.0%** (12/40) | top-25%: **80.0% @ 25%** |
| LargeKitchenAppliances | `logreg_flat` | 60 | **43.3%** (26/60) | **36.7%** (22/60) | 8.3% (5/60) | top-25%: **100.0% @ 25%**; W=1: 95.7% @ 38.3% |

All three passed their frozen co-primary criteria on point estimates, **but
see the erratum**: these protocols used the legacy `explain_best_target`
ranking by `verification_level`, which includes held-out transport. They are
therefore **pre-registered issuance-policy results with selection on
verification gates**, not unbiased independent transport confirmation. The new
default is `explain_best_target(selection="working")` (working-only target
choice). See
[`docs/beacon_2026/selection_leakage_correction_ru.md`](docs/beacon_2026/selection_leakage_correction_ru.md)
and [`docs/beacon_2026/selective_calibration_ru.md`](docs/beacon_2026/selective_calibration_ru.md).

Clean leak-free follow-ups (`selection="working"` or binary fixed
second-best target; no held-out selection leakage):

| Dataset (TEST) | Primary model/config | n | L3+ | L4+ | L5+ | Selective (frozen policy) | Outcome |
|---|---|---:|---:|---:|---:|---|---|
| SyntheticControl | `logreg_flat`/`mixed_b25`, `margin_top` | 120 | **50.0%** | 47.5% | 4.2% | W=1: 67.4% @ 71.7% | criterion 1 PASS, criterion 2 FAIL |
| MiddlePhalanxOutlineAgeGroup | `extra_trees_current12`/`short7_b25`, `length_balanced` | 60 | **48.3%** | 25.0% | 16.7% | SC-core logistic+isotonic: **90.5% @ 35.0%** | **both criteria PASS** |
| Computers | `logreg_flat`/`mixed_b25`, multi-donor **k=4** | 60 | **68.3%** | 63.3% | 13.3% | frozen SC6 top-25%: 73.3% @ 25% | criterion 1 PASS, criterion 2 FAIL; baseline k=2 L3+ 66.7%, SC6 86.7%, L5+ 30.0% |
| DistalPhalanxOutlineAgeGroup | `logreg_flat`/`mixed_b25`, H1 top-25 | 55 | **45.5%** | 21.8% | 9.1% | H1 top-25%: 78.6% @ 25.5% | criterion 1 PASS, criterion 2 FAIL |
| PowerCons | `logreg_flat`/`mixed_b25`, short-mask top-25 | 120 | **56.7%** | 52.5% | 25.0% | short-mask top-25%: 73.3% @ 25% | criterion 1 PASS, criterion 2 FAIL |
| MiddlePhalanxTW | `extra_trees_current12`/`mixed_b25`, H4 top-25 | 128 | **64.8%** | 43.8% | 15.6% | H4 top-25%: **100% @ 25%** (32/32) | **both criteria PASS** |
| FloodModeling1_disc | `extra_trees_current12`/`mixed_b25`, SC6 top-25 | 80 | **60.0%** | 57.5% | 16.3% | SC6 top-25%: **95.0% @ 25%** (19/20) | **both criteria PASS** (gate-conditioned SC6 caveat) |
| FloodModeling3_disc | `extra_trees_current12`/`mixed_b25`, SC6 top-25 | 80 | **47.5%** | 42.5% | 2.5% | SC6 top-25%: **95.0% @ 25%** (19/20) | **both criteria PASS** (sibling-family replication; gate-conditioned SC6 caveat) |
| AsphaltRegularityUni | `extra_trees_current12`/`mixed_b25`, PV4 top-25 | 80 | **33.8%** | 30.0% | 8.8% | PV4 top-25%: 60.0% @ 25% (12/20) | criterion 1 PASS narrowly, criterion 2 FAIL (PV4 dev 88.9% → TEST 60%) |
| FloodModeling2_disc | `extra_trees_current12`/`mixed_b25`, SC6 top-25 | 55 | **21.8%** | 21.8% | 1.8% | SC6 top-25%: 78.6% @ 25.5% (11/14) | criterion 1 FAIL (21.8%), criterion 2 FAIL (public TEST class counts 186/15) |

ProximalPhalanxTW TEST (H4 protocol `e8fea92`) was opened and aborted by its
pre-registered sampling rule (class 0 had 2 TEST windows < 5; zero cards
evaluated); it is burned. A repository-wide audit
(`artifacts/test_usage_audit_2026_12_22.md`) found that older non-BEACON
studies had already opened official TEST splits for 36 datasets including
FreezerRegularTrain, FordA, FordB, Strawberry, TwoPatterns and eight UEA
datasets; those TESTs are excluded from clean candidates and the burned
registry was corrected.

External replication of the MPAG frozen selective recipe on four other
unburned TRAIN-only candidates (ProximalPhalanxTW, Computers,
DistalPhalanxOutlineAgeGroup, SemgHandSubjectCh2; 24 blocks) found **0/24
blocks passing the gate**; no replication TEST was opened. There are now four
clean leak-free positive confirmatory protocols (MPAG with SC-core isotonic;
MiddlePhalanxTW with H4 `decomp_T_W`; FloodModeling1_disc with SC6 top-25;
FloodModeling3_disc with SC6 top-25, a disclosed sibling-family replication),
all with post-hoc TRAIN selection; this is not a universal method. Here *clean
leak-free* means no held-out TEST-label leakage and no tuning on TEST. For
MiddlePhalanxTW/H4, `W` is a post-verification audit-gate composite
(`specificity_calibrated_ranking`, `seam_working_pass`, `minimal`,
`min(noise_ranking_both_flip/4, 1)`) and `ranked_cal` candidate selection maximizes the
same gate tuple, so the top-25% L3+/L4+ precision is partly post-verification
gate-composite selection, not prospective pre-verification triage; criterion 1
(absolute L3+ rate) is unaffected. Class-count erratum: the frozen protocol
mistakenly shows ProximalPhalanxTW TRAIN counts; actual MiddlePhalanxTW TRAIN
counts are 57/84/43/30/25/160 (no effect on sampling/metrics); see
`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md` and
`artifacts/review_mtw_positive_2026_12_22.md`. For FloodModeling1_disc/SC6,
SC6 uses post-edit/gate-conditioned features (`p_target_after`,
`margin_top1_top2_after`, `interval_len_frac`, selected-mask geometry) and
`ranked_cal` maximizes the same gate tuple; criterion 2 (19/20 = 95% L3+ at
25% coverage) is therefore gate-conditioned composite selection, partly by
construction, and its top-25% is 18/20 class 1 (class-1 L3+ 34/40 vs class-0
14/40); criterion 1 (L3+ 60.0%) is unaffected. Protocol typo W 24/45 (L4+)
vs actual W L3+ 27/45 is in
`artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`;
review: `artifacts/review_flood_positive_2026_12_22.md`. See
[`docs/beacon_2026/replication_negative_ru.md`](docs/beacon_2026/replication_negative_ru.md),
[`docs/beacon_2026/confirmatory_mtw_h4_test_ru.md`](docs/beacon_2026/confirmatory_mtw_h4_test_ru.md)
and
[`docs/beacon_2026/confirmatory_flood_sc6_test_ru.md`](docs/beacon_2026/confirmatory_flood_sc6_test_ru.md).

SyntheticControl failed its co-primary selective criterion; Computers TEST
(consensus k=4, post-hoc-selected block disclosed) passed validity/mechanism
criterion 1 but failed selective criterion 2 and did not beat its k=2
baseline; DPAG H1 and PowerCons short-mask passed criterion 1 but failed
criterion 2 (78.6% and 73.3%); AsphaltRegularityUni/PV4 passed criterion 1
narrowly (L3+ 33.8%) but failed criterion 2 (12/20 = 60.0%; dev 88.9%/84.4%);
FloodModeling2_disc/SC6 failed both (L3+ 21.8% due to class0 0/40 and public
TEST minority class only 15 windows; SC6 11/14 = 78.6%);
MiddlePhalanxTW/H4, FloodModeling1_disc/SC6 and FloodModeling3_disc/SC6 passed
both. Details:
[`docs/beacon_2026/confirmatory_synthetic_control_test_ru.md`](docs/beacon_2026/confirmatory_synthetic_control_test_ru.md),
[`docs/beacon_2026/confirmatory_computers_test_ru.md`](docs/beacon_2026/confirmatory_computers_test_ru.md),
[`docs/beacon_2026/confirmatory_dpag_h1_test_ru.md`](docs/beacon_2026/confirmatory_dpag_h1_test_ru.md),
[`docs/beacon_2026/confirmatory_powercons_test_ru.md`](docs/beacon_2026/confirmatory_powercons_test_ru.md),
[`docs/beacon_2026/confirmatory_mtw_h4_test_ru.md`](docs/beacon_2026/confirmatory_mtw_h4_test_ru.md),
[`docs/beacon_2026/confirmatory_flood_sc6_test_ru.md`](docs/beacon_2026/confirmatory_flood_sc6_test_ru.md),
[`docs/beacon_2026/confirmatory_flood3_sc6_test_ru.md`](docs/beacon_2026/confirmatory_flood3_sc6_test_ru.md),
[`docs/beacon_2026/confirmatory_asphalt_pv4_test_ru.md`](docs/beacon_2026/confirmatory_asphalt_pv4_test_ru.md)
and
[`docs/beacon_2026/confirmatory_mpag_test_ru.md`](docs/beacon_2026/confirmatory_mpag_test_ru.md).

Honest limitations: Wilson lower bounds can fall below 80% (e.g., ED selective
precision [74.7%, 90.5%]; Wafer 8/10), `W` is a working-gate composite rather
than an independently calibrated risk score (and independent confidence failed
to reach 80% @ 25% on weak T=720 under strict pre-transport target choice),
TEST accuracy is low for some primary models (cards validate model sensitivity,
not ground truth), n is small on Wafer, adaptive length scaling failed on
LargeKitchen TEST despite strong TRAIN development, weak T=720 multiclass TRAIN
datasets (RefrigerationDevices, ScreenType) remain selective failures, and
external human evaluation / TS counterfactual baselines are still missing.
Details:
[`docs/beacon_2026/confirmatory_electric_devices_test_ru.md`](docs/beacon_2026/confirmatory_electric_devices_test_ru.md),
[`docs/beacon_2026/confirmatory_wafer_test_ru.md`](docs/beacon_2026/confirmatory_wafer_test_ru.md),
[`docs/beacon_2026/confirmatory_large_kitchen_test_ru.md`](docs/beacon_2026/confirmatory_large_kitchen_test_ru.md),
[`docs/beacon_2026/confirmatory_synthetic_control_test_ru.md`](docs/beacon_2026/confirmatory_synthetic_control_test_ru.md),
[`docs/beacon_2026/confirmatory_computers_test_ru.md`](docs/beacon_2026/confirmatory_computers_test_ru.md),
[`docs/beacon_2026/confirmatory_mpag_test_ru.md`](docs/beacon_2026/confirmatory_mpag_test_ru.md),
[`docs/beacon_2026/practitioner_guide_ru.md`](docs/beacon_2026/practitioner_guide_ru.md),
[`docs/beacon_2026/diverse_audit_ru.md`](docs/beacon_2026/diverse_audit_ru.md),
[`docs/beacon_2026/selection_leakage_correction_ru.md`](docs/beacon_2026/selection_leakage_correction_ru.md),
[`docs/beacon_2026/README.md`](docs/beacon_2026/README.md).

## Consolidated audit benchmark (updated 22 December 2026)

Read-only consolidation of all saved reports (no aeon data or TEST arrays
loaded): 82 rows, 42 clean leak-free development blocks, 15 clean TEST rows,
10 historical policy-level TEST rows and 15 historical all-target development
rows. Key facts: four clean leak-free positive confirmatory protocols (MPAG,
n=60; MiddlePhalanxTW, n=128; FloodModeling1_disc, n=80; FloodModeling3_disc,
n=80), six clean TEST protocols that failed at least one criterion
(SyntheticControl; Computers consensus k=4; DPAG; PowerCons;
AsphaltRegularityUni/PV4; FloodModeling2_disc failed both) and one aborted
(ProximalPhalanxTW); **0/24** external replication blocks passing the frozen
selective recipe; accuracy does not positively predict counterfactual validity
(42 clean dev blocks: accuracy vs L4+ Spearman −0.27, Pearson −0.57;
including clean TESTs n=57: Spearman −0.14, Pearson −0.23, but rows are
clustered/repeated; using only 10 primary clean TEST rows n=52: Spearman
−0.09 (p=.55), Pearson −0.19); competitor proxies have high raw flip
but much lower verified L4+, while random-matched auditing matches old margin
ranking and `length_balanced` improves it. Full report, framing and manuscript
draft:
[`docs/beacon_2026/audit_benchmark_ru.md`](docs/beacon_2026/audit_benchmark_ru.md),
[`artifacts/audit_benchmark_2026_12_19/report.md`](artifacts/audit_benchmark_2026_12_19/report.md),
[`docs/beacon_2026/manuscript_reliability_audit_ru.md`](docs/beacon_2026/manuscript_reliability_audit_ru.md)
([PDF](docs/beacon_2026/manuscript_reliability_audit_ru.pdf)).

## Mask size and position controls (17 December 2026)

[Protocol](artifacts/size_control_protocol_2026-12-17.md) · [Results and reproduction](artifacts/size_control_2026_12_17/README.md)

Four UCR datasets, two model families, 320 fixed rows per Q16 comparison.
On FreezerRegularTrain ExtraTrees, the static learned ranking transferred on
169 rows vs 109 with the same planned size schedule and maximin within size.
An exploratory position-only refit transferred on 170. On FordA ExtraTrees
the full learned order fell to 27 vs 40 for the size control. No global
default change. For independent disjoint edits the search now skips whole
infeasible mask families by exact additive support counts. Exhaustive
fallback is retained for nonadditive geometry. Worst-case cost remains exponential.

## Research update: verified counterfactuals under shared Q8/Q16 (November 2026)

The historical `v12-final` tag and the two original studies above are unchanged. The additional research code implements a third, **experimental** track: budget-exact finite-donor counterfactual certificates for time-series classifiers.

- **Complete cross-dataset scientific status:** [counterfactual research summary](artifacts/beacon_counterfactual_research_status_2026-11-22.md). Contains the verified NATOPS, UWaveGestureLibrary, PenDigits, Epilepsy and RacketSports numbers, model accuracies, exact McNemar comparisons, failed hypotheses and TRAIN-only overhead.
- NATOPS ExtraTrees: compact two-donor certificates at Q16 **67/180 vs 51/180** against a strong forward control (paired p=0.00249). This is a conditional operator-dependent result, not universal BEACON superiority.
- UWave ExtraTrees: adaptive pair model **160/320 vs 141/320** static (p=0.0183), but **classifier accuracy only 62.2%**; additive adaptive is higher at 175/320.
- PenDigits raw MLP: additive adaptive **257/320 vs 252/320**, p=0.125; **classifier accuracy 94.77%**, so improvement is **not confirmed** on this model.
- D3/D4 transfer of previously certified masks is poor for both learned variants; **do not describe certification on D1+D2 as invariance across donors**.
- SpokenArabicDigits ExtraTrees, 92.72% accuracy, Q16: K3 (adding one distant donor) gave **80/320** fresh D4+D5 transfers versus **91/320** under K2 (paired p=0.0433, negative result). This required a **documented pre-inference interpolation amendment** for aeon's variable-length MFCC inputs; see [results](artifacts/beacon_spokenarabic_k3_transfer_results_2026-11-22.md).
- CharacterTrajectories _eq, ExtraTrees **97.28% accuracy**: a TRAIN-calibrated nine-feature transfer-risk gate rejected only one extra failed K2 mask. **Successful independent D3+D4 transfer remained 130/320** (original K2 182 issued, risk gate 181). Frozen risk gate **did not improve unconditional transfer**; posthoc risk-score ROC-AUC 0.743 vs support-only 0.515 is exploratory, not an independently validated choice of threshold. [Full report](artifacts/beacon_charactertrajectories_transfer_gate_results_2026-11-22.md), [pre-model archive-geometry amendment A1](artifacts/beacon_charactertrajectories_amendment_A1_eq119_2026-11-22.md), [CI artifacts](https://github.com/fims9000/BeaconXAI/actions/runs/45024767799).

- **UCR Wafer, ExtraTrees accuracy 98.17%**, independent unseen D3/D4 transfer of the exact same compact Q16 mask: original sparse **44/320**, TRAIN-fitted candidate ranking **58/320**, primary paired exact McNemar **p=0.00434**. **LEARNED STATIC and LEARNED ONLINE both reached 58/320; new online feedback gave no established extra benefit**. Positive within one real sensor benchmark, not general XAI superiority.
- **UCR TwoPatterns, ExtraTrees accuracy only 35.73%**: learned online 54/320 vs original 49/320, p=0.522; no confirmed benefit and the preregistered 70% model-quality requirement failed. On Wafer the learned mask label+calibration required **7374 offline black-box evaluations**, an essential cost. [Full preregistered report](artifacts/beacon_ucr_active_transfer_q16_results_2026-11-22.md), [frozen protocol](artifacts/beacon_wafer_twopatterns_active_transfer_preregistered_2026-11-22.md), [two-dataset CI with CSV/JSON](https://github.com/fims9000/BeaconXAI/actions/runs/45026897917).


All methods count one **evaluated input** to the black-box model as one online query (Q=8 or 16 **total across selected donors**), while offline TRAIN-only calibration and independent posthoc donor audits are separately reported in the experiment manifests. Validity means a directly measured target-class switch on the specified edited signal; it does not establish causal attribution, physical plausibility, global minimality or cross-subject transport.

Reproduce using the GitHub Actions workflows `uea_natops_sparse_q16.yml`, `uea_uwave_pairwise_adaptive.yml`, and `uea_pendigits_adaptive.yml` and `ucr_active_transfer_q16.yml` under `.github/workflows/`. Each workflow stores `per_sample.csv`, `summary.csv`, `manifest.json` and provenance. TRAIN/TEST archives are fetched and checked by matching `scripts/preprocess_uea_*.py`. The workflows are research experiments, not a production release.

## December 15 pruning research (experimental; not the default)

The [frozen protocol](artifacts/beacon_transfer_prune_protocol_2026-12-15.md)
tests whether a cumulative TRAIN logit-loss limit (0.5 from the first verified
mask) improves D3/D4 transfer during Q16 mask pruning. Ordinary deletion and
no deletion are matched controls. All three share the same static learned
ranking and first two-donor certificate. The independent datasets are FordA
and Strawberry. [Results](artifacts/beacon_transfer_prune_results_2026-12-15.md):
Strawberry 133/320 guided vs 92/320 ordinary (p=2.72e-8), but no-prune also
133/320. FordA 31/320 guided vs 27/320 ordinary (p=.523), no-prune 34/320.
The frozen cross-corpus criterion failed, and the simpler no-prune control
does not justify promoting the new policy. Keep it experimental.
Run `python scripts/run_ucr_transfer_prune.py --dataset FordA --download --npz-path data/FordA_prune.npz --out-dir outputs_composite/FordA_prune`.
Use the same command with Strawberry for replication. The workflow retains
per-sample masks, full model-input accounting and provenance.

## Cached candidate ranking (December 2026)

The optional learned ranker now caches the exact support counts of disjoint
components and mask-independent features. For 175 masks and two donors this
replaces 350 support-calculation splice operations by 20. The original
per-mask implementation remains available as `feature_mode="reference"` in
`TransferAwareRanking`; nonordinary or overlapping geometries fall back to
the reference feature computation. The cached mode changes neither the
black-box query allowance nor what constitutes a two-donor certificate.
It is an engineering optimization, not a new scientific method or evidence
of better predictive explanations.

The legacy `BeaconAudit` public API and default sparse search (without a
candidate priority callback) are unchanged. Learned ranking and bounded
pruning are opt-in research policies; the latter is not recommended as a
replacement for ordinary pruning based on the independent results above.

Reproduce the new checks from a fresh clone using Python 3.11:

```bash
python -m pip install -e . pytest matplotlib aeon==1.5.0
python -m pytest -q tests/test_cached_candidate_features.py tests/test_cached_archive_download.py
python scripts/benchmark_cached_candidate_ranking.py --download --require-pinned-npz \
  --npz-path data/Strawberry_cached_parity.npz \
  --out outputs_composite/cached_candidate_ranking/benchmark.json
```

The parity benchmark compares the same model, donors, inputs, and policies
using both feature implementations. It checks outputs, certificates and
model-input counts separately from the wall-clock timing. It uses official
Strawberry data, with an alternate official archive and a pinned prior CI
NPZ hash; the test does not silently substitute synthetic data. Use the
`cached_candidate_ranking.yml` workflow to reproduce the experiment. Hardware
and numeric-library versions influence timing; no microcontroller speed
or energy claim follows from a host-CPU benchmark.

## Status

- The historical submission-oriented tag `v12-final` is unchanged.
- Research methods, results and negative findings are retained as opt-in code.
- Datasets and many historical generated outputs are not bundled (prepare
  datasets under `data/` and regenerate outputs locally).
- Older scripts may require configuring the interpreter and dataset paths.
  See their source and the pinned reports rather than treating every
  historical generated filename as a committed artifact.

## Key Results (Claim-Safe)

### Part 1 (Localization, PAMAP2)

Adaptive shortlist (`adaptive_v2`) improves localization over uniform occlusion in the confirmed PAMAP2 setup.

| Method | loc@1 | hit@3 |
|---|---:|---:|
| Uniform (interp) | 0.1211 | 0.2109 |
| BEACON adaptive_v2 | 0.2969 | 0.4609 |

### Part 2 (Risk audit, adaptive budget)

Early stopping reduces average additional checks from `Q=64` to about `~11` (roughly 5–6x budget reduction), but equal-budget quality gains over uniform are **not** supported in the current protocol.

| Dataset | q_mean | ΔAUROC vs equal-budget uniform | p-value |
|---|---:|---:|---:|
| UCI HAR | 10.69 | -0.0528 | 0.252 |
| PAMAP2 | 11.10 | -0.0736 | 0.200 |
| WISDM | 10.59 | -0.0481 | 0.420 |

Interpretation: strong engineering gain (latency/budget), cautious quality claim.

## Edge / Portability Summary

Measured on HAR + ExtraTrees (Ryzen 7 7840HS):

- `inference_only p50`: **7.30 ms**
- `BEACON core Q64 p50`: **436.07 ms**
- `early-stop estimate`: **81.8–93.3 ms** (~5x faster than core Q64)

Raspberry Pi 4 in this repo is **estimate-only** (not direct measurement): about `0.7–1.0 s` per audited sample under current assumptions.

## Repository Layout

- `beaconxai/` — core library (audit logic, features, utilities)
- `scripts/` — experiment runners and aggregators
- `configs/` — experiment configs (cross-dataset, v10/v11)
- `artifacts/` — manuscript insert packs and summaries
- `supplementary/` — export-ready tables used in appendix/supp

Local-only (gitignored): `data/`, `outputs_composite/`, build caches/logs.

## Setup

### Conda

```bash
conda env create -f environment.yml
conda activate beaconxai
```

### venv

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-extra.txt
.venv/bin/pip install -e .
```

## Repro Commands

### Quick

```bash
make reproduce-quick
```

### Main cross-dataset policy block (v11)

```bash
.venv/bin/python scripts/run_cross_dataset_benchmark.py \
  --config configs/experiments_v11_cross_dataset.json \
  --out-root outputs_composite/v11_cross_dataset
```

Then aggregate:

```bash
.venv/bin/python scripts/aggregate_v11_results.py
.venv/bin/python scripts/make_v11_summary_table.py
```

### BEACON vs uniform benchmark (v12)

```bash
.venv/bin/python scripts/benchmark_beacon_vs_uniform.py \
  --datasets har,pamap2,wisdm \
  --budgets 16,32,64 \
  --n-boot 2000 \
  --adaptive-v2 \
  --out-root outputs_composite/v12_beacon_vs_uniform_full
```

### Early-stop full run (HAR/PAMAP2/WISDM)

```bash
./scripts/run_early_stop_v12_full.sh
```

Produces:

- `outputs_composite/early_stop_v12_full_summary.csv`
- `artifacts/early_stop_v12_full_summary.md`

## Historical manuscript output paths (some generated locally, not committed)

- `artifacts/part2_earlystop_insert_pack_ru_en_v12.md`
- `artifacts/handoff_science_analysis_v12_draft_ru.md`
- `artifacts/v11_full_summary.md`
- `outputs_composite/edge_portability_profile_v12.csv`
- `outputs_composite/edge_resource_budget_table_v12.csv`
- `outputs_composite/edge_portability_earlystop_estimate_v12.csv`
- `outputs_composite/early_stop_v12_full_summary.csv`

## Notes on TAN/Fuzzy

- `logit-panel` is the practical baseline.
- `TAN` shows local improvements on specific WISDM settings only.
- `Fuzzy` (current fixed-rule setup) does not support a stable positive quality claim.

Detailed comparisons are kept in supplementary artifacts.

## Citation

If you use this code, cite the associated BEACON-XAI papers and link this repository tag.

