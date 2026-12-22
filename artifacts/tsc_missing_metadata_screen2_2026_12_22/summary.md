# TSC missing-metadata sibling screen + dev: FloodModeling2_disc / FloodModeling3_disc (22 Dec 2026)

Exploratory official TRAIN only. Strict TRAIN-only guard copied from
`artifacts/tsc_missing_metadata_screen_2026_12_22/` (`train_only_common.py` +
`run_search.py`). New outputs live only under
`artifacts/tsc_missing_metadata_screen2_2026_12_22/`; no existing repository
file was modified, no git commit was made, and no `split="test"` load was ever
requested/read (`official_test_arrays_read: false` in every artifact).

## Provenance and guard status

- Scope keys: `FloodModeling2_disc` (Zenodo 11218011) and `FloodModeling3_disc`
  (Zenodo 11218013), both unburned per
  `artifacts/tsc_missing_metadata_screen_2026_12_22/audit_108.json` and
  `remaining_unburned.json` (zero test-usage/burned/pre-existing name hits).
- Protocol: `artifacts/tsc_missing_metadata_screen2_2026_12_22/protocol.md`.
- Screen runner: `run_search.py --stage screen` (adapted CANDIDATES, initial
  attempt + at most 2 retries; same frozen `run_dev.py` helpers and config as
  the prior screen: `mixed_b25`, `length_balanced`, `working`, donor-isolated
  70/30 + 70/30 TRAIN splits). Outputs: `screen/features/*.json`,
  `screen/dataset_preflight.json`, `screen_summary.json`.
- Dev generator: `artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`
  (strict guard, `--cases-per-class 6`, `--seed-start`, `--tag`), three
  independent 5-seed x 12-case sets = 60 cards each (balanced 30/30 classes):
  seeds 20262101-05 (no tag), 20262106-10 (`s20262106`), 20262111-15
  (`s20262111`). Outputs: `dev/features/*.json` (6 files, 360 cards total).
- Policy analysis: `analyze_dev_policies.py` importing helpers from
  `artifacts/selective_v3_2026_12_22/analyze_v3.py` (no aeon); outputs
  `dev_policy_report.json`, `dev_policy_extra.json`.
- Guard self-test (`loader_guard_self_test.json`): `official_test_arrays_read:
  false`; injected fake loader rejected `test`/`TEST`/`validation`/`val`/`''`/
  `None` with **0 underlying calls**; allowed train call=1; real guard rejected
  global and wrapper `split='test'` with underlying calls **1 -> 1**
  (`zero_underlying_calls_for_test: true`). Honest note: aeon's Zenodo bulk
  downloader writes all record files to `/tmp/opencode/aeon_cache/<name>/`, so
  sibling `*_TEST.ts` files exist on disk; they were never opened/parsed and
  only guarded `split='train'` loads were performed (same loader behavior as
  the prior screen).

## Preflight (guarded official TRAIN load)

| Dataset | Status | Attempts | T | C | n TRAIN official | Subsampled | Classes | Class counts TRAIN | Load s |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| FloodModeling2_disc | ok | 1 | 266 | 1 | 466 | no | 0.0, 1.0 | 425 / 41 | 2.25 |
| FloodModeling3_disc | ok | 1 | 266 | 1 | 429 | no | 0.0, 1.0 | 329 / 100 | 9.36 |

FloodModeling3_disc loaded on the first attempt (previously the header read
timed out in the prior audit; no retry was needed here).

## Screen (1 seed 20262101 x 12 cases, mixed_b25, length_balanced, working)

| Dataset | Model | Issued | L3 | L4 | L5 | Val acc | Donor acc | Strong? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| FloodModeling2_disc | extra_trees_current12 | 5 | 2 | 1 | 0 | 0.971 | 0.939 | no |
| FloodModeling2_disc | logreg_flat | 1 | 1 | 1 | 1 | 0.914 | 0.898 | no |
| FloodModeling3_disc | extra_trees_current12 | 12 | 2 | 2 | 0 | 0.899 | 0.944 | no |
| FloodModeling3_disc | logreg_flat | 8 | 3 | 2 | 0 | 0.767 | 0.744 | no |

No block met the strong rule (L3+ >=5/12 and L4+ >=3/12, or L3+ >=8/12); max
L3 was 3/12. **Therefore dev was not triggered by the pre-registered rule.**

### Screen sampling caveat and exploratory dev deviation

The inherited `audit._select_cases` selection is not class-balanced. Because
both datasets are imbalanced (FM2: 41/466 positives; FM3: 100/429), the
12-case screen selected only 2 class-1 cases for FM2 (10 class-0) and 3 class-1
for FM3 (9 class-0). Class-conditional screen L3 was concentrated in class 1:
FM2/ET class 1: 2/2 L3, class 0: 0/10; FM3/ET class 1: 2/3 L3, class 0: 0/9.
To avoid rejecting the siblings due to a sampling artifact, `extra_trees_current12`
was run in the requested balanced 3-set dev design (`run_dev_120.py`,
cases-per-class 6) for both datasets as an **exploratory sensitivity check**;
the strong-rule screen verdict remains "not met". `logreg_flat` was not dev'd
(optional, screen weak: 1-3 L3).

## Dev: extra_trees_current12 / mixed_b25 (60 cards per set; balanced 30/30)

| Dataset | Set (seeds) | Issued | L3 | L4 | L5 | L3 rate | L4 rate | Val acc | Donor acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FloodModeling2_disc | set1 (20262101-05) | 39 | 23 | 20 | 3 | 38.3% | 33.3% | 0.971 | 0.967 |
| FloodModeling2_disc | set2 (20262106-10) | 42 | 24 | 21 | 1 | 40.0% | 35.0% | 0.957 | 0.971 |
| FloodModeling2_disc | set3 (20262111-15) | 51 | 23 | 18 | 0 | 38.3% | 30.0% | 0.967 | 0.965 |
| **FloodModeling2_disc** | **pooled (180)** | **132** | **70** | **59** | **4** | **38.9%** | **32.8%** | - | - |
| FloodModeling3_disc | set1 (20262101-05) | 56 | 32 | 32 | 2 | 53.3% | 53.3% | 0.935 | 0.947 |
| FloodModeling3_disc | set2 (20262106-10) | 56 | 29 | 27 | 4 | 48.3% | 45.0% | 0.938 | 0.907 |
| FloodModeling3_disc | set3 (20262111-15) | 56 | 27 | 26 | 3 | 45.0% | 43.3% | 0.952 | 0.922 |
| **FloodModeling3_disc** | **pooled (180)** | **168** | **88** | **85** | **9** | **48.9%** | **47.2%** | - | - |

Class-conditional dev L3: FM2 class 1 = 68/90 (75.6%), class 0 = 2/90 (2.2%);
FM3 class 1 = 71/90 (78.9%), class 0 = 17/90 (18.9%). FM3 is strong on both
classes; FM2's signal is almost entirely minority-class.

## Fixed policy evaluation (top25_pooled = 15 selected per 60-card set; 45 pooled)

Policy definitions exactly from `analyze_v3.SCORE_SPECS`,
`preverification_selective_2026_12_22/run_preverification.py` (PV4 =
rankavg of `dist_work_ratio_target_pool`, `cand_margin_std`,
`donor_p_target_work_mean`, signs +,+,+), and frozen shortest_interval
(-total_samples). L3+ base rate is column L3 rate above.

### FloodModeling2_disc / extra_trees_current12 (pooled 45 selected)

| Policy | LOSO L3 | LOSO L4 | WG L3 | WG L4 |
|---|---:|---:|---:|---:|
| **SC6** | **42/45 (93.3%)** | **37/45 (82.2%)** | **42/45 (93.3%)** | **37/45 (82.2%)** |
| H4 | 43/45 (95.6%) | 38/45 (84.4%) | 42/45 (93.3%) | 37/45 (82.2%) |
| H1 | 19/45 (42.2%) | 18/45 (40.0%) | 19/45 (42.2%) | 18/45 (40.0%) |
| H5 | 17/45 (37.8%) | 16/45 (35.6%) | 19/45 (42.2%) | 18/45 (40.0%) |
| W | 19/45 (42.2%) | 16/45 (35.6%) | 19/45 (42.2%) | 16/45 (35.6%) |
| shortest_interval | 44/45 (97.8%) | 34/45 (75.6%) | 44/45 (97.8%) | 34/45 (75.6%) |
| PV4 | 32/45 (71.1%) | 30/45 (66.7%) | 31/45 (68.9%) | 29/45 (64.4%) |

### FloodModeling3_disc / extra_trees_current12 (pooled 45 selected)

| Policy | LOSO L3 | LOSO L4 | WG L3 | WG L4 |
|---|---:|---:|---:|---:|
| **SC6** | **42/45 (93.3%)** | **42/45 (93.3%)** | **41/45 (91.1%)** | **41/45 (91.1%)** |
| H4 | 39/45 (86.7%) | 39/45 (86.7%) | 38/45 (84.4%) | 38/45 (84.4%) |
| H1 | 27/45 (60.0%) | 27/45 (60.0%) | 26/45 (57.8%) | 26/45 (57.8%) |
| H5 | 23/45 (51.1%) | 23/45 (51.1%) | 23/45 (51.1%) | 23/45 (51.1%) |
| W | 21/45 (46.7%) | 21/45 (46.7%) | 21/45 (46.7%) | 21/45 (46.7%) |
| shortest_interval | 39/45 (86.7%) | 39/45 (86.7%) | 39/45 (86.7%) | 39/45 (86.7%) |
| PV4 | 34/45 (75.6%) | 34/45 (75.6%) | 31/45 (68.9%) | 31/45 (68.9%) |

Per-set SC6 L3 (LOSO=WG except where noted): FM2 14/15, 15/15, 13/15; FM3
14/15, 15/15, 13/15 LOSO (12/15 WG set3). Per-set H4 L3: FM2 14/15, 15/15,
14/15 LOSO (13/15 WG set3); FM3 14/15, 11/15, 14/15 LOSO (13/15 WG set1).
PV4 per-set L3 is lower and less stable (FM2 11, 13, 8/15 LOSO; FM3 12, 11,
11/15 LOSO).

## Conclusion and caveats

- **Duplicate-family caveat (disclosed):** Both datasets are sibling variants
  of `FloodModeling1_disc` (`FloodModeling*Discrete`, same univariate T=266,
  binary labels, same Zenodo series). FloodModeling1_disc already has TRAIN-only
  dev and a frozen one-shot protocol draft
  (`artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md`). These
  results are **not independent family evidence**; any TEST use must be framed
  as within-family replication and disclosed as such.
- **Policy/circularity caveat:** SC6/H4 use post-edit/gate-conditioned features
  (selected-mask probabilities/geometry; H4 adds W), so they are not gate-free;
  the same circularity caveat as FloodModeling1/MTW applies. PV4 is the
  pre-verification comparator and is weaker here (75.6% FM3, 71.1% FM2 L3).
- **Verdict:** The 1-seed non-balanced screen failed for all four blocks, but
  the balanced 3-set dev shows both ET blocks are strong (base L3 38.9% FM2 /
  48.9% FM3; SC6 L3 93.3% both, SC6 L4 82.2% FM2 / 93.3% FM3 LOSO). If a
  sibling-family replication is acceptable, **`FloodModeling3_disc` /
  `extra_trees_current12` / `mixed_b25`** is the stronger candidate (strong on
  both classes, SC6 L3 and L4 42/45 = 93.3% LOSO and 41/45 = 91.1% WG), with
  **SC6** as the fixed one-shot policy (H4 as secondary comparator; FM2 SC6 L3
  42/45, H4 LOSO 43/45 but FM2 class-0 L3 only 2/90). No TEST was opened and no
  freeze was written; a decision to freeze a one-shot TEST protocol (or to
  decline due to duplicate family) is left to the parent session.
