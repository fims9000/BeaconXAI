# Development bench: TRAIN/validation-only, pooled-transport v2

**Status:** development bench for architecture iteration, **not confirmatory**.
No official TEST arrays were loaded; only aeon official TRAIN splits were
requested through a guard that rejects any non-`train` split.

## Protocol fixed before scoring

- Model: `extra_trees_current12` (FeatureExtraTrees, 300 trees, seed 20261219, existing 12 time-series features).
- Split: official TRAIN stratified window-level fit/donor/val = 0.50/0.25/0.25; no record IDs available in these aeon/UCR datasets, so split is window-level (disclosed; not record-disjoint).
- Val evaluation sample: all val windows if <= 150, else stratified cap 150.
- Cards: current pooled-transport v2 gate `m=8, k=4` (`pooled_transport_m8_k4_v2`); config `mixed_b25`, budget=25, n_random=100, specificity_threshold=0.10, selector=ranked_cal, candidate_selection=length_balanced, max_changed_fraction=0.35, target = gate-blind second-most-probable class.
- `L3+^pool` = issued AND pooled transport pass (>=4/8 flips) AND specificity_calibrated; `L4+^pool`/`L5+^pool` reported secondarily.
- Fixed margin policy top25: score = top1-top2 margin before if issued else -inf; rank descending, tie by case_index; K=ceil(0.25 n); no top-up.
- Reference gate thresholds (descriptive only, from frozen CinC preflight amendment A1): L3+^pool >=0.35, transport among issued >=0.65, specificity among issued >=0.85, issued >=20 and >=0.50.
- Donor records: each donor window treated as its own record id (window-level), so the wrapper's >=2-distinct-record check is vacuous.

## Per-dataset results

| Dataset | Family | T | K | Model | n eval | val acc | issued | L3+^pool | transport (issued) | spec (issued) | policy top25 hits/K (prec) | ref gate | policy pass |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| PhalangesOutlinesCorrect | IMAGE | 80 | 2 | extra_trees_current12 | 150 | 78.0% | 102/150 (68.0%) | 68/150 (45.3%) | 79/102 (77.5%) | 91/102 (89.2%) | 26/38 (68.4%) | PASS | fail |
| DistalPhalanxOutlineCorrect | IMAGE | 80 | 2 | extra_trees_current12 | 150 | 84.0% | 91/150 (60.7%) | 63/150 (42.0%) | 76/91 (83.5%) | 77/91 (84.6%) | 33/38 (86.8%) | fail | PASS |
| MiddlePhalanxOutlineCorrect | IMAGE | 80 | 2 | extra_trees_current12 | 150 | 78.0% | 113/150 (75.3%) | 55/150 (36.7%) | 83/113 (73.5%) | 81/113 (71.7%) | 25/38 (65.8%) | fail | fail |
| TwoPatterns | SIMULATED | 128 | 4 | extra_trees_current12 | 150 | 27.3% | 149/150 (99.3%) | 35/150 (23.3%) | 59/149 (39.6%) | 116/149 (77.9%) | 14/38 (36.8%) | fail | fail |
| ChlorineConcentration | SIMULATED | 166 | 3 | extra_trees_current12 | 117 | 67.5% | 29/117 (24.8%) | 17/117 (14.5%) | 22/29 (75.9%) | 24/29 (82.8%) | 17/30 (56.7%) | fail | fail |
| Strawberry | SPECTRO | 235 | 2 | extra_trees_current12 | 150 | 93.3% | 54/150 (36.0%) | 32/150 (21.3%) | 42/54 (77.8%) | 42/54 (77.8%) | 23/38 (60.5%) | fail | fail |
| FordA | SENSOR | 500 | 2 | extra_trees_current12 | 150 | 74.0% | 119/150 (79.3%) | 40/150 (26.7%) | 81/119 (68.1%) | 73/119 (61.3%) | 14/38 (36.8%) | fail | fail |
| ElectricDeviceDetection | SENSOR | 256 | 2 | extra_trees_current12 | 150 | 97.3% | 39/150 (26.0%) | 21/150 (14.0%) | 33/39 (84.6%) | 24/39 (61.5%) | 21/38 (55.3%) | fail | fail |
| SharePriceIncrease | FINANCIAL | 60 | 2 | extra_trees_current12 | 150 | 69.3% | 76/150 (50.7%) | 33/150 (22.0%) | 37/76 (48.7%) | 72/76 (94.7%) | 8/38 (21.1%) | fail | fail |
| Yoga | IMAGE | 426 | 2 | extra_trees_current12 | 75 | 78.7% | 67/75 (89.3%) | 16/75 (21.3%) | 43/67 (64.2%) | 40/67 (59.7%) | 10/19 (52.6%) | fail | fail |
| SyntheticControl | SIMULATED | 60 | 6 | extra_trees_current12 | 75 | 57.3% | 33/75 (44.0%) | 17/75 (22.7%) | 23/33 (69.7%) | 26/33 (78.8%) | 11/19 (57.9%) | fail | fail |
| GunPointAgeSpan | HAR | 150 | 2 | extra_trees_current12 | 34 | 97.1% | 23/34 (67.6%) | 3/34 (8.8%) | 16/23 (69.6%) | 9/23 (39.1%) | 0/9 (0.0%) | fail | fail |
| PowerCons | DEVICE | 144 | 2 | extra_trees_current12 | 45 | 86.7% | 29/45 (64.4%) | 23/45 (51.1%) | 29/29 (100.0%) | 23/29 (79.3%) | 9/12 (75.0%) | fail | fail |

## Aggregate (dataset-level macro and pooled cases)

- Datasets completed: 13/13.
- Pooled cases: n=1546, val acc 74.7%, issued 924 (59.8%), L3+^pool 423 (27.4%), transport among issued 623 (67.4%), specificity among issued 698 (75.5%), policy top25 211/393 (53.7%), selected issued 392/393.
- Macro mean/median over datasets: val acc 76.0%/78.0%; issued 60.4%/64.4%; L3+^pool 26.9%/22.7%; transport among issued 71.7%/73.5%; specificity among issued 73.7%/77.9%; policy top25 51.8%/56.7%.
- Descriptive reference pass counts: gate 1/13, policy top25 1/13, both 0/13.

## Notes and limitations

- Development bench only; no confirmatory hypothesis, no TEST read, no retry/tuning.
- Window-level splits on UCR datasets without record/subject IDs; windows within
  a dataset may be correlated (same source series/subject), so effective n is smaller
  than the case count. Do not claim record-level or subject-level generalization.
- Small official TRAIN sets (GunPointAgeSpan n=135, PowerCons n=180, SyntheticControl
  n=300, Yoga n=300) yield fewer than 100 evaluation cases; exact n is reported.
- SyntheticControl donor support is borderline (~12-13 windows/class); any
  `pooled_donor_shortage` refusals are kept as non-issued cases and counted.
- Aeon download cache is `/tmp/opencode/dev_bench_cache`; ZIP downloads may place
  TEST files in that external cache as a side effect, but only the TRAIN `.ts` file
  is opened by `split="train"`; no TEST array was requested or read.
- Candidate screening table: `candidate_datasets.md` (written at run time).

## Artifact files

- `report.json` — full per-dataset/per-case metrics and config.
- `summary.md` — this file.
- `candidate_datasets.md` / `candidate_datasets.json` — candidate screen table.
- `run_dev_bench.py`, `pool_transport_wrapper.py` — exact code.
- `run.log` — run log.
