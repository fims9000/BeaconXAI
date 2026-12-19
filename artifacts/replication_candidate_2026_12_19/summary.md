# External replication candidate — summary (19 Dec 2026)

Status: exploratory development on official **TRAIN only**; `official_test_arrays_read: false`.
The strict loader in `run_dev.py` rejects any split other than `"train"` before
calling aeon (self-test logged: `forbidden split 'test': only official TRAIN
may be loaded`). No official TEST array was loaded. No existing files were
modified; no commit or push; all new files are under
`artifacts/replication_candidate_2026_12_19/`.

Protocol: `protocol.md`. Feature extraction: `run_dev.py`.
Analysis: `analyze_replication.py` -> `report.json` (full per-seed/class,
Wilson CIs, top-25% and simple policies for all 24 blocks).
Model fit/freeze tool prepared but **not executed** (no gate-passing block):
`finalize_replication.py`. No frozen model artifact or TEST protocol draft was
written because no candidate met the pre-specified gate.

## 1. Candidate datasets and unburned check

Public metadata from `aeon.datasets.get_dataset_meta_data()` (metadata table
only; no TEST arrays opened). Filter: `TrainSize>=200`, `Length<=1500`,
`2<=NumberClasses<=8`, public `TestSize/NumberClasses>=20`.

| Dataset | Role | Train | Public TEST | TEST/class | T | K | C |
|---|---|---:|---:|---:|---:|---:|---:|
| ProximalPhalanxTW | requested start | 400 | 205 | 34.2 | 80 | 6 | 1 |
| Computers | requested start | 250 | 250 | 125.0 | 720 | 2 | 1 |
| DistalPhalanxOutlineAgeGroup | fresh unmentioned | 400 | 139 | 46.3 | 80 | 3 | 1 |
| SemgHandSubjectCh2 | fresh unmentioned | 450 | 450 | 90.0 | 1500 | 5 | 1 |

Unburned check: none of the four is in `artifacts/burned_tests.md`; none has a
report with `official_test_arrays_read: true`. The two fresh names had **zero**
case-insensitive whole-name mentions across repository docs/code/JSON before
this directory (grep excluding `.venv`, `.git`). Any TEST files in the aeon
cache are unread download side effects of TRAIN loading.

Disclosed family overlap:
- **Bone-age image family:** ProximalPhalanxTW and
  DistalPhalanxOutlineAgeGroup share the phalanx/bone-age family with burned
  MPAG (positive TEST), aborted-no-evaluation PPAG, and previously logged
  PPOC/PhalangesOutlinesCorrect. Their own TEST splits are unburned.
- **SemgHand EMG family:** SemgHandSubjectCh2 shares the family with
  SemgHandMovementCh2, used previously on official TRAIN only and not in
  `artifacts/burned_tests.md`. Its own TEST split is unburned.
- **Computers:** UCR DEVICE family related to burned ScreenType /
  LargeKitchenAppliances / ElectricDevices; own TEST unburned.

## 2. Development protocol (same frozen recipe, no tuning)

All four datasets x three frozen model factories (`extra_trees_current12`,
`logreg_flat`, `mlp_flat`) x two frozen configs (`short7_b25`, `mixed_b25`) =
**24 blocks**; 5 seeds `20262101..20262105`; stratified 70/30 TRAIN ->
`tr`/`va`, then stratified 70/30 of `tr` -> disjoint `fit_idx`/`donor_idx`;
12 validation cases/seed = **60 cards/block**; explicit
`selection="working"`, explicit `candidate_selection="length_balanced"`; same
SC-core 12 working-only features and extraction code as
`artifacts/next_clean_candidate_2026_12_19/run_dev.py`. The ProximalPhalanxTW
and Computers reruns exactly reproduced the earlier TRAIN-only feature files
(labels and feature values validated).

Fixed selective recipe evaluated per block with **no C/feature/threshold
tuning**: SC-core 12 features -> in-fold median impute + z-score -> L2
`LogisticRegression(C=0.03)` on issued rows -> isotonic calibration on
inner-OOF issued scores -> threshold 0.50 plus top-up to `ceil(0.25*n)=15`.
Two cross-fit schemes: leave-one-seed-out (LOSO) and window-grouped (WG by
original TRAIN window index). Gate: L3+ rate >= 30% **and** fixed-recipe
precision >= 80% at coverage >= 25% in **both** LOSO and WG cross-fit.

## 3. Headline results (60 cards/block; see report.json for full detail)

`W1` = `W>=1` L3+ hits/selected (precision) @ coverage; `top25 W` = seed-stratified
top-25% W L3+ hits/15; `raw25` = LOSO SC-core raw-score top-25% hits/15;
`LOSO`/`WG` = fixed SC-core iso threshold 0.50 + top-up L3+ hits/selected
(precision) @ coverage. Val/donor accuracy is mean over 5 seeds.

| Dataset | Model | Config | L3+ | L4+ | L5+ | W1 | top25 W | raw25 | LOSO | WG | Val/Donor acc | Gate both CV |
|---|---|---|---|---|---|---|---|---|---:|---|---|---|:---:|
| ProximalPhalanxTW | extra_trees_current12 | mixed_b25 | 25/60 (41.7%) | 13/60 (21.7%) | 3/60 (5.0%) | 13/18 (72.2%) @ 30.0% | 11/15 | 13/15 | 17/21 (81.0%) @ 35.0% | 19/28 (67.9%) @ 46.7% | 0.823/0.807 | No |
| ProximalPhalanxTW | extra_trees_current12 | short7_b25 | 20/60 (33.3%) | 10/60 (16.7%) | 3/60 (5.0%) | 10/14 (71.4%) @ 23.3% | 12/15 | 11/15 | 11/18 (61.1%) @ 30.0% | 9/15 (60.0%) @ 25.0% | 0.823/0.807 | No |
| ProximalPhalanxTW | logreg_flat | mixed_b25 | 10/60 (16.7%) | 4/60 (6.7%) | 0/60 (0.0%) | 4/7 (57.1%) @ 11.7% | 8/15 | 6/15 | 3/15 (20.0%) @ 25.0% | 3/15 (20.0%) @ 25.0% | 0.793/0.831 | No |
| ProximalPhalanxTW | logreg_flat | short7_b25 | 9/60 (15.0%) | 3/60 (5.0%) | 0/60 (0.0%) | 3/6 (50.0%) @ 10.0% | 8/15 | 5/15 | 3/15 (20.0%) @ 25.0% | 3/15 (20.0%) @ 25.0% | 0.793/0.831 | No |
| ProximalPhalanxTW | mlp_flat | mixed_b25 | 10/60 (16.7%) | 0/60 (0.0%) | 0/60 (0.0%) | 0/0 (n/a) @ 0.0% | 8/15 | 9/15 | 8/15 (53.3%) @ 25.0% | 9/15 (60.0%) @ 25.0% | 0.707/0.710 | No |
| ProximalPhalanxTW | mlp_flat | short7_b25 | 10/60 (16.7%) | 0/60 (0.0%) | 0/60 (0.0%) | 0/1 (0.0%) @ 1.7% | 8/15 | 6/15 | 6/15 (40.0%) @ 25.0% | 5/15 (33.3%) @ 25.0% | 0.707/0.710 | No |
| Computers | extra_trees_current12 | mixed_b25 | 15/60 (25.0%) | 13/60 (21.7%) | 2/60 (3.3%) | 13/38 (34.2%) @ 63.3% | 4/15 | 6/15 | 5/15 (33.3%) @ 25.0% | 5/15 (33.3%) @ 25.0% | 0.771/0.740 | No |
| Computers | extra_trees_current12 | short7_b25 | 14/60 (23.3%) | 11/60 (18.3%) | 3/60 (5.0%) | 12/32 (37.5%) @ 53.3% | 4/15 | 6/15 | 2/15 (13.3%) @ 25.0% | 5/15 (33.3%) @ 25.0% | 0.771/0.740 | No |
| Computers | logreg_flat | mixed_b25 | 32/60 (53.3%) | 31/60 (51.7%) | 11/60 (18.3%) | 32/48 (66.7%) @ 80.0% | 10/15 | 7/15 | 32/48 (66.7%) @ 80.0% | 32/49 (65.3%) @ 81.7% | 0.461/0.491 | No |
| Computers | logreg_flat | short7_b25 | 22/60 (36.7%) | 19/60 (31.7%) | 8/60 (13.3%) | 20/34 (58.8%) @ 56.7% | 11/15 | 10/15 | 21/36 (58.3%) @ 60.0% | 22/38 (57.9%) @ 63.3% | 0.461/0.491 | No |
| Computers | mlp_flat | mixed_b25 | 28/60 (46.7%) | 27/60 (45.0%) | 13/60 (21.7%) | 27/45 (60.0%) @ 75.0% | 7/15 | 6/15 | 27/49 (55.1%) @ 81.7% | 26/49 (53.1%) @ 81.7% | 0.485/0.472 | No |
| Computers | mlp_flat | short7_b25 | 17/60 (28.3%) | 15/60 (25.0%) | 11/60 (18.3%) | 15/30 (50.0%) @ 50.0% | 6/15 | 7/15 | 9/22 (40.9%) @ 36.7% | 7/15 (46.7%) @ 25.0% | 0.485/0.472 | No |
| DistalPhalanxOutlineAgeGroup | extra_trees_current12 | mixed_b25 | 27/60 (45.0%) | 6/60 (10.0%) | 4/60 (6.7%) | 6/8 (75.0%) @ 13.3% | 9/15 | 8/15 | 25/41 (61.0%) @ 68.3% | 24/39 (61.5%) @ 65.0% | 0.817/0.826 | No |
| DistalPhalanxOutlineAgeGroup | extra_trees_current12 | short7_b25 | 25/60 (41.7%) | 3/60 (5.0%) | 2/60 (3.3%) | 3/4 (75.0%) @ 6.7% | 9/15 | 8/15 | 25/31 (80.6%) @ 51.7% | 25/32 (78.1%) @ 53.3% | 0.817/0.826 | No |
| DistalPhalanxOutlineAgeGroup | logreg_flat | mixed_b25 | 29/60 (48.3%) | 13/60 (21.7%) | 4/60 (6.7%) | 13/17 (76.5%) @ 28.3% | 12/15 | 9/15 | 29/50 (58.0%) @ 83.3% | 26/47 (55.3%) @ 78.3% | 0.770/0.790 | No |
| DistalPhalanxOutlineAgeGroup | logreg_flat | short7_b25 | 25/60 (41.7%) | 12/60 (20.0%) | 4/60 (6.7%) | 12/16 (75.0%) @ 26.7% | 12/15 | 8/15 | 15/29 (51.7%) @ 48.3% | 15/25 (60.0%) @ 41.7% | 0.770/0.790 | No |
| DistalPhalanxOutlineAgeGroup | mlp_flat | mixed_b25 | 17/60 (28.3%) | 9/60 (15.0%) | 2/60 (3.3%) | 9/11 (81.8%) @ 18.3% | 13/15 | 11/15 | 15/18 (83.3%) @ 30.0% | 13/20 (65.0%) @ 33.3% | 0.750/0.781 | No |
| DistalPhalanxOutlineAgeGroup | mlp_flat | short7_b25 | 17/60 (28.3%) | 10/60 (16.7%) | 2/60 (3.3%) | 10/12 (83.3%) @ 20.0% | 13/15 | 11/15 | 15/20 (75.0%) @ 33.3% | 13/20 (65.0%) @ 33.3% | 0.750/0.781 | No |
| SemgHandSubjectCh2 | extra_trees_current12 | mixed_b25 | 15/60 (25.0%) | 13/60 (21.7%) | 0/60 (0.0%) | 13/40 (32.5%) @ 66.7% | 7/15 | 5/15 | 3/15 (20.0%) @ 25.0% | 4/15 (26.7%) @ 25.0% | 0.689/0.676 | No |
| SemgHandSubjectCh2 | extra_trees_current12 | short7_b25 | 7/60 (11.7%) | 6/60 (10.0%) | 0/60 (0.0%) | 6/18 (33.3%) @ 30.0% | 7/15 | 0/15 | 1/15 (6.7%) @ 25.0% | 1/15 (6.7%) @ 25.0% | 0.689/0.676 | No |
| SemgHandSubjectCh2 | logreg_flat | mixed_b25 | 23/60 (38.3%) | 19/60 (31.7%) | 9/60 (15.0%) | 19/37 (51.4%) @ 61.7% | 9/15 | 6/15 | 4/15 (26.7%) @ 25.0% | 6/15 (40.0%) @ 25.0% | 0.790/0.823 | No |
| SemgHandSubjectCh2 | logreg_flat | short7_b25 | 5/60 (8.3%) | 1/60 (1.7%) | 0/60 (0.0%) | 1/4 (25.0%) @ 6.7% | 2/15 | 2/15 | 1/15 (6.7%) @ 25.0% | 1/15 (6.7%) @ 25.0% | 0.790/0.823 | No |
| SemgHandSubjectCh2 | mlp_flat | mixed_b25 | 28/60 (46.7%) | 23/60 (38.3%) | 5/60 (8.3%) | 23/42 (54.8%) @ 70.0% | 8/15 | 8/15 | 9/18 (50.0%) @ 30.0% | 5/15 (33.3%) @ 25.0% | 0.683/0.718 | No |
| SemgHandSubjectCh2 | mlp_flat | short7_b25 | 3/60 (5.0%) | 3/60 (5.0%) | 0/60 (0.0%) | 3/10 (30.0%) @ 16.7% | 3/15 | 3/15 | 2/15 (13.3%) @ 25.0% | 0/15 (0.0%) @ 25.0% | 0.683/0.718 | No |

Top-up activation: it activated only in low-coverage blocks (mostly blocks
already failing L3+ >= 30%), e.g., Semg mlp mixed WG (selected 5/15 after
top-up) and Semg extra_trees mixed both schemes; it did not alter any
high-L3 near-miss selection (Distal short7, Proximal extra_trees mixed,
Computers logreg mixed all selected >25% at threshold 0.50 without top-up).

## 4. Gate result: negative; no clean replication TEST warranted

**No block meets the pre-specified gate** (L3+ >= 30% and fixed SC-core
ISO threshold 0.50 + top-up precision >= 80% at coverage >= 25% in both LOSO
and window-grouped cross-fit). In particular **zero blocks reach 80%
precision in WG cross-fit**; the highest WG precision at >=25% coverage is
78.1% (25/32, DistalPhalanxOutlineAgeGroup / extra_trees_current12 /
short7_b25), one hit short of 80% (26/32 = 81.25%).

Blocks with L3+ >= 30%:
- **LOSO-only gate pass (2 blocks):**
  - DistalPhalanxOutlineAgeGroup / extra_trees_current12 / short7_b25:
    L3+ 25/60 = 41.7% (Wilson 30.1–54.3%), L4+ 3/60 = 5.0%
    (1.7–13.7%), L5+ 2/60 = 3.3%; LOSO 25/31 = 80.6% (63.7–90.8%) @ 51.7%
    coverage; WG 25/32 = 78.1% (61.2–89.0%) @ 53.3%. Fails WG by 1 hit.
  - ProximalPhalanxTW / extra_trees_current12 / mixed_b25:
    L3+ 25/60 = 41.7%, L4+ 13/60 = 21.7%, L5+ 3/60 = 5.0%;
    LOSO 17/21 = 81.0% (60.0–92.3%) @ 35.0%; WG 19/28 = 67.9%
    (49.3–82.1%) @ 46.7%. Fails WG clearly; raw SC-core top-25% is 13/15
    in both schemes, but the fixed threshold recipe does not pass WG.
- **Other L3+ >=30% blocks all fail selective >=80%:** e.g.,
  Computers / logreg_flat / mixed_b25 has strong validity (L3+ 32/60 = 53.3%,
  L4+ 31/60 = 51.7%, L5+ 11/60 = 18.3%) but selective precision is only
  66.7% @ 80.0% (LOSO 32/48), 65.3% @ 81.7% (WG 32/49), and W>=1 is 66.7%
  @ 80.0%; SemgHandSubjectCh2 / mlp_flat / mixed_b25 (L3+ 28/60 = 46.7%,
  L4+ 23/60 = 38.3%) has selective precision 50.0% @ 30.0% (LOSO) and 33.3%
  @ 25.0% (WG, after top-up); Semg / logreg_flat / mixed_b25 (L3+ 23/60 =
  38.3%, L4+ 19/60 = 31.7%) has 26.7%/40.0% selective; Distal logreg mixed
  (L3+ 29/60 = 48.3%) has 58.0%/55.3% selective; Distal extra_trees mixed
  (L3+ 27/60 = 45.0%, L4+ 6/60) has 61.0%/61.5%.

### Best near-miss (not validated; no protocol forced)

**DistalPhalanxOutlineAgeGroup / extra_trees_current12 / short7_b25 /
length_balanced / selection="working"** is the closest near-miss on the
primary cross-fit selective gate:
- L3+ 25/60 = 41.7% (Wilson 30.1–54.3%); L4+ 3/60 = 5.0% (1.7–13.7%);
  L5+ 2/60 = 3.3%; issued 43/60 = 71.7%.
- Per-class L3+ (n, issued, L3+, L4+, L5+): class0 (5, 5, 2, 1, 1);
  class1 (28, 18, 11, 1, 0); class2 (27, 20, 12, 1, 1).
- Per-seed L3+ (seed: L3/12): 20262101: 12/12; 20262102: 0/12;
  20262103: 8/12; 20262104: 4/12; 20262105: 1/12 — strongly seed-dependent.
- LOSO fixed recipe: 25/31 = 80.6% precision at coverage 51.7% (Wilson
  63.7–90.8%), 4/5 seeds >=80%, hits by class {0:2, 1:11, 2:12}.
- WG fixed recipe: 25/32 = 78.1% precision at coverage 53.3% (Wilson
  61.2–89.0%), 3/5 seeds >=80%, same hits; top-up not used. Misses the 80%
  WG point precision by 1 hit.
- Simple policies: `W>=1` 3/4 = 75.0% @ 6.7% coverage (n=4 only);
  seed-stratified top-25% W 9/15 = 60.0%; raw SC-core top-25% 8/15
  (LOSO) / 8/15 (WG); isotonic top-25% 8/15 (LOSO) / 7/15 (WG).
  Mean accuracy: val 0.817, donor 0.826; 2147 model calls/card, 0.73 s/card.
- Caveats against using it: L4+ is only 5.0% and selective L4+ precision
  among selected is ~9.7% (very far from MPAG's L4+ 31.7%); strong
  per-seed L3+ heterogeneity (one seed 0/12, one 12/12); only 5 class0 cards;
  bone-age family overlap with burned MPAG/PPAG/PPOC/PhalangesOutlinesCorrect.

Secondary near-misses: ProximalPhalanxTW / extra_trees_current12 / mixed_b25
passes LOSO selective 17/21 = 81.0% @35% and raw SC-core top-25% 13/15 both
schemes, but fails WG (19/28 = 67.9%), has weak W>=1 (72.2% @30%), L4+ 21.7%,
and hits only from classes 0–3 (classes 4–5 zero hits). Computers /
logreg_flat / mixed_b25 has strong L3+/L4+ validity but fails selective
precision (~66%) and has poor model accuracy (val 0.461). No controlled
hyperparameter rescue was attempted (forbidden).

## 5. Decision and caveats

- **Decision: negative replication result under the frozen recipe; a clean
  one-shot replication TEST is NOT warranted.** No candidate passes both CV
  schemes; WG selective >=80% has zero passes. Do not freeze/open any TEST
  from this directory. No model artifact and no frozen protocol draft were
  produced (protocol draft intentionally not forced).
- Cross-fitted TRAIN estimates are optimistic: 60 cards reuse overlapping
  TRAIN windows across seeds (37–43 unique windows/block); window-grouped CV
  still differs from a fresh TEST; model/config/policy choices were explored
  on these same TRAIN development data; Wilson CIs treat cards as marginally
  independent; isotonic calibration uses few issued cards; class imbalance
  and per-seed heterogeneity are large. The two fresh datasets are related to
  previously used families (disclosed above).
- Full per-block results including per-seed/class tables, all W thresholds,
  top-25% policies, failure reasons, accuracies, Wilson CIs, fold definitions,
  and cross-fit scores are in `report.json`. 24 feature JSONs are in
  `features/`; logs in `logs/`.
