# Mask size, interval location and donor transfer

Code [127e9dd](https://github.com/fims9000/BeaconXAI/tree/127e9dd1f98713c06975bbfb51fef0d6a78cde83), [eight-job run](https://github.com/fims9000/BeaconXAI/actions/runs/50055081365), [frozen protocol](../size_control_protocol_2026-12-17.md). The size-matched comparison was fixed at 546aad6 before testing. The geometry-only refit was added **after** the first results. This is a sensitivity analysis, not a second confirmatory test. No change to the default learned or profile ranking.

## What changes when the planned size sequence is fixed?

On FreezerRegularTrain with ExtraTrees at Q16 the learned order transferred in 169/320 cases, compared with 109/320 when the learned mask sizes were retained but each size queue was filled in profile order. Both succeeded on 108 examples, learned only on 61, control only on 1, neither on 150. The paired difference is +18.75 percentage points (descriptive 95% row bootstrap interval +14.375 to +23.125, exact two-sided McNemar p=2.73219e-17). Classifier accuracy and balanced accuracy were both 91.51%. The positive criterion on this dataset passed. Of the 60 net gains, 49 were from predicted class 1. The source data involve two appliances in one home. A row is not an independent household.

| Dataset | Model | Acc / balanced % | Profile | Size | Learned | Geometry | Learned − size (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FreezerRegularTrain | extratrees | 91.51 / 91.51 | 108 | 109 | 169 | 170 | 18.750 |
| FreezerRegularTrain | raw_mlp | 74.70 / 74.70 | 38 | 39 | 81 | 82 | 13.125 |
| Wafer | extratrees | 98.17 / 92.30 | 44 | 51 | 58 | 45 | 2.188 |
| Wafer | raw_mlp | 96.97 / 88.65 | 35 | 37 | 37 | 36 | 0.000 |
| FordA | extratrees | 80.53 / 80.57 | 40 | 40 | 27 | 30 | -4.063 |
| FordA | raw_mlp | 75.15 / 75.14 | 74 | 80 | 82 | 70 | 0.625 |
| Strawberry | extratrees | 91.08 / 91.21 | 81 | 85 | 92 | 112 | 2.188 |
| Strawberry | raw_mlp | 59.19 / 53.60 | 100 | 98 | 116 | 127 | 5.625 |

All transfer counts use 320 TEST rows including abstentions. All policies use ordinary deletion. Each transferred mask first switched the model to the target on both working donors, then on both held-back donors, within 35% actual support per donor. The external check costs two extra evaluated inputs per issued mask. Donors come from the same TRAIN bank. Neither unseen-device validity nor physical realism follows.

- **Profile** uses the original maximin order. **Size** preserves the number of blocks at each planned learned rank, then uses the original ordering within each size. The observed search length, final edited fraction and deletion path can differ.
- **Learned** uses all 25 features. **Geometry** refits the same class-balanced logistic model with all but 13 features zeroed (membership, cardinality, centre, adjacency). Donors still affect feasibility, tie-breaking, probes and pruning. The ranker alone loses access to signal features.
- On FreezerRegularTrain, geometry achieved 170 and 82 transfers vs 169 and 81 learned. Both full-model success sets were subsets of the corresponding positional success sets. The size effect alone cannot account for the primary gain, but there is no evidence here of added value from the signal-dependent features over location. This is not a test of statistical equivalence.
- The gain is not uniform. On FordA with ExtraTrees learned transferred 27 times versus 40 for size. On Wafer with the raw MLP both reached 37. Strawberry raw MLP failed the model quality gate and is diagnostic only. The other datasets and secondary comparisons are descriptive. No direct comparison against external explainers is implied.

## Costs and reconstruction

On FreezerRegularTrain ExtraTrees the profile and learned searches used 3855 and 3146 evaluations respectively. Labeling 440 TRAIN fit masks (12 positives) and 480 validation masks took 521 + 616 model evaluations. Offline label costs alone exceed the 709 saved on these 320 rows. Post-search verification costs another 342 vs 460. No device speed claim follows from these counts.

Run from repository root with Python 3.11 and one numerical thread per library as in the [workflow](../../.github/workflows/size_control.yml).

```bash
python -m pip install -e . pytest matplotlib aeon==1.5.0
python -m pytest -q
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
for dataset in FreezerRegularTrain Wafer FordA Strawberry; do
  for model in extratrees raw_mlp; do
    python scripts/run_size_control.py "$dataset" "$model" --geometry --out "outputs_composite/controls/$dataset/$model"
  done
done
```

Q8 and Q32 are sensitivity checks using the first 64 rows of the fixed permutation and three original arms. Do not compare their raw counts with Q16. ExtraTrees uses internal random state 42, data split 57, bank 67, mask sample 7714. The MLP uses 57. See the run artifacts for each job's row-level JSONL masks, checks, report and environment while retained. The official FordA multi-format ZIP required a larger bounded download limit on the first attempt. The final workflow uses that repair.

- [summary.csv](summary.csv) records coverage, transfers, compactness, search costs and host timings per arm. Means of mask characteristics use issued masks unless stated otherwise.
- [contrasts.csv](contrasts.csv) records ordered paired comparisons, 10,000 paired bootstrap resamples (seed 57) and two-sided exact tests. Secondary p values are unadjusted.
- [by_class.csv](by_class.csv) splits transfer counts by original predicted label, not ground truth. Geometry was only evaluated at Q16.
- [provenance.csv](provenance.csv) records job IDs, NPZ/model hashes, TRAIN labels, accuracy and cumulative counts across all arms, budgets and stages. Labels are reused within a run. Reconstruct the ledger by summing the five setup counts and, across arms, N × mean_Q + 2 × issued.
