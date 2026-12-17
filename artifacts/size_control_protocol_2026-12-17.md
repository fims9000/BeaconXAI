# Does learned ordering help beyond mask size?

Frozen before running this extension. All original results and defaults remain separate.
The primary new comparison on FreezerRegularTrain is static learned vs size-matched profile
at Q16 with ExtraTrees. A superior result requires a positive difference and exact paired
two-sided McNemar p < .05 on the 320 fixed TEST rows, full TEST accuracy >= .70 and
balanced accuracy >= .65. A result below either gate is diagnostic. No substitution
of datasets, seeds or models. All other contrasts are descriptive. Wafer, FordA and
Strawberry have prior results and are explicitly retrospective. A raw MLP checks
sensitivity to model choice. No device-independent or physical interpretation.

Use official UCR splits, ten blocks, taper 2, TRAIN split and bank as in the November
runner, 35% maximum edited fraction, two working donors, ordinary deletion and two
additional post-search donors. Take the first 320 indices of a permutation (NumPy
default_rng, seeds Wafer 5744, FordA 6215, Strawberry 6216, FreezerRegularTrain 1217).
Count abstention as failure. Assess Q8 and Q32 on the first 64 of that permutation
for sensitivity. Run the existing maximin order, a size-matched control and learned
static order. The control keeps the learned number of blocks at each candidate rank
but uses maximin within each size. Equal planned sizes do not imply equal observed
probe counts, equal coordinate fractions or equal final mask sizes. No TEST labels
or audit responses enter any priority. Preserve per-object masks, costs, paired
counts, offline costs and full prediction ledger. Report conditional transfer among
issued masks separately from unconditional success. The unit is an archive row,
not a verified independent subject. Do not select thresholds after observing TEST.
