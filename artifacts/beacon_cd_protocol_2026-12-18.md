# BEACON-CD Class-Descriptive Audit protocol, frozen before official TEST evaluation (18 Dec 2026)

Branch: `experiment/beacon-cd` (based on `feature/beacon-next` at `ea66e9e`). This
protocol freezes the first experimental test of BEACON-CD: Class-Descriptive
Audit (first three stages of the programmer TZ). The frozen BEACON-R protocol
and its artifacts are not modified.

## Scientific hypothesis and scope

The project direction is: automatic formation and verification of class
descriptions to assess whether a model decision agrees with knowledge about
classes. The primary hypothesis for this first BEACON-CD experiment is:

> Using individual pairwise discriminative characteristic descriptions for
> classes improves **error detection** at a limited number of characteristic
> checks compared with using a single global feature set and model confidence.

Data shift is explicitly NOT part of this first test. It remains a later stage
after the usefulness of class descriptions is established. If the hypothesis
does not hold, more complex adaptation architecture is not justified.

## Data and frozen splits

Four official UEA datasets not used in earlier BEACON studies are used through
`aeon==1.5.0` (`load_classification`, official TRAIN/TEST arrays):

- `ecg5000` (`ECG5000`): univariate ECG, 5 classes, raw TRAIN `[500,1,140]`,
  TEST `[4500,1,140]` -> 12 generic window-adapter features;
- `self_regulation_scp1` (`SelfRegulationSCP1`): 6 channels x 896, 2 classes,
  raw TRAIN `[268,6,896]`, TEST `[293,6,896]` -> 72 features;
- `self_regulation_scp2` (`SelfRegulationSCP2`): 7 channels x 1152, 2 classes,
  raw TRAIN `[200,7,1152]`, TEST `[180,7,1152]` -> 84 features;
- `finger_movements` (`FingerMovements`): 28 channels x 50, 2 classes, raw
  TRAIN `[316,28,50]`, TEST `[100,28,50]` -> 336 features.

The shared adapter `time_series_window_features(n_fft_bands=4)` computes per
channel mean, std, min, max, RMS, mean absolute successive difference, q25,
q75, and `log1p(mean FFT power)` in four equal frequency bands. Labels are
mapped to integer indices by lexicographic sort of official TRAIN string labels:
`ecg5000`: `['0','1','2','3','4']` (or actual archive sorted labels stored in
report); `self_regulation_scp1/scp2` and `finger_movements`: binary archive
labels sorted. Official TRAIN arrays are split 70/30 stratified with
`random_state=20261220` into internal train/validation. The fixed base model
and BEACON-CD descriptions are selected/fitted on internal train+validation in
the frozen TEST run; they never see official TEST labels during fitting. The
official TEST set is evaluated exactly once after this protocol is committed.

Before the freeze, only archive shapes/class counts, split indices and feature/
label hashes were computed; no model was fitted on official TEST. Frozen split
hashes (SHA-256 over contiguous bytes with shape/dtype prefix):

- `ecg5000`: train indices `c87b27da4f863c6c4bdcee6e2e9af3936afb265d8326d00876c9a74b4c8ed148`,
  val indices `8614b63f94a3524a09c6c31900ccac6bebe333988927b20ba6b954ac2a7d019f`,
  train features `ef49ea6f0189628f074f6e98e4c3288cb63e5ff1d23bb8611fd027d6352348c5`,
  val features `be2973289f8134f80ee0870aeb404b4d8f58619619f3ad33982c002ddd6597d3`,
  test features `f3d0e766f934c7cc1c80b1981d8e64f0d76c14cfdccfa82b7006db7f0fc973cd`,
  test labels `e4d326630f07c5d6efef312867f716b63d0bf1c384301bb130f292628c0fea0d`.
- `self_regulation_scp1`: train indices `e0d97c3cd46747d689edf21617872cfaec489509c122052a8aa2535257f3bfaa`,
  val indices `604f0a623fcf84dac92465dfca67f72fb9d3d1f808690d61d8b06babc4363ae6`,
  train features `93ce212b82538acc1286607002c7db6e98be51a296f1c3f102c43d6ca876dea8`,
  val features `3685feb566921b65079391ffa9e7617d1b2fee5a576e048ab2787f16d394fb6d`,
  test features `5d9583fc91288b2d730250658a1644df7484eb390fee3966125c211c86b106fb`,
  test labels `89442a156b9f33c81d0049647904589766ad322b9743d7114087bb31685e4185`.
- `self_regulation_scp2`: train indices `e287b90c6bd0e1a61ed4f0034a3ddbce3a54fadef29c06a53bfc48a9c806eab3`,
  val indices `95f1c6a97703b92ce854affbe1928d4f33281cc623b2a1481dac9abb6e79e213`,
  train features `c6ea50353a8c00f7c47b4a52a3f3f5b9a6eedd35196b2e784c6f209c8ee01b3c`,
  val features `c017319bb920f80535440e630483c7e3cd81309930c6f189a66f2f18a2e4955b`,
  test features `38b2be770a698a94b8e4c990636db5b967bad1e0d740ec8009e9907ee982c302`,
  test labels `49db32de6f31ca033cc6d94a8ea7e9cbf27f59d872ac1c5b6628b24a5ebc90e8`.
- `finger_movements`: train indices `097f95787491431d11c322d4265dba2e46c516060c34f9a0a3a92c42251e8f3b`,
  val indices `6e13abe46b7cc6e05f0aac1aaadc21f1253c2cbd1915ec47b78878f3c550da7b`,
  train features `e01841f642af51de4068a1c69e158831c92d636131de82d5ebc2d57068cbdcf6`,
  val features `632a4246bbba5ea9bae1620122785d09343649ab3094f61a8bb7e6ba6eb2dfac`,
  test features `093a1aec698431482cb0252d254ae0388b0b533191d2d25e5c7c2b0ec2f7d6de`,
  test labels `d93dbd842867b0e083d11338d7b7e3a1e1300b22085ddee251e8a06dc1542cd3`.

The runner writes `frozen_splits.json` containing these hashes and metadata
before fitting in frozen TEST mode. The exploratory validation-only pilot used
only official TRAIN internal validation; it was used to fix implementation and
configuration and did not inspect official TEST outcomes. In that pilot the
primary hypothesis was not met; the official TEST run is still a single-shot
confirmation of the predeclared criterion and will be reported in full.

## Base model to be audited

One fixed black-box base classifier is audited by every method:

`ExtraTreesClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1,
random_state=20261220, n_jobs=-1)`, fit on the available fitting rows
(internal train+validation in frozen TEST mode).

All audit methods receive the same base predictions and probabilities. The
auditor does not modify base predictions; it outputs an error-risk score.

## BEACON-CD implementation and frozen configuration

Implementation: `beaconxai/class_descriptive.py`. Stage 1 builds candidate
binary threshold-rule characteristics from fitting data only: both directions
`feature > q` / `feature <= q` at training quantiles `(0.1, 0.25, 0.5, 0.75,
0.9)` and non-empty conjunction paths from shallow class-vs-rest trees and
class-pair trees. For each candidate rule, per-class firing probabilities are
smoothed with Beta(1,1); support count, posterior uncertainty and repeated
subsampling stability are stored. Variable-size class-specific and pairwise
descriptions are selected by forward bias-corrected mutual information
`I_bc(Y; R_S)` with the complexity/cost penalty `lambda_cost * cost(S)`, where
rule cost is the number of involved features; selection stops when the
penalized objective no longer improves (`min_gain=0`) or `max_features` is
reached; each selected set has at least one rule.

Frozen configuration:

```text
quantiles=(0.1, 0.25, 0.5, 0.75, 0.9), tree_depth_pair=2, tree_depth_class=3,
min_tree_leaf=3, alpha=1.0, max_pair_features=5, max_class_features=5,
max_global_features=5, lambda_cost=0.01, min_gain=0.0, min_support_count=3,
pool_size=80, adaptive_budget=3, adaptive_pool_size=80, stability_splits=5,
stability_fraction=0.8, logistic_C=1.0, seed=20261220
```

Stage 2 audit: for base prediction `i` and strongest competing class `j`
(second highest base probability), each selected rule `r` contributes
`L_r^{ij}(x) = log[P(r(X)=1|Y=i)/P(r(X)=1|Y=j)]` if it fires, otherwise
`log[(1-P(r(X)=1|Y=i))/(1-P(r(X)=1|Y=j))]`. Positive contributions form
support for the prediction, negative contributions form contradicting evidence.
Error risk is `support_alternative - support_predicted` (higher = riskier).
Four audit categories use threshold `0.5` nats: `consistent` (high support,
weak alternative), `ambiguous` (both strong), `potential_error` (weak support,
strong alternative), `insufficient_knowledge` (both weak). Sparse logistic
aggregation of the same selected rule bits is also evaluated as an explicit
comparison (`beacon_cd_static_logistic`).

Stage 3 adaptive audit: given a pair, starts with uniform prior inside the
pair and sequentially selects the next unevaluated rule maximizing
`I(error; R_r | H_t) / cost(r)`; after observing the rule outcome updates the
pair posterior and reports posterior error probability `1 - P(predicted | H_t)`.
Budget is a maximum number of rule checks per object.

## Mandatory baseline arms

- **Confidence**: risk `1 - max_k p_base(k|x)`.
- **Entropy**: risk `-sum_k p_base(k|x) log p_base(k|x)`.
- **Trust Score**: standardised-feature kNN trust-score-style ratio with `k=10`;
  risk = distance to nearest predicted-class neighbourhood / distance to
  nearest other-class neighbourhood (higher = less trusted).
- **Global Feature Selection**: same rule library and penalized MI selection,
  but one global multiclass ordered rule set; audit evaluates its prefix.
- **Class-specific Feature Selection**: one-vs-rest class descriptions; audits
  predicted and competitor classes with their own descriptions.
- **BEACON-CD Static**: pairwise ordered rule descriptions, simple LLR
  aggregation; full and budget prefixes.
- **BEACON-CD Static Logistic**: same pairwise descriptions with sparse logistic
  aggregation of rule bits; full and budget prefixes.
- **BEACON-CD Adaptive**: pairwise descriptions with sequential adaptive rule
  checks at budget `B`.
- **BEACON-R**: current frozen architecture
  (`RuleEvidenceArchitecture(max_depth=3, min_samples_leaf=3,
  max_rules_per_class=8, min_precision=0.5, min_class_support=0.0, C=0.5,
  seed=20261220)`) fitted on the same fitting rows; risk for the base predicted
  class is `max_{c != pred} g_c(x) - g_pred(x)`.
- **Error classifier (ordinary)**: logistic regression with standardised raw
  features trained to predict base-model errors using 5-fold out-of-fold base
  predictions on the fitting rows (`StratifiedKFold`, shuffle, seed
  `20261220`, `C=1.0`, `max_iter=5000`).

All characteristic-based methods report the number of rule checks per object;
all arms report fit/audit runtime and `model_queries=0` for the audit (base
model prediction is shared and not counted as an additional audit query).
Confidence/entropy/TrustScore/error-classifier use full features and zero
explicit characteristic checks, as their definitions require.

## Metrics and primary criterion

For each dataset and method, error = `1[base_prediction != true_label]`.
Metrics: error-detection **AUPRC** (`average_precision_score` on errors with
risk score), error-detection **AURC** (mean over `k=1..n` of cumulative error
rate among the `k` lowest-risk objects; lower is better), AUROC (descriptive),
mean number of checks, runtime, base-model accuracy/balanced accuracy and error
count.

Primary evaluation budget is `B=3` rule checks. Additional descriptive budget
curves are reported for `B in {1, 2, 3, 5}`.

**Predeclared primary hypothesis criterion:** the hypothesis is confirmed if,
on the four official TEST sets, at least one of `BEACON-CD Static at B=3` or
`BEACON-CD Adaptive at B=3` satisfies both:

1. macro-average error-detection AUPRC is strictly higher than macro-average
   AUPRC of both `Confidence` and `Global Feature Selection at B=3`; and
2. macro-average error-detection AURC is strictly lower than macro-average
   AURC of both `Confidence` and `Global Feature Selection at B=3`.

Everything else — per-dataset wins, comparison with Trust Score, class-specific
selection, BEACON-R, ordinary error classifier, entropy, logistic aggregation,
adaptive-versus-static at equal budget, budget curves, explanation categories —
is secondary/descriptive and cannot replace the predeclared primary result.

## Reproducibility

Runner: `scripts/run_beacon_cd_benchmark.py`; core:
`beaconxai/class_descriptive.py`; tests:
`tests/test_class_descriptive.py` and `tests/test_beacon_cd_benchmark.py`.
Output directory for the frozen run: `artifacts/beacon_cd_2026_12_18/` with
`frozen_splits.json`, `report.json`, `summary.csv`.

Command from repository root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_beacon_cd_benchmark.py --mode test \
  --out artifacts/beacon_cd_2026_12_18 --aeon-cache data/aeon_cache
```

The protocol is committed before the frozen TEST run; the runner records its
SHA-256 in `report.json`. No test-set hyperparameter or explanation selection
is allowed after observing results.
