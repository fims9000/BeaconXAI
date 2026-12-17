# BEACON-C self-explaining concept architecture protocol, frozen before evaluation (18 Dec 2026)

Parent commit: `e9a193b` (`feature/beacon-next`). This document freezes the
first evaluation of the BEACON-C architecture before any model is fitted or
any frozen-split test prediction is made.

## Motivation and fixed architectural direction

Task 5 showed no practical benefit of directed transition-rule prefixes on a
frozen FordB sample and a negative true-label correction result. The research
direction is therefore changed rather than re-tuned: BEACON is redesigned as
an inherently interpretable, modality-agnostic concept architecture. It does
not search masks or explanations over a fixed black box. Class concepts and
class evidence are part of the model's native computation, trained with a
counterfactual margin objective.

The core implementation is `beaconxai/concept_architecture.py`. It accepts any
finite 2-D vector representation `X [N, D]`: tabular vectors, flattened
images, embeddings or features from an optional adapter. No core mechanism is
specific to time series. `beaconxai/concept_adapters.py` is an optional
generic window-feature adapter used only for the UCI HAR benchmark dataset.

### Frozen model definition

1. **Grounded concepts.** On the standardized training representation, each
   class is clustered with KMeans (`n_init=5`, `max_iter=100`, fixed seed);
   the cluster medoid (minimum sum of squared Euclidean distances among its
   members) is selected. Concepts are therefore real training observations,
   never synthetic centroids. The number per class is
   `min(k_per_class, class count)`; this benchmark uses balanced classes so
   each class yields `k_per_class` concepts.
2. **Learned encoder.** A residual MLP maps standardized `x` to raw embedding
   `u(x) = h W2 + b2 + x Wl`, `h = tanh(x W1 + b1)`. If `normalize=True`, the
   embedding is `f(x) = u(x) / max(||u(x)||, 1e-12)` (unit sphere). Exactly one
   encoder forward pass is needed per sample at inference.
3. **Concept similarities and class evidence.** For concepts `r_k` with class
   `y_k`, `s_k(x) = f(x)^T f(r_k) / tau` (cosine similarity scaled by
   temperature). Class evidence is
   `g_c(x) = logsumexp_{k: y_k = c} s_k(x)`, and `p(c|x) = softmax(g(x))`.
   Prediction is `argmax_c g_c(x)`. There is no separate black-box predictor.
4. **Training objective.** Cross-entropy on `g(x)` plus a weighted hinge
   counterfactual margin on class evidence:
   `L_cf = max(0, m - (g_y(x) - max_{c != y} g_c(x)))` with `m=0.5`,
   weight `lambda=0.5`. Adam (`beta1=0.9, beta2=0.999`, `eps=1e-8`) with
   cosine learning-rate decay, batch size 256, weight decay `1e-4`.
5. **Native exact explanation.** For predicted class `c`, within-class
   responsibilities are `pi_k(x) = softmax_{k: y_k=c}(s_k(x))`. The exact
   identity
   `g_c(x) = sum_k pi_k(x) s_k(x) + H(pi(x))`
   holds, where `H` is Shannon entropy of the responsibilities. Each test
   explanation reports top concepts, similarity, responsibility, contribution
   `pi_k s_k`, and entropy; its reconstruction error is checked numerically.
6. **Native counterfactual concept.** For each prediction, the matched concept
   is the maximum-similarity concept of the predicted class; the native
   counterfactual concept is the maximum-similarity concept among all other
   classes. Every concept additionally stores its nearest opposite-class
   concept as a counterfactual twin. Concept-level input-space contrasts are
   reported as absolute standardized differences between the two real
   reference rows. No perturbation queries are issued: extra model queries = 0.

### Frozen concept configurations (grid selected only on validation)

All configs use `batch_size=256`, `residual=True`, `weight_decay=1e-4`,
`standardize=True`, `normalize=True`, `seed=20261218`, `tau` and dimensions as
listed, `epochs` as listed, `lr=2e-3`, `counterfactual_margin=0.5`,
`counterfactual_weight=0.5`.

| config | k_per_class | hidden | embedding_dim | tau | epochs |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 64 | 16 | 1.0 | 300 |
| 1 | 8 | 64 | 24 | 1.0 | 350 |
| 2 | 8 | 128 | 32 | 0.5 | 400 |
| 3 | 16 | 128 | 32 | 0.5 | 500 |

Selection key is `(balanced_accuracy, accuracy)` on validation; ties keep the
earlier grid index. The selected config is refitted on train+validation only,
then evaluated once on the held-out test split.

## Exploratory development disclosure (burned material)

Before this freeze, local exploratory scripts (not part of this benchmark)
inspected prototype variants on:

- sklearn `digits` and `breast_cancer`: 25% test split with
  `train_test_split(... test_size=0.25, stratify=y, random_state=42)`;
- sklearn `wine` (and unused `iris`): 30% test split with
  `train_test_split(... test_size=0.30, stratify=y, random_state=42)`;
- UCI HAR official TRAIN only, two internal splits:
  - subjects `<=13` train, `14,15,16,17` validation, `18,19,20,21` test
    (actual train subjects `{1,3,5,6,7,8,11}`, actual test subjects `{19,21}`);
  - sorted 21 TRAIN subjects: first 13 train
    (`{1,3,5,6,7,8,11,14,15,16,17,19,21}`), next four validation
    (`{22,23,25,26}`), last four test (`{27,28,29,30}`).

Test metrics from those exploratory splits were observed and informed the
architecture and fixed configuration grid. They are burned. No frozen-split
result below has been inspected before writing this protocol. Official UCI
HAR TEST arrays and the frozen FordB task-5 sample are not read or evaluated
by this benchmark.

To avoid silently reusing burned test sets:

- For each sklearn dataset, every row in its exploratory test split is removed
  from the benchmark entirely; the remaining rows are split into a stratified
  60/20/20 complement with `SEED=20261218` (`train_test_split` 60/40, then
  half of the remainder; exact algorithm in the runner).
- For UCI HAR, validation and test use only the seven TRAIN participants who
  were never placed in validation or test during exploratory development.
  The 14 previously evaluated participants are used only for fitting.
  Validation subjects are `{7,8,11}`; test subjects are `{1,3,5,6}`.

UCI HAR has also appeared in older project studies under other splits; this
is a fresh split for this architecture benchmark, not a claim of a new
never-before-seen dataset. The split choice is fixed by subject ID and the
burned-exclusion rule, not by any frozen-split outcome.

## Frozen datasets and split hashes

Array hash is SHA-256 over `(shape, dtype, contiguous bytes)` of the sorted
index array (or sorted subject-ID arrays for HAR); empty string is not used.
The runner writes `frozen_splits.json` before fitting; its SHA-256 is stored
in `report.json`.

| dataset | source / modality | full N | D | classes | excluded burned rows | retained | train / val / test |
|---|---|---:|---:|---:|---:|---:|---|
| breast_cancer | sklearn tabular | 569 | 30 | 2 | 143 | 426 | 255 / 85 / 86 |
| wine | sklearn tabular | 178 | 13 | 3 | 54 | 124 | 74 / 25 / 25 |
| digits | sklearn 8x8 image vectors | 1797 | 64 | 10 | 450 | 1347 | 808 / 269 / 270 |
| uci_har | UCI HAR official TRAIN, 9 channels x 128 samples -> 108 generic window features | 7352 | 108 | 6 | 0 (participant split) | 7352 | 5132 / 905 / 1315 |

Exact frozen split index hashes (also embedded in `frozen_splits.json`):

- breast_cancer: train `742476238e84220ad631b4d2d3fc2af37872eea44079f95b3d983c567d4c86e9`,
  val `aa8d0dd4475983f0cb89d0a39ae1c22aa50c3fb5811d0d55ec3e095afee17b53`,
  test `5ef7b6fb8f8475b8546a69a453eb629ba2e6a96448910d5206c1f9977026dc48`;
  burned exploratory test `13439e28142281b98abfc52f4ccfc254a60cca68163e1b373467615ae6b47c11`.
- wine: train `97861750bf77d28f17fece7e151026977e7c3f308500f5eb62796d9cfca68648`,
  val `b0f9e84528ec6129291d6233936879543aafe6b73f604bd944ade3019736d8c3`,
  test `8214afd1c351d1b1552b49dc568609c473ffb7476170d51c03c625ae42ece39a`;
  burned exploratory test `c1772fcc52e4b524b08334503baeda6e689f0f4f66419a107d6c758aaddf4231`.
- digits: train `e0e32c3f39312a63d73d2f76016fcb62bd8b2b46d161eb4dafd8c12b71cd2ae7`,
  val `7fe729c52234cbba74ee4875458d0df99038ce0a24db6c5656440c939cdc6d00`,
  test `f5e88902235cff6cb2c4158bd0c146514e3cdb698b7bce6c45fbadaf70d54633`;
  burned exploratory test `63da1316be8a45735cfbffa71787fdac777df334956548246d3140ab2e8a706f`.
- uci_har: train `10e5b2e1df3c107844a68c4e6a027a5b62b084492d7c0d9ed0ecd02aeec5c0c2`,
  val `7ead1bc2964c517dea67cda0c3ac725200f3c0bbc51a461771c925f45978b3a5`,
  test `c85259b794fd600e25fce3f29108d189e73c7e4e2bfd3576cbb8f95fb2dce8df`;
  subjects train `{14,15,16,17,19,21,22,23,25,26,27,28,29,30}`, val `{7,8,11}`,
  test `{1,3,5,6}`. Test class counts `{0:266, 1:210, 2:193, 3:198, 4:227, 5:221}`
  (sum 1315). sklearn test class counts are fixed by stratification and stored
  in the report.

UCI HAR adapter features per channel: mean, std, min, max, RMS, mean absolute
successive difference, q25, q75, and `log1p(mean FFT power)` over four equal
frequency bands (9 channels x 12 = 108 dimensions). The core model code does
not depend on this adapter.

## Baselines (tuned only on validation, refitted on train+validation)

All baselines receive the identical raw feature matrix and frozen split.

- **LogisticRegression:** `max_iter=5000`, `C in {0.1, 1.0, 10.0}`.
- **ExtraTreesClassifier:** `n_estimators=300`, `max_features in {"sqrt", None}`,
  `min_samples_leaf in {1, 2}`, `random_state=20261218`, `n_jobs=-1`.
- **MLPClassifier:** `hidden_layer_sizes in {(64, 32), (128, 64)}`,
  `max_iter=1000`, `random_state=20261218`, other sklearn defaults.

Selection key and tie rule are identical to the concept model. Baselines are
black-box accuracy references only; they are not required to be interpretable.

## Primary criterion, explanation requirements and analysis

### Primary practical-utility criterion

Compute test accuracy on each dataset for BEACON-C and each tuned baseline.
The **primary criterion** is:

1. macro-average test accuracy of BEACON-C across all four datasets is at
   least as high as the macro-average accuracy of every tuned baseline
   (equivalently all three `macro_delta = macro_BEACON-C - macro_baseline`
   are `>= 0`); and
2. every native explanation requirement below holds on every dataset.

The architecture direction is supported only if both hold. Per-dataset paired
accuracy differences, exact two-sided McNemar p-values and 95% stratified
bootstrap intervals are reported descriptively; no per-dataset result is
promoted to a separate primary claim. No alternate endpoint or rerun with
changed settings is allowed after observing results.

### Native explanation requirements (must all pass)

1. Exact decomposition maximum absolute error `< 1e-10` over all test records
   for every dataset.
2. `extra_model_queries == 0` and one encoder forward pass per sample.
3. Every test prediction has a matched concept of the predicted class and a
   counterfactual concept of a different class; both are actual reference rows
   in the train+validation fitting matrix; every concept bank row is an actual
   fit-row and every concept's stored twin has a different class.
4. `counterfactual_concept_available_fraction == 1.0`.

### Secondary descriptive diagnostics (no extra confirmatory claims)

Per dataset: macro-F1; concept count per class; selected config; validation
selection table; 95% stratified bootstrap CIs for accuracy/balanced accuracy;
paired bootstrap and exact McNemar contrasts versus each baseline; exact
decomposition error; mean top-1 responsibility, concept entropy, matched and
counterfactual similarity, concept margin and class margin; error-detection
AUROC of class margin and max softmax (only where both correct/incorrect
predictions exist); first test sample's concept contrast card with
standardized feature differences. `wine` has only 25 frozen test rows and is
reported with its sample size and wide uncertainty; it is not used alone as a
confirmatory dataset.

## Reproducibility and artifacts

Runner: `scripts/run_concept_architecture_benchmark.py`. Unit tests:
`tests/test_concept_architecture.py`. Output directory for the frozen run:
`artifacts/concept_architecture_2026_12_18/`.

The runner writes, in order:

1. `frozen_splits.json` — status `frozen_before_model_fit`, protocol hash,
   seed, configs, baseline grids, split sizes, split hashes and split metadata;
2. `report.json` — full model selections, metrics, native explanation checks,
   paired contrasts, macro-average criterion and top-level checks, including
   the SHA-256 of `frozen_splits.json`;
3. `summary.csv` — one row per dataset.

The protocol file is committed before the run; `report.json` records its
SHA-256. The run is single-shot with fixed seeds; no test-set hyperparameter
or explanation construction is permitted. All tests are run after the frozen
run. Results are reported in full, including any negative or partial outcome.
