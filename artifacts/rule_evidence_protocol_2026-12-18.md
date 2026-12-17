# BEACON-R explicit per-class rule-card evidence architecture protocol, frozen before evaluation (18 Dec 2026)

Parent commit: `cd6084c` (`feature/beacon-next`). This document freezes the
first evaluation of the BEACON-R architecture before any model is fitted on
the four datasets below and before any official TEST prediction is made.

## Motivation and fixed architectural direction

The previous BEACON-C evaluation (`artifacts/concept_architecture_2026_12_18/`)
left its frozen architecture and result untouched. It confirmed exact native
prototype explanations but failed its predeclared black-box accuracy-parity
criterion against ExtraTrees. That criterion was a black-box framing of an
explainability architecture and is not repeated here. The next evaluation is
centred on native explainability and utility under distribution shift; accuracy
is only a guardrail.

BEACON-R is deliberately different from both FAN/ConceptFAN and BEACON-C.
FAN learns a temporal encoder, a sigmoid concept projector, fuzzy membership
functions (Gaussian/bell/sigmoid), learned relevance scores `alpha` and an
`alpha * membership` aggregation to class evidence. BEACON-C learns a residual
MLP encoder, real training-medoid prototypes, cosine similarities, a
logsumexp class evidence and an exact entropy decomposition. Neither mechanism
is copied here.

BEACON-R's explanation units are **explicit threshold rules in the original
input feature coordinates**, mined class by class on the fitting rows:

1. For each class, fit a shallow one-vs-rest `DecisionTreeClassifier` on the
   raw feature matrix with fixed depth/leaf limits.
2. Each positive root-to-leaf path becomes a conjunction of literals
   `feature_j <= threshold` / `feature_j > threshold`. Paths without a split
   (constant rules) are discarded. Rules are filtered by TRAIN precision and
   class support, fall back to the most precise positive leaf if needed, and
   capped per class.
3. Each rule has a fixed integer rule id, primary class, literal tuple and
   TRAIN support/precision/lift. Rule indicators `I_r(x) in {0,1}` feed an
   L2-regularized multinomial logistic readout; there is no learned embedding,
   concept projector, fuzzy membership, softmax attention over concepts or
   prototype similarity.
4. Class evidence is exactly additive:
   `g_c(x) = b_c + sum_r w_{r,c} I_r(x)`, probabilities are `softmax(g(x))`,
   and prediction is `argmax_c g_c(x)`. The additive decomposition is checked
   numerically on every explanation.
5. Each prediction reports fired rules with signed contributions, explicit
   per-class rule cards (conditions, TRAIN support/precision/lift, readout
   weights), and a native counterfactual rule: the nearest inactive rule of a
   different class ranked by minimal standardized literal edits. Applying the
   reported edits must activate the target rule; no perturbation queries are
   issued (`extra_model_queries = 0`).
6. Native shift diagnostics are computed without a black box: feature inside
   the fit-set central support interval `[q01, q99]`, per-feature exceedance
   normalized by fit-set feature scale, evidence margin, entropy, max
   probability and rule firing fraction. The primary predeclared shift score
   is `support_exceedance_max`.

## Fresh datasets and frozen splits

Four official UEA datasets that were not used in earlier BEACON studies are
used through `aeon==1.5.0` (`load_classification`, `split="train"/"test"`):
`Libras`, `HandMovementDirection`, `Heartbeat`, `EthanolConcentration`.
Before this freeze only archive shapes and class counts were inspected; no
model was fitted and no accuracy, explanation or shift metric was computed on
these datasets. None of these datasets appears in earlier repository
experiments, so no prior BEACON split is silently reused. Official UCI HAR
TEST arrays are not read by this benchmark.

The optional generic adapter `beaconxai.concept_adapters.time_series_window_features`
(with four FFT bands) converts `[N, T, C]` windows into `12*C` features:
per channel mean, std, min, max, RMS, mean absolute successive difference,
q25, q75 and `log1p(mean FFT band power)` for four equal frequency bands.

Official TRAIN arrays are split into internal train/validation 70/30 with
`train_test_split(test_size=0.30, stratify=y_train, random_state=20261219)`.
The official TEST arrays are untouched until configuration selection and final
refitting on internal train+validation are complete. All rows of official TEST
are used once for final evaluation and for the predeclared synthetic shifts.

| dataset key | aeon name | raw train/test | channels x length | features | classes | internal train / val | official test |
|---|---|---|---:|---:|---:|---:|---:|
| `libras` | `Libras` | `[180,2,45]` / `[180,2,45]` | 2 x 45 | 24 | 15 | 126 / 54 | 180 |
| `hand_movement_direction` | `HandMovementDirection` | `[160,10,400]` / `[74,10,400]` | 10 x 400 | 120 | 4 | 112 / 48 | 74 |
| `heartbeat` | `Heartbeat` | `[204,61,405]` / `[205,61,405]` | 61 x 405 | 732 | 2 | 142 / 62 | 205 |
| `ethanol_concentration` | `EthanolConcentration` | `[261,3,1751]` / `[263,3,1751]` | 3 x 1751 | 36 | 4 | 182 / 79 | 263 |

Class labels are mapped deterministically to integer indices by lexicographic
sort of the official TRAIN string labels:
`libras`: `['1','10','11','12','13','14','15','2','3','4','5','6','7','8','9']`;
`hand_movement_direction`: `['backward','forward','left','right']`;
`heartbeat`: `['abnormal','normal']`;
`ethanol_concentration`: `['e35','e38','e40','e45']`.
Test class counts (names/indices fixed by TRAIN) are stored in the report and
manifest; the splits are identified by SHA-256 hashes of contiguous array
bytes with shape/dtype prefixes:

- `libras`: train indices `a3104c08ce607c9fdba2549c5f0bebad0cae4c2f2d3c06335e7915d77ab3ef8a`,
  val indices `e5922d7f989d11cdb3a94bb291c2674287d516056d8f133746432a034921a65d`,
  test features `8630f811be2adc80abfb031059a1fb30cdc944b23a1aeb2c07853731f313b382`,
  primary shift test features `6b366c9a6d1cff1f5fbf46246952821a718d31000dca7455152748661d37298b`,
  secondary shift test features `1f808a3e52dabb2e7b628c0e37461e5a2a083940f2fb95995dd740ae1ebb081a`.
- `hand_movement_direction`: train indices `086dc7e3e36615f70cd7966a4cb37794d7c1991242aa146405ff17d7a6f8f8a5`,
  val indices `9a2fcc9aff90f9caaa2e2dea96981c20729ab62ccbce5b22faf2dcfa9c4afcc6`,
  test features `f145c21046f8e8065f39b8a3a544ac1f176e811fe894a5ac582300461bab85bc`,
  primary shift test features `1a2d9e1962f972c5480219e639ea8958e4171f0aad62b38eaff7540fdc3df0c0`,
  secondary shift test features `892308cf069b6f1759c5b8880f7a29fa3f7ef2a8fce4aea74bcbdfcd7f78a5b9`.
- `heartbeat`: train indices `72cfafece04f5cadd24eb7cf8ed4b9f32fb9b4e22f457f110ca391eedff16b82`,
  val indices `1b47ad858c6d35639501c6e1e2620759ebeecdded2a0c7125226b1fc91fabee5`,
  test features `0065d125235b4de94a26c665d693fe983aa71f4960a9e5919dd01d24046bbe5e`,
  primary shift test features `7604c48aaf7201af212014c5b093d7c193a5e89d53e4c27d8cababd9a1fa0790`,
  secondary shift test features `30d055b25590f8f46112d589f9bfe89cd77604e5b1363850c544628fd247d2ee`.
- `ethanol_concentration`: train indices `e5ca4de0e0d9dfac43f7f0b06fbdb85df5ab2dbc9b5c596fc0d7bee2b0c7c7a9`,
  val indices `197fb896fe84775b275831c1474eba6ac5443055fc517374348d1c029feee7ae`,
  test features `2bac7902b083466043b7b0baaf99e12701519fb6a2b0562e49fac10318e0662f`,
  primary shift test features `297bf17c01aef5721015b3443af84d01510a19e03f92dced750e1b6f1d824c81`,
  secondary shift test features `91841f9e7e7d0ffa45d9be5ce148de3e2959d081be8afdd2e3948f9162f3806b`.

The runner writes `frozen_splits.json` with these hashes, split metadata,
shift definitions, configs and baseline grids before fitting any model; its
SHA-256 is stored in `report.json`.

## Predeclared synthetic test shifts

Both shifts alter only the official TEST feature matrix and keep true labels.
They are synthetic covariate perturbations used to probe explanation support
and native shift diagnostics, not claims of natural domain shift.

- **Primary shift `subset_offset_1sigma`:** using the internal training split
  `X_train[train_idx]`, compute per-feature standard deviation. Non-constant
  features are ranked by fixed `numpy.random.default_rng(seed_base)` where
  `seed_base = 20261219 XOR int(sha256(dataset_key)[:8], 16)`; select
  `round(0.25 * n_nonconstant)` features without replacement and add
  `+1.0 * train_std` to those columns for every official TEST row. Selected
  counts: `libras` 6, `hand_movement_direction` 30, `heartbeat` 183,
  `ethanol_concentration` 9; exact indices/names are frozen in the manifest.
- **Secondary shift `isotropic_noise_0p5sigma`:** using
  `default_rng(seed_base XOR 0x9E3779B9)`, add independent standard normal
  noise scaled by `0.5 * train_std` to every official TEST feature (zero for
  constant training columns).

No shift statistics or thresholds are estimated from official TEST labels or
from model predictions.

## Rule architecture configurations (selected only on validation)

Fixed seed `SEED=20261219`; all configs use `min_class_support=0.0` and the
same readout solver defaults (`LogisticRegression(max_iter=5000,
solver="lbfgs")`).

| config | max_depth | min_samples_leaf | max_rules_per_class | min_precision | C |
|---|---:|---:|---:|---:|---:|
| 0 | 2 | 5 | 4 | 0.5 | 1.0 |
| 1 | 3 | 5 | 8 | 0.5 | 1.0 |
| 2 | 3 | 3 | 8 | 0.6 | 0.5 |
| 3 | 4 | 2 | 12 | 0.6 | 0.5 |

Selection key is `(balanced_accuracy, predicted_class_rule_coverage_fraction,
accuracy)` on clean internal validation; ties keep the earlier grid index. The
selected config is refitted on internal train+validation only, then evaluated
once on official TEST.

## Baselines (descriptive guardrail context only)

The identical feature matrix and split are used. Baselines are tuned on clean
internal validation and refitted on internal train+validation; they are not
required to be interpretable or to be beaten under the primary criterion.

- LogisticRegression: `max_iter=5000`, `C in {0.1, 1.0, 10.0}`.
- ExtraTreesClassifier: `n_estimators=300`,
  `max_features in {"sqrt", None}`, `min_samples_leaf in {1, 2}`.

Selection key is `(balanced_accuracy, accuracy)` on validation; ties keep the
earlier grid order.

## Predeclared primary endpoint and guardrail

1. **Primary explainability endpoint:** on every dataset and on clean,
   primary-shifted and secondary-shifted official TEST, all native explanation
   checks must pass:
   - exact additive decomposition maximum absolute error `< 1e-10`;
   - `extra_model_queries == 0`;
   - every class has at least one rule card;
   - every rule has at least one explicit non-empty literal;
   - all rule-card train support/precision/lift values are finite and valid
     (`support, precision in [0,1]`, `lift >= 0`);
   - applying every reported counterfactual-rule edit activates the target
     rule;
   - counterfactual rule availability is at least `0.99` of records.
2. **Primary shift-utility endpoint:** macro-average across the four datasets
   of the AUROC of the native score `support_exceedance_max` separating clean
   official TEST from primary-shifted official TEST is at least `0.75`.
   `support_exceedance_max` is the maximum over features of
   `max(0, q01_j - x_j, x_j - q99_j) / scale_j`, with `q01/q99` and `scale`
   taken from the final train+validation fit matrix.
3. **Accuracy guardrail:** on every dataset, clean official-TEST balanced
   accuracy is strictly greater than chance `1 / n_classes`. No accuracy
   superiority over baselines is required.

The primary criterion is met iff both primary endpoints and the accuracy
guardrail hold. All other quantities are descriptive secondary diagnostics,
not additional confirmatory claims.

### Secondary descriptive diagnostics

Per dataset and condition: accuracy, balanced accuracy, macro-F1, rule firing
fraction, any-rule-fired fraction, predicted-class rule coverage, feature
support fraction, support exceedance, evidence margin/entropy/max probability,
counterfactual availability and standardized edit distance, error-detection
AUROC of margin/entropy/support exceedance, native shift-detection AUROC for
`support_exceedance_max`, `support_exceedance_mean`, `evidence_entropy`,
`-evidence_margin`, `-max_probability`, `-feature_support_fraction` and
`rule_firing_fraction`; selective prediction risk-coverage curves and AURC at
coverage grid `0.1,...,1.0` plus risk/accuracy at `0.5` coverage for the
primary score and the other native risk scores; explanation stability under
5 Gaussian perturbations of scale `0.1 * fit_std` (prediction agreement,
top-rule agreement, fired-rule Jaccard) on clean and primary-shifted TEST;
clean-to-shift explanation retention (prediction agreement, top-rule
agreement, fired-rule Jaccard); class rule-card quality summaries; baseline
clean/shift metrics and descriptive paired accuracy differences. A first
clean test explanation and the full per-class rule cards are saved in the
report and `class_rule_cards.json`.

## Reproducibility and artifacts

Runner: `scripts/run_rule_evidence_benchmark.py`. Core module:
`beaconxai/rule_evidence.py`. Unit tests: `tests/test_rule_evidence.py` and
`tests/test_rule_evidence_benchmark.py`. Output directory:
`artifacts/rule_evidence_2026_12_18/`.

The runner writes, in order:

1. `frozen_splits.json` — status `frozen_before_model_fit`, protocol hash,
   seed, grid, shift definitions and per-dataset split/feature hashes;
2. `report.json` — selections, rule-card summaries and full class cards,
   per-condition explanation/coverage/shift/stability/risk-coverage metrics,
   shift-detection AUROCs, descriptive baselines, macro summary and checks,
   including the SHA-256 of `frozen_splits.json`;
3. `summary.csv` — one row per dataset;
4. `class_rule_cards.json` — human-readable per-class rule cards by dataset.

The protocol file is committed before the frozen run; `report.json` records
its SHA-256. The run is single-shot with fixed seeds; no test-set
hyperparameter tuning or explanation construction is permitted. Results are
reported in full, including any negative or partial outcome.
