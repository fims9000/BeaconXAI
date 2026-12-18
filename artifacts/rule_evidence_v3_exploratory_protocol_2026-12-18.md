# BEACON-R v3 exploratory study protocol (18 Dec 2026)

Branch: `experiment/beacon-r-v3`, based on `experiment/beacon-r-v2`. This is
an **exploratory development study on internal validation only**. It preserves
all frozen protocols and results; **official TEST arrays are NEVER loaded**.
Only official TRAIN arrays of `Libras`, `HandMovementDirection`, `Heartbeat`
and `EthanolConcentration` are loaded and split 70/30 stratified with
`seed=20261219` (same internal split as BEACON-R diagnostics and v2). This
split has already been used for exploration; results are development evidence
only.

## Motivation

v2 showed a partial signal for Catch24 features but rule models remained
below baselines (best catch24:v2_bank macro balanced accuracy 0.483 vs 0.549
for catch24 logistic regression). The likely bottlenecks are: whole-window
per-channel features lose local temporal and cross-channel structure, binary
rule indicators lose continuous feature magnitudes, and the achievable
ceiling on these datasets is unknown. v3 tests these three questions.

## Fixed changes

1. **Ceiling diagnostic (not an interpretable claim).** Fit
   `aeon.classification.convolution_based.MiniRocketClassifier` with
   `n_kernels=2000`, `max_dilations_per_kernel=32`,
   `class_weight="balanced"`, `n_jobs=-1`, `random_state=20261219` on raw
   training windows `[N, C, T]` and evaluate on internal validation. This
   measures a realistic strong-model ceiling, not a candidate BEACON
   architecture.
2. **Local/cross-channel representation** (`local_segment`): split each
   window into 4 equal-time segments; per segment and channel compute mean,
   std, min, max, q25, q75, slope; for multichannel data add mean and maximum
   absolute off-diagonal correlation per segment; for
   `C <= 12` also add pairwise zero-lag correlation and maximum absolute
   cross-correlation over lags −3…+3 between every channel pair. A combined
   `local_catch24` representation concatenates `local_segment` and `catch24`.
3. **Hybrid additive rule architecture** (`HybridRuleArchitecture`):
   - select the top 32 base features by univariate ANOVA F-score on TRAIN
     only, standardize them on TRAIN;
   - mine explicit threshold rules with the v2 ensemble rule bank (30
     per-class trees, depth 3, minimum leaf 3, Wilson lower-bound precision
     ≥0.5, support ≥3, max 8 rules/class; stability variant uses 5 stratified
     80% training subsamples with minimum quality stability 0.6);
   - fit one L2-regularized logistic readout (`C=0.5`,
     `class_weight="balanced"`) on `[standardized selected base features,
     binary rule indicators]`, yielding
     `g_c(x) = b_c + Σ_j β_{c,j} z_j(x) + Σ_r w_{r,c} I_r(x)`.
   - exact additive decomposition must hold on validation (`max abs error <
     1e-10`).
4. **Methods compared on each of `current12`, `catch24`, `local_segment`,
   `local_catch24`:** fixed ExtraTrees and logistic-regression baselines;
   `v2_bank`, `v2_bank_stable` (rules only); `hybrid_bank`,
   `hybrid_stable` (hybrid). Metrics: accuracy, balanced accuracy, macro-F1,
   worst-class recall, own-class rule coverage, accuracy on accepted,
   confidence accuracy at matched coverage, worst true-class rule coverage,
   rule counts, support fractions and exact decomposition error.

## Exploratory decision rule

This is development only. A method is considered a candidate for a future
predeclared confirmatory protocol on completely fresh datasets only if:

- (a) local/cross-channel features improve the fixed baseline macro balanced
  accuracy over `catch24` on at least 3 of 4 datasets by at least +2.0 pp, or
- (b) a hybrid additive variant improves macro balanced accuracy over both
  the matched linear baseline and the rules-only v2 variant by at least
  +2.0 pp, wins on at least 3 of 4 datasets, keeps exact additive
  decomposition, and retains non-trivial own-class rule coverage.

Otherwise the partial/negative result is preserved and no confirmatory TEST
or adaptation mechanism is started. Official TEST splits of these datasets
were already used for frozen BEACON-R and cannot be reused for confirmation.

## Reproducibility

Implementation: `beaconxai/rule_evidence_v3.py`,
`scripts/run_rule_evidence_v3_exploratory.py`.
Output: `artifacts/rule_evidence_v3_exploratory_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v3_exploratory.py \
  --out artifacts/rule_evidence_v3_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
