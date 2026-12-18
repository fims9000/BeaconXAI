# BEACON-R v2 exploratory study protocol (18 Dec 2026)

Branch: `experiment/beacon-r-v2`. This is an **exploratory development study
on internal validation only**. It preserves the frozen BEACON-R protocol and
its official TEST result; **official TEST arrays are never loaded**. Only the
official TRAIN arrays of the four BEACON-R datasets (`Libras`,
`HandMovementDirection`, `Heartbeat`, `EthanolConcentration`) are loaded and
split 70/30 stratified with `seed=20261219`, matching the earlier internal
diagnostics. The internal validation split has already been used for
diagnostics, so results are development evidence, not confirmatory.

## Question

The frozen BEACON-R result passed native explanation checks but had weak
accuracy (42.4% macro balanced accuracy vs 54.0% ExtraTrees) and low rule
coverage (e.g. 33.1% on `ethanol_concentration`). Diagnostics identified four
candidate causes: coarse hand-crafted features, single-tree rule mining,
point-precision rules with tiny support, and silent intercept predictions when
no own-class rule fires. This study tests whether a richer feature space and
an ensemble rule bank with statistical filtering and explicit abstention
improve validation behaviour.

## Fixed changes

1. **Feature representation comparison.** For each dataset compare:
   - `current12`: the existing 12 hand-crafted statistics per channel;
   - `catch22`: 22 Catch22 features per channel (`aeon` 1.5.0 `Catch22`,
     `outlier_norm=True`, `replace_nans=True`, no pycatch22);
   - `catch24`: the same 22 features plus `Mean` and `StandardDeviation` per
     channel.
   Fixed baselines (no validation hyperparameter search): ExtraTrees
   (`n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=1`,
   `class_weight="balanced"`, `random_state=20261219`);
   logistic regression on standardized features (`C=1.0`, `max_iter=5000`,
   `class_weight="balanced"`, `random_state=20261219`).
2. **Ensemble explicit rule architecture** (`EnsembleRuleArchitecture`):
   - per-class RandomForest one-vs-rest candidate mining (30 trees, depth 3,
     `min_samples_leaf=3`, `max_features="sqrt"`, bootstrap, fixed seed);
   - extract positive root-to-leaf threshold conjunctions, deduplicate, keep
     top `max_candidates_per_class=60` after filters;
   - filter by `min_precision=0.5`, `min_support_count=3`, and Wilson 95%
     lower bound of precision (`z=1.96`) at least `0.5`; if a class has no
     passing candidate, keep its best fallback candidate and record it;
   - optional quality-stability filter: 5 stratified 80% training subsamples,
     keep rules whose fixed definition retains precision >=0.5 and Wilson
     lower bound >=0.5 in at least 0.6 of subsamples;
   - cap `max_rules_per_class=8`, fit a fixed L2 logistic readout
     (`C=0.5`, class-weighted balanced) on binary rule indicators; exact
     additive evidence `g_c(x) = b_c + sum_r w_rc I_r(x)` remains required.
3. **Rule variants.** `v1_single_tree` is the original
   `RuleEvidenceArchitecture` with fixed settings (`max_depth=3`,
   `min_samples_leaf=5`, `max_rules_per_class=8`, `min_precision=0.5`,
   `min_class_support=0.0`, `C=1.0`, seed `20261219`). `v2_bank` enables the
   ensemble/Wilson bank without stability filtering; `v2_bank_stable` adds
   the 5-split stability filter. Each variant is evaluated on all three
   representations.
4. **Explicit abstention metrics.** For each rule model, an object is
   accepted only if at least one rule of its predicted class fires. Report
   full accuracy/balanced accuracy/macro-F1/worst-class recall, own-class rule
   coverage, accuracy on accepted, and confidence-based acceptance accuracy
   from the same model at matched coverage. Also report worst true-class rule
   coverage, rule counts, support fractions, Wilson/stability means, and
   exact decomposition error.

## Exploratory decision rule

This study is exploratory and development-only. A candidate is considered
worth a future predeclared confirmatory protocol only if (a) Catch22/Catch24
improves baseline macro balanced accuracy over `current12` on at least 3 of
4 datasets by at least +2.0 pp, or (b) a v2 rule variant improves macro
balanced accuracy and coverage over fixed v1 on at least 3 of 4 datasets,
without losing exact additive decomposition and while improving accepted
accuracy or worst-class coverage. Otherwise negative/partial results are
preserved and no confirmatory TEST or adaptation mechanism is started.
Because the official TEST splits of these datasets were already used for the
frozen BEACON-R result, any confirmatory follow-up requires fresh datasets.

## Reproducibility

Implementation: `beaconxai/rule_evidence_v2.py`,
`scripts/run_rule_evidence_v2_exploratory.py`.
Output: `artifacts/rule_evidence_v2_exploratory_2026_12_18/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v2_exploratory.py \
  --out artifacts/rule_evidence_v2_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
