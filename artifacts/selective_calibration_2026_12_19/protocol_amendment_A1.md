# Protocol amendment A1 (19 Dec 2026, after first analysis run)

Scope: methodological correction and separation of post-hoc exploratory
variants. Official TRAIN only; no TEST arrays loaded; existing repo files not
modified.

## 1. Seed-stratified primary top-25% metric

In the first analysis run, cross-fitted logistic scores were ranked globally
across all 60 out-of-fold cards for the top-25% metric. Because each outer
leave-one-seed-out fold fits a separate logistic model, OOF scores have
fold-specific intercept/scale shifts and are not guaranteed to be comparable
across folds. Example observed before the correction: for a single-feature
`entropy_after` model on RefrigerationDevices MLP `adaptive6_b25` L3+,
per-seed top-3 precision was `2/3,2/3,2/3,2/3,3/3` (11/15 = 0.733), while
global ranking of raw OOF probabilities selected only 7/15 (0.467) because
fold probability scales differed.

Primary LOSO metric is therefore **seed-stratified top-25%**: within each
held-out split seed (12 cards), select top `k=ceil(0.25*12)=3` cards by that
fold's cross-fitted score, count hits, and pool over 5 seeds =
15/60 selected (25% coverage). This is invariant to monotone fold-specific
score rescaling and matches batch deployment on a new split. The old raw
pooled-OOF ranking is retained in the report as
`top25_pooled_raw_oof` for transparency (and matches the existing benchmark
definition when all cards come from one fitted model, e.g. LODO per-block or
W baseline). W baseline is reported under both definitions because existing
reports pool W over 60 cards.

Risk-coverage curves and oracle `max coverage at precision>=0.80` are also
reported seed-stratified. The nested policy is now a nested **coverage-quantile
policy**: inner OOF per-batch ranking chooses the largest per-batch coverage
`q` with point precision >=0.80 (fallback `q=0.25`); that `q` is applied to
each held-out outer seed batch. Fixed probability thresholds are retained as
descriptive only because raw OOF probability scales are fold-dependent.

## 2. Inner C selection

Inner-CV C selection now averages per-inner-fold log-loss equally across
folds instead of pooling raw probabilities across folds, preventing
fold-intercept shifts from driving C choice. C grid remains
`{0.03, 0.1, 0.3, 1.0}`.

## 3. Post-hoc exploratory compact models

After observing the pre-specified SC-core / SC-full LOSO results, the analysis
noticed that the expanded independent set contained `entropy_after` (model
output entropy after the working-donor intervention), which was strongly
oriented with validity while the 70-feature logistic overfit with 60 cards.
Compact post-hoc variants (e.g., `PostHoc_entropy_only`,
`PostHoc_entropy_interval`, `PostHoc_W_plus_entropy`) are reported separately
in `posthoc_report.json` and clearly marked exploratory/selection-biased. They
are not primary pre-specified results and are not confirmatory evidence.

## 4. Card regeneration sanity note

Rerun cards match stored development report cards exactly on issued status,
verification level, strong flags, W, all gates, target probabilities and model
calls for all 15 blocks (900/900 rows). For 21 rows in four ED/Wafer blocks,
only `failure_reason` differs (`working_only` in older stored reports vs
`noise_failed`/`seam_failed` from the current explainer when a level-3 card
fails an L4 gate); all labels/gates used in this analysis are identical.
