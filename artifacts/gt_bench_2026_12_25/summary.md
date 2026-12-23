# GT-BEACON synthetic bench — summary

**Scope label (binding): bench-validity only.** No real-data claim, no CLAIMS.md change, no submission decision.

- Probe frozen: `PROTOCOL.md` SHA-256 `42a3172785ed0e8ca764fdb4fdd4beb2c77b37421da214bbaaf34291557fd8c6`
- Verdict: **BENCH_UNUSABLE**
- Bench-valid gate: **FAIL**
- H1: **None**; H2: **None**
- CPU 5.4s (cap 5400s), wall 4.9s, query windows 0, errors 0
- Stop reason: static_validation_guard_failure

## Bench-validity guards (per family)

| Family | I1 bal acc | I2 flip | I3 flip | static | query n | (b) pass | bench-valid |
|---|---:|---:|---:|---|---:|---|---|
| F1 | 0.587 | 0.500 | 0.450 | False | 240 | None | False |
| F2 | 0.917 | 0.833 | 0.183 | True | 240 | None | False |
| F3 | 0.542 | 0.383 | 0.367 | False | 240 | None | False |

## Per-family endpoints and hypotheses

| Family | n | issued | rec | IoU | rho [95% CI] | L4+ n | rec L4+ | Delta_true [95% CI] | H1 fam | H2 fam |
|---|---:|---:|---:|---:|---|---:|---:|---|---|---|
| F1 | 0 | — | — | — | — | — | — | — | — | — |
| F2 | 0 | — | — | — | — | — | — | — | — | — |
| F3 | 0 | — | — | — | — | — | — | — | — | — |

Note: per-family CIs are unadjusted 95% stratified percentile bootstrap CIs (2000 resamples, seed 20261225); no multiplicity adjustment (pre-registered >=2/3 rule).

## Per-stratum descriptive endpoints

## Descriptive extras


## Interpretation (mechanical)

This is a synthetic bench-validity calibration only. If the bench-valid gate failed, the hypothesis columns are not claimed. Positive or negative outcomes are scope statements about BEACON's gates on the pre-registered generator, not real-data evidence.

