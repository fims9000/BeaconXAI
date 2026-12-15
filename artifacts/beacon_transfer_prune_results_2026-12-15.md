# Independent transfer-preserving pruning: results, 15 December 2026

**Decision: do not promote bounded-score pruning to the default.** The protocol's cross-corpus positive criterion fails. A simpler no-prune control matches or exceeds its transferred count, so the positive Strawberry comparison with ordinary pruning does not establish added value of the proposed gate.

Frozen protocol: [protocol](beacon_transfer_prune_protocol_2026-12-15.md), commit `5169e3e6bcbe112690ade889f4a9fd18c9bd0f6f`. Tested source: `9c3f2b1a3a6f37259a8b3b1364ada41deb26fc01`. [Experiment run](https://github.com/fims9000/BeaconXAI/actions/runs/49635316311); [push smoke](https://github.com/fims9000/BeaconXAI/actions/runs/49635315892); [PR smoke](https://github.com/fims9000/BeaconXAI/actions/runs/49635360757). Mechanism: 43 passed; each smoke: 373 passed, 4 warnings. Both benchmark jobs completed successfully. These are CI-observed results, not a local rerun.

## Frozen primary endpoint
Every row uses 320 fixed TEST windows, counting abstentions as failures. Q is the **joint** online classifier-input budget, with D3/D4 audit and TRAIN labeling paid separately. Model quality gates passed on both datasets.

| Dataset | Full TEST acc / balanced acc | Issued (all arms) | Ordinary transferred | No pruning transferred | Bounded pruning transferred | Bounded minus ordinary | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FordA | 80.53% / 80.57% | 161 | 27 | 34 | 31 | +1.25 pp | 0.523467 |
| Strawberry | 91.08% / 91.21% | 191 | 92 | 133 | 133 | +12.8125 pp | 2.71685e-8 |

Paired counts (both, guided-only, ordinary-only, neither): FordA (18, 13, 9, 280), Strawberry (84, 49, 8, 179). Descriptive 95% paired bootstrap CI for guided minus ordinary: FordA [-1.5625, 4.0625] pp; Strawberry [8.4375, 17.5] pp. Bonferroni primary alpha=.025/corpus. Guided versus no-prune: FordA (25,6,9,280), delta -0.9375 pp, p=.60724; Strawberry (133,0,0,187), delta 0, p=1. These secondary comparisons do not prove equivalence.

| Corpus | Arm | Mean Q | Max Q | Mean components (issued) | Mean modified fraction (issued) | Verified one-deletion minimality |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FordA | Ordinary | 13.30625 | 16 | 2.2671 | 22.67% | 139 |
| FordA | None | 11.15 | 16 | 3.0000 | 30.00% | 0 |
| FordA | Bounded | 11.909375 | 16 | 2.7329 | 27.33% | 2 |
| Strawberry | Ordinary | 11.303125 | 16 | 1.6754 | 16.95% | 182 |
| Strawberry | None | 8.65 | 16 | 3.0000 | 30.26% | 0 |
| Strawberry | Bounded | 8.6875 | 16 | 2.9843 | 30.10% | 0 |

TRAIN fit/calibration mask evaluations: FordA 14420+14888=29308, Strawberry 2434+2472=4906. All classifier inputs across all stages and three arms: 44344 and 15804 respectively. Archived per-window CSV, manifest and provenance: [FordA artifact](https://github.com/fims9000/BeaconXAI/actions/runs/49635316311/artifacts/16926550302), [Strawberry artifact](https://github.com/fims9000/BeaconXAI/actions/runs/49635316311/artifacts/16925650438), retention expires 2027-03-15. Archive row independence and physical causality are not established.

## Interpretation and next step
The first certified masks all contain three components in these experiments. Ordinary deletion trades transfer for compactness and verified local minimality. The 0.5 logit bound barely changes the no-prune mask on Strawberry (mean 2.984 instead of 3 components). FordA does not support a superiority claim. Do not select a new tolerance using these TEST outcomes. Keep this experiment and its optional implementation in a research branch, not main. The observed loss of transfer when deleting components is a valid bounded finding, not a new generally superior explainer.

Next engineering objective: reduce the CPU overhead of the initial TRAIN-fitted candidate ranking without changing its feature values, order, model-query ledger or certificates. For disjoint ordinary regions the support of a mask is exactly the sum of singleton edited-coordinate counts; compute once and reuse. This is an implementation improvement, not a claim of new scientific novelty. Use exact feature and end-to-end search parity tests and a measured CPU timing comparison before any promotion.
