# Model-agnostic donor-isolated benchmark (ElectricDevices TRAIN)

Protocol: `artifacts/model_agnostic_protocol_2026-12-19.md`. Exploratory, TEST not read.

| Model | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| extra_trees_current12 | 0.820 | 53/60 (88.3%) | 19/60 (31.7%) | 9/60 (15.0%) | 1/60 (1.7%) | 0.833 @ 0.200 | 0.800 @ 0.250 | 0.750 @ 0.200 | 0.600 @ 0.250 |
| logreg_flat | 0.528 | 57/60 (95.0%) | 35/60 (58.3%) | 30/60 (50.0%) | 2/60 (3.3%) | 0.857 @ 0.583 | 0.933 @ 0.250 | 0.857 @ 0.583 | 0.933 @ 0.250 |
| mlp_flat | 0.679 | 59/60 (98.3%) | 46/60 (76.7%) | 42/60 (70.0%) | 14/60 (23.3%) | 0.955 @ 0.733 | 0.933 @ 0.250 | 0.955 @ 0.733 | 0.933 @ 0.250 |

L3+ = issued + transport_pass on unseen held-out donors + specificity_calibrated (wrong-class controls absent, random interval flip rate <= 0.10, N=100). L4+ = strong_except_delay adds minimal, seam and noise gates. L5+ = strong_with_delay adds delay unchanged. W=1 is the working-only confidence threshold; Top25% selects k=15 of 60 pairs by W descending (unissued W=-1). Model configs are frozen in the protocol; 5 split seeds reuse the same official TRAIN pool, so no confirmatory inference is claimed.
