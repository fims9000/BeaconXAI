# Model-agnostic donor-isolated benchmark (wafer TRAIN)

Protocol: `artifacts/wafer_model_agnostic_protocol_2026-12-19.md`. Exploratory, TEST not read.

| Model | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L3+ | Top25% L3+ | W=1 L4+ | Top25% L4+ |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| extra_trees_current12 | 0.991 | 53/60 (88.3%) | 21/60 (35.0%) | 19/60 (31.7%) | 0/60 (0.0%) | 0.475 @ 0.667 | 0.467 @ 0.250 | 0.475 @ 0.667 | 0.467 @ 0.250 |
| logreg_flat | 0.954 | 53/60 (88.3%) | 35/60 (58.3%) | 35/60 (58.3%) | 20/60 (33.3%) | 0.795 @ 0.733 | 0.933 @ 0.250 | 0.795 @ 0.733 | 0.933 @ 0.250 |
| mlp_flat | 0.982 | 13/60 (21.7%) | 10/60 (16.7%) | 10/60 (16.7%) | 3/60 (5.0%) | 0.769 @ 0.217 | 0.667 @ 0.250 | 0.769 @ 0.217 | 0.667 @ 0.250 |

L3+ = issued + transport_pass on unseen held-out donors + specificity_calibrated (wrong-class controls absent, random interval flip rate <= 0.10, N=100). L4+ = strong_except_delay adds minimal, seam and noise gates. L5+ = strong_with_delay adds delay unchanged. W=1 is the working-only confidence threshold; Top25% selects k=15 of 60 pairs by W descending (unissued W=-1). Model configs are frozen in the protocol; 5 split seeds reuse the same official TRAIN pool, so no confirmatory inference is claimed.
