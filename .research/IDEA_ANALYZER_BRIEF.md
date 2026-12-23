# Idea Analyst brief

Input: Dreamer's `.research/IDEAS.md` + `.research/STATE.md`, `.research/CLAIMS.md`, current evidence/audit results, literature pack (`docs/beacon_2026/paper_draft_en.md` refs, `manuscript_reliability_audit_ru.md` refs), and latest exploratory artifacts (e.g., Gate-Blind audit, pending pre-search/tier studies).

Tasks:
- For each Dreamer idea: extract core hypothesis, implementation feasibility on existing TRAIN-only artifacts, required data/compute, novelty vs existing repo evidence, overlap with already-completed audits/experiments, falsifiability, citation status, Q1 value, risks/gimmick potential.
- Check explicitly: does it stay on the BEACON-XAI last line (counterfactual cards/verification/selective issuance/time-series XAI)? Reject or down-rank drift, neural/bandwagon gimmicks without mechanism, and unfalsifiable proposals.
- Produce scores (e.g., 1-5 for evidence grounding, novelty, feasibility, Q1 value, risk) and a ranked shortlist; recommend to Scientist/Director what to run next (or stop/finalize). Read-only; no TEST, no existing file edits, no commit.
- Deliverable: `.research/IDEAS_ANALYSIS.md`.
