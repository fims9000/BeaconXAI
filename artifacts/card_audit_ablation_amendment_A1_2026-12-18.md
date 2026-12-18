# Amendment A1 to the card-selection ablation (18 Dec 2026)

The first run of `run_card_audit_ablation.py` used the same noise seeds and
random-control masks for the **working-only ranking** and for the **final
audit gates** of each candidate. This creates a mild selection leakage: a
mask could be chosen because it passed the exact noise/random draws later used
in the audit.

This amendment separates the controls:

- final audit keeps the original protocol controls: noise seeds
  `seed + 1000 + s` (5 seeds) and random masks drawn from `seed + vpos`;
- working-only ranking uses disjoint controls: noise seeds
  `seed + 20000 + s` (5 seeds) and random masks drawn from
  `seed + vpos + 7000`, with the candidate mask excluded;
- `wrong-class` working donors and seam checks remain TRAIN-only; held-out
  donors and delay modes are never used for ranking.

Because the initial run was already observed, this is a transparent
post-hoc methodological fix. Baseline `first_fit` and the oracle over all
candidates do not depend on ranking controls; only `ranked` changes. The
original protocol and report are retained in Git history; the rerun report
replaces the analysis with the leakage-free ranking.
