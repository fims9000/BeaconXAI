# Practical batch-audit demo (TRAIN/validation only, 28 Dec 2026)

Purpose: demonstrate the new `scripts/beacon_explain.py audit` batch mode on existing processed Sleep-EDF **fit** windows (the official TEST was not used; no new dataset opened).

Command:
```bash
python scripts/beacon_explain.py audit \
  --train-npz artifacts/external_sleepedf_2026_12_27/dataset/fit.npz \
  --model extra_trees_current12 --limit 12 --start-index 0 \
  --out-dir artifacts/practical_audit_demo_2026_12_28 --save-cards
```

Result on 12 windows (window-level 70/30 fit/audit split, donor-isolated):
issued 3/12 = 0.25; strong_except_delay 2; strong_with_delay 1; failures: no_working_interval 9, delay_failed 1, noise_failed 1; mean 10,185 model calls per issued card; mean 0.41 s/window.

**Caveats.** This is a tooling/pilot demonstration, not a confirmatory evaluation: the split is window-level, not subject-disjoint, and the demo uses the baseline BeaconExplainer v1 card pipeline (2 working donors, 2/2 gate), not pooled gate v2 or arch4. Cards are audit-only; no selective-issuance precision, causal, human-validity or deployment claim. For a real pilot, use the Sponsor-named dataset/model and a domain reviewer; see `.research/APPLIED_DOMAIN_ANALYSIS.md`.
