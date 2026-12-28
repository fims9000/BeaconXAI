# Practical batch-audit scaling demo — 40 windows (TRAIN/validation only, 29 Dec 2026)

Command:
```bash
python scripts/beacon_explain.py audit \
  --train-npz artifacts/external_sleepedf_2026_12_27/dataset/fit.npz \
  --model extra_trees_current12 --limit 40 --start-index 12 \
  --out-dir artifacts/practical_audit_demo40_2026_12_29 --save-cards
```

Result: 40/40 evaluated, 0 errors; issued 9/40 = 0.225; level counts L0=31, L1=6, L2=0, L3=2, L4=1, L5=0; strong_except_delay 1, strong_with_delay 0; failures no_working_interval 31, transport_failed 6, noise_failed 2, delay_failed 1; mean 8,568 calls/issued card; 0.42 s/window; 17.9 s total.

**Caveats.** Tooling/scaling demo only: window-level 70/30 split (not subject-disjoint), baseline BeaconExplainer v1 (2 donors, 2/2 gate), not pooled v2/arch4, no human review, not a confirmatory evaluation. The high refusal rate (77.5%) is expected under the conservative v1 gate and is useful for the pilot: the tool is designed to withhold rather than invent a card.
