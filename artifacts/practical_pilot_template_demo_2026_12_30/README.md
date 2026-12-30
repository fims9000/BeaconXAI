# Practical pilot template demo — 8 windows (TRAIN/validation, 30 Dec 2026)

Shows the pilot-ready audit bundle: `audit_report.json/md`, `cards/card_*.{json,md,png}`, and `review_form_template.csv` pre-filled with card/refusal rows (rating columns blank for the domain reviewer).

Command:
```bash
python scripts/beacon_explain.py audit \
  --train-npz artifacts/external_sleepedf_2026_12_27/dataset/fit.npz \
  --model extra_trees_current12 --limit 8 --start-index 12 \
  --budget 10 --n-random 20 \
  --out-dir artifacts/practical_pilot_template_demo_2026_12_30 \
  --save-cards --save-plots
```

Result: 8 windows; issued 2/8 = 0.25; L0=6, L1=2; failures no_working_interval 6, transport_failed 2. Report includes input NPZ SHA-256 for reproducibility.

**Caveat:** tooling demo only (window-level split, baseline v1, not confirmatory, not TEST).
