# PTB-XL fold-10 pooled-transport protocol — TEST READY report (pre-TEST)

- Protocol: `protocol.md` (FROZEN candidate; new gate `pooled_transport_m8_k4_v2`).
- Preflight (fold 1–9 only): reproduced 200 val beats, ET current12 val acc 0.750, issued 151/200, L3+^pool 111/200=0.555, transport 122/151=0.808, specificity 140/151=0.927.
- Policy: logistic on 7 pre-edit features, 151 finite issued rows (111 pos / 40 neg); artifact `policy_fold9.json`.
- Fold-10 metadata/signals: NEVER read/downloaded before lock; guard tests included.
- LOCK_MANIFEST / BURN_MANIFEST created; test mode guarded (protocol SHA, lock SHAs, burn authorized, burn-log token absent, git clean).
- TEST invocation: `.venv/bin/python artifacts/external_ptbxl_fold10_pool_2026_12_26/run_protocol.py test`
