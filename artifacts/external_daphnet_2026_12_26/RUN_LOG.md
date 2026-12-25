# RUN_LOG — external_daphnet_2026_12_26 (TRAIN-only preflight)

- Date: 2026-12-26
- Repo: /home/lebedeffson/Code/BeaconXAI
- Protocol: artifacts/external_daphnet_protocol_2026_12_26/PROTOCOL_DRAFT.md (sha256 57e85701ca2d0a6a45a100f3ac5586d9ccc30c77be19393868b8f16e2d91ccc2)
- Artifact dir (only writes): artifacts/external_daphnet_2026_12_26/
- Python: /home/lebedeffson/Code/BeaconXAI/.venv/bin/python
- TEST S01/S09: never extracted/opened/parsed (0 records).

## Commands
1. `curl -L --fail -o uci245.zip https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip`
   - SHA-256 `27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399`, 21443961 bytes; 17-file set verified from central directory names only.
2. `unzip -o -j uci245.zip` for README/documentation only into `metadata/`, and only the 14 fit/donor/val `.txt` into `data/`. TEST members never extracted.
3. `/home/lebedeffson/Code/BeaconXAI/.venv/bin/python run_preflight.py | tee run_preflight.log` (~30.8 s).
4. `/home/lebedeffson/Code/BeaconXAI/.venv/bin/python -m pytest -q test_daphnet_guards.py | tee guard_tests.log`.

## Result
- Status: `TRAIN_PREFLIGHT_ABORT_NO_BURN`; gate FAIL/ABORT; TEST unread; no lock.
- Blocker: donor S04/S10 have zero annotation-2 (freeze) samples (documentation: users 4 and 10 did not show any freeze), so donor freeze class y=1 available=0 (<5, <10, 0 records).
- Diagnostic val (not valid gate): acc 0.7167 (86/120), issued 36/120=0.3000, L3+^pool 32/120=0.2667, transport among issued 36/36=1.0000, specificity among issued 32/36=0.8889, failure reasons {insufficient_target_donors:58, no_working_interval:26, delay_failed:17, noise_failed:10, non_specific:4, full_verified:3, seam_failed:2}.
- Fixed policy val descriptive: K=30, selected issued 30, hits 28, precision 28/30=0.9333, coverage 30/120=0.2500, all_K_issued True.
- Gate numeric: G1 FAIL, G2 FAIL, G3 PASS, G4 PASS, G5 FAIL; gate_all_pass=False (precheck ABORT overrides).
- Artifacts: report.json, TRAIN_PREFLIGHT_REPORT.md, policy_daphnet_val.json, LOCK_MANIFEST_DRAFT.json, BLOCKERS.md, model_extra_trees_current12_daphnet_DIAGNOSTIC.pkl, donor_windows_daphnet_DIAGNOSTIC.npz.
