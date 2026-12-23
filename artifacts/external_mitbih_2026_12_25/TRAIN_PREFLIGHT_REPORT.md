# MIT-BIH external protocol — TRAIN-only freeze preparation report (pre-TEST, not a result)

Date: 2026-12-23 UTC  
Scope: TRAIN DS1 only. **No DS2/TEST record, signal, annotation, or array was
downloaded, read, or touched.** No aeon loader was used. No commit was made.
Frozen `artifacts/confirmatory_*`, `.research/config_locked.*`, and existing
docs were not modified.

## 1. Pre-freeze protocol Amendment 1 (channel selection)

- Finalized protocol: `artifacts/external_mitbih_protocol_2026_12_25/protocol.md`
  (SHA-256 `f525da1a60de35579fac7f5add435e53b193da08b499ffaacd808e53c0c434ae`),
  status **FROZEN — pre-freeze DS1 amendment 2026-12-23**.
- Historical draft retained at `PROTOCOL_DRAFT.md` for audit only.
- Prior strict §2 rule required MLII as fixed channel 0 and aborted otherwise.
  DS1 preflight found record **114** header names `['V5', 'MLII']` (MLII is
  channel 1); the other 21 DS1 records have MLII as channel 0. The prior strict
  abort is preserved in `train_preflight_strict_abort.json`.
- Amendment (DS1-only evidence, no TEST read, made before freeze): select MLII
  **by header channel name** for every record; preflight verifies every DS1
  record contains MLII by name and aborts if any lacks it. Record 114 remains
  included; all other preprocessing, records, splits, caps, seeds, model,
  gates, policy, criteria, and TEST rules are unchanged.
- Post-amendment preflight (`protocol_mlii_by_name_preflight_passed: true`):
  all 22 DS1 records have MLII by name; record 114 channel_used=1.
- DS1 dataset regenerated with the amended preprocessing:
  - eligible: N=45,846; S=944; V=3,788; F=414.
  - capped selected: N=500; S=500; V=500; F=414 (n=1,914; cap is at most 500).
  - splits (seeds 2026122503/2026122504): fit=937, donor=402, val=575;
    pairwise disjoint, all four classes present in each split.
  - `split_config_hash`:
    `edc0a91ac07d517447470639eb01c530b8163fa2b8a52ad5c0ac5667c43e5479`.

## 2. TRAIN preflight results (amended protocol, still not a result)

- `logreg_flat`, fit on fit windows only; classes exactly `[0,1,2,3]`.
- Accuracy: fit 0.8815; donor 0.7662; val 0.7461.
- Gate-blind card pipeline (`candidate_selection="gate_blind_length"`,
  `selector="first_fit"`, target = pre-edit second-most-probable class,
  per-case seed `2026122506 + case_index`), amended dataset:
  - First 8 val windows (`[2,6,7,10,12,14,19,20]`, all true N): issued 8/8,
    L3+ 2/8, L4+ 0, L5+ 0; failures `transport_failed` 6, `noise_failed` 2.
    File `train_preflight_result.json`.
  - Stratified 8 val windows (2/class): issued 7/8, L3+ 1/8, L4+ 0, L5+ 0;
    failures `transport_failed` 6, `noise_failed` 1, `no_working_interval` 1.
    File `train_preflight_result_stratified.json`.
- Tests: `.venv/bin/python -m pytest
  artifacts/external_mitbih_2026_12_25/test_mitbih_guard_extract.py
  tests/test_beacon_gate_blind_length.py tests/test_beacon_explainer.py -q`
  → **64 passed** (includes TEST-mode guard abort while BURN_MANIFEST is
  unauthorized, DS2-id rejection, MLII-by-name metadata, preprocessing tests).

## 3. §5 primary selective policy fit on TRAIN `va` (completed)

Command:
` .venv/bin/python artifacts/external_mitbih_2026_12_25/run_mitbih_protocol.py
--mode train-preflight --sample-n 8 --fit-policy`

- Sampling: up to 50/class (≤200) from `va` with rng `2026122505`: sampled
  200 rows (50 per class 0–3).
- Exact frozen gate-blind card pipeline run on all sampled `va` rows; finite
  4-feature rows = **186** (14 refused cards dropped because working donors /
  features missing); labels **L3+ positives = 47**, negatives = **139**.
- Both fallback thresholds satisfied (≥40 finite rows, ≥10 positives, ≥10
  negatives), so **logistic policy fit succeeded**, fallback not used:
  `StandardScaler` + `LogisticRegression(C=0.03, max_iter=1000,
  solver="lbfgs", class_weight="balanced", random_state=0)`.
- Coefficients (feature order `p_target_before`, `margin_top1_top2_before`,
  `dist_work_ratio_target_pool`, `donor_p_target_work_mean`):
  `[-0.11734531810822055, 0.05895655837688436, 0.056872551919317706, 0.06548378466168657]`,
  intercept `-0.016267900704110872`; scaler mean
  `[0.1361608342753019, 0.6779440672100047, 0.28083784375683585, 0.7318622116823873]`,
  scale `[0.12386153413901171, 0.28432972048498617, 0.15195133805683378, 0.13208787581413348]`.
- Policy-fit runtime: **23.46 s** fit; full preflight+fit command **25.50 s**
  wall (well within budget; no setting changed).
- Among sampled rows: issued 186, L3+ 47 (25.3%), L4+ 13, L5+ 2.
- Policy artifact: `policy_artifact.json` SHA-256
  `d5b0a67712c648760693fb0b159a203075522e6bdbf3c54a85756a62e54a3269`
  (`policy_artifact.sha256` also written); full per-row fit record
  `policy_fit_result.json` SHA-256
  `db1fa5b49c36ab75411a35c21c38cd7f596992dff05af330a6496bbbd20cc04b`.
  The artifact includes logistic coefficients/scaler and sorted TRAIN `va`
  reference quantiles for all four features (fallback reference).

## 4. SHA-lock summary

- `LOCK_MANIFEST.json` SHA-256
  `fca99fdd7caf6243daeac9d24499e6297130e0a2d9cddaa63704298e35aac554`
  records: protocol SHA; `beaconxai/explainer.py` SHA
  `ab3c90743237586e567c8f6db65d4c9055522c7d69107ad4479ecdca541b9822`;
  runner SHA `b47985f98477098dfe658d373e7f109bc26ce5f1f44785ecb2e034c456d96315`;
  common/loader/downloader/test SHAs; all 66 DS1 raw file hashes (22 records
  `.dat/.hea/.atr`, manifest SHA
  `2d17d285ce4352d05171e785e6e5981fa9fb13126233f994f1990c25fd8be281`);
  DS1 dataset NPZ SHA `e2cae1c59277f6dc0094ee545f2ab1af30a90f2aacd5c82404634d3f2a709411`;
  split JSON SHA `36b22e75441c9586cfd87b2033996de4817e199a9cf96f195cafde73e1df6174`;
  dataset meta SHA `5326d328b1a6ef6649e6c33097bcfab5031b84db9887b60483d33056a9f9cb54`;
  split/config hash; policy artifact SHA; `wfdb==6.3.0`.
- `BURN_MANIFEST.json` SHA-256
  `d4d1931c549d1c92b9cb8c49af111fd403a55d8575ed7c357a14218e2d2155e0`
  is a **placeholder with `test_burn_authorized: false`** (single-shot spec,
  21 allowed DS2 records excluding 202, cap 20/class n≤80, abort rule,
  invocation, guard order, preconditions).
- Static TEST-mode review: `run_mitbih_protocol.py --mode test` first calls
  `_test_mode_guards()` before any DS2 access: protocol FROZEN + SHA,
  `LOCK_MANIFEST.json` SHAs + protocol path, `BURN_MANIFEST.json` protocol SHA
  + `test_burn_authorized is True`, burn log exists with no MIT-BIH row,
  `git status --porcelain` clean, policy artifact SHA/features; then appends
  the burn row immediately before the single DS2 open; abort rule writes
  `aborted_report.json` with `official_test_arrays_read=true`,
  `official_test_burned=true`, 0 cards. Exact invocation:
  `cd /home/lebedeffson/Code/BeaconXAI && .venv/bin/python
  artifacts/external_mitbih_2026_12_25/run_mitbih_protocol.py --mode test
  --confirm-burn-mitbih-test`.
- TEST was **not** executed; `/tmp/opencode/mitdb_ds2` does not exist;
  `artifacts/burned_tests.md` has no MIT-BIH row.

## 5. Remaining blockers before TEST

1. **Commit required:** no commit was made; working tree is dirty/untracked.
   Coordinator must review and commit protocol.md, code, tests, DS1
   cache/split, policy artifact, LOCK_MANIFEST.json, BURN_MANIFEST.json, and
   this report so `git status --porcelain` is empty.
2. **Freeze acceptance:** coordinator must accept Amendment 1 and the frozen
   `protocol.md` (SHA above); any edit changes SHA and requires re-locking.
3. **Burn authorization:** `BURN_MANIFEST.json` intentionally remains
   unauthorized (`test_burn_authorized: false`). Coordinator/human must
   explicitly authorize the single DS2 TEST burn (set to `true`; re-verify
   lock/burn hashes; do not edit protocol/code/policy/thresholds/seeds after
   any DS2 read).
4. **TEST execution:** TEST mode has been statically reviewed but not run;
   after commit + authorization it is ready for the one-shot invocation above.
   Post-TEST role updates (`burned_tests.md` row is runner-appended;
   `.research/config_locked.*`, STATE/CLAIMS/SOURCES) remain per §8.
