# CC-CARD Phase 0 — pre-registered protocol (TRAIN-only, record-disjoint MIT-BIH DS1 N vs V)

Status: **FROZEN before any card scoring** (session date 2026-12-23 UTC; artifact dir carries 2026_12_25 naming per coordinator). This is a bounded Phase 0 diagnostic, not a confirmatory external test. No DS2/TEST data, no network, no `aeon`. Protocol SHA-256 is recorded in `protocol.sha256` and checked by the runner before execution; no setting below is changed after val labels/cards are scored.

Reference design: `.research/IDEAS_ANALYSIS_v3.md` §7 (B.1–B.4) and `.research/IDEAS_v3.md` §Rank1, scoped by the coordinator to MIT-BIH DS1 N vs V only, CC-CARD interval proposal only (no medoid-donor change, no CV-TRANSPORT, no REV-CARD, no two-segment).

## 1. Hard data guards

- Source: only the 22 MIT-BIH DS1 records already cached at `/tmp/opencode/mitdb_ds1` (`*.hea`, `*.dat`, `*.atr`).
- Records (fixed): `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`.
- The runner rejects any cache file whose 3-digit prefix is in the DS2/TEST list (`100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234`) or is not a DS1 record; it never opens `/tmp/opencode/mitdb_ds2` or any TEST array. `official_test_arrays_read=false`, `ds2_files_read=false`.
- The frozen artifact `artifacts/external_mitbih_2026_12_25/ds1_dataset.npz` is opened **read-only** solely to verify preprocessing agreement on matching `(record_id, peak_sample)` N/V windows (require ≥100 matches and max abs diff ≤1e-6).
- No `aeon` import (runner asserts `"aeon" not in sys.modules`).

## 2. Preprocessing (existing DS1 preprocessing)

Exact frozen DS1 preprocessing steps, applied to cached DS1 records:
- Sampling rate 360 Hz; select lead `MLII` **by header channel name** (record 114 has MLII at channel index 1); abort if any record lacks `MLII`.
- Reference R-peak positions from each record's `.atr`; beat window fixed 260 samples `[r-130, r+130)`, R-peak at local index 130; discard beats whose window leaves the record.
- AAMI mapping `N=0` = {N,L,R,e,j}, `S=1` = {A,a,J,S}, `V=2` = {V,E}, `F=3` = {F}; unmapped/non-beat annotations dropped.
- Binary arm: keep only AAMI `N` (binary 0) and `V` (binary 1); drop `S` and `F` due to record-concentrated donor scarcity (Analyst §1.2). No synthetic windows, no augmentation.
- Per-beat z-score over the 260 samples: `(x - mean(x)) / max(std(x), 1e-8)` (population std, float64).

## 3. Record-disjoint split (frozen before any model/card evaluation)

Partition the 22 DS1 records into disjoint fit/donor/val (10/5/7), stratified by available N/V record counts:

- **fit (10 records)**: `101, 109, 112, 115, 116, 122, 124, 208, 220, 223`
- **donor (5 records)**: `106, 118, 203, 207, 209`
- **val (7 records)**: `108, 114, 119, 201, 205, 215, 230`

Assertions in runner: pairwise record disjointness (`fit ∩ donor = fit ∩ val = donor ∩ val = ∅`), declared record sets match observed record ids, donor bank contains only donor-record windows, model fitted only on fit-record windows, val windows only from val records. No window-random split.

Deterministic per-record/per-class sampling caps and seeds (candidate beats sorted by `peak_sample`, uniform without replacement via `numpy.random.default_rng(seed)`, seed = `2026122601 + 1_000_000*arm_code + 100*record_id + class`, arm codes fit=1, donor=2, val=3, class N=0, V=1):
- fit: N cap 60/record, V cap 150/record;
- donor: N cap 100/record, V cap 100/record;
- val: N cap 20/record, V cap 20/record.

Expected frozen counts: fit ≈ 600 N + 494 V; donor ≈ 500 N + 317 V; val = 140 N + 118 V = 258 windows (7 records). Underpowered abort rule (pre-registered): if val has <4 records or <60 windows, KILL before scoring (not expected).

## 4. Model and donor isolation

- Model: `logreg_flat` exactly as frozen external protocol: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)` with `StandardScaler` fitted on the same fit windows; inputs `[N,260,1]` flattened to 260 features. Classes must be exactly `{0,1}`.
- Fit only on fit-record windows; donor bank for `BeaconExplainer` is donor-record windows only; model never fitted on donor/val windows; val windows never in donor bank.
- Baseline validation accuracy gate: `val_accuracy = mean(argmax predict_proba(val) == y_val) ≥ 0.70`. If `< 0.70`, report NEGATIVE/KILL immediately without scoring cards (no tuning, no fallback split).

## 5. Card pipeline (identical baseline vs CC-CARD except mask proposal)

Both arms use the identical frozen `BeaconConfig` except CC-CARD's optional `proposal_intervals`:
- `lengths=(5,7,9,12,13,16,20,21,24,29,42,57,78)` (mixed_b25 for T=260), `budget=25`, `n_random=100`, `specificity_threshold=0.10`, `taper=2`, `noise_std_fraction=0.10`, `noise_repeats=5`, `delay_fraction=0.10`, `selector="first_fit"`, `max_changed_fraction=0.35`, `max_intervals=1`, `beam_width=15`, `min_mask_fraction=0.0`, `candidate_selection="gate_blind_length"`.
- Target rule (gate-blind, unchanged): `pred = argmax p_before`; `target = argmax_{c != pred} p_before[c]` (binary: the other class; ties smallest class index). `explain_best_target` is forbidden.
- Donor rule (unchanged): `_donor_indices` nearest correct-target donors (all target donors if <4 correct), working = first 2, held-out = next 2. All L0–L5 gates, transport, specificity (random-interval calibrated; no wrong-class groups exist in binary), seam/range, minimal, noise, delay computed as in `beaconxai/explainer.py` and used only as outcomes.
- Per-case seed: `config.seed = 2026122606 + case_index`; val case order sorted by `(record_id, peak_sample)`.

### CC-CARD proposal only (frozen)

- Compute `D(a,L)` on **fit windows only** using true binary fit labels (fit class N vs fit class V):
  `D(a,L) = |mean_V(a,L) - mean_N(a,L)| / sqrt(var_N(a,L) + var_V(a,L) + 1e-8)`, where `mean_c(a,L)` and `var_c(a,L)` are the pooled mean and population variance (`ddof=0`) over all samples `t in [a, a+L)` across all fit windows of class `c`. Binary absolute contrast is symmetric in direction. No donor, val, held-out gate, or model-output information enters `D`.
- Length grid: relative `{0.05, 0.10, 0.15, 0.20, 0.30} * T` rounded, min 3 -> `(13, 26, 39, 52, 78)`; all starts `a = 0..260-L` (step 1).
- NMS: sort all `(a,L)` candidates by `(-D, L, a)`; greedily accept an interval if for every already accepted interval `intersection_length <= 0.50 * min(L, L_prev)`; stop at `K = 20` accepted or candidates exhausted. Record `k_used <= K`.
- Proposal set: the accepted intervals (canonical order sorted by `(a,b)`). The CC-CARD `BeaconConfig.proposal_intervals` restricts the candidate-mask pool to these single intervals only (filtered by window bounds and `max_changed_fraction`); all subsequent working-donor feasibility, candidate selection (`gate_blind_length` budget 25), `first_fit` selector, target rule, donor bank, and gates are byte-for-byte identical to baseline. No medoid-donor or target rule change.
- Library change: optional `proposal_intervals` field in `BeaconConfig` (default `None` preserves all existing behaviour); unit tests cover validation, pool restriction, gate-permutation invariance, and default equivalence.

## 6. Endpoints, uncertainty, and pass rule

Both arms are scored on the same 258 val windows with the same model/donor bank/seeds. Primary/co-primary binary endpoints:
- **transport pass among issued** = `#(issued and transport_pass) / #issued`;
- **L3+ rate** = `#(issued and transport_pass and specificity_calibrated) / n_val`.

Uncertainty: paired **record-clustered bootstrap** resampling the 7 val records with replacement (`B=10000`, seed `2026122608`), resampling the same record multiset for both arms, computing the difference CC-CARD minus baseline for each replicate; report percentile 95% CI. With only 7 clusters this CI is wide and exploratory. Also report exact paired McNemar two-sided p-value over cards for L3+ (secondary; ignores clustering), per-record breakdown, failure-reason counts, mask-length summary, and AUROC of `D_selected` for L3+ (descriptive only; D is used in construction).

**Pre-registered pass rule (single decision):**
- **GO** iff baseline val accuracy ≥0.70 AND CC-CARD issued coverage ≥0.5 × baseline issued coverage AND (Δtransport among issued ≥ +0.15 with record-clustered bootstrap 95% CI lower > 0 **OR** ΔL3+ ≥ +0.10 with record-clustered bootstrap 95% CI lower > 0).
- **KILL** otherwise. No tuning after seeing val; no second iteration on the same saved data; no external dataset opened. Phase 0 result is EXPLORATORY/NEGATIVE unless cleanly confirmed later.

## 7. Compute cap and outputs

Cap ≤1–2 CPU-h (expected seconds–minutes). Outputs in this directory: `protocol.md`, `protocol.sha256`, `run_cc_card_phase0.py`, `split.json`, `proposal_intervals.json`, `cards_baseline.json`, `cards_cc_card.json`, `report.json`, `summary.md`, `run.log`. `report.json` records protocol/runner/explainer SHA-256, split records/counts, preprocessing check, model accuracies, proposal intervals, configs, arm metrics, clustered CIs, paired test, per-record results, verdict, and timing.
