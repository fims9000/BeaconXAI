# RECOMMENDATION / pre-registration draft: NEW frozen protocol for fold-10 one-shot PTB-XL beat-level test with pooled transport gate m=8, k=4 (v2)

**Status:** recommendation / protocol draft, **not frozen, no fold-10 data
read**. Written from exploratory fold-9 diagnostic only. Fold 10 is unburned;
opening it (any fold-10 signal, label, or metadata row) burns it permanently
(one-shot). Do not open fold 10 until this protocol, the new gate wrapper and
SHA-256 manifest are frozen and locked by the coordinator.

## 1. Disclosure of gate version and selection

- **New gate version:** `pooled_transport_m8_k4_v2`, explicitly different from
  the frozen v1 `2/2 held-out donors (both must flip)` transport gate.
- **Only gate change:** transport pass is evaluated on `m=8` held-out
  target-class donors (same donor pool as `BeaconExplainer._donor_indices`,
  exclude the 2 base working donors, take nearest 8; require `>=2` distinct
  donor records; if all 8 from one record replace last with nearest following
  eligible donor from another record). Pass iff `flip_count >= 4` of 8.
- **Unchanged:** all data/label/lead/window/z-score/model/featurization/donor
  bank/working-donor search/candidate pool/`ranked_cal`/`length_balanced`
  selection/specificity/minimal/seam/noise/delay gates/case seed. Seam and
  delay donor windows remain the base held-out `pool[2:4]`; thus L4+/L5+ use
  the unchanged v1 non-transport gates with the new transport gate.
- **Selection disclosure:** m=8 and all thresholds k=2..8 were computed
  exploratory on fold-9 beat-level diagnostic
  (`artifacts/ptbxl_pool_transport_diag_2026_12_26/`); k=4 majority was
  proposed in the diagnostic task and passed fold-9 screening criteria
  (L3+ 111/200 = 0.555 >= 0.35, specificity among issued 140/151 = 0.927 >=
  0.85, issued 151/200 = 0.755 >= 0.50). This is selection on fold 9, not a
  confirmatory claim. No threshold is re-chosen after fold 10.
- **Model/featurization fixed:** `extra_trees_current12` (same make_model,
  fit on the same 6000 fit beats); fold-9 val accuracy 0.750; 200/200 cached
  fold-9 predictions reproduced with max probability difference 0.0.

## 2. Fold-10 one-shot protocol (pre-registered)

1. **Data guards:** PTB-XL v1.0.3, folds 1-9 ONLY for any prior fit/donor/
   diagnostics; fold 10 is only opened once, via the frozen guard path
   (`ptbxl_io` folds-1-9 guards must be extended with a locked fold-10
   one-shot allowlist before use; no fold-10 row touched beforehand). Lead II,
   100 Hz, T=80 samples (0.8 s), R-peak centered `[p-40,p+40)`, per-beat
   z-score population std `max(std,1e-8)`, R-peak detector
   `find_peaks(distance=30, prominence=0.8)` on z-scored full-record Lead II,
   interior peaks only; label NORM vs abnormal as in
   `artifacts/ptbxl_beat_diag_2026_12_26`. Deterministic per-class sampling
   from frozen fold-10 arm with caps/seeds frozen before opening; no tuning
   or re-sampling on fold-10 outcomes.
2. **Model:** fit `extra_trees_current12` on the same frozen fit-arm beat
   sample (folds 1-8, 6000 beats) exactly as baseline; do not refit/tune on
   fold 10 or fold 9 outcomes beyond frozen protocol.
3. **Cards:** standard `BeaconExplainer` config identical to
   `artifacts/ptbxl_beat_diag_2026_12_26` (`lengths=(4,5,6,7,9,12,13,16,18,20,
   24)`, budget 25, n_random 100, specificity_threshold 0.10, taper 2,
   noise_std_fraction 0.10, noise_repeats 5, delay_fraction 0.10,
   max_changed_fraction 0.35, max_intervals 1, beam_width 15,
   min_mask_fraction 0.0, selector `ranked_cal`, candidate_selection
   `length_balanced`, seed `2026122606+ci`, target `1-pred`), but use
   `PooledTransportExplainer` (new gate version v2) with
   `donor_records` = donor-arm `ecg_id` aligned to `donor_X`.
4. **Primary reported quantities (all pre-specified):**
   - issued fraction (#issued / n),
   - transport among issued using pooled gate (flip_count >= 4/8),
   - specificity among issued (unchanged gate),
   - L3+ count/rate = issued & pooled transport pass & specificity_calibrated,
   - L4+ and L5+ count/rate using unchanged minimal/seam/noise/delay gates
     with pooled transport gate.
   Also report donor flip-count histogram and per-case counts; all k=2..8
   sensitivity tables are descriptive only (no threshold selection).
5. **Pre-registered success criterion for the fold-10 one-shot:** same as
   fold-9 screening gate applied once, without modification:
   - L3+ rate >= 0.35,
   - specificity among issued >= 0.85,
   - issued fraction >= 0.50.
   Additionally require L4+ and L5+ reported (not criteria) and all failure
   reasons/levels reported. If any criterion fails, report honest negative;
   fold 10 remains burned and is not reopened. No post-hoc thresholds,
   no re-running on fold 10, no model/featurization tuning on fold 10.
6. **Freeze checklist before opening fold 10:** lock this protocol, runner,
   `pool_transport_wrapper.py` SHA, wrapper validation result, frozen arms
   manifest, and data manifest; confirm fold-10 manifest hashes and fold
   guard; coordinator records one-shot open (PASS/PARTIAL/FAIL/ABORT all
   burn fold 10).

## 3. Exact wrapper (new gate version, validated on fold 9)

File: `artifacts/ptbxl_pool_transport_diag_2026_12_26/pool_transport_wrapper.py`
SHA-256: `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`

```python
from pool_transport_wrapper import PooledTransportExplainer
ex = PooledTransportExplainer(
    model, donor_X, donor_y,
    donor_records=donor_ecg_ids,   # aligned to donor_X rows
    config=cfg,                    # exact beat-diag BeaconConfig
    transport_m=8, transport_k=4,
)
card = ex.explain(x, target=1 - pred, source_id=ci)
```

No edits to `beaconxai/explainer.py`: the subclass overrides only
`_audit_selected` to replace candidate `transport_pass` with pooled m=8 k=4
flips and recompute derived candidate `strong_except_delay`/`strong_with_delay`;
all other parent gate and card semantics are inherited unchanged. Note: the
card fields `heldout_donor_indices` still list the base two donors used for
seam/delay; the pooled gate fields are in the selected candidate:
`pooled_transport_gate_version`, `pooled_transport_flip_count`,
`pooled_transport_flip_rate`, `pooled_transport_k`, `pooled_transport_m`,
`pooled_heldout_donor_indices`, `pooled_heldout_donor_records`.

**Wrapper validation (fold 9):** `verify_wrapper_m8k4.py` (SHA-256
`e436366b907553549ccd10b51ae3200b7543b7dcd533700e541505dabe85ea21`)
ran the full card path on all 200 fold-9 beats with the wrapper and matched
the recomputed diagnostic exactly (`all_match=True`: issued 151, L3+ 111/200,
L4+ 82, L5+ 10, transport 122/151, specificity 140/151, per-case flip counts
and donor indices identical; wall 27.7 s, 4 workers). See
`wrapper_check.json` and `wrapper_stdout.log`.

## 4. File hashes (diagnostic artifacts)

- `run_pool_transport_diag.py`: `9230ee38258f68ed0cbef3292be72e9d4b19776f2f4c8a56195bec8c3084f2f4`
- `pool_transport_wrapper.py`: `adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61`
- `verify_wrapper_m8k4.py`: `e436366b907553549ccd10b51ae3200b7543b7dcd533700e541505dabe85ea21`
- `beaconxai/explainer.py` (unmodified): `bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa`
- source `artifacts/ptbxl_beat_diag_2026_12_26/run_beat_diag.py` (unmodified):
  `97f868786eb780acee443cdd6577e528b2586ca672f18b1e5947584c2d1dab49`

Fold 10 untouched; no commit; no aeon; frozen artifacts and `.research`
unchanged; only `artifacts/ptbxl_pool_transport_diag_2026_12_26/` written.
