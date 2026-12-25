# Daphnet preflight blockers / outcome (2026-12-26, Amendment 1)

**Status:** `TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN` — Amendment 1 preflight ran on fit/donor/val only; **TEST subjects S01/S09 never extracted/opened/parsed**; no lock; no commit.

## Amendment 1 split (pre-lock, pre-TEST)

- Excluded S04, S10 from all arms: both have **zero** annotation-2 (freeze) samples; dataset `documentation.html` states "Users 4 and 10 did not show any freeze." Files archived in `data_excluded_no_freeze/` and refused by loader; initial ABORT run preserved in `initial_split_ABORT_archive/`.
- TEST remains `{S01,S09}` (`S01R01,R02; S09R01`) unchanged and unread.
- Deterministic fixed split of remaining six sorted subjects: **fit `{S02,S03}` / donor `{S05,S06}` / val `{S07,S08}`** (salt `2026122603:daphnet:amendment1:excluded_S04_S10; sorted remaining -> fit2/donor2/val2`). No channel/model/config/gate/policy/threshold change.
- Donor now has freeze: available y0=1648, y1=258; sampled y0=60, y1=60 across records y0 4 records, y1 3 records (`S05R01,R02; S06R01`). No precheck abort.
- Val available y0=1023, y1=119; sampled 60/60 (n=120). Fit available y0=1432, y1=191; sampled 300/191 (n=491).

## Gate FAIL (valid no-burn TRAIN val result; TEST unread)

- G1 val accuracy = **0.6333** (76/120) < 0.75 → **FAIL**
- G2 val `L3+^pool` = **0.2583** (31/120) < 0.35 (0.30 boundary also not met) → **FAIL**
- G3 pooled transport among issued = **0.7115** (37/52) ≥ 0.50 → PASS
- G4 specificity among issued = **0.8269** (43/52) < 0.85 → **FAIL**
- G5 issued count/fraction = **52/120 = 0.4333** < 0.50 (count ≥20 satisfied) → **FAIL**
- Fixed gate-blind margin policy (val descriptive only): n=120, K=30, selected issued=30, hits=16, precision=**16/30=0.5333**, coverage=0.2500, all_K_issued=True, descriptive criterion-2 pass=False.
- Failure reasons: `{no_working_interval: 68, transport_failed: 15, noise_failed: 14, delay_failed: 12, non_specific: 6, full_verified: 5}`.
- Per-class accuracy: y0 0.55 (33/60), y1 0.7167 (43/60). Per-subject: S07 0.7091, S08 0.5692.

## Conclusion

Protocol requires STOP on any G1–G5 fail: **no TEST open, no re-split, no retune**. The earlier donor-freeze blocker is resolved by Amendment 1, but the amended preflight fails the no-burn gate numerically (G1, G2, G4, G5). TEST remains unburned. Do not lock or open TEST for this pre-registered configuration.
