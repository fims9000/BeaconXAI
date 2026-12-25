# Daphnet preflight blockers (2026-12-26)

**Status:** `TRAIN_PREFLIGHT_ABORT_NO_BURN` — protocol abort triggered before TEST; TEST subjects S01/S09 never extracted/opened/parsed.

## Hard blocker: donor arm has zero freeze (code 2) samples

- Protocol split: donor = `{S04, S10}` → records `S04R01`, `S10R01`.
- Observed annotation counts (fit/donor/val only):
  - `S04R01`: `{0: 63255, 1: 132482}` — code 2 = **0**
  - `S10R01`: `{0: 50581, 1: 142722}` — code 2 = **0**
- Dataset `documentation.html` explicitly states: **"Users 4 and 10 did not show any freeze."**
- After frozen windowing: donor available class 1 (freeze) = **0** windows (class 0 = 2147 windows).
- Protocol requirements violated:
  1. `§2.4 / A2`: donor bank must have `>=10` windows per target class, else abort.
  2. `§1.4 / §2.4`: pooled transport `m=8, k=4` needs held-out target-class donors spanning `>=2` distinct donor records; class 1 has 0 windows / 0 records.
  3. Any arm with `<5` available/sampled windows/class aborts.
- Consequence: cards whose predicted class is non-freeze (target = freeze) cannot be explained (`insufficient_target_donors`); pooled transport v2 for the freeze target is impossible on this split. No re-split or tuning allowed.

## Secondary observations (diagnostic only; not valid gate)

- 64 Hz verification PASS: all 14 records have integer-ms time stamps alternating 15/16 ms; mean Δt = 15.625 ms; median 16 ms within the protocol 0.5 ms tolerance; 0% |Δt − median| > 1 ms.
- Layout PASS: 17 files in zip; 11 columns; channel col 2 = ankle vertical; annotation subset {0,1,2}.
- Numeric val gate also fails (even as diagnostic): G1 accuracy 0.7167 (<0.75), G2 L3+^pool 0.2667 (<0.35), G3 1.0000, G4 0.8889, G5 issued 36/120 = 0.30 (<0.50). G1/G2/G5 fail.
- Not a valid no-burn gate result because donor class 1 is absent and the protocol requires ABORT before fitting/gating; numbers are reported transparently as `DIAGNOSTIC_NON_GATING`.

## Required human decision before any further step

Do **not** lock or open TEST. Options: accept negative/abort result as final for this pre-registered split, or issue a new pre-lock protocol amendment with a new label-blind split only if the original draft's no-resplit rule is explicitly amended by the human BEFORE any TEST access. No post-hoc split or retuning was performed here.
