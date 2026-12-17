# Event-binding stress protocol, frozen before outcome inspection (17 Dec 2026)

Parent commit: 9469c12 (`feature/beacon-next`). Question: are clean TEST
successes of fixed transition masks tied to absolute event positions, or do
they persist when the mask and donor fragment are moved together with a known
synthetic shift? This is a controlled stress check, not a drift-correction
method and not evidence of physical causality.

## Frozen setup

- Reproduce the transition-rules pipeline exactly (same data, seeds, model,
  donor bank, splits, feature-family selection, rules and deployed policy).
- Audit corpus: UCI HAR, ExtraTrees, clean deployed policy. Units are clean
  TEST successes of that policy (expected denominator 36 out of 288 windows
  from the parent report). Each unit keeps its original mask and four original
  donors; the target is the original clean predicted pair A>B (class B).
- Ten all-channel time bins, taper 2 samples, changed-sample cap 0.35
  (`|edited - source| > 1e-8`). The cap is checked before any model call; a
  violation is an abstention with reason `support_cap`.
- Synthetic shift operator: integer sample shift with edge clipping and no
  circular wrap. Positive lag pads the left edge with the first sample and
  drops the right tail; negative lag pads the right edge with the last sample
  and drops the left tail; lag 0 is identity. Values are never copied across
  the opposite edge.
- Lag grid: `0`, `±round(0.10*T)` and `±round(0.25*T)` (T = 128 gives
  `-32, -13, 0, 13, 32`). Zero shift is a sanity check; both signs and edge
  clipping/abstention are required checks.

## Three methods compared at every lag

1. `unchanged`: keep the original mask intervals and original donor fragments
   at their original coordinates on the shifted input (current replay rule).
2. `known_lag`: move every selected mask interval and its donor fragment by
   the known applied lag (oracle reference).
3. `estimated_lag`: the same transfer, but the applied lag is estimated from
   the original and shifted signal values only, without TEST labels or model
   outputs. The estimator exhaustively minimizes mean squared difference over
   `[-round(0.25*T), +round(0.25*T)]`; ties choose smaller absolute lag, then
   the negative lag. Both signals are available in this paired stress audit;
   a truly deployable blind drift estimator is outside this protocol.

If any shifted selected interval lies outside `[0, T)`, the method abstains
with reason `edge` and zero model calls (no truncation or wrapping).
Otherwise the four original donors are spliced and evaluated; each evaluated
window costs exactly four model examples. Success means all four donors
predict class B. Model calls for alignment are charged separately from the
fitted pipeline and must reconcile.

## Reporting and checks

- Report unconditional success out of all clean successes, conditional success
  among evaluated windows, abstention rate with reasons, max support, model
  calls, and estimated-lag agreement with the known lag, for each method/lag.
- Per-index records include pair, mask bins, donor identifiers, estimated lag,
  applied shift, status, reason, support and predictions.
- Acceptance checks: zero shift gives identical results for all three methods
  and reproduces all clean successes; shifted-mask edge exit abstains without
  calls; support cap is enforced before calls; no circular wrap; calls
  reconcile; tests cover zero, both signs and edge clipping.
- No new threshold, feature family or lag is selected from TEST outcomes.
