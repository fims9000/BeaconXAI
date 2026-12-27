/-!
Policy arithmetic core for the PCG-2022 external protocol (DRAFT, unverified).
No Mathlib; checked with `lean PolicyCore.lean` (Lean 4.37.1).
Scope: only the deterministic top-K coverage arithmetic for K = ceil(n/4).
It does NOT formalize the stochastic gates, binomial test, or model behavior.
-/

/-- `K n = ceil(n / 4)` in `Nat`. -/
def K (n : Nat) : Nat := (n + 3) / 4

/-- Upper-bound property of `K`. -/
theorem K_eq_ceil (n : Nat) : n ≤ 4 * K n ∧ 4 * K n ≤ n + 3 := by
  unfold K
  omega

/-- If all `K n` selected cases are issued (`qa = K n`), then the selected
issued count is at least `n/4`, i.e. coverage `>= 25%`. -/
theorem coverage_ge_quarter (n qa : Nat) (hqa : qa = K n) :
    n ≤ 4 * qa := by
  subst hqa
  unfold K
  omega

/-- If at least one of the `K n` selected cases is unissued (`qa < K n`), then
`4 * qa < n`, so coverage is strictly below 25% and the frozen criterion 2
(which requires coverage `>= 25%`, i.e. all selected cases issued) fails. -/
theorem missing_selected_fails_coverage (n qa : Nat) (h : qa < K n) :
    4 * qa < n := by
  unfold K at h
  omega

/-- Strict-monotonicity helper: `K` is nondecreasing. -/
theorem K_mono : ∀ {a b : Nat}, a ≤ b → K a ≤ K b := by
  intro a b hab
  unfold K
  omega
