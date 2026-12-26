import Mathlib

/-!
Source: .research/Q1_THEORY_SECTION.md §§2-4; docs/beacon_2026/paper_q1_v2_en.md §5.6.
Exact binomial tail identities/inequalities used in the manuscript.
-/

namespace BeaconTheory

def binomTail (n k : Nat) (p : ℚ) : ℚ :=
  Finset.sum (Finset.Icc k n) (fun x =>
    (Nat.choose n x : ℚ) * p ^ x * (1 - p) ^ (n - x))

-- n=60, x=18, p0=1/5: one-sided exact p = binomTail 60 18 (1/5) = 0.042697...
theorem binom60_p_lt_005 : binomTail 60 18 (1/5) < 1/20 := by
  norm_num [binomTail, Finset.sum_Icc_succ_top, Nat.choose]

theorem binom60_p_gt_004 : (4/100 : ℚ) < binomTail 60 18 (1/5) := by
  norm_num [binomTail, Finset.sum_Icc_succ_top, Nat.choose]

-- n=60, x=17 is below exact 5% threshold
theorem binom60_17_p_ge_005 : (1/20 : ℚ) <= binomTail 60 17 (1/5) := by
  norm_num [binomTail, Finset.sum_Icc_succ_top, Nat.choose]

-- criterion 1 power at theta=3/10 for n=60 cutoff 18 is about 0.5486 > 0.5
theorem binom60_power_gt_half : (1/2 : ℚ) < binomTail 60 18 (3/10) := by
  norm_num [binomTail, Finset.sum_Icc_succ_top, Nat.choose]

-- specificity: random controls 100, F<=10 at q=1/10 has probability > 0.58 and < 0.59
theorem specificity_pass_gt_058 :
    (58/100 : ℚ) < Finset.sum (Finset.Icc 0 10) (fun f =>
      (Nat.choose 100 f : ℚ) * (1/10) ^ f * (9/10) ^ (100 - f)) := by
  norm_num [Finset.sum_Icc_succ_top, Nat.choose]

-- exact Clopper-Pearson upper bound is Beta quantile; algebra not formalized here.

#print axioms binom60_p_lt_005
#print axioms binom60_p_gt_004
#print axioms binom60_17_p_ge_005
#print axioms binom60_power_gt_half
#print axioms specificity_pass_gt_058

-- criterion 2 point rule: K=50, true precision 4/5, pass if >= 40 hits
theorem criterion2_K50_power_between_058_059 :
    (58/100 : ℚ) < binomTail 50 40 (4/5) ∧ binomTail 50 40 (4/5) < (59/100 : ℚ) := by
  constructor <;> norm_num [binomTail, Finset.sum_Icc_succ_top, Nat.choose]

-- specificity: F<=4 at q=1/10 has probability < 0.025 (and equals ~0.0237)
theorem specificity_F4_lt_0025 :
    Finset.sum (Finset.Icc 0 4) (fun f =>
      (Nat.choose 100 f : ℚ) * (1/10) ^ f * (9/10) ^ (100 - f)) < (25/1000 : ℚ) := by
  norm_num [Finset.sum_Icc_succ_top, Nat.choose]

#print axioms criterion2_K50_power_between_058_059
#print axioms specificity_F4_lt_0025


end BeaconTheory
