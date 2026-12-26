import Mathlib

/-!
Source: .research/Q1_THEORY_SECTION.md §1, docs/beacon_2026/paper_q1_v2_en.md §5.6.
The 2/2 gate passes with probability p^2; the pooled 8/4 gate passes with
sum_{s=4}^8 C(8,s) p^s (1-p)^(8-s).
-/

namespace BeaconTheory

def pooledPass (p : ℚ) : ℚ :=
  Finset.sum (Finset.Icc 4 8) (fun s => (Nat.choose 8 s : ℚ) * p ^ s * (1 - p) ^ (8 - s))

theorem pooledPass_half : pooledPass (1/2) = 163/256 := by
  norm_num [pooledPass, Finset.sum_Icc_succ_top, Nat.choose]

theorem pooledPass_four_fifths : pooledPass (4/5) = 77312/78125 := by
  norm_num [pooledPass, Finset.sum_Icc_succ_top, Nat.choose]

theorem two_two_half : ((1/2 : ℚ) ^ 2) = 1/4 := by norm_num
theorem two_two_four_fifths : ((4/5 : ℚ) ^ 2) = 16/25 := by norm_num

#print axioms pooledPass_half
#print axioms pooledPass_four_fifths
#print axioms two_two_half
#print axioms two_two_four_fifths

end BeaconTheory
