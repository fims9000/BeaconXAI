
## 2026-12-26 — Lean 4 math check (Q1 theory)
- Command: `~/.agents/skills/lean-math-check/scripts/check_lean.sh .research/lean`
- Status: PASS strict; 2 files; no sorry/admit/axiom/native_decide.
- Verified: gate pass probabilities (2/2 vs 8/4 at p=1/2,4/5), exact binomial tail inequalities for n=60 x=17/18, criterion-1 power at θ=0.30 >0.5, criterion-2 K=50 pass probability in (0.58,0.59), specificity F<=10 >0.58 and F<=4 <0.025.
- Not formalized: Wilson/Clopper-Pearson quantiles, n=80/200 values, AUC/precision relation, cluster design effect, multiplicity arithmetic → overall PARTIAL.
- Report: `.research/LEAN_MATH_CHECK.md`; files: `.research/lean/theorem_gate_pass_probs.lean`, `.research/lean/theorem_binomial_tests.lean`.
