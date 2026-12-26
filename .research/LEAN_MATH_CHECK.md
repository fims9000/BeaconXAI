# Lean 4 math check — Q1 theory section (26 Dec 2026)

Command:
```bash
export PATH="$HOME/.elan/bin:$PATH"
~/.agents/skills/lean-math-check/scripts/check_lean.sh .research/lean
```
Result: `PASS` (strict), Lean 4.37.1, 2 files, 0 compile failures, 0 `sorry`/`admit`/`axiom`/`native_decide` in source; `#print axioms` show only standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

## Formalized and verified (`LEAN_VERIFIED` for these statements)
- `.research/lean/theorem_gate_pass_probs.lean`
  - `pooledPass (1/2) = 163/256` (0.63671875) and `(1/2)^2 = 1/4` (2/2 gate).
  - `pooledPass (4/5) = 77312/78125` (0.9895936) and `(4/5)^2 = 16/25` (0.64).
- `.research/lean/theorem_binomial_tests.lean`
  - `binomTail 60 18 (1/5)` lies in `(0.04, 0.05)` (exact one-sided p = 0.042697…; threshold 18/60).
  - `binomTail 60 17 (1/5) >= 0.05` (17/60 is below the exact 5% threshold).
  - `binomTail 60 18 (3/10) > 0.5` (criterion-1 power at θ=0.30 is 0.5486 > 0.5).
  - `binomTail 50 40 (4/5)` lies in `(0.58, 0.59)` (criterion-2 point-rule pass probability at true precision 0.80 is 0.584…).
  - Specificity control sums: `P(F<=10 | R=100, q=0.10) > 0.58` (exact 0.583…); `P(F<=4 | R=100, q=0.10) < 0.025` (exact 0.0237…).

## Not formalized (`PARTIAL`)
- Wilson 95% interval numeric endpoints, Clopper–Pearson Beta quantiles (upper 0.164 at 10/100; 0.089 at 4/100), exact n=80/200 binomial critical/power values and sample-size formula, binormal AUC/precision relation, patient-cluster design-effect claims, and selection/multiplicity arithmetic. These are standard analytical formulas or numerical evaluations in `.research/Q1_THEORY_SECTION.md`; they are not Lean-verified and should be cited/evaluated as standard facts, not as formally proven contributions.

## Consistency notes
- The formalized gate probabilities and binomial values match `.research/Q1_THEORY_SECTION.md` and `docs/beacon_2026/paper_q1_v2_en.md` §5.6.
- `pooledPass 4/5` rational is `77312/78125`; the decimal `0.9895936` in text matches.
- Lean check supports the arithmetic/power claims only; it does not validate data independence, model, or empirical selection assumptions.
