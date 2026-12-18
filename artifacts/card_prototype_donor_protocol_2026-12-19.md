# Prototype-donor BEACON cards protocol (19 Dec 2026)

Motivation: boundary refinement did not survive stabilized specificity
controls. This experiments with a genuinely different intervention ingredient:
a **mean-prototype donor** built from multiple TRAIN target-class windows
instead of one raw donor window, aiming at donor-invariant transport, noise
stability and specificity.

Only official TRAIN ElectricDevices; official TEST is never loaded.
Post-hoc exploratory, not confirmatory.

Setup (same 60 pairs as baseline ablation, seeds `20261219…20261223`,
`current12:ExtraTrees`, target `B` second-highest alternative, 10 bins, 175
masks, taper 2):
- **Baseline single-donor method:** model-correct target donors sorted by MSE
  to source; working donors 0,1; held-out donors 2,3; wrong-class controls use
  two individual working donors per other class (same as existing audit).
- **Mean-prototype method:** take up to 40 nearest model-correct target
  donors, split into 4 disjoint contiguous groups of 10; groups 0,1 are two
  independent working prototypes (element-wise mean windows), groups 2,3 are
  two held-out prototypes. For each other class take up to 20 nearest
  model-correct donors split into two groups of 10 and form two wrong-class
  prototypes. Minimality, noise, seam/range and random controls use prototype
  donors exactly as working/heldout/wrong donors in the baseline protocol.
- Both methods scanned over all 175 masks on their working donors; candidates
  flipping both working donors get the same full audit: held-out transport,
  wrong-class prototypes/donors, minimality, seam q99/range, noise (5 seeds),
  delay unchanged/equivariant, and **stabilized 30-draw specificity controls**
  for both bin-grid (`bin30`) and matched interval-length (`interval30`)
  families (RNG seeds as before; ranking uses disjoint seed). Endpoints:
  `strong_bin30`, `strong_interval30`, `strong_dual30`, plus delay variants.
  Primary endpoint: `strong_interval30`; selectors per endpoint:
  `first_fit` and working-only `ranked` (baseline working key with that
  endpoint's ranking specificity), plus endpoint local oracles.
- Primary comparison (pre-specified): prototype `ranked` vs baseline `ranked`
  on `strong_interval30` across 60 pairs; secondary first_fit, bin30/dual30,
  coverage, oracle, delay, gained/lost pairs and paired bootstrap 95% CI
  (2000 pair resamples, seed 20261219). Report all; no official TEST.

Output: `artifacts/card_prototype_donor_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_prototype_donor.py \
  --out artifacts/card_prototype_donor_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
