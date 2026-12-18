# External TRAIN-only validation of boundary refinement on OSULeaf (19 Dec 2026)

The boundary-refinement signal on ElectricDevices was small and sensitive to
the random-mask control family. This protocol tests the **frozen procedure**
on a fresh external dataset, using only its official TRAIN array. Official
TEST is never loaded by the script.

Dataset: UCR `OSULeaf` official TRAIN (200 windows, 1 channel, length 427,
6 classes; class sizes 34/29/33/53/36/15). `OSULeaf` does not appear in any
previous BEACON-XAI experiment in this repository. The dataset choice was
made from its size/class balance and availability of TRAIN; no TEST data or
labels were accessed.

Pre-specified evaluation:
- 5 stratified 70/30 splits of official TRAIN with **new seeds
  `20261229…20261233`**;
- same model `current12:ExtraTrees` (300 trees, `max_features="sqrt"`,
  `min_samples_leaf=1`, `random_state=20261219`), 12 validation cases/split
  selection rule, target `B` = second-highest predicted alternative,
  2 working + 2 held-out target donors, 10 bins, 175 masks, taper 2;
- run the baseline all-175-mask audit on each split (bin-control protocol,
  already frozen before this dataset) to determine baseline issued pairs and
  their `first_fit` / `ranked` masks;
- for every baseline issued pair apply the frozen local boundary refinement:
  original masks plus single-interval start/end shifts −2…+2 samples, length
  ≥4, non-overlap, both fixed working donors must flip; full audit including
  held-out transport, wrong-class donors, minimality, seam q99/range, noise,
  delay unchanged/equivariant, and **two co-primary specificity controls**:
  1. baseline control: 10 random k-bin masks from the 10-bin grid;
  2. interval control: 10 random non-overlapping intervals preserving the
     candidate's number and exact lengths;
- endpoints:
  - `strong_bin`: baseline bin-control strong_except_delay;
  - `strong_interval`: interval-control strong_except_delay;
  - `strong_robust`: both specificity controls pass (same other gates);
  - `strong_*_with_delay`: additionally unchanged-mask 10% shift on working
    donors (`strong_with_delay` for the bin endpoint).
- selectors (pre-specified):
  - `original_first_fit`, `original_ranked` — baseline masks re-audited;
  - `refined_first_fit` — smallest (mask_size, total_changed_samples,
    intervals);
  - `refined_ranked_bin` — ElectricDevices main working key with bin-control
    working specificity;
  - `refined_ranked_interval` — same key with interval-control working
    specificity;
  - `refined_ranked_robust` — same key requiring **both** working specificity
    controls to pass;
  - local oracles per endpoint.

**Primary external endpoint (pre-specified):**
`refined_ranked_robust` vs `original_ranked` on `strong_robust` across the 60
pairs. Secondary: bin-only and interval-only protocols, `refined_first_fit`,
per-split details, local oracles, candidate tiers and delay. Report gained/
lost pair keys, paired bootstrap 95% CI (2000 resamples, seed 20261219).
This is a fresh-dataset internal-TRAIN validation, not an evaluation on
official TEST and not a claim of universal superiority.

Output: `artifacts/card_boundary_external_osuleaf_2026_12_19/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_card_boundary_external.py \
  --out artifacts/card_boundary_external_osuleaf_2026_12_19 \
  --aeon-cache /tmp/opencode/aeon_cache
```
