# PowerCons TRAIN-only selective candidate development (22 Dec 2026)

Status: exploratory development on official TRAIN only. Official TEST is never
requested/loaded (`split!="train"` rejected before aeon; `official_test_arrays_read:
false`). Existing repository files are not modified; all new files are under
`artifacts/powercons_candidate_2026_12_22/`.

Dataset: PowerCons (UCR DEVICE, TrainSize=180, public TestSize=180, T=144, C=1,
K=2, balanced 90/90 TRAIN). Discovered as unburned by expanded fresh search;
no prior repository mention; not in `artifacts/burned_tests.md`.

Development design: frozen PowerCons donor-isolated splits (70/30 seed
20262101..20262105; 70/30 fit/donor seed+1), model `logreg_flat`
(`LogisticRegression(C=1.0,max_iter=500,random_state=0)` + scale), config
mixed_b25 lengths `(5,7,9,12,16,20,23,24,32,43)` (computed for T=144: union of short7 and adaptive fractions 0.05..0.30 capped at 35% of T), budget 25, n_random 100,
specificity 0.10, ranked_cal, max_intervals 1, beam 15, max_changed_fraction
0.35, taper 2, noise 0.10x5, delay 0.10, `candidate_selection="length_balanced"`,
`explain_best_target(selection="working")`. To reduce variance versus the
initial 12-case screen, each seed uses up to 12 validation windows per true
class (24/seed, 120 cards total) selected deterministically in validation
order. Test protocol (if warranted) will use frozen split seed 20262101,
donor seed 20262102, cap 60/class (n=120 public TEST), and frozen selector
reference/coefficients trained only on this TRAIN data.
