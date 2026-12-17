# Feature-count stability and nested grouped-feature audit, frozen before outcome inspection (17 Dec 2026)

Parent commit: 49b9f20 (`feature/beacon-next`). Question: is the choice
between the four current ranking blocks (profile k=0, signal k=8, position
k=13, joint k=21) stable when whole TRAIN development groups are excluded, and
do individual features inside the 21 used columns survive nested grouped
regularization? This audit uses official TRAIN only. No TEST prediction, TEST
label, or row from the published TEST tables is read or used to choose any
configuration here.

## Frozen data and pipeline

- Reproduce the transition-rules pipeline exactly: same data, seeds, model
  parameters, donor bank, ten all-channel bins, taper 2, 35% support cap, 175
  masks, four donors and TRAIN/development splits. For UCI HAR the rule and
  validation groups are the five rule-fit subjects and five selection subjects
  from official TRAIN; UCR FordB, Wafer and FreezerRegularTrain use their five
  deterministic development blocks as pseudo-participants (not independent
  subjects). All eight dataset x model combinations are audited separately.
- The 25-column candidate layout contains only 21 columns used by any ranking
  family or profile tie-break. Columns 19..22 (`source_d1_mse`,
  `source_d2_mse`, `d1_d2_mse`, `original_target_margin`) are row-constant and
  were always zeroed in fitting. They are no longer computed. Parity is checked
  column-by-column against the original full matrix on fixtures, and every
  family/profile mask order is checked equal before and after skipping them.
- Audit costs are reported separately: TRAIN label checks, development
  selection calls, extra rule-group exclusion refits, nested-selection
  validation transfer calls, logistic fits and feature columns computed. Model
  call deltas must reconcile with the model ledger.

## Audit 1: leave-one-group-out selection stability (TRAIN only)

1. **Validation-group jackknife.** Using the already measured family outcomes
   on the validation split, recompute `one_se` and the `guard` policy excluding
   each whole validation group in turn (four remaining groups). Record the
   selected family/width `k`, best family, guard decision, deployed policy and
   their frequencies.
2. **Rule-group exclusion refits.** For each whole rule-fit group, refit the
   four ranking models and coverage rules on the remaining rule groups, keep
   the validation rows fixed, and repeat the existing validation comparison
   (`compare`) to obtain `one_se`, `guard` and deployed policy. Report the same
   selections, frequencies and separate model-call costs.
3. Report stability of chosen `k` (frequency of 0/8/13/21 and agreement with
   the full selection), frequency of choosing each of the four blocks
   (profile, signal, position, joint), and deployed-policy frequencies.

## Audit 2: nested individual-feature check with grouped regularization

- Data are the eligible TRAIN rule-fit windows: each window contributes its
  175 masks. Features are the 21 used columns in compact order
  `FEATURE_COLUMNS = (0..18, 23, 24)`. Binary labels are the measured
  four-donor joint target hits already used to fit the ranking models. Groups
  are whole rule-fit development groups repeated for every window x mask.
- The compact columns are partitioned into six interpretable feature blocks:
  `size` (n_selected_fraction), `membership` (ten component indicators),
  `support` (mean and max online support), `prior_gain` (min/mean/spread),
  `component_gain` (min/max/mean), `geometry_summary` (time_mask_center,
  adjacent_selected_pair_fraction).
- Fit a sparse group logistic model (group L2 penalty plus within-group L1
  penalty, fixed `alpha=0.5`) after training-only standardization with balanced
  class weights. Lambda grid is frozen to
  `(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)`. Outer leave-one-rule-group-out keeps
  the whole selection step inside its training groups; inner grouped CV over
  the remaining groups selects lambda by unweighted mean held-out logistic
  loss. Single-class training folds use a Laplace-smoothed intercept-only
  model and select no features. The same procedure is repeated on all rule
  groups for the final diagnostic model.
- Report outer-fold lambda values, selected compact features, selected feature
  blocks and their frequencies, final selection, held-out log-loss, logistic
  fit count and wall time.
- Compare against the current fixed families 0/8/13/21 on the identical outer
  rule-group splits and held-out rows: k=0 is an intercept-only smoothed
  probability; k=8, 13, 21 fit the exact current balanced L2 logistic model on
  their family columns. Report equal-weight mean held-out log-loss over the
  five groups and paired fold differences. Also evaluate the final nested
  model's ranking on the TRAIN validation split with the existing Q16
  `evaluate` procedure (base, global and pair queues) to compare validation
  transfer counts with the four current families; charge every model call.

## Frozen configuration rule (before any outcome inspection)

- No TEST evaluation is run in this task. The existing four blocks
  0/8/13/21 and the existing `one_se` plus `guard` rule remain the frozen
  configuration for any future new test on each dataset x model.
- The nested sparse-group model replaces that selection in the frozen
  configuration only if, for that dataset x model, (a) the same nonempty
  compact feature subset is selected in at least 4 of 5 outer rule folds, and
  (b) its equal-weight mean held-out log-loss is lower than the best fixed
  family by more than the paired one-SE across the five outer folds
  (`mean(nested - best_fixed) < -std(ddof=1)/sqrt(5)`). If adopted, freeze the
  modal nonempty subset; otherwise no new subset is introduced. The decision
  and all frequencies are written to a frozen JSON configuration artifact.
- Report both denominators and do not select `k` by the best row of the
  published TEST table.
