# Amendment A1 to boundary-refinement protocol (19 Dec 2026)

The first run used random interval masks preserving each candidate's exact
interval lengths as the specificity control. That changed the control family
relative to the baseline audit and altered the re-audited original baseline
cards (original strong 1/2 instead of 2/3). The interval-control report is
retained as `report_interval_controls.json` for transparency.

This amendment restores the exact baseline specificity control: for any
candidate with k intervals, draw k random bins from the same 10-bin grid using
the same RNG sequence (`seed+vpos` for final controls, `seed+vpos+7000` for
ranking controls), skipping duplicates and the candidate mask itself. Under
this control the original `first_fit`/`ranked` masks reproduce the committed
baseline gates exactly (`original_masks_reproduce_baseline_gates=true`).
Refined interval masks keep the same number of intervals and are tested
against the same k-bin random controls; no held-out or delay data enter
refinement or selection. No official TEST is used.
