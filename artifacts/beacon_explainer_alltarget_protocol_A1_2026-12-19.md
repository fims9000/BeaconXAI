# Amendment A1: expanded odd motif lengths for all-target BeaconExplainer (19 Dec 2026)

Exploratory development probe on one ElectricDevices split (12 cases) showed
that all-target search with lengths {5,7,9,12,16,20,24} gave 3/12 strong
cards; adding finer odd lengths {3,5,...,31} gave 4/12 strong and 2/12
delay-strong. This amendment freezes a full-development test on all 60
ElectricDevices main pairs (same seeds/splits, current12-ET, budget25,
calibrated specificity N=100 rate<=0.10, selector ranked_cal, all-target
selection) comparing:
1. original lengths {5,7,9,12,16,20,24};
2. expanded odd lengths {3,5,...,31}.
Only official TRAIN; official TEST never loaded. Primary: strong_except_delay
rate and selective precision at W=1 with coverage; report L0-L5, delay,
issued, model calls, runtime. Post-hoc exploratory; no threshold changes.
