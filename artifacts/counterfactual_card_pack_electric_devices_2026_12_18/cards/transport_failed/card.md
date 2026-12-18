# Counterfactual intervention card — electric_devices 1→4
**Prototype demonstration on official TRAIN only; TEST not read.** UCR ElectricDevices official TRAIN internal 70/30 split, prototype only; official TEST not read. ElectricDevices was not used in the BEACON-R/class-description series.
- Validation case 1 (official TRAIN index 7); true class: **1**
- Baseline prediction: **1** (p = 0.853); target: **4**
- Mask intervals: `[9,19)`
- Working donors [3919, 3940]: flip, flip
- Held-out donors [5483, 3906]: no, flip
## Minimality
- remove bin 1: breaks
## Specificity
- wrong-class donor: both flip = False
- random same-size masks both flip: 7/9
## Admissibility and stability
- seam exceeds TRAIN q99: False
- out-of-range values: 0/40
- noise flip fraction: 1.00
- delay flip: False
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** FAIL; **minimality:** PASS; **wrong-class control:** PASS; **random masks:** FAIL (7/9); **seam q99:** PASS; **noise stability:** 1.00; **delay:** FAIL.
- **Verdict:** Do not treat as a stable class rule without further evidence: held-out transport failed; 7/9 random masks also flip.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
