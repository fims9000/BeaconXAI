# Counterfactual intervention card — electric_devices 1→5
**Prototype demonstration on official TRAIN only; TEST not read.** UCR ElectricDevices official TRAIN internal 70/30 split, prototype only; official TEST not read. ElectricDevices was not used in the BEACON-R/class-description series.
- Validation case 0 (official TRAIN index 2); true class: **1**
- Baseline prediction: **1** (p = 0.693); target: **5**
- Mask intervals: `[28,38)`
- Working donors [1935, 2517]: flip, flip
- Held-out donors [4570, 1756]: flip, flip
## Minimality
- remove bin 3: breaks
## Specificity
- wrong-class donor: both flip = True
- random same-size masks both flip: 0/10
## Admissibility and stability
- seam exceeds TRAIN q99: False
- out-of-range values: 0/40
- noise flip fraction: 1.00
- delay flip: False
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** PASS; **minimality:** PASS; **wrong-class control:** FAIL; **random masks:** PASS (0/10); **seam q99:** PASS; **noise stability:** 1.00; **delay:** FAIL.
- **Verdict:** Do not treat as a stable class rule without further evidence: wrong-class donor also flips.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
