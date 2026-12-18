# Counterfactual intervention card — cricket 1.0→9.0
**Prototype demonstration on official TRAIN only; TEST not read.** UEA Cricket official TRAIN internal 70/30 split, prototype only; official TEST not read. Cricket was not used in the BEACON-R/class-description series.
- Validation case 0 (official TRAIN index 0); true class: **1.0**
- Baseline prediction: **1.0** (p = 0.550); target: **9.0**
- Mask intervals: `[0,119)`, `[239,359)`
- Working donors [52, 51]: flip, flip
- Held-out donors [53, 55]: flip, no
## Minimality
- remove bin 0: breaks
- remove bin 2: breaks
## Specificity
- wrong-class donor: both flip = False
- random same-size masks both flip: 1/10
## Admissibility and stability
- seam exceeds TRAIN q99: True
- out-of-range values: 0/5736
- noise flip fraction: 0.00
- delay flip: False
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** FAIL; **minimality:** PASS; **wrong-class control:** PASS; **random masks:** FAIL (1/10); **seam q99:** FAIL; **noise stability:** 0.00; **delay:** FAIL.
- **Verdict:** Do not treat as a stable class rule without further evidence: held-out transport failed; 1/10 random masks also flip; noise-sensitive.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
