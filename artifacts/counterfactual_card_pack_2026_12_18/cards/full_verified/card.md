# Counterfactual intervention card — cricket 3.0→7.0
**Prototype demonstration on official TRAIN only; TEST not read.** UEA Cricket official TRAIN internal 70/30 split, prototype only; official TEST not read. Cricket was not used in the BEACON-R/class-description series.
- Validation case 5 (official TRAIN index 18); true class: **3.0**
- Baseline prediction: **3.0** (p = 0.407); target: **7.0**
- Mask intervals: `[598,718)`
- Working donors [43, 42]: flip, flip
- Held-out donors [39, 44]: flip, flip
## Minimality
- remove bin 5: breaks
## Specificity
- wrong-class donor: both flip = False
- random same-size masks both flip: 0/10
## Admissibility and stability
- seam exceeds TRAIN q99: True
- out-of-range values: 0/2880
- noise flip fraction: 1.00
- delay flip: False
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** PASS; **minimality:** PASS; **wrong-class control:** PASS; **random masks:** PASS (0/10); **seam q99:** FAIL; **noise stability:** 1.00; **delay:** FAIL.
- **Verdict:** All core checks pass: transportable, specific, locally minimal and noise-stable on this validation case. Domain plausibility still requires expert review.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
