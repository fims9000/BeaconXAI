# Counterfactual intervention card — japanese_vowels_eq 8→1
**Prototype demonstration on official TRAIN only; TEST not read.** JapaneseVowels_eq (equal-length variant shipped with aeon 1.5.0, derived from UEA JapaneseVowels) official TRAIN internal 70/30 split, prototype only; official TEST not read. Not used in the BEACON-R/class-description series.
- Validation case 9 (official TRAIN index 30); true class: **2**
- Baseline prediction: **8** (p = 0.227); target: **1**
- Mask intervals: `[22,25)`
- Working donors [15, 20]: flip, flip
- Held-out donors [10, 13]: flip, flip
## Minimality
- remove bin 9: breaks
## Specificity
- wrong-class donor: both flip = True
- random same-size masks both flip: 0/10
## Admissibility and stability
- seam exceeds TRAIN q99: True
- out-of-range values: 0/144
- noise flip fraction: 1.00
- delay flip: False
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** PASS; **minimality:** PASS; **wrong-class control:** FAIL; **random masks:** PASS (0/10); **seam q99:** FAIL; **noise stability:** 1.00; **delay:** FAIL.
- **Verdict:** Do not treat as a stable class rule without further evidence: wrong-class donor also flips.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
