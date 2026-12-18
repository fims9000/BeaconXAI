# Counterfactual intervention card — japanese_vowels_eq 8→4
**Prototype demonstration on official TRAIN only; TEST not read.** JapaneseVowels_eq (equal-length variant shipped with aeon 1.5.0, derived from UEA JapaneseVowels) official TRAIN internal 70/30 split, prototype only; official TEST not read. Not used in the BEACON-R/class-description series.
- Validation case 9 (official TRAIN index 30); true class: **2**
- Baseline prediction: **8** (p = 0.227); target: **4**
- Mask intervals: `[22,25)`
- Working donors [74, 68]: flip, flip
- Held-out donors [75, 63]: flip, no
## Minimality
- remove bin 9: breaks
## Specificity
- wrong-class donor: both flip = False
- random same-size masks both flip: 0/10
## Admissibility and stability
- seam exceeds TRAIN q99: True
- out-of-range values: 0/144
- noise flip fraction: 1.00
- delay flip: True
## Expert takeaway
- **Working donors:** PASS; **held-out transport:** FAIL; **minimality:** PASS; **wrong-class control:** PASS; **random masks:** PASS (0/10); **seam q99:** FAIL; **noise stability:** 1.00; **delay:** PASS.
- **Verdict:** Do not treat as a stable class rule without further evidence: held-out transport failed.
- This is an audit artifact, not a causal claim or replacement for model prediction.
![Card overview](card_overview.png)
