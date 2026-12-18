# Counterfactual intervention card — Cricket 3.0→7.0
**Prototype demonstration on official TRAIN only; TEST not read.** Cricket was not used in BEACON-R/class-description series.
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
- Does the card pass working donors, held-out transport, specificity and stability? working: yes; heldout: PASS; random masks: 0/10; noise: 1.00; delay: FAIL.
- Use this card to decide whether the model's sensitivity is a credible, transportable cue or a fragile local artifact; do not treat the mask as causal unless domain inspection supports it.
![Card overview](card_overview.png)
