# Counterfactual intervention card — Cricket 1.0→9.0
**Prototype demonstration on official TRAIN only; TEST not read.** Cricket was not used in BEACON-R/class-description series.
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
- Does the card pass working donors, held-out transport, specificity and stability? working: yes; heldout: FAIL; random masks: 1/10; noise: 0.00; delay: FAIL.
- Use this card to decide whether the model's sensitivity is a credible, transportable cue or a fragile local artifact; do not treat the mask as causal unless domain inspection supports it.
![Card overview](card_overview.png)
