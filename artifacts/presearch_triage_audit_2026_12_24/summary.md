# Pre-search explainability triage ("Refuse Before You Search") — TRAIN-only audit summary (24 Dec 2026)

Deliverables in this directory: `protocol.md` (written before any G0 score was
computed; fixed 6-score family, comparators, metrics, LODO, cost and decision
rule), `analyze_presearch_triage.py` (deterministic read-only runner),
`report.json` (full per-unit/per-dataset/per-score results), `summary.md`
(this file), `run.log`. **No TEST was read, `aeon` was never imported, no
dataset was loaded, no existing file was modified, and no commit was made.**
Only saved TRAIN-only feature JSONs with `official_test_arrays_read: false`
(42 clean blocks + 24 dev files / 8 datasets) were used.

## 1. Headline answer

**Decision rule: NOT SUPPORTED — reject pre-search triage on these artifacts.**
No G0 pre-search score reaches L3 precision >= 0.80 at coverage >= 0.25 on
>= 6/8 dev datasets under LODO (strict combined with LOSO/WG: **0/8** for every
G0 score; looser LODO datasets pass is also 0/7 eligible datasets for every G0
score). Nor does any G0 score match PV4 precision within 5 pp while cutting mean
model calls per selected card by >= 40% (all G0 scores are **15.9–28.7 pp below
PV4** on dev LOSO/WG; selected-subset call cut vs PV4 is only **0.9–18.0%**,
not >=40%; the ~98.5% cut vs PV4's *full-search* cost is structural because
PV4 needs the full search to be computed, not evidence of cost-efficient
precision). Class-conditional thresholds fail to improve worst-class precision
on the 42-block LOSO audit for all six G0 scores.

Best G0 scores are weak and not clearly above random:
- `PS_logistic_G0_L3` (in-fold L2 logistic on six G0 features): best dev mean L3
  **0.522 LOSO / 0.549 WG**, L4 0.451/0.466, LODO mean L3 **0.603**, but only
  **3/24** dev files pass L3, **0/8** datasets pass, and 42-block mean L3 is
  **0.400** (below random 0.439). Dev paired difference vs PV4 = **−0.159**
  (unit bootstrap 95% CI [−0.246, −0.080]; dataset-cluster [−0.277, −0.039]).
- `PS_single_p_target_before` (`p_target_before` sign −): dev mean L3 **0.459**,
  4/24 dev files pass (0/8 datasets), 42-block mean L3 **0.490** (6/42 both-mode
  pass, 4/21 eligible), but dev is **below random** (0.520): −0.061, unit CI
  [−0.155, +0.025]. It is strongly dataset-dependent: high on MTW/Asphalt
  (0.80–0.90 on several files) but near chance on Flood (0.00–0.47).
- Other rank averages (`PS_rankavg_core`, `PS_rankavg_target`,
  `PS_rankavg_all6`, `PS_rankavg_confidence`): dev mean L3 **0.394–0.443**,
  1–2/24 dev files pass, 0/8 datasets; 42-block mean L3 0.452–0.492. All are
  below PV4 by 7.8–28.7 pp (all paired unit and dataset-cluster CIs exclude 0
  on dev except none; on blocks all CIs also exclude 0) and are at or below
  random on dev.

## 2. All pre-specified scores and comparators (fixed k=15 blocks; k=ceil(0.25n) dev)

Pass = L3 precision >= 0.80 and coverage >= 0.25; "both" = pass in LOSO and WG.
Dev has 22 eligible files / 7 eligible datasets (Sleep has no eligible file).

| Score | 42b both (elig/21) | 42b mean L3 L/WG | Dev both (elig/22) | Dev mean L3 L/WG | Dev mean L4 L/WG | Dev LODO pass (elig/22) | Dev LODO mean L3/L4 | Dev LODO datasets lodo/both/strict (/8) |
|---|---|---|---|---|---|---|---|---|
| PS_rankavg_core | 3 (1) | 0.452/0.452 | 1 (1) | 0.412/0.414 | 0.344/0.360 | 2 (2) | 0.403/0.340 | 0/0/0 |
| PS_rankavg_target | 6 (4) | 0.492/0.484 | 2 (2) | 0.443/0.445 | 0.390/0.408 | 2 (2) | 0.436/0.377 | 0/0/0 |
| PS_rankavg_all6 | 3 (1) | 0.459/0.452 | 1 (1) | 0.430/0.432 | 0.366/0.382 | 2 (2) | 0.408/0.349 | 0/0/0 |
| PS_rankavg_confidence | 3 (1) | 0.452/0.438 | 1 (1) | 0.394/0.399 | 0.326/0.344 | 2 (2) | 0.388/0.323 | 0/0/0 |
| PS_single_p_target_before | 6 (4) | 0.490/0.490 | 4 (4) | 0.459/0.459 | 0.391/0.391 | 4 (4) | 0.459/0.391 | 0/0/0 |
| PS_logistic_G0_L3 | 1 (1) | 0.400/0.400 | 3 (3) | 0.522/0.549 | 0.451/0.466 | 3 (3) | 0.603/0.518 | 0/0/0 |
| *PV4 (post-search)* | 12 (12) | 0.570/0.559 | 9 (9) | 0.681/0.667 | 0.575/0.566 | 8 (8) | 0.672/0.567 | 1/1/1 |
| *H4 (gate ceiling)* | 14 (12) | 0.567/0.570 | 14 (14) | 0.787/0.779 | 0.759/0.751 | 13 (13) | 0.719/0.694 | 1/2/1 |
| *SC6 (gate ceiling)* | 8 (8) | 0.510/0.505 | 15 (15) | 0.762/0.753 | 0.698/0.692 | 14 (14) | 0.732/0.657 | 3/3/3 |
| *W_single* | 9 (6) | 0.575/0.575 | 4 (4) | 0.560/0.560 | 0.541/0.541 | 4 (4) | 0.560/0.541 | 0/0/0 |
| *Random matched* | 0 (0) | 0.439/0.439 | 0 (0) | 0.520/0.520 | 0.443/0.443 | 1.4 (1.4) | 0.520/0.443 | n/a |

Pooled dev L3 precision with Wilson 95% CI (LOSO): best G0
`PS_logistic_G0_L3` 0.563 [0.515, 0.610]; `PS_single_p_target_before` 0.492
[0.444, 0.539]; PV4 0.708 [0.663, 0.749]; H4 0.805 [0.765, 0.840]. Block pooled
LOSO: G0 0.452–0.492; PV4 0.570 [0.531, 0.608]; random 0.439 [0.401, 0.478].

Paired dev LOSO differences vs PV4 (unit bootstrap / dataset-cluster bootstrap
95% CIs): all six G0 scores negative, mean −0.159 to −0.287, both CIs exclude 0
(e.g. PS_single −0.223 [−0.342, −0.117] / [−0.388, −0.061]; PS_logistic −0.159
[−0.246, −0.080] / [−0.277, −0.039]). On 42 blocks: G0−PV4 −0.078 to −0.170,
all CIs exclude 0. Vs random on dev: G0 differences −0.126 to +0.002; only
PS_logistic is ~flat (+0.002, unit CI [−0.074, +0.073]); other G0 scores are
negative; on blocks G0 vs random +0.013 to +0.053 (only PS_rankavg_target and
PS_single unit CI above 0; dataset-cluster CIs include 0).

## 3. Cost accounting (pre-search refusal)

Using stored per-row `model_calls` (all rows; no score uses them as features).
At matched top-25% coverage, mean calls per selected (accepted) card, dev LOSO:
- G0 scores: **14,365–17,519** calls/card (mean selected calls 14.4k–17.5k);
  calls per L3+ card **33.6k–47.7k**; avoided fraction of total calls **0.715–0.786**.
- PV4: 17,513 calls/card; 31,586 calls per L3+ card; avoided fraction 0.714.
- H4 17,417; SC6 17,974; W 16,481; Random 16,655 calls/card.
Thus a pre-search G0 triage would avoid ~71–79% of total calls if it skipped the
unselected 75%, but at matched k it cuts calls per selected card vs PV4 by only
**0.9–18.0%** (PS_single 13.0%, best core 17.8%, PS_logistic 0.9%) — below the
pre-specified 40% bar — while losing 16–29 pp L3 precision vs PV4. Calls per
L3+ card are generally *worse* than PV4/H4/SC6/W because hit rate is lower.
On 42 blocks: G0 selected-subset call cut vs PV4 is 4.6–13.4% (all <40%); mean
selected calls 12,372–13,586 vs PV4 14,300; G0 calls per L3 card 43.2k–48.3k vs
PV4 46.9k (some G0 have similar or slightly lower calls per L3 only because
they select cheaper cards, not because they preserve precision).

## 4. LODO transfer

All G0 scores fail dataset-level LODO: **0/8 dev datasets** pass all eligible
files (0/7 datasets with eligible files) under LODO alone, and 0/8 under strict
combined LODO + within LOSO/WG. Best G0 file-level LODO pass is 4/24 (PS_single;
4/22 eligible) and best LODO mean L3 is 0.603 (PS_logistic_G0_L3), but for
example PS_logistic passes only 0–3 eligible files per dataset (Flood1/2,
Asphalt, Bone, MTW: 0–1; Flood3: 2/3). For comparison, PV4 passes LODO all
eligible files in 1/8 datasets (MTW; 8/24 files) and SC6 in 3/8 (Flood2, Flood3,
MTW; 14/24 files). On 42 blocks, G0 LODO pass is 3–7/42 blocks (1–5/21 eligible),
0/7 datasets for all G0; PV4 12/42 (12/21; 2/7 datasets), H4 11/42 (11/21; 1/7),
SC6 8/42 (8/21; 1/7). No G0 score is viable under LODO shift.

## 5. Class-conditional risks and caveats

Per-dataset true-class tables (at matched top-25%) show large class gaps for
G0 and comparators alike, with tiny per-class n (often 2–15 selected; labels
are dataset-specific and never pooled). Examples at dev LOSO true-class gaps
(classes with >=10 selected): PS_single 0.04 (AsphaltPavement), 0.43
(AsphaltRegularity), 0.13 (Bone), 0.65 (Flood1), 0.58 (MTW); PV4 gaps 0.03,
0.52, 0.70, 0.10 on the same datasets. Per-class Wilson CIs are wide (see
`report.json`).

Class-conditional equal-quota thresholds (top 25% within each `true_class`
per unit, in-fold OOF scores) keep mean coverage ~0.268–0.276, but do **not**
robustly improve worst-class precision: 42-block LOSO worst-class mean
(marginal -> class-conditional): PS_core 0.410->0.404, PS_target 0.450->0.410,
PS_all6 0.412->0.405, PS_conf 0.404->0.399, PS_single 0.450->0.391,
PS_logistic 0.357->0.287 (improved in only 12–14/42 units); on dev LOSO changes
are mixed/slightly positive for PS_single (0.306->0.330, 11/24 units) but
negative for PS_logistic (0.462->0.253). The pre-specified class-conditional
check fails on the 42-block audit for all six scores; no class-conditional
threshold is supported.

## 6. Decision summary (fixed rule)

| Rule | Result |
|---|---|
| (A) LODO L3>=0.80@cov>=0.25 on >=6/8 dev datasets in both LOSO/WG | **false for all six G0 scores** (strict 0/8; loose 0/8). |
| (B) PV4 precision within 5 pp AND mean model-call cut >=40% vs PV4 | **false for all six** (precision −15.9 to −28.7 pp on dev; selected-subset call cut 0.9–18.0%). |
| Class-conditional threshold check | fails 42-block LOSO worst-class test for all six; no robust improvement. |
| Overall | **REJECT** pre-search G0 triage on these saved TRAIN-only artifacts. |

## 7. Limits and caveats

- Exploratory post-hoc score/sign choice informed by saved TRAIN diagnostics
  (`feature_diagnostics.json`), not a blind or confirmatory design.
- Residual target-selection provenance: saved rows came from
  `explain_best_target(selection="working")`; "pre-search" means feature-level
  G0 observability only, not independence from target selection.
- `model_calls` are saved-artifact costs, not a prospective re-run; "avoided"
  assumes skipped cards cost zero and that pre-search features are available
  before search. Post-search comparators cannot actually avoid search cost.
- Small n: 60 cards/block (~40–50 issued), 24 dev files from 8 datasets (several
  related/sibling datasets), tiny per-class counts; discrete pass events at
  k=15/23/30; dev overlaps in origin with some blocks; non-exchangeable rows.
- Only TRAIN-only artifacts were touched; no TEST, no submission or authorship
  decision, and no `VERIFIED` claim is made. This is an honest negative result
  about pre-search G0 triage on these data, not a proof about other feature
  sets or regenerated prospective cards.
