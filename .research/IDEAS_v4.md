# IDEAS_v4 — Dreamer / Inventor (26 Dec 2026)

Status: proposal only; new file; no other edit, no commit, no TEST/data read.

## 0. Bottom line

Criterion 1 is already met under pooled gate v2 (PTB-XL fold 10: 105/200 = 52.5%; CinC 2017: 103/200 = 51.5%; fold-9 val 55.5%). The binding gap is arithmetic: fold 10 issued 153/200 (0.765), transport 120/153 (0.784), specificity 138/153 (0.902). To clear 60% and criterion 2 at 80% we must raise **issued coverage** (the 47 no-working-interval cases), **transport** (~0.78), and add a **gate-blind score ranking pooled transport**. All five ideas are gate-blind: only donor/panel selection, mask ordering, splice alignment, or the issued set; never the 8 gate donors, W, or stored L3+ labels.

## 1. Top five

### Rank 1 — RESERVE-PANEL donor ladder (construction + selective score)
**Mechanism.** The donor bank `_donor_indices` is sorted by distance to query; wrapper uses `pool[:2]` as working and `pool[2:10]` as the 8 gate donors. The next `pool[10:18]` ("reserve", ≥2 records) are farther and never used. Compute at construction, per candidate mask, `reserve_flip(c,δ)` = flips on 8 reserve donors (gate-blind, disjoint from gate). Use it (a) to pick the issued card among the 25 audited masks instead of the gate-conditioned `ranked_cal`, (b) as the criterion-2 feature. Far-donor flips are a conservative proxy for transport; a card flipping ≥6/8 reserve donors should pass ≥4/8 nearer gate donors, and top-quartile ranking should concentrate L3+^pool.
**Why prior failures don't apply.** PV4/G0/G0-logistic used only pre-edit features and had no transport signal; H4/SC6 were circular via W. This is a donor-disjoint construction statistic, not a gate outcome; v3 Rank 2 (CV-transport) was never executed; v3 CC-CARD was killed. Not conformal.
**Exact change.** In `PooledTransportExplainer._audit_selected` add `reserve_ids = eligible[m:m+8]` (after pooled), `_eval_masks(x, reserve_windows, candidate_masks, target)`, store `reserve_flip_count`, `reserve_min_margin`. Add `BeaconConfig.selector="ranked_reserve"` (or override `_select_candidate`): key = `(reserve_flip_count, min_target_margin_working, -total_samples)`, no spec/seam/noise. In runner `_features`, add `reserve_flip_frac`; fixed logistic on `{reserve_flip_frac, reserve_min_margin, margin_top1_top2_before}`; unissued score = −inf.
**Falsifiable rule (TRAIN).** Fold-9 val + CinC TRAIN val (records 70–79) + MIT-BIH DS1 val: **GO** if top-25% L3+^pool precision ≥0.80 (or ≥+10 pp over margin baseline) with record-cluster bootstrap 95% CI lower >0.70 in ≥2 of 3 arms, and mean L3+^pool ≥0.60; **KILL** otherwise.
**Minimal experiment.** Add `artifacts/reserve_panel_train_2026_12_26/`: frozen `protocol.md`, `run_reserve_train.py` (fold-9 + CinC TRAIN + DS1 val only; assert no TEST path); ~1–2 CPU-h. **Prior:** 0.40 full pass, 0.55 GO. **Not novelty:** pre-edit refusal, W ranking, conformal/CRC.

### Rank 2 — WORKING-PANEL voting issuance
**Mechanism.** Issuance currently requires a single mask to flip exactly `pool[:2]` sequentially; 47/200 fold-10 cards fail here. Require the mask to flip ≥3 of 6 nearest target donors (≥2 records) instead. The candidate pool is larger, so flippable-but-hard cases issue; voting also removes donor-pair accidents, so transport should not fall.
**Why prior failures don't apply.** k=4 consensus was tested for *candidate selection among* working donors; issuance threshold and donor-pair fallback were never relaxed. v3 CC-CARD is unrelated.
**Exact change.** Add `BeaconConfig.working_panel: int = 2`, `working_vote_k: int = 2`; in `explain` (lines 775–792) evaluate masks on `working_windows[:working_panel]`, keep `flips.sum(1) >= working_vote_k`; pass panel as `working_donors`; wrapper pooled = `eligible[:8]` = `pool[6:14]` (still nearest after panel, ≥2 records). Seam/noise/delay loops already iterate `working_windows`; no gate change.
**Falsifiable rule.** Fold-9 val: **GO** if issued ≥0.88 and L3+^pool ≥0.60 and transport|issued ≥0.78 (not below baseline −0.02) and spec|issued ≥0.85; **KILL** otherwise. **Minimal experiment:** same runner, config-only (`working_panel=6, working_vote_k=3`), ~1 CPU-h. **Prior:** 0.35 full pass, 0.50 GO.

### Rank 3 — Donor-side phase alignment (splice offset search)
**Mechanism.** Query mask `[a,b)` takes the donor slice at the same `[a,b)`. Beat morphology in a donor can be offset by a few samples, so the splice injects a phase jump and the model reacts to the seam rather than class evidence. Choose one global shift `δ*∈{-4,-2,0,2,4}` per card maximizing mean working-donor target margin (tie 0), then use `δ*` for all working and gate splices. Mask stays a single contiguous query interval; operator is preserved.
**Why prior failures don't apply.** Motif/boundary/coalescing changed query mask geometry; donor-offset alignment was never tested; seam gate only affects L4+, not L3+^pool.
**Exact change.** Add `BeaconConfig.donor_shift_radius: int = 0`; in `_splice_intervals` accept `donor_shift` and clip donor slice; wrapper override `_eval_masks` applying the fixed `δ*` (selected on working donors only) to every donor. Store `donor_shift` in candidate dict.
**Falsifiable rule.** Fold-9 val/CinC val: **GO** if L3+^pool improves ≥+8 pp with paired cluster CI lower >0 and specificity|issued drops ≤3 pp; **KILL** otherwise. **Minimal experiment:** `run_phase_align_train.py`, ~1 CPU-h. **Prior:** 0.28 full pass, 0.45 GO.

### Rank 4 — NMS-margin candidate ordering (de-redundify the audited 25)
**Mechanism.** `candidate_selection="length_balanced"` round-robins length signatures but lets overlapping masks of neighboring lengths fill the 25-slot budget, so the audited pool can miss the class-discriminative region. Order `working_success` by descending `min_margin`, greedily skip any mask whose query overlap with an already kept mask ≥0.5, take 25. Gate-blind, uses only working margins; the selected card is still the gate-blind reserve selector or `ranked_reserve`.
**Why prior failures don't apply.** Length balance/coalescing did not suppress spatial redundancy; budget=25 is audited, not searched; no gate outcome involved.
**Exact change.** Add `candidate_selection="nms_margin"` in `explain` ordering block (lines 860–895) and `BeaconConfig.validate`.
**Falsifiable rule.** Fold-9 val: **GO** if L3+^pool +≥5 pp with CI lower >0 and min(mask length) not shorter than baseline by >20%; **KILL** otherwise. **Minimal experiment:** config-only. **Prior:** 0.22 full pass, 0.40 GO.

### Rank 5 — Issued-conditional criterion 2 (evaluation endpoint, new protocol only)
**Mechanism.** Criterion 2 selects top K=⌈0.25 n⌉ of *all* TEST cards, so unissued cards can enter top-25 and a −1.0 constant outranks issued logits (fold-10 flaw). Define a new pre-registered endpoint `crit2-issued`: top K'=⌈0.25·n_issued⌉ **issued** cards, all selected issued by construction; unissued score strictly −inf. Rank by a frozen gate-blind score (Ranks 1–4). Disclose it as a new endpoint, report original criterion 2 as secondary, never compare to burned splits.
**Why prior failures don't apply.** The paper recommended issued-only ranking (§7 item 3) but no protocol pre-registered it; fold-10 cannot be rescored. No gate is changed.
**Exact change.** In a future runner, `score(r) = −inf if not issued`; `scores` computed only for issued; `K' = ceil(0.25*sum(issued))`; policy artifact evaluated on issued only.
**Falsifiable rule.** On an unburned domain (none currently; needs Scout): **PASS** if crit1 unchanged and top K' issued precision ≥0.80 with cluster CI lower >0.70; **FAIL** otherwise. **Prior:** 0.45 that rank-1+2 scores clear this endpoint on a fresh domain; 0.20 under the original endpoint. **Not novelty:** changing the bar; must be labelled a separate endpoint.

## 2. Combined prior and recommendation

Combining Rank 1 + Rank 2 + Rank 5 on a fresh external domain: **P(full pass under pooled v2 + crit2-issued) ≈ 0.35; P(original crit2 at 80%) ≈ 0.20.** These are subjective priors, not evidence.

**One executable recommendation.** Authorize one TRAIN-only bundle `artifacts/reserve_panel_train_2026_12_26/`: freeze `protocol.md` (Rank 1 reserve selector/policy, Rank 2 panel `6/3`, Rank 4 `nms_margin`, Rank 3 `δ*` as secondary arm), run on PTB-XL fold-9 val, CinC TRAIN val, MIT-BIH DS1 val only (no TEST/aeon, assert guards), 3 CPU-h cap; GO only if Rank 1 or Rank 2 clears its rule in ≥2/3 arms; on GO, freeze the winning config and open a fresh unburned domain (Scout must supply one; none now) one-shot under pooled v2 + pre-registered crit2-issued. On KILL, stop and keep the current audit paper.
