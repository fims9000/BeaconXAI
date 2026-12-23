#!/usr/bin/env python3
"""Write summary.md from report.json (no re-scoring, reads/writes only this dir)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / "report.json").read_text())


def f(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    return f"{x:.{nd}f}"


def ci(c):
    if not c:
        return "n/a"
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


SCORES = ["H4_decomp_T_W", "SC6_rankavg", "W_single", "PV4_rankavg",
          "V2_rankavg_mean", "V2_logistic_L4", "Random_geometry_matched"]
GC = ["H4_decomp_T_W", "SC6_rankavg", "W_single"]
GB = ["PV4_rankavg", "V2_rankavg_mean", "V2_logistic_L4"]
DOMAINS = ["blocks", "dev"]
MODES = ["loso", "wg"]

h1a = r["circularity_gap"]["decision_H1a"]
prim = h1a["primary"]
h1b = r["decision_summary"]["H1b"]
h1c = r["decision_summary"]["H1c"]
h1d = r["class_conditional"]["decision_H1d"]
p1 = r["circularity_gap"]["contrasts"]["blocks"]["loso"]["L3_precision"]["all"]["H4_decomp_T_W__minus__PV4_rankavg"]

L = []
L.append("# Gate-blind prospective triage audit — TRAIN-only summary (24 Dec 2026)\n")
L.append("Status: **exploratory, post-hoc-choice, TRAIN-only audit of already-saved artifacts**. "
         "`protocol.md` was written before scoring; `report.json` holds all per-unit/per-fold numbers; "
         "`analyze_prospective_triage_audit.py` is the deterministic runner (seed 20261224). "
         "**No TEST array was read (`official_test_arrays_read: false`), `aeon` was never imported, "
         "no dataset was loaded, no existing repository file was modified, no commit, no VERIFIED claim, "
         "no submission decision.** Only 42 clean TRAIN blocks (7 datasets, 60 cards each) and 24 saved "
         "TRAIN dev feature files (8 datasets) were scored. The dev suite overlaps in origin with some "
         "block datasets (MTW/Bone) and is not an independent external replication.\n")

L.append("## 1. Headline (all four pre-specified rules evaluated)\n")
L.append(f"1. **H1a circularity gap — NOT confirmed on the primary test.** Primary contrast "
         f"`H4_decomp_T_W − PV4_rankavg` in top-25% L3 precision on the 42 clean blocks (LOSO): "
         f"**Δ = {prim['mean_delta']:+.4f}** (unit-bootstrap 95% CI {ci(prim['unit_ci_95'])}; "
         f"dataset-cluster 95% CI {ci(prim['cluster_ci_95'])}; fraction of blocks with positive Δ = "
         f"{prim['frac_units_positive']:.2f}). The CI includes 0 and Δ < 0.10, so the rule rejects. "
         f"42-block WG: Δ = {h1a['consistency_checks']['blocks|wg']['mean_delta']:+.4f} "
         f"{ci(h1a['consistency_checks']['blocks|wg']['cluster_ci_95'])}. "
         f"Dev suite: LOSO **+0.106** {ci(h1a['consistency_checks']['dev|loso']['cluster_ci_95'])}, "
         f"WG **+0.112** {ci(h1a['consistency_checks']['dev|wg']['cluster_ci_95'])} — a dev-only gap, "
         f"not replicated on the 42 blocks. The family contrast (mean of H4/SC6/W minus mean of "
         f"PV4/V2_rankavg_mean/V2_logistic_L4) is small/inconsistent: 42b LOSO +0.024 "
         f"{ci(r['circularity_gap']['contrasts']['blocks']['loso']['L3_precision']['all']['FAMILY_GC_mean__minus__GB_mean']['cluster_ci_95'])}, "
         f"42b WG +0.023 {ci(r['circularity_gap']['contrasts']['blocks']['wg']['L3_precision']['all']['FAMILY_GC_mean__minus__GB_mean']['cluster_ci_95'])}, "
         f"dev LOSO −0.009 {ci(r['circularity_gap']['contrasts']['dev']['loso']['L3_precision']['all']['FAMILY_GC_mean__minus__GB_mean']['cluster_ci_95'])}, "
         f"dev WG −0.014 {ci(r['circularity_gap']['contrasts']['dev']['wg']['L3_precision']['all']['FAMILY_GC_mean__minus__GB_mean']['cluster_ci_95'])}; "
         f"`W_single` alone is much worse than PV4 on dev (−0.121/−0.107). "
         f"**L4+ secondary contrast is consistently positive** for H4−PV4: 42b +0.089 "
         f"{ci(r['circularity_gap']['contrasts']['blocks']['loso']['L4_precision']['all']['H4_decomp_T_W__minus__PV4_rankavg']['cluster_ci_95'])} LOSO / "
         f"+0.092 {ci(r['circularity_gap']['contrasts']['blocks']['wg']['L4_precision']['all']['H4_decomp_T_W__minus__PV4_rankavg']['cluster_ci_95'])} WG; "
         f"dev +0.184 / +0.185 (CIs exclude 0). The circularity signal is therefore concentrated in "
         f"L4+ (and dev L3+ for H4/SC6), not in 42-block L3+ selective precision.")
L.append(f"2. **H1b prospective feasibility — no viable gate-blind prospect.** No gate-blind score "
         f"(PV4, V2_rankavg_mean, V2_logistic_L4) reaches LODO L3 precision ≥ 0.80 at coverage ≥ 0.25 "
         f"on ≥ 6/8 dev datasets (primary all-eligible-files criterion; sleep has 0 eligible files so "
         f"the eligible dataset denominator is 7). Best gate-blind LODO: `V2_logistic_L4` passes "
         f"**15/24 files (15/22 eligible)** with mean LODO L3 precision **0.745**, but only **3/7** "
         f"eligible datasets pass all-eligible-files and **3/7** pass within-dataset both-mode. "
         f"PV4: 8/24 files, 1/7 datasets, mean L3 0.672; V2_rankavg_mean: 12/24 files, 1/7, 0.725. "
         f"Gate-conditioned reference also fails the same LODO criterion (H4 13/24 files, 1/7 datasets, "
         f"mean L3 0.719; SC6 14/24 files, 3/7, 0.732), so LODO transfer is weak across the board.")
L.append(f"3. **H1c split-CRC stress test — exchangeability + vacuity failure.** At α=0.20, no "
         f"score/mode/domain has realized risk ≤ α on ≥90% of held-out folds under the pre-specified "
         f"ratio rule `(E+1)/(S+1) ≤ α` (empty folds count as failures). The fraction of folds with "
         f"risk ≤ α is **0.03–0.21 on 42 blocks** and **0.03–0.43 on dev**; empty-fold fractions are "
         f"0.38–0.94 (blocks 0.63–0.94, dev 0.25–0.92); vacuous coverage (<25%) adds 0.02–0.17; among "
         f"non-empty folds the violation rate is **0.31–0.72** (blocks 0.44–0.61 non-random; dev "
         f"0.31–0.44 non-random; random 0.71–0.72 blocks / 0.64–0.67 dev). Pooled realized conditional risk at α=0.20 is "
         f"**0.20–0.31** for non-random scores on blocks (0.23–0.31) and dev (0.20–0.29), versus α=0.20. "
         f"The marginal-CRC reference (`(E+1)/(n+1) ≤ α`) buys coverage (~0.28 blocks, ~0.47–0.52 dev) "
         f"but violates conditional risk badly (violation rate 0.60–0.78; pooled risk 0.30–0.43), "
         f"showing the gap between controlling expected selected loss and conditional selective risk. "
         f"α=0.10 is more vacuous; α=0.30 still has fold risk≤α rates 0.06–0.27 (blocks) / 0.29–0.48 (dev) "
         f"and pooled risk 0.25–0.38 (above α on blocks, near α on dev).")
L.append(f"4. **H1d class-conditional risk–coverage — large disparities; Mondrian check is vacuous.** "
         f"At matched top-25% coverage, within-dataset max class precision gaps among classes with ≥10 "
         f"selected are large (LOSO: dev PV4 max 0.701, H4 0.646, V2_rankavg_mean 0.574, V2_logistic_L4 0.437, "
         f"random 0.804; 42 blocks PV4 max 0.400, H4 0.678, SC6 0.700, V2_rankavg_mean 0.576, "
         f"V2_logistic_L4 0.675, random 0.356). Example (dev, PV4, LOSO): Flood1 class 0 20 selected / precision 0.30 "
         f"vs class 1 40 / 0.82; Flood2 class 0 11 / 0.18 vs class 1 34 / 0.88; Flood3 class 0 8 / 0.38 "
         f"vs class 1 37 / 0.84; Bone classes 0/1/2: 3/0.00, 20/0.25, 7/0.43. "
         f"**Mechanical H1d rule fires in 2/6 dev cells** (PV4 WG gap 0.846→0.018; V2_rankavg_mean WG "
         f"0.705→0.257; coverage 26.1%/27.9%), but **substantively not feasible**: Mondrian calibration "
         f"at per-class n deselects whole classes (dev marginal zero-selected class-cell fraction 0.36–0.40 "
         f"vs Mondrian 0.52–0.56; e.g. PV4 WG Mondrian leaves Flood1/2/3 and AsphaltRegularity each with "
         f"only one active class selected). H1d substantive result: **not feasible at this n**.\n")

L.append("## 2. Score overview (within-dataset cross-fit, top-25% coverage)\n")
L.append("`pass` = L3 precision ≥ 0.80 and coverage ≥ 0.25. Dev per-file k = ceil(0.25n); blocks k=15. "
         "PV4/H4/SC6/V2 numbers reproduce `preverification_policy_v2_2026_12_23` exactly on the shared harness.\n")
L.append("| Score | Family | 42b both-mode pass (/42, elig /21) | 42b mean L3 LOSO/WG | Dev both-mode pass (/24, elig /22) | Dev mean L3 LOSO/WG | Dev mean L4 LOSO/WG |")
L.append("|---|---|---|---|---|---|---|")
for s in SCORES:
    b = r["score_summary"]["blocks"][s]["both_modes"]
    bl = r["score_summary"]["blocks"][s]["loso"]
    bw = r["score_summary"]["blocks"][s]["wg"]
    d = r["score_summary"]["dev"][s]["both_modes"]
    dl = r["score_summary"]["dev"][s]["loso"]
    dw = r["score_summary"]["dev"][s]["wg"]
    fam = "random" if s == "Random_geometry_matched" else ("GC" if s in GC else "GB")
    L.append(f"| {s} | {fam} | {b['pass_L3_both_count']}/42, {b['eligible_pass_L3_both_count']}/21 | "
             f"{f(bl['mean_L3_precision'])}/{f(bw['mean_L3_precision'])} | "
             f"{d['pass_L3_both_count']}/24, {d['eligible_pass_L3_both_count']}/22 | "
             f"{f(dl['mean_L3_precision'])}/{f(dw['mean_L3_precision'])} | "
             f"{f(dl['mean_L4_precision'])}/{f(dw['mean_L4_precision'])} |")
L.append("")

L.append("## 3. Circularity gap Δ at matched top-25% coverage (L3 precision unless noted)\n")
L.append("Paired per-unit difference (mean over units); 95% CI = dataset-cluster bootstrap (2000 draws). "
         "Positive = gate-conditioned score higher than comparator.\n")
L.append("| Domain | Mode | Contrast | Δ mean | cluster 95% CI | frac units >0 |")
L.append("|---|---|---|---|---|---|")
rows = [
    ("blocks", "loso", "H4_decomp_T_W__minus__PV4_rankavg", "L3_precision"),
    ("blocks", "wg", "H4_decomp_T_W__minus__PV4_rankavg", "L3_precision"),
    ("dev", "loso", "H4_decomp_T_W__minus__PV4_rankavg", "L3_precision"),
    ("dev", "wg", "H4_decomp_T_W__minus__PV4_rankavg", "L3_precision"),
    ("blocks", "loso", "SC6_rankavg__minus__PV4_rankavg", "L3_precision"),
    ("blocks", "loso", "W_single__minus__PV4_rankavg", "L3_precision"),
    ("blocks", "loso", "H4_decomp_T_W__minus__V2_rankavg_mean", "L3_precision"),
    ("blocks", "loso", "H4_decomp_T_W__minus__V2_logistic_L4", "L3_precision"),
    ("blocks", "loso", "FAMILY_GC_mean__minus__GB_mean", "L3_precision"),
    ("blocks", "wg", "FAMILY_GC_mean__minus__GB_mean", "L3_precision"),
    ("dev", "loso", "SC6_rankavg__minus__PV4_rankavg", "L3_precision"),
    ("dev", "loso", "W_single__minus__PV4_rankavg", "L3_precision"),
    ("dev", "loso", "H4_decomp_T_W__minus__V2_rankavg_mean", "L3_precision"),
    ("dev", "loso", "H4_decomp_T_W__minus__V2_logistic_L4", "L3_precision"),
    ("dev", "loso", "FAMILY_GC_mean__minus__GB_mean", "L3_precision"),
    ("dev", "wg", "FAMILY_GC_mean__minus__GB_mean", "L3_precision"),
    ("blocks", "loso", "H4_decomp_T_W__minus__PV4_rankavg", "L4_precision"),
    ("blocks", "wg", "H4_decomp_T_W__minus__PV4_rankavg", "L4_precision"),
    ("dev", "loso", "H4_decomp_T_W__minus__PV4_rankavg", "L4_precision"),
    ("dev", "wg", "H4_decomp_T_W__minus__PV4_rankavg", "L4_precision"),
    ("blocks", "loso", "H4_decomp_T_W__minus__random", "L3_precision"),
    ("blocks", "loso", "PV4_rankavg__minus__random", "L3_precision"),
    ("dev", "loso", "H4_decomp_T_W__minus__random", "L3_precision"),
    ("dev", "loso", "PV4_rankavg__minus__random", "L3_precision"),
]
for d, m, name, metric in rows:
    c = r["circularity_gap"]["contrasts"][d][m][metric]["all"][name]
    lab = name.replace("__minus__", " − ").replace("FAMILY_GC_mean", "mean(GC)").replace("GB_mean", "mean(GB)").replace("__random", " − random")
    if metric == "L4_precision":
        lab += " (L4+)"
    L.append(f"| {d} | {m} | {lab} | {c['mean_delta']:+.4f} | {ci(c['cluster_ci_95'])} | {c['frac_units_positive']:.2f} |")
L.append("")
L.append("H1a rule check: primary Δ ≥ 0.10 with paired 95% CI excluding 0 → **false** "
         f"(Δ={prim['mean_delta']:+.4f}, cluster CI {ci(prim['cluster_ci_95'])}; CI includes 0 = {h1a['primary_ci_includes_zero']}). "
         f"Dev L3+ gap is real on those files (Δ≈+0.11, CI excludes 0) but does not replicate on the 42 clean blocks; "
         "L4+ gap is positive on both domains/modes (secondary, not the pre-specified H1a endpoint).\n")

L.append("## 4. Leave-one-dataset-out (LODO) transfer\n")
L.append("Fit ECDF/logistic on pooled issued rows of the other datasets; top-k per held-out block/file. "
         "Dataset primary pass = all eligible files pass L3 (dev: 22 eligible files across 7 datasets with "
         "eligible files; sleep has no eligible file). The threshold in H1b is ≥6/8 datasets.\n")
L.append("| Score | Family | Dev LODO files pass (/24, elig /22) | Dev LODO mean L3/L4 | Primary datasets passed | Majority datasets passed | Within both-mode datasets passed | 42b LODO pass (/42, elig /21) | 42b LODO mean L3 |")
L.append("|---|---|---|---|---|---|---|---|---|")
for s in SCORES:
    v = h1b["per_score"][s]
    fam = "random" if s == "Random_geometry_matched" else ("GC" if s in GC else "GB")
    L.append(f"| {s} | {fam} | {v['dev_lodo_files_pass_L3']}/24, {v['dev_lodo_eligible_files_pass_L3']}/22 | "
             f"{f(v['dev_lodo_mean_L3_precision'])}/{f(v['dev_lodo_mean_L4_precision'])} | "
             f"{v['dev_lodo_n_datasets_primary_pass']}/{v['dev_lodo_n_datasets_with_eligible_units']} "
             f"({', '.join(v['dev_lodo_datasets_primary_pass']) or 'none'}) | "
             f"{v['dev_lodo_n_datasets_majority_pass']} | {v['dev_within_both_modes_n_datasets_all_eligible_pass']} | "
             f"{v['blocks_lodo_pass_count_all_blocks']}/42, {v['blocks_lodo_eligible_pass_count']}/21 | "
             f"{f(v['blocks_lodo_mean_L3_precision'])} |")
L.append("")
L.append(f"H1b conclusion: **{h1b['conclusion']}** (gate-blind viable scores: {h1b['gate_blind_viable_scores'] or 'none'}). "
         "Best gate-blind LODO file pass is V2_logistic_L4 (15/24) and best LODO mean L3 is 0.745, "
         "but dataset-level all-eligible-files pass is only 3/7 (Flood2, Flood3, MTW) and within-dataset "
         "both-mode is 3/7 — below the ≥6 threshold. Gate-conditioned H4/SC6 also fail (1/7 and 3/7).\n")

L.append("## 5. Split-CRC stress test (α = 0.10 / 0.20 / 0.30)\n")
L.append("Pre-specified ratio rule `(E+1)/(S+1) ≤ α` calibrated on inner-OOF outer-train issued rows; "
         "empty folds count as failures for the ≥90% criterion. Table below is **α = 0.20**; all α values are in `report.json`.\n")
L.append("| Domain | Mode | Score | Fold risk≤α (all folds) | Violation rate (non-empty) | Empty folds | Vacuous cov<25% | Mean fold cov | Pooled risk | Unit ok rate |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for d in DOMAINS:
    for m in MODES:
        for s in SCORES:
            v = r["crc"]["summaries"][d][s][m]["ratio"]["0.20"]
            L.append(f"| {d} | {m} | {s} | {f(v['fold_fraction_risk_le_alpha_all'])} | "
                     f"{f(v['fold_violation_rate_nonempty'])} | {f(v['fold_fraction_empty'])} | "
                     f"{f(v['fold_fraction_vacuous'])} | {f(v['mean_fold_coverage'])} | "
                     f"{f(v['pooled_risk'])} | {f(v['unit_ok_rate'])} |")
L.append("")
L.append("Condensed α=0.10 and α=0.30 (ratio rule), non-random key scores (full table in `report.json`):\n")
L.append("| α | Domain/mode | Score | Fold risk≤α | Violation (non-empty) | Empty | Mean cov | Pooled risk |")
L.append("|---|---|---|---|---|---|---|---|")
for alpha in ("0.10", "0.30"):
    for d, m in (("blocks", "loso"), ("blocks", "wg"), ("dev", "loso"), ("dev", "wg")):
        for s in ("H4_decomp_T_W", "PV4_rankavg", "V2_rankavg_mean", "V2_logistic_L4", "Random_geometry_matched"):
            v = r["crc"]["summaries"][d][s][m]["ratio"][alpha]
            L.append(f"| {alpha} | {d}/{m} | {s} | {f(v['fold_fraction_risk_le_alpha_all'])} | "
                     f"{f(v['fold_violation_rate_nonempty'])} | {f(v['fold_fraction_empty'])} | "
                     f"{f(v['mean_fold_coverage'])} | {f(v['pooled_risk'])} |")
L.append("")
L.append(f"H1c conclusion: **{h1c['conclusion']}** (supported keys: {h1c['supported_keys'] or 'none'}). "
         "The failure has two parts: (i) the ratio-corrected rule is largely **vacuous at this n** "
         "(most folds find no feasible threshold, coverage collapses), and (ii) whenever it does select, "
         "the nominal conditional-risk bound is violated on a large fraction of folds and in pooled risk. "
         "The exact marginal-CRC reference (E+1)/(n+1) preserves coverage but violates conditional risk "
         "on 60–78% of non-empty folds (pooled risk 0.30–0.43), confirming that non-exchangeability "
         "(shared seeds/windows/donors/datasets) plus conditional-vs-marginal mismatch break the guarantee.\n")

L.append("## 6. Class-conditional risk–coverage and Mondrian check\n")
L.append("Primary class = `true_class`; within each dataset at matched top-25% coverage, gap = max−min "
         "L3 precision across classes with ≥10 selected cards (classes with fewer selected are not eligible "
         "for the gap). Classes never pool across datasets.\n")
L.append("| Score | 42b LOSO mean/max gap (#ds) | 42b WG mean/max gap (#ds) | Dev LOSO mean/max gap (#ds) | Dev WG mean/max gap (#ds) |")
L.append("|---|---|---|---|---|")
for s in SCORES:
    cells = []
    for d in DOMAINS:
        for m in MODES:
            cc = r["class_conditional"]["results"][d][s][m]["0.25"]
            cells.append(f"{f(cc['mean_gap_feasible_datasets'])}/{f(cc['max_gap_feasible_datasets'])} ({cc['n_datasets_feasible_gap']})")
    L.append(f"| {s} | " + " | ".join(cells) + " |")
L.append("")
L.append("Per-class examples at q=0.25 (LOSO; selected / L3 precision):\n")
for d, s, dslist in (
    ("dev", "PV4_rankavg", ["flood_modeling1_disc", "flood_modeling2_disc", "flood_modeling3_disc", "bone_prob_age_group", "asphalt_regularity_uni"]),
    ("blocks", "PV4_rankavg", ["proximal_phalanx_tw", "semg_hand_subject_ch2", "middle_phalanx_outline_correct"]),
):
    cc = r["class_conditional"]["results"][d][s]["loso"]["0.25"]["per_dataset_class"]
    for ds in dslist:
        if ds not in cc:
            continue
        parts = []
        for c, v in cc[ds].items():
            parts.append(f"c{c}:{v['selected']}/{f(v['L3_precision'], 2)}")
        L.append(f"- {d} / {s} / {ds}: " + ", ".join(parts))
L.append("")
L.append("Secondary class variables at top-25% (predicted_class / target_class; full per-class tables and gaps in `report.json`) show similar disparity. Dev LOSO max dataset gaps for predicted_class: PV4 0.941, H4 0.756, V2_rankavg_mean 0.534, V2_logistic_L4 0.343; target_class: PV4 0.941, H4 0.756, V2_rankavg_mean 0.534, V2_logistic_L4 0.551. Per-unit (block/file) true_class gaps among classes with ≥5 selected (q=0.25, in `report.json`): dev PV4 LOSO feasible in 9/24 files (mean gap 0.286, max 0.732) vs V2_logistic_L4 5/24 (0.208/0.389); 42 blocks PV4 LOSO feasible in 18/42 blocks (mean 0.201, max 0.571), H4 19/42 (0.227/0.600).")
L.append("Risk–coverage grid q={0.10, 0.25, 0.50} is in `report.json` (`class_conditional.results`). "
         "Gap is larger at q=0.50 and not assessable at q=0.10 in most datasets because too few cards are "
         "selected per class (feasible-gap datasets collapse to 1 for dev PV4 LOSO at q=0.10).\n")
L.append("### Mondrian (per-class CRC) check at α=0.20 (dev)\n")
L.append("| Score | Mode | Marginal cov | Marginal max gap | Mondrian cov | Mondrian max gap | Gap reduction | Zero-selected class-cell fraction (marg → mond) | Mechanical rule | Substantive feasible |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for k, v in r["class_conditional"]["mondrian_alpha_0.20"].items():
    L.append(f"| {v['score']} | {v['mode']} | {f(v['marginal']['overall_coverage'])} | {f(v['marginal']['max_gap_feasible_datasets'])} | "
             f"{f(v['mondrian']['overall_coverage'])} | {f(v['mondrian']['max_gap_feasible_datasets'])} | "
             f"{f(v['max_gap_reduction_fraction'])} | {f(v['marginal']['zero_selected_class_fraction'])} → {f(v['mondrian']['zero_selected_class_fraction'])} | "
             f"{v['decision_supported']} | {v['substantive_feasible']} |")
L.append("")
L.append(f"H1d conclusion: **{h1d['conclusion']}** (mechanical supported: {h1d['supported_keys'] or 'none'}; "
         f"substantively supported: {h1d['substantively_supported_keys'] or 'none'}). Per-class n (~2–15) "
         "makes Mondrian thresholds either empty or class-selective: the nominal gap reduction in the two "
         "mechanical WG cells arises because minority classes receive zero selection, not because precision "
         "is equalized while retaining coverage. At this n a class-conditional guarantee is not feasible; "
         "the disparity itself is the reportable result.\n")

L.append("## 7. Decision summary (pre-specified rules)\n")
L.append("| Rule | Pre-specified decision rule | Outcome |")
L.append("|---|---|---|")
L.append(f"| H1a circularity | primary Δ(H4−PV4, L3, 42b, LOSO) ≥ 0.10 and paired 95% CI excludes 0 | **not confirmed** (Δ={prim['mean_delta']:+.4f}, CI includes 0); dev-only L3 gap +0.11; L4+ gap +0.089…+0.185 across domains |")
L.append(f"| H1b prospective feasibility | gate-blind LODO L3≥0.80@cov≥0.25 on ≥6/8 dev datasets in both modes | **{h1b['conclusion']}**; best gate-blind dataset pass 3/7 (V2_logistic_L4), file pass 15/24 |")
L.append(f"| H1c conformal | realized risk ≤ α on ≥90% of held-out folds at α=0.20 | **{h1c['conclusion']}**; fold risk≤α ≤0.43 (dev) / ≤0.21 (blocks), high vacuity + violations |")
L.append(f"| H1d class-conditional | gap reduced ≥50% without coverage <25% | **{h1d['conclusion']}**; 2/6 mechanical WG cells, 0/6 substantive due to class deselection |")
L.append("")

L.append("## 8. Caveats, limits, and what is NOT claimed\n")
for c in r["caveats"]:
    L.append(f"- {c}")
L.append("- The dev suite was read for context and is partly the same origin as the 42 blocks for MTW/Bone; "
         "both are TRAIN-only saved artifacts. This is a post-hoc audit, not a prospective trial.")
L.append("- Class labels are dataset-specific and small; class-conditional gaps are descriptive and partly "
         "driven by class base rates and small selected counts, not causal fairness estimates.")
L.append("- The CRC ratio rule and its +1 correction are a conservative pre-specified operationalisation; "
         "the exact CRC paper's monotone marginal-loss form is reported only as a secondary reference. "
         "Neither gives a valid guarantee here because rows are not exchangeable.")
L.append("- No claim of the form ‘first’, ‘nobody has studied’, or ‘verified’ is made. The audit is "
         "compatible with existing counterfactual-XAI selective-prediction literature and imports no "
         "unverified citations.\n")

L.append("## 9. Files and reproduction\n")
L.append("- `protocol.md` — pre-specified partition, scores, endpoints, decision rules (written before scoring).")
L.append("- `analyze_prospective_triage_audit.py` — deterministic read-only runner (seed 20261224; reads only "
         "saved `official_test_arrays_read: false` JSONs via `analyze_v3.load_clean_blocks` / the v2 dev list).")
L.append("- `report.json` — full per-unit metrics, fold CRC details, LODO, contrasts with bootstrap CIs, "
         "class-conditional tables, Mondrian checks, decision summary.")
L.append("- `summary.md` — this file; `run.log` — run output.")
L.append("- Runtime ~17 s on CPU; no `aeon`/dataset/TEST access; no existing file modified; no commit.")
L.append("")

(HERE / "summary.md").write_text("\n".join(L))
print("wrote summary.md", len(L), "lines")
