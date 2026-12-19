#!/usr/bin/env python3
"""Render summary.md from the competitor_baselines report.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent


def pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def num(x, nd=1):
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def main() -> None:
    r = json.loads((DIR / "report.json").read_text())
    rows = r["rows"]
    summary = r["summary"]
    lines: list[str] = []
    lines += [
        "# Competitor baseline comparison summary (2026-12-19)",
        "",
        "Protocol: `artifacts/competitor_baselines_2026_12_19/protocol.md` "
        "(Amendment A1 corrects the existing Wafer reference seed metadata only). "
        "Literature review: `competitor_review.md`. Exploratory, official "
        "**TRAIN only**, `official_test_arrays_read: false`; all new files are "
        "under `artifacts/competitor_baselines_2026_12_19/`.",
        "",
        "## Scope and fairness setup",
        "",
        f"- Seeds: `{r['seeds']}`, 12 validation cases/split (60 pairs per "
        "dataset/model combination, 180 cases total), 5 methods = "
        f"{len(rows)} rows.",
        "- Datasets/models: ElectricDevices TRAIN (`T=96`, 7 classes) with "
        "`logreg_flat` and `mlp_flat`; Wafer TRAIN (`T=152`, 2 classes) with "
        "`logreg_flat`. Official TRAIN only, loader monkeypatched to reject "
        "any split other than `train`.",
        "- Splits: stratified 70/30 TRAIN -> tr/va; 70/30 of tr -> disjoint "
        "fit_idx (model) and donor_idx (BeaconExplainer donor bank, unseen by "
        "the model). Model val/donor accuracies match the existing "
        "model-agnostic TRAIN benchmark exactly for ElectricDevices "
        "(logreg val=0.5276, mlp val=0.6786).",
        "- Fixed target = second-highest predicted alternative (same as "
        "`BeaconExplainer.explain` default), identical for every method on a "
        "case; verified target mismatch count = 0 across 180 cases.",
        "- Hard cap = 5000 model input windows per case for every method, "
        "counting initial prediction, search, BEACON gates, and final "
        "`probs_after`. All 900 rows are within budget; maximum actual calls "
        f"= {max(x['model_calls'] for x in rows)}.",
        "- Shared verification: baselines are audited with the exact "
        "`BeaconExplainer._audit_selected` gates (2 working donors, 2 "
        "held-out target donors, wrong-class donors, N=100 calibrated "
        "random-interval controls, seam/range, 5 noise repeats, delay 10%) "
        "and the same level/failure/W derivation; all methods use BEACON's "
        "interval splice operator (`taper=2`).",
        "",
        "## Key results by dataset/model",
        "",
        "Columns: raw = method produced a working target flip (issued card); "
        "L3+ = issued + transport on held-out donors + calibrated specificity; "
        "L4+ = L3+ + minimal + seam/range + noise; L5+ = L4+ + delay. "
        "Calls are mean/max evaluated model windows per case; seconds are "
        "mean wall time per case.",
        "",
    ]
    for combo, methods in summary.items():
        lines += [
            f"### {combo}",
            "",
            "| Method | Raw/issued | L3+ | L4+ | L5+ | mean/max calls | mean s | "
            "median samples (issued) | median rel-L2 (issued) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, v in methods.items():
            s = v["summary"]
            c = s["cost"]
            sp = s["sparsity_all_issued"]
            pr = s["proximity_all_issued"]
            lines.append(
                f"| {m} | {s['raw_flip_count']}/{s['n_pairs']} | "
                f"{s['L3plus_count']}/{s['n_pairs']} ({pct(s['L3plus_rate'])}) | "
                f"{s['L4plus_count']}/{s['n_pairs']} ({pct(s['L4plus_rate'])}) | "
                f"{s['L5plus_count']}/{s['n_pairs']} | "
                f"{num(c['mean_model_calls'], 0)}/{c['max_model_calls']} | "
                f"{num(c['mean_seconds'], 3)} | "
                f"{num(sp['total_samples_median'], 1)} | "
                f"{num(pr['relative_l2_median'], 3)} |"
            )
        lines.append("")
        lines += [
            "Gate pass rates among issued cards (paired discordance vs "
            "`beacon_fixed` below):",
            "",
            "| Method | transport | specificity | seam | noise | delay | "
            "wrong-class any | mean random flip rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, v in methods.items():
            s = v["summary"]
            g = s["gate_pass_rates_issued"]
            lines.append(
                f"| {m} | {pct(g['transport_pass'])} | "
                f"{pct(g['specificity_calibrated'])} | {pct(g['seam_pass'])} | "
                f"{pct(g['noise_stable'])} | "
                f"{pct(g['delay_pass_unchanged'])} | "
                f"{pct(s['wrong_class_any_issued_rate'])} | "
                f"{num(s['random_flip_rate_issued_mean'], 3)} |"
            )
        lines.append("")
        lines += [
            "Paired comparison versus `beacon_fixed` on the same 60 pairs "
            "(discordant counts `beacon_only/method_only`):",
            "",
            "| Method | L3+ beacon/method | L3+ discordant | "
            "L4+ beacon/method | L4+ discordant | mean calls beacon/method |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m, v in methods.items():
            if m == "beacon_fixed":
                continue
            p = v["paired_vs_beacon"]
            lines.append(
                f"| {m} | {p['beacon_L3plus']}/{p['method_L3plus']} | "
                f"{p['discordant_L3plus_beacon_only']}/"
                f"{p['discordant_L3plus_method_only']} | "
                f"{p['beacon_L4plus']}/{p['method_L4plus']} | "
                f"{p['discordant_L4plus_beacon_only']}/"
                f"{p['discordant_L4plus_method_only']} | "
                f"{num(p['mean_calls_beacon'], 0)}/"
                f"{num(p['mean_calls_method'], 0)} |"
            )
        lines.append("")

    # pooled across all 180 pairs
    lines += [
        "## Pooled totals across all 180 pairs (3 dataset/model combinations)",
        "",
        "| Method | Raw flip | L3+ | L4+ | L5+ | max calls |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in r["methods"]:
        mrows = [x for x in rows if x["method"] == m]
        if not mrows:
            continue
        raw_c = sum(bool(x["raw_flip"]) for x in mrows)
        l3_c = sum(
            bool(
                x["issued"]
                and x["gates"].get("transport_pass", False)
                and x["gates"].get("specificity_calibrated", False)
            )
            for x in mrows
        )
        l4_c = sum(bool(x["strong_except_delay"]) for x in mrows)
        l5_c = sum(bool(x["strong_with_delay"]) for x in mrows)
        max_c = max(x["model_calls"] for x in mrows)
        lines.append(
            f"| {m} | {raw_c}/180 | {l3_c}/180 ({pct(l3_c/180)}) | "
            f"{l4_c}/180 ({pct(l4_c/180)}) | {l5_c}/180 | {max_c} |"
        )
    lines += [
        "",
        "## Selective W diagnostics (post-hoc for baselines)",
        "",
        "W is derived from the identical shared-audit candidate fields for "
        "every audited card; `beacon_fixed` and `random_geometry_matched` use "
        "W in selection, while NG/SHAP/LIME do not. W>=1 L4+ precision and "
        "coverage use the BEACON thresholds; Top25% selects k=15 of 60 by W "
        "(unissued W=-1). Full numbers are in `report.json`.",
        "",
        "| Combination | Method | AP(W,L3+) | AP(W,L4+) | W>=1 L4+ prec@cov | Top25% L4+ prec |",
        "|---|---|---:|---:|---|---:|",
    ]
    for combo, methods in summary.items():
        for m, v in methods.items():
            s = v["summary"]
            sel3 = s.get("selective_L3plus") or {}
            sel4 = s.get("selective_L4plus") or {}
            ap3 = sel3.get("average_precision")
            ap4 = sel4.get("average_precision")
            t1 = (sel4.get("thresholds") or {}).get("1.0") or {}
            top = sel4.get("top25_coverage") or {}
            if t1.get("precision") is not None:
                w1 = f"{num(t1['precision'], 3)} @ {pct(t1.get('coverage'))}"
            else:
                w1 = "n/a"
            lines.append(
                f"| {combo} | {m} | {num(ap3, 3)} | {num(ap4, 3)} | "
                f"{w1} | {num(top.get('precision'), 3)} |"
            )
    lines += [
        "",
        "## Existing all-target BEACON reference (context, not primary comparison)",
        "",
    ]
    for k, v in r["beacon_all_target_reference_existing"].items():
        lines.append(
            f"- `{k}`: source `{v['source_report']}`, source seeds "
            f"`{v['source_seeds']}`, same seeds as this run="
            f"`{v['same_seeds_as_this_run']}`; issued "
            f"{v['issued_count']}/{v['n_pairs']}, L3+ "
            f"{v['valid_portable_L3plus_count']}/{v['n_pairs']}, L4+ "
            f"{v['strong_except_delay_count']}/{v['n_pairs']}, L5+ "
            f"{v['strong_with_delay_count']}/{v['n_pairs']}, mean calls "
            f"{num(v['mean_model_calls'], 0)}. {v['note']}."
        )
    lines += [
        "",
        "## Honest negative result: random geometry-matched selection",
        "",
        "`random_geometry_matched` uses the identical BEACON mask grid, working "
        "donors, two-stage working-donor search, verification gates, and "
        "`ranked_cal` selector, but audits a uniformly random subset of up to "
        "25 working-success masks (subject to the 5000 budget) instead of "
        "BEACON's top-25 by minimum working-donor margin. It performs at least "
        "as well as `beacon_fixed` on verified L3+/L4+ in ElectricDevices "
        "(logreg 25 vs 20 L3+, 17 vs 16 L4+; mlp 29 vs 26 L3+, 24 vs 22 L4+) "
        "and is comparable on Wafer (28 vs 28 L3+, 24 vs 25 L4+, 10 vs 8 L5+), "
        "using similar actual calls (~2.7k-2.9k vs ~2.6k-2.7k mean). Paired "
        "discordance is mixed. Under this fixed-target protocol, BEACON's "
        "margin-based top-25 pre-ranking is not shown to beat random candidate "
        "selection once the same gates/selector are applied; the verified-card "
        "gain comes from the gate/audit pipeline, not demonstrably from margin "
        "ranking. This is an exploratory result on reused TRAIN splits, but it "
        "is a direct fairness ablation that the paper should disclose or fix "
        "(e.g., diversity-aware candidate auditing).",
        "",
        "## External baseline proxies: what raw validity hides",
        "",
        "- Native-Guide-style occlusion and SHAP/LIME donor splices achieve "
        "high raw flip/issued rates (NG 180/180, SHAP 176/180, LIME 148/180) "
        "with shorter raw intervals on ElectricDevices (median 6-9 samples vs "
        "16 for BEACON) and mixed intervals on Wafer (NG 16.5, SHAP 24, "
        "LIME 20 vs 20 for BEACON), and often lower proximity, but their cards "
        "are rarely portable: pooled L4+ is NG "
        "16/180 (8.9%), SHAP 18/180 (10.0%), LIME 1/180 (0.6%), versus BEACON "
        "fixed 63/180 (35.0%) and random matched 65/180 (36.1%). Pooled L3+ is "
        "BEACON 74/180 (41.1%), random matched 82/180 (45.6%), NG 60/180 "
        "(33.3%), SHAP 44/180 (24.4%), LIME 34/180 (18.9%).",
        "- The main gate failures for NG/SHAP/LIME are transport to held-out "
        "donors and noise stability (plus seam for LIME and wrong-class donors "
        "for SHAP on ElectricDevices). Raw validity alone would make these "
        "proxies look competitive; BEACON's L3+/L4+ gates expose fragility.",
        "- These are proxies, not official Native Guide/DiscoX/CoMTE/FastPACE "
        "implementations. All use BEACON's taper-2 splice operator and fixed "
        "target; proximity/sparsity numbers are therefore internal comparisons, "
        "not published-protocol numbers.",
        "",
        "## What is truly comparable / what remains hard to reproduce",
        "",
        "- **Directly comparable in this harness:** all five methods on the "
        "same fitted model instance, same validation windows, same donor bank "
        "unseen by the model, same fixed target, same hard 5000-window cap, "
        "same verification gates and same interval operator. In particular the "
        "`random_geometry_matched` ablation is a clean matched comparison of "
        "BEACON's candidate ranking under identical gates.",
        "- **Proxies only:** `native_guide_occlusion` (occlusion saliency instead "
        "of CAM/gradients; no DBA), `shap_interval_donor` (existing BEACON "
        "interval Shapley map with 512 calls), `lime_interval_donor` (raw "
        "tabular LIME with 256 samples, not LIMESegment segmentation).",
        "- **Hard to reproduce here:** official Native Guide (CAM/DBA, deep "
        "model weights), DiscoX (matrix profile/stumpy over concatenated "
        "target-class corpus), CoMTE (multivariate channel subset search; "
        "univariate datasets collapse it to whole-series NUN replacement), "
        "FastPACE/Multi-SpaCE (torch/TF, trained autoencoder IOS, population/"
        "planner settings requiring thousands of classifier calls; repo notes "
        "and `native_fastpace_meter.py` show `cf_max_plan_calls` is not a "
        "model-query count and earlier pinned-upstream pilots were adapted "
        "settings, not publication SOTA).",
        "",
        "## Limitations",
        "",
        "- Official TRAIN only; 5 split seeds reuse the same TRAIN pool, so "
        "results are exploratory and not confirmatory. No TEST arrays touched.",
        "- Primary target is fixed to the second-highest alternative; all-target "
        "BEACON (`explain_best_target`) is reported only as existing reference "
        "(ElectricDevices same seeds; Wafer reference has different seeds and "
        "is context-only).",
        "- Single-candidate audit for NG/SHAP/LIME baselines; random matched "
        "audits up to 25 candidates like BEACON. BEACON fixed also refuses "
        "when no interval flips both working donors; this is why its raw "
        "issued rate is lower than NG/SHAP.",
        "- Baselines use BEACON's taper-2 donor splice operator and fixed "
        "length/geometry conventions, not each competitor's native operator. "
        "LIME with 256 samples is budget-limited, not LIME's 5000-sample "
        "default; SHAP map has 12 segments and 512 calls.",
        "- Wall times are for this CPU/sklearn setup and not directly "
        "comparable to GPU/deep-model competitor runtimes.",
        "",
        "## Recommendation for the paper's main comparison",
        "",
        "1. **Do not claim superiority of BEACON's margin-ranked search over "
        "random geometry-matched candidate selection.** The matched ablation "
        "shows equal or slightly better verified rates for random selection "
        "under identical gates and budget. Reframe the contribution around "
        "(i) the verified card gate hierarchy (transport, calibrated "
        "specificity, seam/noise, delay), (ii) selective W coverage/precision, "
        "and (iii) all-target verified coverage at higher cost; or upgrade "
        "candidate ranking/auditing (e.g., diversify audited candidates across "
        "lengths/positions and include gate-aware pre-ranking) and rerun.",
        "2. **Use the equal-budget TRAIN harness as the main empirical table:** "
        "report raw validity separately from L3+/L4+/L5+, gate pass rates, "
        "sparsity/proximity, actual model calls and wall time for BEACON fixed, "
        "random geometry-matched, Native-Guide-style occlusion, SHAP interval, "
        "and LIME interval baselines. Highlight that raw-valid NG/SHAP/LIME "
        "cards mostly fail transport/noise specificity when audited, while "
        "explicitly labelling them as reproducible proxies rather than official "
        "implementations.",
        "3. **Keep official FastPACE/Multi-SpaCE/DiscoX out of a claimed "
        "SOTA win unless actually run with metered classifier queries.** Cite "
        "their access/budget assumptions and the repo's earlier FastPACE/"
        "MultiSubSpaCE pilot caveats; if possible, run one official competitor "
        "on a small TRAIN subset with exact online query metering and report "
        "it as a separate budget-unmatched or adapted-setting result.",
        "4. **Disclose the random-matched ablation and the fixed-target "
        "limitation in the paper**, and consider adding a diversity-preserving "
        "candidate audit or target-selection equal-budget comparison before "
        "confirmatory claims.",
        "",
    ]
    (DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {DIR / 'summary.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
