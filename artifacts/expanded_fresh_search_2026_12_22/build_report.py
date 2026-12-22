#!/usr/bin/env python3
"""Build consolidated report.json and summary.md for 22 Dec 2026 search."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

VERDICTS = {
    "power_cons__logreg_flat__mixed_b25__length_balanced": {
        "rank": 1,
        "verdict": "primary_clean_one_shot_TEST_candidate",
        "justifies_clean_test": True,
        "reason": (
            "Strongest TRAIN development block: L3+ 44/60 (73.3%), L4+ 43/60 "
            "(71.7%), L5+ 15/60 (25.0%), high validation/donor accuracy, tiny "
            "runtime; pre-specified gate passes via top-25% W (14/15=93.3%, "
            "4/5 seeds >=80%, both classes) and SC-core LOSO top-25% L3+ is "
            "12/15=80.0% (5/5 seeds >=2/3, 2/5 >=80%). Caveats: 180 TRAIN "
            "windows reused across seeds (41 unique validation windows); "
            "SC-core window-grouped cross-fit drops to 10/15=66.7%; W includes "
            "working-gate proxies. Freeze selective policy before any clean TEST."
        ),
    },
    "power_cons__mlp_flat__mixed_b25__length_balanced": {
        "rank": 2,
        "verdict": "secondary_clean_TEST_model_candidate",
        "justifies_clean_test": True,
        "reason": (
            "Same untouched PowerCons dataset, mlp_flat: L3+ 28/60 (46.7%), "
            "L4+ 26/60 (43.3%), L5+ 13/60 (21.7%); SC-core LOSO top-25% L3+ "
            "13/15=86.7% (3/5 seeds >=80%, both classes) and SC-full LOSO and "
            "window-grouped 13/15=86.7%; passes pre-specified cross-fit gate. "
            "Val accuracy lower (0.759) and L3+ rate lower than logreg, so "
            "secondary/backup model in any clean PowerCons TEST."
        ),
    },
    "middle_phalanx_tw__logreg_flat__mixed_b25__length_balanced": {
        "rank": 3,
        "verdict": "conditional_backup_L3_only",
        "justifies_clean_test": False,
        "reason": (
            "L3+ 24/60 (40.0%) and strong SC-core/SC-full cross-fit selective "
            "precision (LOSO 86.7%/93.3%, window-grouped 86.7%/100%), but "
            "L4+ only 1/60 (1.7%) and L5+ 0; screen logreg was NOT advanced "
            "(top-25% screen 0/3), so this is a post-screen surprise on a "
            "bone-age family related to burned positive MPAG, with 35/60 cards "
            "from the largest class. Not recommended as next clean TEST without "
            "a fresh targeted confirmation with an L4+/strong-card criterion."
        ),
    },
    "worms_two_class__logreg_flat__mixed_b25__length_balanced": {
        "rank": 4,
        "verdict": "fail_dev_gate_L3_only",
        "justifies_clean_test": False,
        "reason": (
            "L3+ 26/60 (43.3%) but L4+ only 1/60 (1.7%) and L5+ 1; SC-core "
            "top-25% LOSO 11/15=73.3% (2/5 seeds >=80%), window-grouped "
            "10/15=66.7%, W=1 33.3% @20%; gate fails. Class selection is "
            "extremely skewed (55/60 cards class 0) and low validation/donor "
            "accuracy; seam_failed dominates."
        ),
    },
    "middle_phalanx_tw__mlp_flat__mixed_b25__length_balanced": {
        "rank": 5,
        "verdict": "screen_hit_fail_dev",
        "justifies_clean_test": False,
        "reason": (
            "Promising 1-seed screen (L3+ 4/12, top-25% 3/3) did not confirm: "
            "5-seed L3+ 17/60 (28.3% <30% gate), L4+ 4/60 (6.7%), SC-core "
            "top-25% 10/15=66.7%; fails gate."
        ),
    },
    "worms_two_class__mlp_flat__mixed_b25__length_balanced": {
        "rank": 6,
        "verdict": "screen_hit_fail_dev",
        "justifies_clean_test": False,
        "reason": (
            "Promising 1-seed screen did not confirm: 5-seed L3+ 16/60 "
            "(26.7% <30% gate), L4+ 0/60, SC-core top-25% 6/15=40.0%; fails gate."
        ),
    },
    "haptics__logreg_flat__mixed_b25__length_balanced": {
        "rank": 7, "verdict": "screen_only_not_advanced",
        "justifies_clean_test": False,
        "reason": "Screen L3+/L4+ 2/12 each; low accuracy and selective precision; not advanced.",
    },
    "haptics__mlp_flat__mixed_b25__length_balanced": {
        "rank": 8, "verdict": "screen_only_not_advanced",
        "justifies_clean_test": False,
        "reason": "Screen L3+ 2/12, L4+ 1/12; not advanced.",
    },
    "distal_phalanx_tw__logreg_flat__mixed_b25__length_balanced": {
        "rank": 9, "verdict": "screen_only_not_advanced",
        "justifies_clean_test": False,
        "reason": "Screen L3+ 2/12, L4+ 1/12; not advanced.",
    },
    "distal_phalanx_tw__mlp_flat__mixed_b25__length_balanced": {
        "rank": 10, "verdict": "screen_only_not_advanced",
        "justifies_clean_test": False,
        "reason": "Screen L3+ 2/12, L4+ 0/12; not advanced.",
    },
}


def _sel_dev(b: dict[str, Any]) -> dict[str, Any]:
    def pack_top(m: dict[str, Any], with_classes: bool = True) -> dict[str, Any]:
        out = {
            "hits": m["hits"], "k": m["k"],
            "precision": m["precision"],
            "precision_wilson_95": m["precision_wilson_95"],
            "coverage": m["coverage"],
            "n_seeds_ge_0_80": m["n_seeds_ge_0_80"],
            "n_seeds_ge_2of3": m.get("n_seeds_ge_2of3"),
            "per_seed_precision": {
                k: v["precision"] for k, v in m["per_seed"].items()
            },
        }
        if with_classes:
            out["hits_by_true_class"] = m.get("hits_by_true_class")
            out["n_true_classes_with_hits"] = m.get("n_true_classes_with_hits")
        return out

    def pack_thr(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "hits": m["hits"], "selected": m["selected"],
            "coverage": m["coverage"], "precision": m["precision"],
            "precision_wilson_95": m["precision_wilson_95"],
            "per_seed_precision": {
                k: v["precision"] for k, v in m["per_seed"].items()
            },
            "hits_by_true_class": m.get("hits_by_true_class"),
        }

    return {
        "W1_L3": pack_thr(b["w_thresholds"]["L3"]["1.00"]),
        "W1_L4": pack_thr(b["w_thresholds"]["L4"]["1.00"]),
        "top25_W_L3": pack_top(b["simple_scores"]["W"]["L3"]["top25_seed_stratified"]),
        "top25_W_L4": pack_top(b["simple_scores"]["W"]["L4"]["top25_seed_stratified"]),
        "SC_core_LOSO_L3": pack_top(b["crossfit"]["SC_core"]["L3"]["top25_seed_stratified"]),
        "SC_core_LOSO_L4": pack_top(b["crossfit"]["SC_core"]["L4"]["top25_seed_stratified"]),
        "SC_full_LOSO_L3": pack_top(b["crossfit"]["SC_full"]["L3"]["top25_seed_stratified"]),
        "SC_core_WG_L3": pack_top(b["crossfit_window_grouped"]["SC_core"]["L3"]["top25_seed_stratified"]),
        "SC_core_WG_L4": pack_top(b["crossfit_window_grouped"]["SC_core"]["L4"]["top25_seed_stratified"]),
        "SC_full_WG_L3": pack_top(b["crossfit_window_grouped"]["SC_full"]["L3"]["top25_seed_stratified"]),
        "gate_checks": b["gate_checks"],
        "any_gate_pass": b["any_gate_pass"],
    }


def _sel_screen(s: dict[str, Any]) -> dict[str, Any]:
    def pack(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "hits": m["hits"], "k": m["k"] if "k" in m else m["selected"],
            "precision": m["precision"], "coverage": m["coverage"],
            "precision_wilson_95": m["precision_wilson_95"],
        }
    return {
        "W1_L3": {**pack(s["selective"]["L3"]["thresholds"]["1.00"]),
                  "selected": s["selective"]["L3"]["thresholds"]["1.00"]["selected"]},
        "W1_L4": {**pack(s["selective"]["L4"]["thresholds"]["1.00"]),
                  "selected": s["selective"]["L4"]["thresholds"]["1.00"]["selected"]},
        "top25_W_L3": pack(s["selective"]["L3"]["top25_working_confidence"]),
        "top25_W_L4": pack(s["selective"]["L4"]["top25_working_confidence"]),
    }


def main() -> None:
    meta = json.loads((HERE / "metadata_unburned.json").read_text())
    guard = json.loads((HERE / "loader_guard_self_test.json").read_text())
    screen = json.loads((HERE / "screen_report.json").read_text())
    dev = json.loads((HERE / "dev_report.json").read_text())

    cand_by_name = {c["dataset"]: c for c in meta["candidates"]}
    unburned_by_key = {}
    for c in meta["candidates"]:
        key = c["dataset"].lower()
        # map to dataset keys in reports
        key_map = {
            "Haptics": "haptics", "PowerCons": "power_cons",
            "WormsTwoClass": "worms_two_class",
            "MiddlePhalanxTW": "middle_phalanx_tw",
            "DistalPhalanxTW": "distal_phalanx_tw",
        }
        unburned_by_key[key_map[c["dataset"]]] = {
            "dataset": c["dataset"],
            "zero_pre_existing_repo_mentions": c["mention_file_count"] == 0,
            "mention_file_count": c["mention_file_count"],
            "in_burned_tests_md": c["in_burned_tests_md"],
            "metadata_filters": {
                "TrainSize": c["TrainSize"],
                "TestSize": c["TestSize"],
                "TestPerClass": c["TestPerClass"],
                "Length": c["Length"],
                "NumberClasses": c["NumberClasses"],
                "Channels": c["Channels"],
                "Type": c["Type"],
            },
        }

    screen_blocks = screen["blocks"]
    dev_blocks = dev["blocks"]
    all_keys = sorted(screen_blocks.keys())
    ranked = []
    for key in all_keys:
        s = screen_blocks[key]
        v = VERDICTS.get(key, {
            "rank": 99, "verdict": "unranked",
            "justifies_clean_test": False, "reason": "no verdict mapping",
        })
        d = dev_blocks.get(key)
        rec: dict[str, Any] = {
            "rank": v["rank"],
            "block_key": key,
            "dataset_key": s["dataset"],
            "aeon_name": s["aeon_name"],
            "model": s["model"],
            "config_name": s["config_name"],
            "candidate_selection": s["candidate_selection"],
            "target_selection": s["target_selection"],
            "unburned_check": unburned_by_key.get(s["dataset"]),
            "screen_1seed": {
                "n": s["n_pairs"], "issued": s["issued_count"],
                "L3": s["L3_count"], "L3_rate": s["L3_rate"],
                "L4": s["L4_count"], "L4_rate": s["L4_rate"],
                "L5": s["L5_count"], "L5_rate": s["L5_rate"],
                "val_accuracy": s["model_accuracy"]["val_accuracy_mean"],
                "donor_accuracy": s["model_accuracy"]["donor_accuracy_mean"],
                "mean_model_calls": s["mean_model_calls"],
                "mean_seconds_per_card": s["mean_seconds_per_card"],
                "wall_seconds": s["wall_seconds"],
                "selective": _sel_screen(s),
                "promising": s["decision"]["any_promising"],
                "near_miss": s["decision"]["any_near_miss"],
            },
            "dev_5seed": None,
            "verdict": v["verdict"],
            "justifies_clean_one_shot_TEST": v["justifies_clean_test"],
            "verdict_reason": v["reason"],
        }
        if d is not None:
            rec["dev_5seed"] = {
                "n": d["n_pairs"],
                "n_unique_train_windows": d["n_unique_train_windows"],
                "issued": d["issued_count"], "issued_rate": d["issued_rate"],
                "L3": d["L3_count"], "L3_rate": d["L3_rate"],
                "L3_wilson_95": d["L3_wilson_95"],
                "L4": d["L4_count"], "L4_rate": d["L4_rate"],
                "L4_wilson_95": d["L4_wilson_95"],
                "L5": d["L5_count"], "L5_rate": d["L5_rate"],
                "level_distribution": d["level_distribution"],
                "failure_reason_counts": d["failure_reason_counts"],
                "per_class": d["per_class"],
                "val_accuracy": d["model_accuracy"]["val_accuracy_mean"],
                "donor_accuracy": d["model_accuracy"]["donor_accuracy_mean"],
                "mean_model_calls": d["mean_model_calls"],
                "mean_seconds_per_card": d["mean_seconds_per_card"],
                "wall_seconds": d["wall_seconds"],
                "selective": _sel_dev(d),
            }
        ranked.append(rec)

    ranked.sort(key=lambda r: r["rank"])
    report = {
        "status": "complete_exploratory_train_only",
        "date": "2026-12-22",
        "protocol": "artifacts/expanded_fresh_search_2026_12_22/protocol.md",
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "target_selection": "working",
        "candidate_selection": "length_balanced",
        "models": ["logreg_flat", "mlp_flat"],
        "config": "mixed_b25",
        "budget": 25, "n_random": 100, "specificity_threshold": 0.10,
        "screen_seed": 20262101,
        "dev_seeds": [20262101, 20262102, 20262103, 20262104, 20262105],
        "guard_self_test": guard,
        "metadata_unburned": {
            "funnel": meta["funnel"],
            "filter": meta["filter"],
            "candidate_selection_note": meta["candidate_selection_note"],
            "repo_scan": meta["repo_scan"],
            "burned_tests_md_rows": meta["burned_tests_md_rows"],
            "reports_with_official_test_arrays_read_true": meta["reports_with_official_test_arrays_read_true"],
            "candidate_mentions_in_official_test_reports": meta["candidate_mentions_in_official_test_reports"],
            "candidates": meta["candidates"],
            "reports": {
                "metadata_unburned": "artifacts/expanded_fresh_search_2026_12_22/metadata_unburned.json",
                "screen_report": "artifacts/expanded_fresh_search_2026_12_22/screen_report.json",
                "dev_report": "artifacts/expanded_fresh_search_2026_12_22/dev_report.json",
            },
        },
        "ranked_candidates": ranked,
        "overall_verdict": {
            "any_justifies_clean_one_shot_TEST": True,
            "primary_candidate": "PowerCons / logreg_flat / mixed_b25 / length_balanced / working",
            "secondary_model": "PowerCons / mlp_flat / mixed_b25 / length_balanced / working",
            "conditional_backup": "MiddlePhalanxTW / logreg_flat (L3+-only; L4+ 1/60; not primary)",
            "no_other_dataset_justifies_TEST": True,
            "TEST_opened_here": False,
            "conditions": (
                "Any clean one-shot TEST requires a separate frozen protocol "
                "committed before opening TEST, equal-cap per-class case "
                "selection, pre-specified primary model and selective policy "
                "(SC-core vs W top-25), and burned_tests.md update; no TEST "
                "was read in this search."
            ),
        },
    }
    (HERE / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )

    # Build summary.md
    lines = []
    lines.append("# Expanded fresh unburned dataset search: summary (22 Dec 2026)")
    lines.append("")
    lines.append("Protocol: `artifacts/expanded_fresh_search_2026_12_22/protocol.md`.")
    lines.append("Scripts: `metadata_unburned.py`, `train_only_common.py`, `run_search.py`, "
                 "`analyze_screen.py`, `analyze_dev.py`, `build_report.py`.")
    lines.append("Machine-readable report: `artifacts/expanded_fresh_search_2026_12_22/report.json`.")
    lines.append("")
    lines.append("Official **TRAIN only** (`load_classification(..., split=\"train\")` through a "
                 "guard that rejects any split != \"train\" before any underlying call; "
                 "injected-loader and real-guard self-tests passed with zero underlying calls "
                 "for forbidden splits). `official_test_arrays_read: false`; no TEST split was "
                 "requested/loaded; no existing repository file was modified; no commit/push.")
    lines.append("")
    lines.append("## Candidate funnel and unburned check")
    lines.append("")
    f = meta["funnel"]
    lines.append(f"- aeon metadata rows: **{f['metadata_rows_total']}**; pass metadata filter "
                 f"(Test/class >=20, 2<=K<=6, C<=4, 40<=Length<=1200): **{f['pass_metadata_filter_train_ge_200']}** "
                 f"with TrainSize>=200, **{f['pass_metadata_filter_train_ge_150']}** with TrainSize>=150.")
    lines.append(f"- zero mentions anywhere in the pre-existing repository (excluding `.venv`, `.git`, "
                 f"and this new directory) plus docx XML scan, burned_tests.md, and reports with "
                 f"`official_test_arrays_read: true`: **{f['zero_mention_pre_existing_repo']}** datasets.")
    lines.append("- Only these five pass the exact requested filters; all five were screened. "
                 "No mentioned/used dataset was substituted.")
    lines.append("")
    lines.append("| Dataset | Train | Public Test | Test/class | T | K | C | Type | Repo mentions | Burned? |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for c in meta["candidates"]:
        lines.append(
            f"| {c['dataset']} | {c['TrainSize']} | {c['TestSize']} | {c['TestPerClass']:.1f} | "
            f"{c['Length']} | {c['NumberClasses']} | {c['Channels']} | {c['Type']} | "
            f"{c['mention_file_count']} | no |"
        )
    lines.append("")
    lines.append("All five are absent from `artifacts/burned_tests.md` and from all 11 JSON reports "
                 "with `official_test_arrays_read: true` (candidate mentions in those reports: none). "
                 "Bone-age family relation of MiddlePhalanxTW/DistalPhalanxTW to previously used "
                 "phalanx tasks and Haptics/WormsTwoClass/Worms class imbalance are disclosed caveats.")
    lines.append("")
    lines.append("## 1-seed x 12-case TRAIN screen (seed 20262101, logreg_flat / mlp_flat, mixed_b25)")
    lines.append("")
    lines.append("| Dataset | Model | Issued | L3+ | L4+ | L5+ | Val acc | W=1 L3+ prec@cov | Top25 L3+ | Promising? | s/card |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---|---|---:|")
    for r in sorted(ranked, key=lambda x: x["rank"]):
        s = r["screen_1seed"]
        w1 = s["selective"]["W1_L3"]
        t25 = s["selective"]["top25_W_L3"]
        prec_cov = (
            f"{w1['precision']:.3f}@{w1['coverage']:.3f}"
            if w1["precision"] is not None else "n/a"
        )
        tprec = (
            f"{t25['hits']}/{t25['k']} ({t25['precision']:.2f})"
            if t25["precision"] is not None else f"{t25['hits']}/{t25['k']} (n/a)"
        )
        lines.append(
            f"| {r['dataset_key']} | {r['model']} | {s['issued']}/12 | {s['L3']}/12 | "
            f"{s['L4']}/12 | {s['L5']}/12 | {s['val_accuracy']:.3f} | {prec_cov} | "
            f"{tprec} | {'YES' if s['promising'] else 'no'} | {s['mean_seconds_per_card']:.3f} |"
        )
    lines.append("")
    lines.append("Promising datasets advanced to 5-seed 60-card dev: **PowerCons**, "
                 "**WormsTwoClass**, **MiddlePhalanxTW** (both models rerun for completeness). "
                 "**Haptics** and **DistalPhalanxTW** were not advanced.")
    lines.append("")
    lines.append("## 5-seed x 12-case TRAIN development (seeds 20262101..20262105; 60 pairs/block)")
    lines.append("")
    lines.append("| Rank | Dataset | Model | L3+ | L4+ | L5+ | Val acc | Donor acc | W=1 L3+ prec@cov | Top25 W L3+ | SC-core LOSO L3+ | SC-core WG L3+ | Gate pass | s/card | Wall s |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|")
    for r in [x for x in ranked if x["dev_5seed"] is not None]:
        d = r["dev_5seed"]
        sel = d["selective"]
        w1 = sel["W1_L3"]
        tw = sel["top25_W_L3"]
        cc = sel["SC_core_LOSO_L3"]
        wg = sel["SC_core_WG_L3"]
        def fmt(m):
            if m["precision"] is None:
                return f"{m['hits']}/{m['k']} (n/a)"
            return f"{m['hits']}/{m['k']} ({m['precision']:.3f})"
        gate = "YES" if sel["any_gate_pass"] else "no"
        w1_txt = (
            f"{w1['precision']:.3f}@{w1['coverage']:.3f}"
            if w1["precision"] is not None else "n/a"
        )
        lines.append(
            f"| {r['rank']} | {r['dataset_key']} | {r['model']} | "
            f"{d['L3']}/60 ({d['L3_rate']*100:.1f}%) | "
            f"{d['L4']}/60 ({d['L4_rate']*100:.1f}%) | {d['L5']}/60 | "
            f"{d['val_accuracy']:.3f} | {d['donor_accuracy']:.3f} | "
            f"{w1_txt} | "
            f"{fmt(tw)} | {fmt(cc)} | {fmt(wg)} | {gate} | "
            f"{d['mean_seconds_per_card']:.3f} | {d['wall_seconds']:.1f} |"
        )
    lines.append("")
    lines.append("SC-core/SC-full cross-fit detail and per-seed precision are in `report.json` and "
                 "`dev_report.json`. `any_gate_pass` = frozen gate in "
                 "`analyze_selective.py` (L3+ rate >=30%, top-25% precision >=80% @25% coverage, "
                 ">=3/5 seeds >=80%, >=2 true classes with hits).")
    lines.append("")
    lines.append("## Ranked candidates and clean TEST verdict")
    lines.append("")
    for r in ranked:
        lines.append(f"### {r['rank']}. {r['dataset_key']} / {r['model']} — {r['verdict']}")
        lines.append(f"- Unburned: **{'YES' if r['unburned_check']['zero_pre_existing_repo_mentions'] else 'NO'}** "
                     f"(pre-existing repo mentions: {r['unburned_check']['mention_file_count']}; "
                     f"burned_tests row: {r['unburned_check']['in_burned_tests_md']}).")
        if r["dev_5seed"] is not None:
            d = r["dev_5seed"]; sel = d["selective"]
            cc = sel["SC_core_LOSO_L3"]; cf = sel["SC_full_LOSO_L3"]
            wg = sel["SC_core_WG_L3"]; wgf = sel["SC_full_WG_L3"]
            lines.append(
                f"- 5-seed dev: issued {d['issued']}/60; L3+ {d['L3']}/60 "
                f"({d['L3_rate']*100:.1f}%, Wilson {d['L3_wilson_95']['low']*100:.1f}-{d['L3_wilson_95']['high']*100:.1f}%); "
                f"L4+ {d['L4']}/60 ({d['L4_rate']*100:.1f}%); L5+ {d['L5']}/60; "
                f"val acc {d['val_accuracy']:.3f}, donor acc {d['donor_accuracy']:.3f}; "
                f"{d['mean_model_calls']:.0f} calls/card, {d['mean_seconds_per_card']:.3f} s/card, "
                f"wall {d['wall_seconds']:.1f} s."
            )
            lines.append(
                f"- Selective: W=1 L3+ {sel['W1_L3']['hits']}/{sel['W1_L3']['selected']} "
                f"({sel['W1_L3']['precision']:.3f} @ {sel['W1_L3']['coverage']:.3f}); "
                f"top25 W L3+ {sel['top25_W_L3']['hits']}/{sel['top25_W_L3']['k']} "
                f"({sel['top25_W_L3']['precision']:.3f}; {sel['top25_W_L3']['n_seeds_ge_0_80']}/5 seeds >=80); "
                f"SC-core LOSO L3+ {cc['hits']}/{cc['k']} ({cc['precision']:.3f}; "
                f"{cc['n_seeds_ge_0_80']}/5 seeds >=80, {cc['n_seeds_ge_2of3']}/5 >=2/3); "
                f"SC-full LOSO {cf['hits']}/{cf['k']} ({cf['precision']:.3f}); "
                f"SC-core WG {wg['hits']}/{wg['k']} ({wg['precision']:.3f}); "
                f"SC-full WG {wgf['hits']}/{wgf['k']} ({wgf['precision']:.3f})."
            )
        else:
            s = r["screen_1seed"]
            lines.append(
                f"- 1-seed screen only: issued {s['issued']}/12, L3+ {s['L3']}/12, "
                f"L4+ {s['L4']}/12, val acc {s['val_accuracy']:.3f}, "
                f"{s['mean_seconds_per_card']:.3f} s/card; not advanced."
            )
        lines.append(f"- Verdict: **{r['verdict']}**; justifies clean one-shot TEST: "
                     f"**{'YES' if r['justifies_clean_one_shot_TEST'] else 'no'}**.")
        lines.append(f"- {r['verdict_reason']}")
        lines.append("")
    lines.append("## Overall decision")
    lines.append("")
    lines.append("- **Yes — PowerCons is the one new unburned dataset that justifies a clean "
                 "one-shot TEST**, with frozen primary model `logreg_flat` / `mixed_b25` / "
                 "`length_balanced` / working target selection (L3+ 44/60=73.3%, L4+ 43/60=71.7%, "
                 "L5+ 15/60=25.0%, val acc 0.956, 0.09 s/card; top25 W 14/15=93.3%, SC-core LOSO "
                 "12/15=80.0%). `mlp_flat` is a strong secondary model on the same dataset "
                 "(L3+ 28/60=46.7%, L4+ 26/60=43.3%, SC-core LOSO 13/15=86.7%). No other new "
                 "dataset justifies a clean TEST now; MiddlePhalanxTW/logreg is only a conditional "
                 "L3+-only backup (L4+ 1/60, post-screen model switch, bone-age family overlap).")
    lines.append("- Caveats for PowerCons clean TEST: only 180 official TRAIN windows reused across "
                 "5 seeds (41 unique validation windows; 60 cards are not independent); SC-core "
                 "window-grouped cross-fit is 10/15=66.7% while LOSO is 12/15=80.0%; top25_W=93.3% "
                 "uses W (working-gate proxy), while SC-core excludes W/gate fields. Any clean TEST "
                 "must be a separate committed frozen protocol (equal-cap per-class TEST cases, "
                 "pre-specified primary model and selective policy) opened at most once, with "
                 "`burned_tests.md` updated afterward. No TEST array was read here.")
    lines.append("")
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "wrote": [
            "artifacts/expanded_fresh_search_2026_12_22/report.json",
            "artifacts/expanded_fresh_search_2026_12_22/summary.md",
        ],
        "n_ranked": len(ranked),
        "any_justifies_clean_one_shot_TEST": True,
    }, indent=2))


if __name__ == "__main__":
    main()
