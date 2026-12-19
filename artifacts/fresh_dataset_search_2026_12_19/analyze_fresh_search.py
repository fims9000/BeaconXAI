#!/usr/bin/env python3
"""Derive summary statistics and summary.md for fresh dataset search.

Reads/writes only artifacts/fresh_dataset_search_2026_12_19/report.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report.json"
SUMMARY = HERE / "summary.md"


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _is_l3(card: dict[str, Any]) -> bool:
    return bool(
        card["issued"]
        and card["gates"].get("transport_pass", False)
        and card["gates"].get("specificity_calibrated", False)
    )


def _seed_stratified_top25(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_seed[int(r["seed"])].append(r)
    h3 = h4 = n = 0
    per_seed = []
    for seed, rs in sorted(by_seed.items()):
        k = int(math.ceil(0.25 * len(rs)))
        rs2 = sorted(
            rs,
            key=lambda r: -(
                float(r["card"]["working_confidence"])
                if r["card"]["issued"] and r["card"]["working_confidence"] is not None
                else -1.0
            ),
        )
        sel = rs2[:k]
        a = sum(1 for r in sel if _is_l3(r["card"]))
        b = sum(1 for r in sel if r["card"]["strong_except_delay"])
        h3 += a
        h4 += b
        n += k
        per_seed.append({"seed": seed, "k": k, "L3plus_hits": a, "L4plus_hits": b})
    return {
        "selected": n,
        "L3plus_hits": h3,
        "L4plus_hits": h4,
        "L3plus_precision": float(h3 / n) if n else None,
        "L4plus_precision": float(h4 / n) if n else None,
        "L3plus_wilson95": wilson(h3, n),
        "L4plus_wilson95": wilson(h4, n),
        "per_seed": per_seed,
    }


def enrich_block(block: dict[str, Any]) -> None:
    s = block["summary"]
    n = int(block["n_pairs"])
    l3 = int(s["valid_portable_L3plus_count"])
    l4 = int(s["strong_except_delay_count"])
    l5 = int(s["strong_with_delay_count"])
    s["valid_portable_L3plus_wilson95"] = wilson(l3, n)
    s["strong_except_delay_wilson95"] = wilson(l4, n)
    s["strong_with_delay_wilson95"] = wilson(l5, n)
    p3 = binomtest(l3, n, 0.20, alternative="greater")
    p4 = binomtest(l4, n, 0.20, alternative="greater")
    s["valid_portable_L3plus_binom_p_gt_020"] = float(p3.pvalue)
    s["strong_except_delay_binom_p_gt_020"] = float(p4.pvalue)
    for name, key in [
        ("L3plus", "selective_L3plus"),
        ("L4plus", "selective_L4plus"),
        ("L5plus", "selective_L5plus"),
    ]:
        top = s[key]["top25_coverage"]
        top["wilson95"] = wilson(int(top["hits"]), int(top["k"]))
        for tau in ("0.5", "0.75", "1.0"):
            th = s[key]["thresholds"][tau]
            th["wilson95"] = (
                wilson(int(round(th["precision"] * th["selected"])), int(th["selected"]))
                if th["selected"] and th["precision"] is not None else None
            )
    s["seed_stratified_top25"] = _seed_stratified_top25(block["rows"])


def row_line(label: str, block: dict[str, Any]) -> str:
    s = block["summary"]
    n = block["n_pairs"]
    sel3 = s["selective_L3plus"]
    w1 = sel3["thresholds"]["1.0"]
    top = sel3["top25_coverage"]
    ss = s["seed_stratified_top25"]

    def pct(v, digits=1):
        return "n/a" if v is None else f"{v * 100:.{digits}f}%"

    return (
        f"| {label} | {block['model']} | {block['config_name']} | {n} | "
        f"{s['model_accuracy']['val_accuracy_mean']:.3f} | "
        f"{s['issued_count']}/{n} ({pct(s['issued_rate'])}) | "
        f"{s['valid_portable_L3plus_count']}/{n} ({pct(s['valid_portable_L3plus_rate'])}) | "
        f"{s['strong_except_delay_count']}/{n} ({pct(s['strong_except_delay_rate'])}) | "
        f"{s['strong_with_delay_count']}/{n} ({pct(s['strong_with_delay_rate'])}) | "
        f"{w1['selected']}/{n} ({pct(w1['coverage'])}), {pct(w1['precision'])} | "
        f"{top['hits']}/{top['k']} ({pct(top['precision'])}) | "
        f"{ss['L3plus_hits']}/{ss['selected']} ({pct(ss['L3plus_precision'])}) | "
        f"{s['average_precision_strong'] if s['average_precision_strong'] is not None else 'n/a'} | "
        f"{round(s['mean_model_calls'])} | {s['mean_seconds_per_card']:.2f} |"
    )


HEADER = (
    "| Dataset | Model | Config | n | Val acc | Issued | L3+ | L4+ | L5+ | "
    "W=1 L3+ cov, prec | Top25% L3+ | Seed-strat top25 L3+ | AP L4+ | calls/card | s/card |\n"
    "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|"
)


def main() -> None:
    report = json.loads(REPORT.read_text())
    for section in ("screens", "confirmations"):
        for key, ds in report.get(section, {}).items():
            for run_key, block in ds["runs"].items():
                enrich_block(block)

    lines = [
        "# Fresh unburned dataset search: summary (19 Dec 2026)",
        "",
        "Protocol: `artifacts/fresh_dataset_search_2026_12_19/protocol.md`.",
        "Script: `artifacts/fresh_dataset_search_2026_12_19/run_fresh_screen.py`;",
        "analysis: `artifacts/fresh_dataset_search_2026_12_19/analyze_fresh_search.py`.",
        "Machine-readable report: `artifacts/fresh_dataset_search_2026_12_19/report.json`.",
        "",
        "Official TRAIN only (`load_classification(..., split=\"train\")`); the official",
        "TEST split was never requested or loaded (`official_test_arrays_read: false`;",
        "any TEST files in the aeon cache are unread download side effects).",
        "Every card was produced by `explain_best_target(..., selection=\"working\")`,",
        "so target choice uses only working-donor evidence observable before held-out",
        "verification. Existing repository files were not modified.",
        "",
        "## Candidate list and unburned check",
        "",
        "Public metadata from `aeon.datasets.get_dataset_meta_data()` (timeseriesclassification.com)",
        "was filtered to TrainSize >= 200, 60 <= Length <= 1200, 2 <= NumberClasses <= 6,",
        "and public TestSize/NumberClasses >= 20. Whole-name case-insensitive grep across",
        "all repository text/code/JSON files (excluding `.venv`, `.git`) returned zero",
        "mentions for every shortlisted dataset below; none appears in `artifacts/burned_tests.md`",
        "or in any report with `official_test_arrays_read: true`.",
        "",
        "| Dataset | Train | Public Test | Test/class | T | K | C | Tier | Rationale |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    rationale = {
        "Computers": "UCR DEVICE family like ScreenType/LargeKitchen; fresh binary T=720.",
        "ElectricDeviceDetection": "Device sensor binary T=256; ample public test; distinct from killed ElectricDevices.",
        "StarLightCurves": "Large train/public test, 3-class T=1024 sensor.",
        "Yoga": "Binary image outlines T=426, large public test.",
        "Earthquakes": "Binary sensor T=512, public test >=20/class.",
        "ChlorineConcentration": "3-class simulated T=166, large public test.",
        "SyntheticControl": "6-class simulated T=60, 300/300 public train/test; 5 alternative targets.",
        "SharePriceIncrease": "Binary financial T=60, large train/test.",
        "Blink": "4-channel EEG binary T=510.",
        "MixedShapes": "5-class image T=1024 (not available in aeon 1.5 download list).",
        "MiddlePhalanxOutlineCorrect": "Fresh bone-age task T=80 (related image family to used PPOC/PPAG, disclosed).",
        "DistalPhalanxOutlineCorrect": "Fresh bone-age task T=80 (related family, disclosed).",
        "MiddlePhalanxOutlineAgeGroup": "Fresh 3-class bone-age task T=80 (related family, disclosed).",
        "ProximalPhalanxTW": "Fresh 6-class bone-age task T=80 (related family, disclosed).",
    }
    meta = report.get("candidate_metadata", {})
    for name, m in meta.items():
        tpc = m["test_public"] / m["K"]
        lines.append(
            f"| {name} | {m['train']} | {m['test_public']} | {tpc:.1f} | {m['T']} | "
            f"{m['K']} | {m['C']} | {m['tier']} | {rationale.get(name, '')} |"
        )
    lines += [
        "",
        "Metadata-excluded examples: HandOutlines (T=2709), InlineSkate (train 100, 7 classes, T=1882),",
        "ItalyPowerDemand (train 67, T=24), Sleep (train 478785), EMOPain (public test/class 16.7),",
        "FaceDetection/MindReading (144/204 channels), Heartbeat/SelfRegulationSCP1/2 (used/burned).",
        "MixedShapes metadata had no aeon 1.5 Zenodo download entry; not screened.",
        "",
        "## 1-seed screens (donor-isolated TRAIN, 12 validation cases/block)",
        "",
        HEADER,
    ]
    for key, ds in report.get("screens", {}).items():
        for rk, block in ds["runs"].items():
            lines.append(row_line(key, block))

    lines += [
        "",
        "SyntheticControl T=60 follow-up: adaptive6_b25 and mixed_b25 were screened after the",
        "strong short7 screen (Amendment A1 in protocol.md); Computers T=720 adaptive6/mixed",
        "were screened per protocol after its promising short7 screen.",
        "",
        "## 5-seed confirmations (60 pairs/block; seeds 20262101..20262105)",
        "",
        HEADER,
    ]
    for key, ds in report.get("confirmations", {}).items():
        for rk, block in ds["runs"].items():
            lines.append(row_line(key, block))

    lines += [
        "",
        "## Best confirmed development candidate: SyntheticControl / logreg_flat / mixed_b25",
        "",
        "- Dataset: official UCR `SyntheticControl` TRAIN only (300 windows, 6 classes, T=60, C=1;",
        "  public metadata TEST=300, 50/class expected, unburned).",
        "- Model: `SklearnWindowAdapter(LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)`",
        "  on flattened windows, donor-isolated split.",
        "- Config: lengths `(3,5,7,9,10,12,13,16,18,20,24)` (union of adaptive fractions 0.05..0.30",
        "  clipped to floor(0.35*60)=21 and short7), budget 25, n_random=100,",
        "  specificity_threshold=0.10, selector `ranked_cal`, max_intervals=1, beam_width=15;",
        "  explicit `explain_best_target(selection=\"working\")`.",
        "- 5-seed development (60 pairs): issued 53/60 (88.3%); L3+ 39/60 = 65.0%",
        "  (Wilson 95% CI 52.4-75.8%, exact p vs H0 0.20 < 0.0001); L4+ 39/60 = 65.0%;",
        "  L5+ 5/60 = 8.3%. Validation accuracy 0.847, donor accuracy 0.876.",
        "  W=1 selective L3+/L4+ precision 39/46 = 84.8% at coverage 46/60 = 76.7%",
        "  (Wilson 95% CI 71.8-92.4%). Pooled top-25% (k=15) L3+/L4+ precision 12/15 = 80.0%",
        "  (Wilson 95% CI 54.8-93.0%); seed-stratified top-3/seed 13/15 = 86.7%.",
        "  Mean 6078 model calls/card, 0.22 s/card; block wall 13.3 s. Failure reasons:",
        "  delay_failed 34, transport_failed 10, no_working_interval 7, full_verified 5, non_specific 4.",
        "- Per-class L3+/L4+ (n): class0 25/35, class1 5/5, class2 2/5, class3 0/5, class4 5/5,",
        "  class5 2/5. Class0 dominates validation selections because `audit._select_cases` fills",
        "  remaining slots in validation-index order; per-class heterogeneity is a frozen-TEST risk",
        "  and motivates the 20/class equal-cap TEST protocol.",
        "- Secondary config short7_b25: L3+/L4+ 38/60 = 63.3%, L5+ 6/60 = 10.0%, W=1 79.2%",
        "  @ 80.0% coverage, top-25% 11/15 = 73.3%; adaptive6_b25: 35/60 = 58.3%,",
        "  W=1 77.8% @ 75.0%, top-25% 9/15 = 60.0%.",
        "",
        "## Other confirmed candidates",
        "",
        "- MiddlePhalanxOutlineAgeGroup / mlp_flat / short7_b25: L3+ 22/60 = 36.7%",
        "  (Wilson 25.7-49.3%), L4+ 8/60 = 13.3%, W=1 L3+ 8/10 = 80.0% @ 16.7%",
        "  coverage, pooled top-25% L3+ 13/15 = 86.7% @ 25% (seed-stratified 11/15 = 73.3%).",
        "  Meets L3+ >=30% and pooled top-25% >=80% @25%, but bone-age family is related to",
        "  already-used PPAG/PPOC and L4+ rate is low; secondary fallback only.",
        "- Computers / logreg_flat / short7_b25: L3+ 22/60 = 36.7%, L4+ 19/60 = 31.7%,",
        "  L5+ 8/60 = 13.3%, W=1 58.8% @ 56.7%, top-25% 11/15 = 73.3%.",
        "- MiddlePhalanxOutlineAgeGroup / logreg_flat / short7_b25: L3+ 25/60 = 41.7%,",
        "  L4+ 7/60 = 11.7%, W=1 53.3% @ 25%, top-25% 53.3%.",
        "- DistalPhalanxOutlineCorrect / logreg_flat / short7_b25: L3+ 16/60 = 26.7%,",
        "  L4+ 9/60 = 15.0%, W=1 45.0% @ 33.3%, top-25% 53.3%.",
        "- MiddlePhalanxOutlineCorrect / extra_trees_current12 / short7_b25: L3+ 16/60 = 26.7%,",
        "  L4+ 7/60 = 11.7%, W=1 53.8% @ 21.7%, top-25% 53.3%.",
        "- Computers / mlp_flat / adaptive6_b25: L3+ 21/60 = 35.0%, L4+ 21/60 = 35.0%,",
        "  L5+ 11/60 = 18.3%, W=1 75.0% @ 46.7%, top-25% 66.7%.",
        "",
        "Screens that did not advance: Computers did advance for logreg/MLP; ElectricDeviceDetection",
        "(max L3+ 3/12, L4+ 1/12), StarLightCurves (max L3+ 1/12), Yoga (max L3+ 3/12, L4+ 0/12),",
        "Earthquakes (max L3+ 1/12), ChlorineConcentration (max L3+ 4/12, L4+ 2/12, weak selective),",
        "SharePriceIncrease (max L3+/L4+ 2/12), Blink (max L3+/L4+ 2/12), ProximalPhalanxTW (max L4+ 1/12).",
        "",
        "## Confirmatory recommendation",
        "",
        "A clean one-shot confirmatory TEST is warranted for SyntheticControl with frozen primary",
        "model `logreg_flat`, config `mixed_b25` (lengths 3,5,7,9,10,12,13,16,18,20,24; budget 25;",
        "leak-free `selection=\"working\"`). Draft protocol (NOT executed):",
        "`artifacts/fresh_dataset_search_2026_12_19/frozen_protocol_draft_synthetic_control.md`.",
        "Key caveats: synthetic dataset; per-class heterogeneity (class3 0/5 dev);",
        "classification accuracy 0.847; 5 seeds reuse the same 300 TRAIN windows;",
        "development followed 1-seed exploration on the same TRAIN; no TEST evidence yet.",
        "",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n")
    report["search_summary"] = {
        "best_candidate": {
            "dataset": "SyntheticControl",
            "aeon_name": "SyntheticControl",
            "dataset_key": "synthetic_control",
            "model": "logreg_flat",
            "config_name": "mixed_b25",
            "config": report["confirmations"]["synthetic_control"]["runs"][
                "mixed_b25__logreg_flat__20262101_20262102_20262103_20262104_20262105"
            ]["config"],
            "target_selection": "working",
            "confirm_block_key": "mixed_b25__logreg_flat__20262101_20262102_20262103_20262104_20262105",
            "confirm_summary": report["confirmations"]["synthetic_control"]["runs"][
                "mixed_b25__logreg_flat__20262101_20262102_20262103_20262104_20262105"
            ]["summary"],
            "unburned_check": "zero repo mentions; not in burned_tests.md; official_train_only",
        },
        "confirmatory_test_warranted": True,
        "frozen_protocol_draft": "artifacts/fresh_dataset_search_2026_12_19/frozen_protocol_draft_synthetic_control.md",
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print("wrote", SUMMARY, "and enriched", REPORT)


if __name__ == "__main__":
    main()
