#!/usr/bin/env python3
"""Threshold sensitivity analysis for calibrated-specificity reports (no model calls)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = [
    ("electric_devices_main", "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_main.json"),
    ("electric_devices_replication", "artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json"),
    ("phalanges_outlines_correct", "artifacts/card_calibrated_specificity_2026_12_19/phalanges_outlines_correct.json"),
    ("proximal_phalanx_outline_correct", "artifacts/card_calibrated_specificity_2026_12_19/proximal_phalanx_outline_correct.json"),
    ("refrigeration_devices", "artifacts/card_calibrated_specificity_2026_12_19/refrigeration_devices.json"),
]
THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)


def _rate(c, prefix):
    tested = int(c.get(prefix + "_tested", 0))
    if tested <= 0:
        return 1.0
    return int(c.get(prefix + "_both_flip", 0)) / tested


def _rank_key(c, threshold):
    spec = bool(
        (not c["wrong_any"])
        and _rate(c, "int_ranking") <= threshold
    )
    return (
        int(spec),
        int(c["seam_working_pass"]),
        int(c["minimal"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["mask_size"]),
        -int(c["total_changed_samples"]),
        -_rate(c, "int_ranking"),
    )


def analyze(thresholds=THRESHOLDS) -> dict[str, Any]:
    per_dataset = {}
    for name, rel in REPORTS:
        report = json.loads((ROOT / rel).read_text())
        records = report["records"]
        rows = {}
        for t in thresholds:
            first = 0
            ranked = 0
            oracle = 0
            first_pairs = []
            ranked_pairs = []
            oracle_pairs = []
            for r in records:
                if not r.get("issued"):
                    continue
                cands = r["candidates"]
                for c in cands:
                    good_spec = bool(
                        (not c["wrong_any"])
                        and _rate(c, "int_random") <= t
                    )
                    c["_tmp_strong"] = bool(
                        c["transport_pass"] and c["minimal"]
                        and c["seam_pass"] and c["noise_stable"]
                        and good_spec
                    )
                c0 = cands[0]
                cr = max(cands, key=lambda c: _rank_key(c, t))
                if c0["_tmp_strong"]:
                    first += 1
                    first_pairs.append([r["seed"], r["validation_position"]])
                if cr["_tmp_strong"]:
                    ranked += 1
                    ranked_pairs.append([r["seed"], r["validation_position"]])
                if any(c["_tmp_strong"] for c in cands):
                    oracle += 1
                    oracle_pairs.append([r["seed"], r["validation_position"]])
            rows[str(t)] = {
                "first_fit": first,
                "ranked_cal": ranked,
                "oracle": oracle,
                "first_pairs": first_pairs,
                "ranked_pairs": ranked_pairs,
                "oracle_pairs": oracle_pairs,
            }
        per_dataset[name] = {
            "n_pairs": len(records),
            "n_issued": sum(1 for r in records if r.get("issued")),
            "thresholds": rows,
        }
    pooled = {}
    for t in thresholds:
        pooled[str(t)] = {
            "first_fit": sum(
                per_dataset[d]["thresholds"][str(t)]["first_fit"]
                for d, _ in REPORTS
            ),
            "ranked_cal": sum(
                per_dataset[d]["thresholds"][str(t)]["ranked_cal"]
                for d, _ in REPORTS
            ),
            "oracle": sum(
                per_dataset[d]["thresholds"][str(t)]["oracle"]
                for d, _ in REPORTS
            ),
        }
    return {
        "status": "complete_exploratory",
        "datasets": [d for d, _ in REPORTS],
        "thresholds": list(thresholds),
        "per_dataset": per_dataset,
        "pooled": pooled,
        "total_pairs": sum(per_dataset[d]["n_pairs"] for d, _ in REPORTS),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path(
            "artifacts/card_calibrated_specificity_2026_12_19/"
            "threshold_sensitivity.json"
        ),
    )
    args = p.parse_args()
    r = analyze()
    args.out.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "total_pairs": r["total_pairs"],
        "pooled": r["pooled"],
    }, indent=2))


if __name__ == "__main__":
    main()
