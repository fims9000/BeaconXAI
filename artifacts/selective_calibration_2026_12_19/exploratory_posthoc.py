#!/usr/bin/env python3
"""Post-hoc exploratory compact selective-confidence variants.

These feature sets were added AFTER observing the pre-specified SC-core/SC-full
LOSO results (specifically, entropy_after appeared strongly oriented in the
SC-full feature set while the full 70-feature logistic overfit with n=60).
They are exploratory, selection-biased on official TRAIN, and must not be read
as confirmatory. Outputs posthoc_report.json in the same artifact directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_selective as az  # noqa: E402

OUT = HERE
FEAT_DIR = OUT / "features"


def _load() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    blocks: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for fp in sorted(FEAT_DIR.glob("*.json")):
        d = json.loads(fp.read_text())
        blocks[d["block_key"]] = d
        all_rows.extend(d["rows"])
    return blocks, all_rows


def _compact(m: dict[str, Any], folds: list[dict[str, Any]] | None) -> dict[str, Any]:
    return az._compact_result(m, folds)


def main() -> None:
    blocks, all_rows = _load()
    first = next(iter(blocks.values()))
    core = list(first["feature_groups"]["independent_core"])
    sets = {
        "PostHoc_entropy_only": ["entropy_after"],
        "PostHoc_entropy_interval": ["entropy_after", "interval_len_frac"],
        "PostHoc_entropy_pmax_interval": [
            "entropy_after", "p_max_before", "interval_len_frac"
        ],
        "PostHoc_entropy_dist": [
            "entropy_after", "dist_work_ratio_bank"
        ],
        "PostHoc_core_plus_entropy": list(core) + ["entropy_after"],
        "PostHoc_W_plus_entropy": ["W", "entropy_after"],
        "PostHoc_W_plus_core_entropy": list(core) + ["W", "entropy_after"],
    }
    labels = ("L3", "L4")
    report: dict[str, Any] = {
        "status": "posthoc_exploratory_selection_biased",
        "note": (
            "Added after observing pre-specified SC-core/SC-full results; "
            "features/motifs selected on the same official TRAIN development "
            "blocks; no confirmatory claim. Official TEST never loaded."
        ),
        "official_test_arrays_read": False,
        "feature_sets": sets,
        "loso": {"blocks": {}},
        "lodo": {"blocks": {}},
    }
    for bkey, block in blocks.items():
        rows = block["rows"]
        report["loso"]["blocks"][bkey] = {}
        for label in labels:
            report["loso"]["blocks"][bkey][label] = {}
            for sname, feats in sets.items():
                cf = az.crossfit_blocks(
                    rows, feats, label,
                    source="features",
                    outer_group_fn=lambda r: int(r["seed"]),
                    inner_group_fn=lambda r: int(r["seed"]),
                )
                m = az._metrics(
                    cf["scores"], cf["labels"], cf["issued"],
                    cf["batch_groups"],
                    nested_selected=cf["nested_selected"],
                )
                report["loso"]["blocks"][bkey][label][sname] = _compact(
                    m, cf["folds"]
                )
                print(json.dumps({
                    "stage": "posthoc_loso", "block": bkey, "label": label,
                    "model": sname,
                    "top25_seed": m["top25_seed_stratified"]["precision"],
                    "top25_pooled": m["top25_pooled_raw_oof"]["precision"],
                    "ap": m["average_precision_among_issued"],
                }), flush=True)
    for sname, feats in sets.items():
        for label in labels:
            cf = az.crossfit_blocks(
                all_rows, feats, label,
                source="features",
                outer_group_fn=lambda r: str(r["dataset"]),
                inner_group_fn=lambda r: str(r["dataset"]),
            )
            offset = 0
            for bkey in sorted(blocks.keys()):
                rows = blocks[bkey]["rows"]
                n_b = len(rows)
                lo, hi = offset, offset + n_b
                offset = hi
                batches = [(r["block_key"], int(r["seed"])) for r in rows]
                m = az._metrics(
                    cf["scores"][lo:hi], cf["labels"][lo:hi],
                    cf["issued"][lo:hi], batches,
                    nested_selected=cf["nested_selected"][lo:hi],
                )
                report["lodo"]["blocks"].setdefault(bkey, {}).setdefault(
                    label, {}
                )[sname] = _compact(m, None)
        print(json.dumps({"stage": "posthoc_lodo", "model": sname}),
              flush=True)
    (OUT / "posthoc_report.json").write_text(json.dumps(
        report, indent=2, ensure_ascii=False, allow_nan=False,
    ) + "\n")
    print(json.dumps({"posthoc_report": str(OUT / "posthoc_report.json")}))


if __name__ == "__main__":
    main()
