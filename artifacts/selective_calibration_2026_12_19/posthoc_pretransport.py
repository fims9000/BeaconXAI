#!/usr/bin/env python3
"""Post-hoc entropy variants under working-only (pre-transport) target selection.

Writes posthoc_pretransport.json. Exploratory/selection-biased; official TRAIN
only, no TEST arrays loaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_selective as az  # noqa: E402

OUT = HERE
FEAT_DIR = OUT / "features"


def main() -> None:
    blocks = {}
    for fp in sorted(FEAT_DIR.glob("*.json")):
        d = json.loads(fp.read_text())
        blocks[d["block_key"]] = d
    sets = {
        "PostHoc_entropy_only": ["entropy_after"],
        "PostHoc_W_plus_entropy": ["W", "entropy_after"],
    }
    out = {
        "status": "posthoc_pretransport_sensitivity",
        "note": (
            "Working-only target selection replaces explain_best_target; "
            "exploratory/selection-biased; official TEST never loaded."
        ),
        "official_test_arrays_read": False,
        "loso": {"blocks": {}},
    }
    for bkey, block in blocks.items():
        rows = block["rows"]
        out["loso"]["blocks"][bkey] = {}
        for label in ("L3", "L4"):
            out["loso"]["blocks"][bkey][label] = {}
            for sname, feats in sets.items():
                cf = az.crossfit_blocks(
                    rows, feats, label, source="pretransport",
                    outer_group_fn=lambda r: int(r["seed"]),
                    inner_group_fn=lambda r: int(r["seed"]),
                )
                m = az._metrics(
                    cf["scores"], cf["labels"], cf["issued"],
                    cf["batch_groups"],
                    nested_selected=cf["nested_selected"],
                )
                out["loso"]["blocks"][bkey][label][sname] = (
                    az._compact_result(m, cf["folds"])
                )
            w, y, issued, batches = az._baseline_scores(
                rows, label, "pretransport"
            )
            m = az._metrics(w, y, issued, batches)
            out["loso"]["blocks"][bkey][label]["W_baseline"] = (
                az._compact_result(m, None)
            )
        print(json.dumps({"done": bkey}), flush=True)
    (OUT / "posthoc_pretransport.json").write_text(json.dumps(
        out, indent=2, ensure_ascii=False, allow_nan=False,
    ) + "\n")
    print(json.dumps({"saved": str(OUT / "posthoc_pretransport.json")}))


if __name__ == "__main__":
    main()
