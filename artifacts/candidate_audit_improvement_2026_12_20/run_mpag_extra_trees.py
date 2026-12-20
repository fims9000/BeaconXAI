#!/usr/bin/env python3
"""Optional follow-up: MPAG extra_trees_current12 short7 official TRAIN only.

Fixed-target adaptation of the frozen candidate-audit harness (same donor
isolation, splits, model, gates, selector, 5000-window cap, fixed second-best
target). Seeds 20262101..20262105, 12 cases/split (60 pairs). Official TRAIN
only; loader guard active; no split="test" is requested.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location(
    "run_candidate_audit_mpag_ref", HERE / "run_candidate_audit.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

MPAG_SEEDS = (20262101, 20262102, 20262103, 20262104, 20262105)
MPAG_EXPERIMENTS = [{
    "dataset": "middle_phalanx_age_group",
    "aeon_name": "MiddlePhalanxOutlineAgeGroup",
    "model": "extra_trees_current12",
}]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "mpag_extra_trees")
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument(
        "--policies", nargs="+",
        default=[
            "margin_top25", "random_matched", "length_balanced",
            "short_weighted_invsqrt", "stable_short_invsqrt",
        ],
        choices=list(runner.ALL_POLICIES),
    )
    p.add_argument("--max-cases", type=int, default=12)
    p.add_argument("--budget-cap", type=int, default=5000)
    args = p.parse_args()
    report = runner.run(
        args.out,
        cache=args.aeon_cache,
        seeds=MPAG_SEEDS,
        max_cases=args.max_cases,
        budget_cap=args.budget_cap,
        policies=tuple(args.policies),
        experiments=MPAG_EXPERIMENTS,
    )
    print(json.dumps({
        "wall_seconds": round(report["wall_seconds"], 1),
        "n_rows": len(report["rows"]),
        "pooled": {
            k: {
                "L3": v["L3plus_count"],
                "L4": v["L4plus_count"],
                "L5": v["L5plus_count"],
                "issued": v["issued_count"],
                "mean_calls": v["mean_model_calls"],
                "max_calls": v["cost"]["max_model_calls"],
            }
            for k, v in report["pooled_summary"].items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
