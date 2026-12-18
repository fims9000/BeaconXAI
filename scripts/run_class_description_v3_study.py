#!/usr/bin/env python3
"""Exploratory v3 class-description study: threshold+BIC + continuous readout."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import run_class_description_study as study

PROTOCOL = "artifacts/class_descriptions_v3_protocol_2026-12-18.md"
DESCRIPTION_V3_KWARGS = dict(
    quantiles=(0.25, 0.5, 0.75),
    max_features_per_class=10,
    lambda_cost=0.0,
    stability_weight=0.05,
    min_gain=0.0,
    min_support_count=3,
    pool_size=80,
    alpha=1.0,
    stability_splits=5,
    stability_fraction=0.8,
    selection_stability_splits=3,
    use_tree_conjunctions=False,
    complexity_penalty="bic",
    bic_multiplier=1.0,
    seed=study.SEED,
)


def run(out: Path, *, aeon_cache: Path = study.AEON_CACHE,
        which: list[str] | None = None):
    return study.run(
        out,
        aeon_cache=aeon_cache,
        which=which,
        protocol=PROTOCOL,
        description_model_kwargs=DESCRIPTION_V3_KWARGS,
        description_readout="continuous",
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path,
                   default=Path("results/class_description_study_v3"))
    p.add_argument("--aeon-cache", type=Path, default=study.AEON_CACHE)
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in study.DATASETS])
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets)


if __name__ == "__main__":
    main()
