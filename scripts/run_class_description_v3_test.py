#!/usr/bin/env python3
"""Frozen confirmatory TEST run of the v3 class-description study."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import run_class_description_study as study
from scripts.run_class_description_v3_study import DESCRIPTION_V3_KWARGS

PROTOCOL = "artifacts/class_descriptions_v3_test_protocol_2026-12-18.md"


def run(out: Path, *, aeon_cache: Path = study.AEON_CACHE,
        which: list[str] | None = None,
        bootstrap_replicates: int = 2000):
    return study.run(
        out,
        aeon_cache=aeon_cache,
        which=which,
        protocol=PROTOCOL,
        description_model_kwargs=DESCRIPTION_V3_KWARGS,
        description_readout="continuous",
        mode="test",
        bootstrap_replicates=bootstrap_replicates,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path,
                   default=Path("results/class_description_study_v3_test"))
    p.add_argument("--aeon-cache", type=Path, default=study.AEON_CACHE)
    p.add_argument("--datasets", nargs="*", default=None,
                   choices=[k for k, _ in study.DATASETS])
    p.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = p.parse_args()
    run(args.out, aeon_cache=args.aeon_cache, which=args.datasets,
        bootstrap_replicates=args.bootstrap_replicates)


if __name__ == "__main__":
    main()
