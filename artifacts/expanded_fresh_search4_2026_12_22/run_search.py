#!/usr/bin/env python3
"""TRAIN-only screening / 5-seed development runner (22 Dec 2026 search).

Uses the frozen donor-isolated block implementation from
`artifacts/next_clean_candidate_2026_12_19/run_dev.py` with its loader
replaced by the strict TRAIN-only guarded loader. Never requests split="test".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "expanded_fresh_search_2026_12_22"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PREV))

from train_only_common import (  # noqa: E402
    frozen_dev,
    guard_real_self_test,
    guard_self_test,
    install_train_only_guard,
    json_safe,
    load_official_train,
    load_official_split,
)

CANDIDATES = {
    "ACSF1": {"key": "acsf1"},
    "Colposcopy": {"key": "colposcopy"},
    "ECG200": {"key": "ecg200"},
    "Epilepsy2": {"key": "epilepsy2"},
    "GunPointAgeSpan": {"key": "gun_point_age_span"},
    "GunPointMaleVersusFemale": {"key": "gun_point_male_versus_female"},
    "GunPointOldVersusYoung": {"key": "gun_point_old_versus_young"},
    "MelbournePedestrian": {"key": "melbourne_pedestrian"},
    "MixedShapesSmallTrain": {"key": "mixed_shapes_small_train"},
    "NerveDamage": {"key": "nerve_damage"},
    "Worms": {"key": "worms"},
}
SCREEN_SEEDS = (20262101,)
DEV_SEEDS = tuple(range(20262101, 20262106))
DEFAULT_MODELS = ("logreg_flat", "mlp_flat")
DEFAULT_CONFIG = "mixed_b25"
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/expanded_fresh_search4_2026_12_22/protocol.md"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["screen", "dev"], required=True)
    p.add_argument("--datasets", nargs="+", default=list(CANDIDATES.keys()))
    p.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = p.parse_args()

    seeds = tuple(args.seeds) if args.seeds else (
        SCREEN_SEEDS if args.stage == "screen" else DEV_SEEDS
    )
    out_root = HERE / ("screen" if args.stage == "screen" else "dev")
    (out_root / "features").mkdir(parents=True, exist_ok=True)

    install_info = install_train_only_guard()
    self_test = guard_self_test()
    real_test = guard_real_self_test(Path(args.cache))
    guard_report = {
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "stage": args.stage,
        "install": install_info,
        "injected_fake_loader_self_test": self_test,
        "real_guard_self_test": real_test,
    }
    (HERE / "loader_guard_self_test.json").write_text(
        json.dumps(guard_report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"GUARD_SELF_TEST_OK": True, "install": install_info}), flush=True)

    # Replace frozen run_dev loader with guarded loader and force overwrite.
    frozen_dev.load_official_split = load_official_split
    frozen_dev.args_force = True
    frozen_dev.PROTOCOL = PROTOCOL

    preflight_path = out_root / "dataset_preflight.json"
    preflight: dict[str, Any] = {}
    if preflight_path.exists():
        preflight = json.loads(preflight_path.read_text())

    for aeon_name in args.datasets:
        if aeon_name not in CANDIDATES:
            raise SystemExit(f"unknown dataset {aeon_name}")
        dkey = CANDIDATES[aeon_name]["key"]
        if aeon_name not in preflight:
            t0 = time.time()
            d = load_official_train(aeon_name, Path(args.cache))
            windows, y, classes = d["windows"], d["y"], d["classes"]
            preflight[aeon_name] = {
                "aeon_name": aeon_name,
                "dataset_key": dkey,
                "split_loaded": "train",
                "official_test_arrays_read": False,
                "shape_T_C": [int(windows.shape[1]), int(windows.shape[2])],
                "n_train_official": int(len(y)),
                "classes": list(map(str, classes)),
                "class_counts_train": {
                    str(c): int((y == i).sum()) for i, c in enumerate(classes)
                },
                "load_seconds": float(time.time() - t0),
            }
            preflight_path.write_text(
                json.dumps(preflight, indent=2, ensure_ascii=False) + "\n"
            )
            print(json.dumps({
                "PREFLIGHT": aeon_name,
                "T": int(windows.shape[1]),
                "C": int(windows.shape[2]),
                "n": int(len(y)),
                "class_counts": preflight[aeon_name]["class_counts_train"],
            }), flush=True)
        for model_name in args.models:
            t0 = time.time()
            res = frozen_dev.run_block(
                out=out_root,
                cache=Path(args.cache),
                aeon_name=aeon_name,
                dataset_key=dkey,
                model_name=model_name,
                config_name=args.config,
                candidate_selection="length_balanced",
                seeds=seeds,
            )
            print(json.dumps({
                "BLOCK_DONE": res,
                "stage": args.stage,
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)


if __name__ == "__main__":
    main()
