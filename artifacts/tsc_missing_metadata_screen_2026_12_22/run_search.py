#!/usr/bin/env python3
"""TRAIN-only screen/dev runner for 108 missing-metadata TSC candidate set.

Strict guard rejects any split != "train" before the underlying aeon loader is
called. Never requests split="test". Writes only under this directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_only_common import (  # noqa: E402
    frozen_dev,
    guard_real_self_test,
    guard_self_test,
    install_train_only_guard,
    load_official_train,
)

CANDIDATES = {
    "InsectWingbeatSound": {"key": "insect_wingbeat_sound"},
    "BoneIntensitiesAgeGroup": {"key": "bone_intensities_age_group"},
    "BoneProbAgeGroup": {"key": "bone_prob_age_group"},
    "MixedShapesRegularTrain": {"key": "mixed_shapes_regular_train"},
    "AconityMINIPrinterSmall": {"key": "aconity_miniprinter_small"},
    "Covid3Month_disc": {"key": "covid3month_disc"},
    "EpilepticSeizures": {"key": "epileptic_seizures"},
    "FloodModeling1_disc": {"key": "flood_modeling1_disc"},
    "ButtonPress": {"key": "button_press"},
    "LowCost": {"key": "low_cost"},
}
SCREEN_SEEDS = (20262101,)
DEV_SEEDS = tuple(range(20262101, 20262106))
DEFAULT_MODELS = ("logreg_flat", "extra_trees_current12")
DEFAULT_CONFIG = "mixed_b25"
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/tsc_missing_metadata_screen_2026_12_22/protocol.md"
SUBSAMPLE_N = 1500
SUBSAMPLE_SEED = 20262100


def load_train_for_screen(aeon_name: str, cache: Path) -> dict[str, Any]:
    """Guarded official TRAIN load, with documented stratified subsample if n>5000."""
    d = load_official_train(aeon_name, cache)
    d["official_n"] = int(len(d["y"]))
    d["subsampled"] = False
    if len(d["y"]) > 5000:
        idx = np.arange(len(d["y"]))
        keepl, _ = train_test_split(
            idx, train_size=SUBSAMPLE_N, stratify=d["y"],
            random_state=SUBSAMPLE_SEED,
        )
        keepl = np.sort(keepl.astype(int))
        d["windows"] = np.ascontiguousarray(d["windows"][keepl])
        d["y"] = np.asarray(d["y"][keepl], dtype=int)
        d["subsampled"] = True
    return d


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

    # Replace frozen run_dev loader with guarded (and, if needed, subsampled) loader.
    frozen_dev.load_official_split = lambda name, split, cache: (
        load_train_for_screen(name, cache) if split == "train" else
        (_ for _ in ()).throw(ValueError(f"forbidden split {split!r}"))
    )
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
            d = None
            err = None
            for attempt in (1, 2):  # at most one retry
                try:
                    d = load_train_for_screen(aeon_name, Path(args.cache))
                    break
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                    if attempt == 1:
                        time.sleep(5)
            if d is None:
                preflight[aeon_name] = {
                    "aeon_name": aeon_name, "dataset_key": dkey,
                    "split_loaded": "train",
                    "official_test_arrays_read": False,
                    "status": "load_failed",
                    "attempts": 2,
                    "error": err,
                    "load_seconds": float(time.time() - t0),
                }
                preflight_path.write_text(json.dumps(preflight, indent=2) + "\n")
                print(json.dumps({"PREFLIGHT_FAILED": aeon_name, "error": err}), flush=True)
                continue
            windows, y, classes = d["windows"], d["y"], d["classes"]
            preflight[aeon_name] = {
                "aeon_name": aeon_name,
                "dataset_key": dkey,
                "split_loaded": "train",
                "official_test_arrays_read": False,
                "status": "ok",
                "shape_T_C": [int(windows.shape[1]), int(windows.shape[2])],
                "n_train_official": int(d["official_n"]),
                "subsampled": bool(d["subsampled"]),
                "subsample_n": int(len(y)) if d["subsampled"] else None,
                "subsample_seed": SUBSAMPLE_SEED if d["subsampled"] else None,
                "n_train_used": int(len(y)),
                "classes": list(map(str, classes)),
                "class_counts_train": {
                    str(c): int((y == i).sum()) for i, c in enumerate(classes)
                },
                "load_seconds": float(time.time() - t0),
            }
            preflight_path.write_text(json.dumps(preflight, indent=2) + "\n")
            print(json.dumps({
                "PREFLIGHT": aeon_name,
                "T": int(windows.shape[1]),
                "C": int(windows.shape[2]),
                "n_official": int(d["official_n"]),
                "n_used": int(len(y)),
                "subsampled": bool(d["subsampled"]),
                "class_counts": preflight[aeon_name]["class_counts_train"],
                "load_seconds": round(time.time() - t0, 2),
            }), flush=True)
        if preflight[aeon_name].get("status") != "ok":
            continue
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
