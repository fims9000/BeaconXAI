#!/usr/bin/env python3
"""TRAIN-only stratified-subsample screen/dev for Sleep (22 Dec 2026).

Strict guard from train_only_common: loads official TRAIN only, rejects any
other split before the underlying aeon loader is called. A deterministic
stratified subsample (random_state=20262101) is taken from official TRAIN.
No official TEST array is requested or read. Frozen donor-isolated
splits/config/features from next_clean run_dev are reused via an in-memory
loader patch.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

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

AEON_NAME = "Sleep"
DATASET_KEY = "sleep"
SUBSAMPLE = 3000
SUBSAMPLE_SEED = 20262101
SCREEN_SEED = 20262101
CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/sleep_subsample_screen_2026_12_22/protocol.md"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["screen", "dev"], required=True)
    p.add_argument("--models", nargs="+", default=["logreg_flat"])
    p.add_argument("--subsample", type=int, default=SUBSAMPLE)
    p.add_argument("--subsample-seed", type=int, default=SUBSAMPLE_SEED)
    p.add_argument("--config", default="mixed_b25")
    args = p.parse_args()

    install_info = install_train_only_guard()
    guard_report = {
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "stage": args.stage,
        "install": install_info,
        "injected_fake_loader_self_test": guard_self_test(),
        "real_guard_self_test": guard_real_self_test(CACHE),
    }
    (HERE / "loader_guard_self_test.json").write_text(
        json.dumps(guard_report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({"GUARD_SELF_TEST_OK": True}), flush=True)

    t0 = time.time()
    try:
        d = load_official_train(AEON_NAME, CACHE)
    except Exception as exc:  # record exact error and stop
        err = {
            "protocol": PROTOCOL,
            "official_test_arrays_read": False,
            "aeon_name": AEON_NAME,
            "split_attempted": "train",
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        (HERE / "train_load_error.json").write_text(
            json.dumps(err, indent=2, ensure_ascii=False) + "\n"
        )
        print(json.dumps({"TRAIN_LOAD_FAILED": err}), flush=True)
        raise
    load_seconds = time.time() - t0
    windows, y, classes = d["windows"], d["y"], d["classes"]
    official_n = int(len(y))
    official_counts = {str(c): int((y == i).sum()) for i, c in enumerate(classes)}

    idx = np.arange(official_n)
    if official_n > args.subsample:
        sub, _ = train_test_split(
            idx, train_size=args.subsample, stratify=y,
            random_state=int(args.subsample_seed),
        )
        sub = np.sort(sub.astype(int))
    else:
        sub = idx
    sub_windows, sub_y = windows[sub], y[sub]
    sub_counts = {
        str(c): int((sub_y == i).sum()) for i, c in enumerate(classes)
    }
    preflight = {
        "protocol": PROTOCOL,
        "aeon_name": AEON_NAME,
        "dataset_key": DATASET_KEY,
        "split_loaded": "train",
        "official_test_arrays_read": False,
        "shape_T_C": [int(windows.shape[1]), int(windows.shape[2])],
        "n_train_official": official_n,
        "classes": [str(c) for c in classes],
        "class_counts_official_train": official_counts,
        "subsample_requested": int(args.subsample),
        "subsample_seed": int(args.subsample_seed),
        "stratified": True,
        "n_subsample": int(len(sub_y)),
        "class_counts_subsample": sub_counts,
        "load_seconds": round(load_seconds, 2),
    }
    (HERE / "dataset_preflight.json").write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False) + "\n"
    )
    (HERE / "subsample_indices.json").write_text(
        json.dumps({
            "official_test_arrays_read": False,
            "subsample_seed": int(args.subsample_seed),
            "subsample_size": int(len(sub)),
            "indices_sorted_ascending": [int(v) for v in sub.tolist()],
        }) + "\n"
    )
    print(json.dumps({"PREFLIGHT_SUBSAMPLE": preflight}), flush=True)

    sub_d = {"windows": sub_windows, "y": sub_y, "classes": classes}
    frozen_dev.load_official_split = lambda name, split, cache: sub_d
    frozen_dev.args_force = True
    frozen_dev.PROTOCOL = PROTOCOL

    out_root = HERE / args.stage
    (out_root / "features").mkdir(parents=True, exist_ok=True)
    seeds = (SCREEN_SEED,) if args.stage == "screen" else tuple(
        range(SCREEN_SEED, SCREEN_SEED + 5)
    )
    for model_name in args.models:
        t1 = time.time()
        res = frozen_dev.run_block(
            out=out_root, cache=CACHE, aeon_name=AEON_NAME,
            dataset_key=DATASET_KEY, model_name=model_name,
            config_name=args.config,
            candidate_selection="length_balanced", seeds=seeds,
        )
        # Annotate saved payload with true official n and subsample metadata.
        fp = Path(res.get("path", out_root / "features" / f"missing.json"))
        if fp.exists():
            payload = json.loads(fp.read_text())
            payload["n_train_official"] = official_n
            payload["n_subsample"] = int(len(sub_y))
            payload["subsample_seed"] = int(args.subsample_seed)
            payload["subsample_stratified"] = True
            payload["subsample_screen"] = True
            payload["class_counts_official_train"] = official_counts
            payload["class_counts_subsample"] = sub_counts
            payload["class_counts_train"] = sub_counts
            fp.write_text(
                json.dumps(frozen_dev._json_safe(payload), indent=1,
                           ensure_ascii=False, allow_nan=False) + "\n"
            )
        print(json.dumps({
            "BLOCK_DONE": res, "stage": args.stage,
            "elapsed": round(time.time() - t1, 1),
        }), flush=True)


if __name__ == "__main__":
    main()
