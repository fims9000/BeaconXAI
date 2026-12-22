#!/usr/bin/env python3
"""TRAIN-only subsampled screen for very large unburned datasets.

Strict guard from train_only_common; loads official TRAIN only. For screening
only, a fixed stratified 1500-window TRAIN subsample is used (rng seed
20262101) because the full TRAIN splits are 25k-44k windows. No TEST read.
Frozen donor-isolated splits/config/features from next_clean run_dev are reused
through a patched in-memory loader.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_only_common import (  # noqa: E402
    frozen_dev, guard_real_self_test, guard_self_test,
    install_train_only_guard, load_official_train,
)

SUBSAMPLE = 1500
CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/expanded_fresh_search6_2026_12_22/protocol.md"
SCREEN_SEED = 20262101


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aeon", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--model", default="logreg_flat")
    p.add_argument("--subsample", type=int, default=SUBSAMPLE)
    a = p.parse_args()
    install_info = install_train_only_guard()
    guard_report = {
        "protocol": PROTOCOL, "official_test_arrays_read": False,
        "install": install_info,
        "injected_fake_loader_self_test": guard_self_test(),
        "real_guard_self_test": guard_real_self_test(CACHE),
    }
    (HERE / "loader_guard_self_test.json").write_text(
        json.dumps(guard_report, indent=2) + "\n"
    )
    print(json.dumps({"GUARD_SELF_TEST_OK": True}), flush=True)
    t0 = time.time()
    d = load_official_train(a.aeon, CACHE)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    rng_state = SCREEN_SEED
    idx = np.arange(len(y))
    if len(idx) > a.subsample:
        sub, _ = train_test_split(
            idx, train_size=a.subsample, stratify=y, random_state=rng_state
        )
        sub = np.sort(sub.astype(int))
        windows, y = windows[sub], y[sub]
    print(json.dumps({
        "PREFLIGHT_SUBSAMPLE": a.aeon, "T": int(windows.shape[1]),
        "C": int(windows.shape[2]), "n_official_train": int(len(idx)),
        "n_subsample": int(len(y)), "classes": [str(c) for c in classes],
        "class_counts_subsample": {
            str(c): int((y == c).sum()) for c in range(len(classes))
        },
        "load_seconds": round(time.time() - t0, 1),
    }), flush=True)
    sub_d = {"windows": windows, "y": y, "classes": classes}
    frozen_dev.load_official_split = lambda name, split, cache: sub_d
    frozen_dev.args_force = True
    frozen_dev.PROTOCOL = PROTOCOL
    out = HERE / "screen"
    (out / "features").mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    res = frozen_dev.run_block(
        out=out, cache=CACHE, aeon_name=a.aeon, dataset_key=a.key,
        model_name=a.model, config_name="mixed_b25",
        candidate_selection="length_balanced", seeds=(SCREEN_SEED,),
    )
    print(json.dumps({"BLOCK_DONE": res, "elapsed": round(time.time() - t1, 1)}), flush=True)


if __name__ == "__main__":
    main()
