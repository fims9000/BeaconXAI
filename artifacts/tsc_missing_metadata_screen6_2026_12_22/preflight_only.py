#!/usr/bin/env python3
"""Guarded TRAIN-only preflight for screen6 candidates."""
from __future__ import annotations
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_only_common import (guard_real_self_test, guard_self_test,
                               install_train_only_guard)
from run_search import (CANDIDATES, DEFAULT_CACHE, PREFILTER, PROTOCOL,
                        SUBSAMPLE_SEED, load_train_for_screen)

install_info = install_train_only_guard()
selftest = guard_self_test()
real = guard_real_self_test(DEFAULT_CACHE)
(HERE / "loader_guard_self_test.json").write_text(json.dumps({
    "protocol": PROTOCOL, "official_test_arrays_read": False, "stage": "preflight",
    "install": install_info, "injected_fake_loader_self_test": selftest,
    "real_guard_self_test": real}, indent=2) + "\n")
print(json.dumps({"GUARD_SELF_TEST_OK": True}), flush=True)

preflight = {}
for aeon_name in CANDIDATES:
    dkey = CANDIDATES[aeon_name]["key"]
    if aeon_name in PREFILTER:
        pf = PREFILTER[aeon_name]
        preflight[aeon_name] = {
            "aeon_name": aeon_name, "dataset_key": dkey,
            "split_loaded": "none (prefiltered before load)",
            "official_test_arrays_read": False,
            "status": "skipped_prefilter",
            "train_ts_bytes": pf["train_ts_bytes"],
            "record_total_bytes": pf["record_total_bytes"],
            "reason": pf["reason"], "load_seconds": 0.0}
        print(json.dumps({"PREFLIGHT_SKIPPED_PREFILTER": aeon_name,
                          "reason": pf["reason"]}), flush=True)
        continue
    t0 = time.time(); d = None; err = None
    for attempt in (1, 2):
        try:
            d = load_train_for_screen(aeon_name, DEFAULT_CACHE); break
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            if attempt == 1: time.sleep(5)
    if d is None:
        preflight[aeon_name] = {"aeon_name": aeon_name, "dataset_key": dkey,
            "split_loaded": "train", "official_test_arrays_read": False,
            "status": "load_failed", "attempts": 2, "error": err,
            "load_seconds": float(time.time()-t0)}
        print(json.dumps({"PREFLIGHT_FAILED": aeon_name, "error": err}), flush=True)
        continue
    w, y, classes = d["windows"], d["y"], d["classes"]
    entry = {"aeon_name": aeon_name, "dataset_key": dkey, "split_loaded": "train",
        "official_test_arrays_read": False, "status": "ok",
        "shape_T_C": [int(w.shape[1]), int(w.shape[2])],
        "resulting_shape_n_T_C": [int(w.shape[0]), int(w.shape[1]), int(w.shape[2])],
        "n_train_official": int(d["official_n"]), "subsampled": bool(d["subsampled"]),
        "subsample_n": int(len(y)) if d["subsampled"] else None,
        "subsample_seed": SUBSAMPLE_SEED if d["subsampled"] else None,
        "n_train_used": int(len(y)), "classes": list(map(str, classes)),
        "class_counts_train": {str(c): int((y==i).sum()) for i,c in enumerate(classes)},
        "load_seconds": float(time.time()-t0)}
    for k in ("ragged_unequal_length","rectifier_applied","truncated",
              "original_T_min","original_T_median","original_T_p95",
              "original_T_max","T_cap","resulting_T","padding"):
        if k in d: entry[k] = d[k]
    if entry["shape_T_C"][1] > 9:
        entry["status"] = ("skipped_gt12_channels" if entry["shape_T_C"][1] > 12
                           else "skipped_gt9_channels")
    preflight[aeon_name] = entry
    print(json.dumps({"PREFLIGHT": entry}), flush=True)
(HERE / "screen").mkdir(exist_ok=True)
(HERE / "screen" / "dataset_preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
