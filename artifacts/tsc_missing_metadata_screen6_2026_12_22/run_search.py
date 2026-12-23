#!/usr/bin/env python3
"""TRAIN-only screen/dev runner for 6 remaining tsc_zenodo keys (22-23 Dec 2026).

Strict guard rejects any split != "train" before the underlying aeon loader is
called. Never requests split="test". Writes only under this directory.

Preflight stops before load for TRAIN files >50 MB or records with no base
TRAIN .ts and only a huge archive (S2Agri-17/34 zip ~27.9 GB each, Skoda TRAIN
~775.8 MB). Feasible datasets are guard-loaded official TRAIN only, with a
frozen T_cap=1500 right-zero-pad/truncate rectifier (as in screen5). Screen is
skipped for C>9 channels.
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
)

CANDIDATES = {
    "IRDS-SAR": {"key": "irds_sar"},
    "KINECAL-3WFV": {"key": "kinecal_3wfv"},
    "S2Agri-17": {"key": "s2agri_17"},
    "S2Agri-34": {"key": "s2agri_34"},
    "Skoda": {"key": "skoda"},
    "UIPRMD-SL-C": {"key": "uiprmd_sl_c"},
}
# Pre-filtered from Zenodo record API metadata only (no arrays); see
# prefilter_skips.json for full file/size details.
PREFILTER = {
    "S2Agri-17": {
        "train_ts_bytes": 0,
        "record_total_bytes": 27880132210,
        "reason": (
            "no base TRAIN .ts (only S2Agri-17.zip, 27,880,132,210 bytes = "
            "27.88 GB > 50 MB); aeon loader would download full archive then "
            "fail looking for S2Agri-17_TRAIN.ts / S2Agri-17_TEST.ts"
        ),
    },
    "S2Agri-34": {
        "train_ts_bytes": 0,
        "record_total_bytes": 27887172459,
        "reason": (
            "no base TRAIN .ts (only S2Agri-34.zip, 27,887,172,459 bytes = "
            "27.89 GB > 50 MB); aeon loader would download full archive then "
            "fail looking for S2Agri-34_TRAIN.ts / S2Agri-34_TEST.ts"
        ),
    },
    "Skoda": {
        "train_ts_bytes": 775803285,
        "record_total_bytes": 970037051,
        "reason": (
            "TRAIN .ts is 775,803,285 bytes (~775.8 MB) > 50 MB preflight cap; "
            "not downloaded/loaded"
        ),
    },
}
SCREEN_SEEDS = (20262101,)
DEV_SEEDS = tuple(range(20262101, 20262106))
DEFAULT_MODELS = ("logreg_flat", "extra_trees_current12")
DEFAULT_CONFIG = "mixed_b25"
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/tsc_missing_metadata_screen6_2026_12_22/protocol.md"
SUBSAMPLE_N = 1500
SUBSAMPLE_SEED = 20262100
T_CAP = 1500


def _rectify_sequences(seqs: list[np.ndarray], *, was_ragged: bool) -> tuple[np.ndarray, dict[str, Any]]:
    """Frozen right-zero-pad / right-truncate rectifier at T_cap=1500."""
    lens = np.asarray([a.shape[1] for a in seqs], dtype=int)
    C = int(seqs[0].shape[0])
    max_T = int(lens.max())
    min_T = int(lens.min())
    if not was_ragged and min_T == max_T and max_T <= T_CAP:
        arr = np.stack(seqs, axis=0)
        return arr, {
            "ragged_unequal_length": False,
            "rectifier_applied": False,
            "truncated": False,
            "original_T_min": min_T,
            "original_T_median": float(np.median(lens)),
            "original_T_p95": float(np.percentile(lens, 95)),
            "original_T_max": max_T,
            "T_cap": T_CAP,
            "resulting_T": max_T,
            "padding": "none (equal-length T<=T_cap)",
        }
    target_T = T_CAP if max_T > T_CAP else max_T
    arr = np.zeros((len(seqs), C, target_T), dtype=np.float64)
    for i, a in enumerate(seqs):
        L = min(int(a.shape[1]), target_T)
        arr[i, :, :L] = a[:, :L]
    return arr, {
        "ragged_unequal_length": bool(was_ragged),
        "rectifier_applied": True,
        "truncated": bool(max_T > target_T),
        "original_T_min": min_T,
        "original_T_median": float(np.median(lens)),
        "original_T_p95": float(np.percentile(lens, 95)),
        "original_T_max": max_T,
        "T_cap": int(target_T),
        "resulting_T": int(target_T),
        "padding": (
            "right zero-pad shorter / right-truncate >T_cap"
            if was_ragged else
            "right-truncate only (equal-length T>T_cap); no padding"
            if max_T > target_T else "none"
        ),
    }


def load_train_for_screen(aeon_name: str, cache: Path) -> dict[str, Any]:
    """Guarded official TRAIN load with frozen T_cap=1500 rectifier."""
    import aeon.datasets as aeon_datasets
    from train_only_common import _INSTALLED_GUARD

    if _INSTALLED_GUARD is None:
        raise RuntimeError("train-only guard not installed")
    if aeon_datasets.load_classification is not _INSTALLED_GUARD:
        raise RuntimeError("aeon load_classification is not the installed guard")
    x_raw, y_raw = aeon_datasets.load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    was_ragged = False
    seqs: list[np.ndarray] | None = None
    try:
        arr = np.asarray(x_raw, dtype=np.float64)
        if arr.ndim == 3 and np.isfinite(arr).all():
            seqs = [arr[i] for i in range(arr.shape[0])]
            was_ragged = False
        else:
            raise ValueError("not rectangular")
    except Exception:
        if not (isinstance(x_raw, (list, tuple)) or getattr(x_raw, "dtype", None) == object):
            raise
        seqs = []
        for item in x_raw:
            a = np.asarray(item, dtype=np.float64)
            if a.ndim == 1:
                a = a[None, :]
            if a.ndim != 2 or not np.isfinite(a).all():
                raise ValueError("expected finite 2-D (C,T) series")
            seqs.append(a)
        if not seqs or not all(a.shape[0] == seqs[0].shape[0] for a in seqs):
            raise ValueError("inconsistent or missing channel dimension")
        was_ragged = True
    assert seqs is not None
    arr, rect_info = _rectify_sequences(seqs, was_ragged=was_ragged)
    x_arr = np.asarray(arr, dtype=np.float64)
    if x_arr.ndim != 3 or not np.isfinite(x_arr).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_arr.transpose(0, 2, 1))
    d = {"windows": windows, "y": y, "classes": classes, "split": "train", **rect_info}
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
            if aeon_name in PREFILTER:
                pf = PREFILTER[aeon_name]
                preflight[aeon_name] = {
                    "aeon_name": aeon_name,
                    "dataset_key": dkey,
                    "split_loaded": "none (prefiltered before load)",
                    "official_test_arrays_read": False,
                    "status": "skipped_prefilter",
                    "train_ts_bytes": pf["train_ts_bytes"],
                    "record_total_bytes": pf["record_total_bytes"],
                    "reason": pf["reason"],
                    "load_seconds": 0.0,
                }
                preflight_path.write_text(json.dumps(preflight, indent=2) + "\n")
                print(json.dumps({"PREFLIGHT_SKIPPED_PREFILTER": aeon_name,
                                  "reason": pf["reason"]}), flush=True)
                continue
            t0 = time.time()
            d = None
            err = None
            for attempt in (1, 2):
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
                "resulting_shape_n_T_C": [int(windows.shape[0]), int(windows.shape[1]), int(windows.shape[2])],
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
                **{k: d.get(k) for k in (
                    "ragged_unequal_length", "rectifier_applied", "truncated",
                    "original_T_min", "original_T_median", "original_T_p95",
                    "original_T_max", "T_cap", "resulting_T", "padding",
                ) if k in d},
            }
            if int(windows.shape[2]) > 9:
                preflight[aeon_name]["status"] = (
                    "skipped_gt12_channels" if int(windows.shape[2]) > 12
                    else "skipped_gt9_channels"
                )
            preflight_path.write_text(json.dumps(preflight, indent=2) + "\n")
            print(json.dumps({
                "PREFLIGHT": aeon_name,
                "T": int(windows.shape[1]),
                "C": int(windows.shape[2]),
                "n_official": int(d["official_n"]),
                "n_used": int(len(y)),
                "subsampled": bool(d["subsampled"]),
                "classes": list(map(str, classes)),
                "class_counts": preflight[aeon_name]["class_counts_train"],
                "load_seconds": round(time.time() - t0, 2),
                "status": preflight[aeon_name]["status"],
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
