#!/usr/bin/env python3
"""Launcher for frozen artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py
with a TRAIN-only guard + documented ragged zero-pad rectifier for Asphalt*_Uni.

Never edits existing files; only intercepts aeon.datasets.load_classification
before run_dev_120 imports it. Any split != 'train' is rejected before the
original aeon loader is called.
"""
from __future__ import annotations
import runpy
import sys
from pathlib import Path
import numpy as np
import aeon.datasets as aeon_datasets

ROOT = Path(__file__).resolve().parents[2]
_ORIG = aeon_datasets.load_classification


def _guard_rectify(*args, **kwargs):
    split = kwargs.get("split", None)
    if split is None and len(args) >= 2:
        split = args[1]
    if split != "train":
        raise ValueError(f"forbidden split {split!r}: only official TRAIN may be loaded")
    if "split" in kwargs:
        kwargs["split"] = "train"
    elif len(args) >= 2:
        args = list(args); args[1] = "train"; args = tuple(args)
    else:
        kwargs["split"] = "train"
    x_raw, y_raw = _ORIG(*args, **kwargs)
    try:
        arr = np.asarray(x_raw, dtype=np.float64)
        if not (arr.ndim == 3 and np.isfinite(arr).all()):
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
            raise ValueError("inconsistent/missing channel dimension")
        lens = np.asarray([a.shape[1] for a in seqs], dtype=int)
        T_cap = int(min(int(lens.max()), 1500))
        C = int(seqs[0].shape[0])
        arr = np.zeros((len(seqs), C, T_cap), dtype=np.float64)
        for i, a in enumerate(seqs):
            L = min(int(a.shape[1]), T_cap)
            arr[i, :, :L] = a[:, :L]
        print(f"RAGGED_RECTIFIED T_cap={T_cap} original_max={int(lens.max())} n={len(seqs)}", flush=True)
    return arr, np.asarray(y_raw)


aeon_datasets.load_classification = _guard_rectify
target = ROOT / "artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py"
sys.argv = [str(target)] + sys.argv[1:]
runpy.run_path(str(target), run_name="__main__")
