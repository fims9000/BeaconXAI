#!/usr/bin/env python3
"""Strict TRAIN-only guard + frozen donor-isolated helpers for 22 Dec 2026 search.

The aeon loader is wrapped so ANY split other than the exact string "train" is
rejected BEFORE the underlying loader is called. The guard is also installed
as `aeon.datasets.load_classification` and on already-imported repository
module aliases. Self-tests prove forbidden splits make zero underlying calls.

Feature extraction, model factories, config lengths, and SC-core/SC-full
definitions are imported from the frozen
`artifacts/next_clean_candidate_2026_12_19/run_dev.py` (never edited).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import aeon.datasets as aeon_datasets
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_beacon_explainer_benchmark as rbeb

_NEXT_DEV_PATH = ROOT / "artifacts/next_clean_candidate_2026_12_19/run_dev.py"
_spec = importlib.util.spec_from_file_location(
    "expanded_frozen_next_clean_run_dev", _NEXT_DEV_PATH
)
frozen_dev = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = frozen_dev
_spec.loader.exec_module(frozen_dev)

_ORIGINAL_LOAD_CLASSIFICATION = aeon_datasets.load_classification
_CALL_LOG = {"n_underlying_calls": 0}
_INSTALLED_GUARD = None


def make_train_only_guard(orig):
    """Return a wrapper that rejects any split != 'train' before calling orig."""

    def guarded(*args, **kwargs):
        split = kwargs.get("split", None)
        if split is None and len(args) >= 2:
            split = args[1]
        if split != "train":
            raise ValueError(
                f"forbidden split {split!r}: only official TRAIN may be loaded"
            )
        if "split" in kwargs:
            kwargs["split"] = "train"
        elif len(args) >= 2:
            args = list(args)
            args[1] = "train"
            args = tuple(args)
        else:
            kwargs["split"] = "train"
        _CALL_LOG["n_underlying_calls"] += 1
        return orig(*args, **kwargs)

    return guarded


def install_train_only_guard() -> dict[str, Any]:
    """Install the guard globally and on all already-imported module aliases."""
    global _INSTALLED_GUARD
    guarded = make_train_only_guard(_ORIGINAL_LOAD_CLASSIFICATION)
    _INSTALLED_GUARD = guarded
    aeon_datasets.load_classification = guarded
    patched = []
    for mod_name, mod in (
        ("scripts.build_counterfactual_card", base),
        ("scripts.build_counterfactual_card_pack", pack),
        ("scripts.run_beacon_explainer_benchmark", rbeb),
        ("frozen_next_clean_run_dev", frozen_dev),
    ):
        if hasattr(mod, "load_classification"):
            setattr(mod, "load_classification", guarded)
            patched.append(mod_name)
    return {
        "installed": True,
        "aeon_datasets_load_classification_guarded": (
            aeon_datasets.load_classification is guarded
        ),
        "patched_module_aliases": patched,
    }


def guard_self_test() -> dict[str, Any]:
    """Prove forbidden splits are rejected before the underlying loader runs."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_loader(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        return ("should_not_be_reached_for_bad_split", None)

    g = make_train_only_guard(fake_loader)
    rejected = []
    for bad in ("test", "TEST", "validation", "val", "", None):
        try:
            g(name="__guard_self_test__", split=bad)
        except ValueError as exc:
            rejected.append({"split": repr(bad), "error": str(exc)})
        else:
            raise AssertionError(f"guard failed to reject split={bad!r}")
    if calls:
        raise AssertionError(
            f"underlying loader called for forbidden splits: {calls}"
        )
    # Allowed path: exactly one underlying call, with split forced to train.
    _ = g(name="__guard_self_test__", split="train")
    if len(calls) != 1 or calls[0][1].get("split") != "train":
        raise AssertionError(f"allowed train call malformed: {calls}")
    return {
        "ok": True,
        "forbidden_splits_rejected": rejected,
        "underlying_calls_for_forbidden_splits": 0,
        "allowed_train_calls": len(calls),
        "allowed_call_kwargs_split": calls[0][1].get("split"),
    }


def load_official_train(aeon_name: str, cache: Path) -> dict[str, Any]:
    """Load official TRAIN only through the installed guarded aeon loader."""
    if _INSTALLED_GUARD is None:
        raise RuntimeError("train-only guard not installed")
    if aeon_datasets.load_classification is not _INSTALLED_GUARD:
        raise RuntimeError("aeon load_classification is not the installed guard")
    x_raw, y_raw = aeon_datasets.load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return {"windows": windows, "y": y, "classes": classes, "split": "train"}


def load_official_split(aeon_name: str, split: str, cache: Path) -> dict[str, Any]:
    """Frozen run_dev.load_official_split-compatible strict wrapper."""
    if split != "train":
        raise ValueError(
            f"forbidden split {split!r}: only official TRAIN may be loaded"
        )
    return load_official_train(aeon_name, cache)


def guard_real_self_test(cache: Path) -> dict[str, Any]:
    """Attempt forbidden real calls and verify zero underlying aeon calls."""
    if _INSTALLED_GUARD is None:
        raise RuntimeError("train-only guard not installed")
    before = int(_CALL_LOG["n_underlying_calls"])
    wrapper_errors = []
    # Own wrapper rejects before even reaching the guard.
    try:
        load_official_split("PowerCons", "test", cache)
    except ValueError as exc:
        wrapper_errors.append(str(exc))
    else:
        raise AssertionError("own loader wrapper failed to reject split='test'")
    # Global monkeypatched aeon entry point rejects before original call.
    try:
        aeon_datasets.load_classification(
            name="PowerCons", split="test", extract_path=str(cache)
        )
    except ValueError as exc:
        global_errors = [str(exc)]
    else:
        raise AssertionError("guarded aeon loader failed to reject split='test'")
    after = int(_CALL_LOG["n_underlying_calls"])
    if after != before:
        raise AssertionError(
            f"underlying loader called during forbidden self-test: {before}->{after}"
        )
    return {
        "ok": True,
        "own_wrapper_test_split_rejection": wrapper_errors,
        "global_guard_test_split_rejection": global_errors,
        "underlying_calls_before": before,
        "underlying_calls_after": after,
        "zero_underlying_calls_for_test": after == before,
    }


def json_safe(obj: Any) -> Any:
    return frozen_dev._json_safe(obj)
