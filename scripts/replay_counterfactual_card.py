#!/usr/bin/env python3
"""Replay an executable counterfactual intervention card (PASS/FAIL)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from aeon.datasets import load_classification
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.contrastive import make_components
from beaconxai.verified_counterfactual import splice

DATASETS = {
    "epilepsy": "Epilepsy",
    "cricket": "Cricket",
    "electric_devices": "ElectricDevices",
    "japanese_vowels_eq": "JapaneseVowels_eq",
}


def _load(card: dict, cache: Path):
    key = card.get("dataset")
    if key not in DATASETS:
        raise ValueError(f"unsupported card dataset {key!r}")
    x_raw, y_raw = load_classification(
        name=DATASETS[key], split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    return windows, y, classes


def _model(card: dict, windows: np.ndarray, y: np.ndarray, tr: np.ndarray):
    m = card["model"]
    clf = ExtraTreesClassifier(
        n_estimators=int(m.get("n_estimators", 300)),
        max_features=m.get("max_features", "sqrt"),
        min_samples_leaf=int(m.get("min_samples_leaf", 1)),
        random_state=int(card["split_seed"]),
        n_jobs=-1,
    )
    clf.fit(time_series_window_features(windows[tr], n_fft_bands=4), y[tr])
    return clf


def _predict_windows(clf, windows: np.ndarray) -> np.ndarray:
    feat = time_series_window_features(windows, n_fft_bands=4)
    return np.asarray(clf.predict_proba(feat), dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("card", type=Path)
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    card = json.loads(args.card.read_text())
    status0 = str(card.get("status", ""))
    if status0 not in {"refusal", "working_certified_transport_verified",
                       "working_certified_transport_failed", "verified_card"}:
        raise ValueError(f"unknown card status {status0!r}")
    windows, y, classes = _load(card, args.aeon_cache)
    if classes != list(card["classes"]):
        raise ValueError("card classes do not match dataset classes")
    tr, _ = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y,
        random_state=int(card["split_seed"]),
    )
    tr = np.sort(tr.astype(int))
    clf = _model(card, windows, y, tr)
    idx = int(card["split"]["official_train_index"])
    x = windows[idx]
    pred_idx = int(card["prediction"]["baseline_class"])
    target = int(card["prediction"]["target_class"])
    components = make_components(
        windows.shape[1:],
        int(card.get("recipe", {}).get("time_bins", 10)),
        group_mode="all_channels",
    )
    baseline_probs = _predict_windows(clf, x[None])[0]
    baseline = int(clf.classes_[np.argmax(baseline_probs)])
    print(f"baseline: {baseline} (claimed {pred_idx})")
    status = baseline == pred_idx

    if status0 == "refusal":
        from itertools import combinations
        taper = 2
        working = [int(v) for v in card["donors"]["working"]]
        masks = [m for k in (1, 2, 3)
                 for m in combinations(range(10), k)]
        preds = []
        for donor_idx in working[:2]:
            edits = [
                splice(x, windows[donor_idx], components, list(m), taper=taper)
                for m in masks
            ]
            probs = _predict_windows(clf, np.stack(edits))
            preds.append(clf.classes_[np.argmax(probs, axis=1)])
        counts = {
            "donor0_flip_count": int(np.sum(preds[0] == target)),
            "donor1_flip_count": int(np.sum(preds[1] == target)),
            "both_flip_count": int(np.sum(
                (preds[0] == target) & (preds[1] == target)
            )),
        }
        claimed = card["refusal_evidence"]
        print("refusal replay counts:", counts)
        ok = all(counts[k] == int(claimed[k]) for k in counts)
        ok &= counts["both_flip_count"] == 0
        status &= ok
        print("PASS" if status else "FAIL")
        if not status:
            raise SystemExit(1)
        return

    mask = [int(v) for v in card["recipe"]["mask_bins"]]
    taper = int(card["recipe"]["taper_samples"])
    for group in ("working", "heldout"):
        for rec in card["outcomes"][group]:
            donor_idx = int(rec["donor_train_index"])
            edited = splice(x, windows[donor_idx], components, mask, taper=taper)
            probs = _predict_windows(clf, edited[None])[0]
            pred = int(clf.classes_[np.argmax(probs)])
            claimed = bool(rec["flip_to_target"])
            ok = (pred == target) == claimed
            status &= ok
            print(
                f"{group} donor {donor_idx}: predicted {pred}, "
                f"target {target}, claimed_flip={claimed}, "
                f"{'OK' if ok else 'FAIL'}"
            )
    print("PASS" if status else "FAIL")
    if not status:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
