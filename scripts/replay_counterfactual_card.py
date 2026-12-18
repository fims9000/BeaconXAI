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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("card", type=Path)
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    card = json.loads(args.card.read_text())
    if not str(card.get("status", "")).startswith((
        "working_certified", "verified_card"
    )):
        print("PASS (refusal card: no counterfactual claim to replay)")
        return
    x_raw, y_raw = load_classification(
        name="Epilepsy", split="train", extract_path=str(args.aeon_cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    tr, _ = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y,
        random_state=int(card["split_seed"]),
    )
    tr = np.sort(tr.astype(int))
    model = ExtraTreesClassifier(
        n_estimators=int(card["model"]["n_estimators"]),
        max_features=card["model"]["max_features"],
        min_samples_leaf=int(card["model"]["min_samples_leaf"]),
        random_state=int(card["split_seed"]),
        n_jobs=-1,
    )
    model.fit(time_series_window_features(windows[tr], n_fft_bands=4), y[tr])
    idx = int(card["split"]["official_train_index"])
    x = windows[idx]
    baseline = int(model.classes_[np.argmax(model.predict_proba(
        time_series_window_features(x[None], n_fft_bands=4)
    )[0])])
    target = int(card["prediction"]["target_class"])
    baseline_claimed = int(card["prediction"]["baseline_class"])
    components = make_components(
        windows.shape[1:],
        int(card["recipe"]["time_bins"]),
        group_mode="all_channels",
    )
    mask = [int(v) for v in card["recipe"]["mask_bins"]]
    taper = int(card["recipe"]["taper_samples"])
    status = True
    print(f"baseline: {baseline} (claimed {baseline_claimed})")
    status &= baseline == baseline_claimed
    for group in ("working", "heldout"):
        for j, rec in enumerate(card["outcomes"][group]):
            donor_idx = int(rec["donor_train_index"])
            edited = splice(x, windows[donor_idx], components, mask, taper=taper)
            probs = model.predict_proba(
                time_series_window_features(edited[None], n_fft_bands=4)
            )[0]
            pred = int(model.classes_[np.argmax(probs)])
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
