#!/usr/bin/env python3
"""Post-hoc exploratory repeated-split feature comparison on ElectricDevices.

Only official TRAIN is loaded; official TEST is never accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.rule_evidence_v2 import extract_catch22_features
from beaconxai.rule_evidence_v4 import extract_multiscale_local_features

PROTOCOL = "artifacts/electric_devices_catch24_exploratory_protocol_2026-12-18.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)


def _metrics(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    recalls = [
        float(np.mean(pred[y == c] == c)) for c in np.unique(y)
    ]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "worst_class_recall": float(min(recalls)),
    }


def _fit_model(Xtr, ytr, Xva, yva, kind):
    if kind == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt",
            min_samples_leaf=1, class_weight="balanced",
            random_state=20261219, n_jobs=-1,
        )
    elif kind == "logistic_regression":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=1.0, max_iter=5000, class_weight="balanced",
                random_state=20261219,
            )),
        ])
    else:
        raise ValueError(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xva)
    return _metrics(yva, pred)


def run(out: Path, *, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    x_raw, y_raw = load_classification(
        name="ElectricDevices", split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    reps = {
        "current12": time_series_window_features(windows, n_fft_bands=4),
        "catch24": extract_catch22_features(
            windows, include_mean_std=True
        )[0],
        "local_multiscale": extract_multiscale_local_features(
            windows, segment_counts=(2, 4, 8), min_segment_length=8
        )[0],
    }
    methods = [
        (rep, kind)
        for rep in ("current12", "catch24", "local_multiscale")
        for kind in ("extra_trees", "logistic_regression")
    ]
    per_seed: dict[str, dict[str, dict[str, Any]]] = {
        str(s): {} for s in SEEDS
    }
    for seed in SEEDS:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        for rep, kind in methods:
            X = reps[rep]
            mk = f"{rep}:{kind}"
            per_seed[str(seed)][mk] = _fit_model(
                X[tr], y[tr], X[va], y[va], kind
            )
    summary: dict[str, Any] = {}
    for rep, kind in methods:
        mk = f"{rep}:{kind}"
        vals = [per_seed[str(s)][mk]["balanced_accuracy"] for s in SEEDS]
        summary[mk] = {
            "balanced_accuracy_mean": float(np.mean(vals)),
            "balanced_accuracy_std": float(np.std(vals)),
            "accuracy_mean": float(np.mean([
                per_seed[str(s)][mk]["accuracy"] for s in SEEDS
            ])),
            "macro_f1_mean": float(np.mean([
                per_seed[str(s)][mk]["macro_f1"] for s in SEEDS
            ])),
            "worst_class_recall_mean": float(np.mean([
                per_seed[str(s)][mk]["worst_class_recall"] for s in SEEDS
            ])),
            "per_seed_balanced_accuracy": vals,
        }
    paired = {}
    for a, b in (
        ("catch24:extra_trees", "current12:extra_trees"),
        ("catch24:logistic_regression",
         "current12:logistic_regression"),
        ("local_multiscale:extra_trees", "current12:extra_trees"),
        ("catch24:extra_trees", "catch24:logistic_regression"),
    ):
        deltas = [
            (per_seed[str(s)][a]["balanced_accuracy"]
             - per_seed[str(s)][b]["balanced_accuracy"]) * 100.0
            for s in SEEDS
        ]
        paired[f"{a} vs {b}"] = {
            "mean_delta_pp": float(np.mean(deltas)),
            "std_delta_pp": float(np.std(deltas)),
            "wins": int(sum(d > 0 for d in deltas)),
            "n_splits": len(SEEDS),
            "per_seed_delta_pp": [float(d) for d in deltas],
        }
    report = {
        "status": "complete_posthoc_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "dataset": "ElectricDevices",
        "official_test_arrays_read": False,
        "note": (
            "Post-hoc exploratory repeated-split check after single-split "
            "probe was observed; not confirmatory."
        ),
        "raw_shape": list(x_raw.shape),
        "classes": classes,
        "seeds": list(SEEDS),
        "feature_shapes": {k: list(v.shape) for k, v in reps.items()},
        "summary": summary,
        "paired_comparisons": paired,
        "per_seed": per_seed,
        "wall_seconds": float(time.time() - t0),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
    }
    (out / "report.json").write_text(json.dumps(
        report, indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/electric_devices_catch24_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "summary": {
            k: round(v["balanced_accuracy_mean"], 4)
            for k, v in r["summary"].items()
        },
        "paired": {
            k: {
                "mean_delta_pp": round(v["mean_delta_pp"], 2),
                "wins": v["wins"],
            }
            for k, v in r["paired_comparisons"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
