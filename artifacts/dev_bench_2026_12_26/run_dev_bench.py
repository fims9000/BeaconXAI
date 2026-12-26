#!/usr/bin/env python3
"""TRAIN/validation-only multi-dataset development bench.

Purpose: architecture iteration on the current pooled-transport v2 gate
(m=8, k=4) cards.  Development bench only; NOT confirmatory.

Hard data rules
---------------
* Only aeon official TRAIN splits are requested.  The guarded loader rejects
  any split other than "train" BEFORE calling aeon.
* Official TEST arrays are never requested, loaded, inspected or scored.
  Aeon's downloader may put a TEST file in the external cache as a download
  side effect; this script never opens it (aeon split="train" opens only the
  TRAIN .ts file).
* No model changes, no gate changes, no policy tuning.  All outputs are
  written under artifacts/dev_bench_2026_12_26/ only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

warnings.filterwarnings("ignore")

from aeon.datasets import load_classification  # noqa: E402

from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    PooledTransportExplainer,
)

CACHE_DEFAULT = Path("/tmp/opencode/dev_bench_cache")
OUT_DIR = HERE

# ---- frozen development-bench constants ----
MODEL_NAME = "extra_trees_current12"
MODEL_SEED = 20261219
SPLIT_SEED_FIT = 2026122601
SPLIT_SEED_DONOR = 2026122602
VAL_SAMPLE_SEED = 2026122603
CASE_SEED = 2026122606
FIT_FRACTION = 0.50
DONOR_FRACTION = 0.25
VAL_FRACTION = 0.25
VAL_CAP = 150
MIN_DONOR_PER_CLASS = 10

SHORT7 = (5, 7, 9, 12, 16, 20, 24)
ADAPT_FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)
CARD_CONFIG_KW = dict(
    budget=25,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=0.35,
    max_intervals=1,
    beam_width=15,
    min_mask_fraction=0.0,
    selector="ranked_cal",
    candidate_selection="length_balanced",
)

# Descriptive reference thresholds copied from the frozen pooled-transport v2
# preflight gate (CinC 2017 amendment A1); NOT a confirmatory decision rule.
REF_GATE = {
    "L3plus_pool_ge": 0.35,
    "transport_issued_ge": 0.65,
    "specificity_issued_ge": 0.85,
    "issued_count_ge": 20,
    "issued_fraction_ge": 0.50,
    "policy_precision_ge": 0.80,
}

# Candidate metadata observed by guarded official-TRAIN loads on 2026-12-26.
# TEST status is repository-audit status only; no TEST array was loaded here.
SCREENED_ROWS = [
    # name, Type/family, T, K, n_train, min_class_train, decision, reason, test_status
    ("PhalangesOutlinesCorrect", "IMAGE", 80, 2, 1800, 628, "selected",
     "easy image-outline binary; ample TRAIN",
     "TRAIN-only in prior artifacts; TEST not burned"),
    ("DistalPhalanxOutlineCorrect", "IMAGE", 80, 2, 600, 222, "selected",
     "easy image-outline binary; sibling family disclosed",
     "TRAIN-only in fresh search 19; TEST not burned"),
    ("MiddlePhalanxOutlineCorrect", "IMAGE", 80, 2, 600, 212, "selected",
     "image-outline binary; sibling family disclosed",
     "TRAIN-only in fresh search 19; TEST not burned"),
    ("ProximalPhalanxOutlineCorrect", "IMAGE", 80, 2, 600, 194,
     "not_selected", "near-duplicate IMAGE sibling; bench already has two",
     "TRAIN-only in prior artifacts; TEST not burned"),
    ("DistalPhalanxTW", "IMAGE", 80, 6, 400, 18, "excluded",
     "min class 18 -> donor/support too small for m=8 + working donors",
     "TRAIN-only in expanded search 4; TEST not burned"),
    ("TwoPatterns", "SIMULATED", 128, 4, 1000, 237, "selected",
     "multi-class simulated; ample support", "TEST previously burned/accessed"),
    ("ECG5000", "ECG", 140, 5, 500, 2, "excluded",
     "rare classes 2/10/19 TRAIN windows -> donor support impossible",
     "TEST previously burned/accessed"),
    ("ChlorineConcentration", "SIMULATED", 166, 3, 467, 91, "selected",
     "3-class simulated; moderate T", "TRAIN-only in fresh search 19; TEST not burned"),
    ("Strawberry", "SPECTRO", 235, 2, 613, 219, "selected",
     "spectro binary; T=235", "TEST previously burned/accessed"),
    ("FordA", "SENSOR", 500, 2, 3601, 1755, "selected",
     "long-T=500 sensor binary; stress for mask length/T",
     "TEST previously burned/accessed"),
    ("ElectricDeviceDetection", "SENSOR", 256, 2, 624, 81, "selected",
     "sensor binary; T=256", "TRAIN-only in fresh search 19; TEST not burned"),
    ("SharePriceIncrease", "FINANCIAL", 60, 2, 965, 302, "selected",
     "financial binary; short T=60; other family",
     "TRAIN-only in fresh search 19; TEST not burned"),
    ("Yoga", "IMAGE", 426, 2, 300, 137, "selected",
     "long-T=426 image-outline binary", "TRAIN-only in fresh search 19; TEST not burned"),
    ("SyntheticControl", "SIMULATED", 60, 6, 300, 50, "selected",
     "6-class simulated; donor per class ~12-13 (borderline, disclosed)",
     "TEST previously burned/accessed"),
    ("GunPointAgeSpan", "HAR", 150, 2, 135, 67, "selected",
     "HAR binary; small official TRAIN -> val n < 100 disclosed",
     "TRAIN-only in expanded search 4/7; TEST not burned"),
    ("GunPointMaleVersusFemale", "HAR", 150, 2, 135, 64, "not_selected",
     "near-duplicate GunPoint variant; one HAR set selected",
     "TRAIN-only in expanded search 4; TEST not burned"),
    ("SmoothSubspace", "SIMULATED", 15, 3, 150, 50, "excluded",
     "short T=15 and small TRAIN -> tiny val; not in target T range",
     "No prior TEST use found; TEST not touched"),
    ("ECG200", "ECG", 96, 2, 100, 31, "excluded",
     "min class 31 -> too few donor windows per class",
     "TRAIN-only in expanded search 4; TEST not burned"),
    ("Ham", "SPECTRO", 431, 2, 109, 52, "excluded",
     "small official TRAIN -> val split ~27 windows; donor support thin",
     "No prior TEST use found; TEST not burned"),
    ("Trace", "SENSOR", 275, 4, 100, 21, "excluded",
     "min class 21 -> donor support < required 10/class",
     "Script-only prior split=test call in audit; treat as prior TEST access"),
    ("OSULeaf", "IMAGE", 427, 6, 200, 15, "excluded",
     "min class 15 -> donor support impossible",
     "TRAIN-only in prior artifacts; TEST not burned"),
    ("FreezerRegularTrain", "SENSOR", 301, 2, 150, 75,
     "not_selected", "small TRAIN (~38 val windows); SENSOR family already covered",
     "TEST previously burned/accessed"),
    ("PowerCons", "DEVICE", 144, 2, 180, 90, "selected",
     "DEVICE binary; balanced; small TRAIN -> val n < 100 disclosed",
     "TEST previously burned/accessed"),
]

SELECTED = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "TwoPatterns",
    "ChlorineConcentration",
    "Strawberry",
    "FordA",
    "ElectricDeviceDetection",
    "SharePriceIncrease",
    "Yoga",
    "SyntheticControl",
    "GunPointAgeSpan",
    "PowerCons",
]

DIFFICULTY_HINT = {
    "PhalangesOutlinesCorrect": "easy_likely",
    "DistalPhalanxOutlineCorrect": "easy_likely",
    "MiddlePhalanxOutlineCorrect": "easy_likely",
    "TwoPatterns": "medium",
    "ChlorineConcentration": "medium",
    "Strawberry": "medium",
    "FordA": "hard_long_T",
    "ElectricDeviceDetection": "medium",
    "SharePriceIncrease": "easy_to_medium",
    "Yoga": "medium_long_T",
    "SyntheticControl": "hard_6class",
    "GunPointAgeSpan": "medium_small_n",
    "PowerCons": "easy_likely_small_n",
}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- hard loader guard ----
def guarded_load_classification(
    name: str, cache: Path, *, split: str = "train",
) -> tuple[np.ndarray, np.ndarray]:
    """Only official TRAIN may be requested; reject any other split first."""
    if split != "train":
        raise RuntimeError(
            f"FORBIDDEN split {split!r}: this bench loads official TRAIN only"
        )
    x_raw, y_raw = load_classification(
        name=name, split="train", extract_path=str(cache)
    )
    return x_raw, y_raw


def load_official_train(name: str, cache: Path) -> dict[str, Any]:
    x_raw, y_raw = guarded_load_classification(name, cache, split="train")
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3:
        raise ValueError(f"expected 3-D aeon array, got {x_raw.shape}")
    if x_raw.shape[1] != 1:
        raise ValueError(f"expected univariate [N,1,T], got {x_raw.shape}")
    T = int(x_raw.shape[2])
    if T > 500:
        raise ValueError(f"T={T} > 500 cap")
    if not np.isfinite(x_raw).all():
        raise ValueError("non-finite TRAIN values")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    if not (2 <= len(classes) <= 6):
        raise ValueError(f"n_classes={len(classes)} outside 2..6")
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))  # [N,T,1]
    return {
        "X": windows,
        "y": y,
        "classes": classes,
        "T": T,
        "n_train_official": int(len(y)),
    }


class FeatureExtraTrees:
    """Black-box classifier on raw windows via the existing 12 features."""

    def __init__(self, n_estimators: int = 300, seed: int = MODEL_SEED):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        )
        self.n_calls_windows = 0

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "FeatureExtraTrees":
        X = time_series_window_features(windows, n_fft_bands=4)
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "extra_trees_current12":
        return FeatureExtraTrees(300, MODEL_SEED).fit(X, y)
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    raise ValueError(f"unknown model {name}")


def mixed_b25_lengths(T: int) -> tuple[int, ...]:
    cap = max(2, int(0.35 * int(T)))
    adaptive = sorted({
        max(2, min(cap, int(round(float(f) * int(T)))))
        for f in ADAPT_FRACTIONS
    })
    return tuple(sorted(set(SHORT7) | set(adaptive)))


def stratified_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y), dtype=int)
    fit_idx, rest = train_test_split(
        idx, test_size=1.0 - FIT_FRACTION, stratify=y,
        random_state=SPLIT_SEED_FIT,
    )
    donor_idx, val_idx = train_test_split(
        rest, test_size=VAL_FRACTION / (DONOR_FRACTION + VAL_FRACTION),
        stratify=y[rest], random_state=SPLIT_SEED_DONOR,
    )
    return (
        np.sort(fit_idx.astype(int)),
        np.sort(donor_idx.astype(int)),
        np.sort(val_idx.astype(int)),
    )


def sample_val(
    val_idx: np.ndarray, y: np.ndarray, *, cap: int = VAL_CAP,
) -> np.ndarray:
    if len(val_idx) <= cap:
        return val_idx
    sss = StratifiedShuffleSplit(
        n_splits=1, train_size=cap, random_state=VAL_SAMPLE_SEED
    )
    train_pos, _ = next(sss.split(val_idx, y[val_idx]))
    return np.sort(val_idx[np.sort(train_pos)])


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Fixed gate-blind margin policy: issued margin, unissued -inf, top 25%."""
    n = len(results)
    K = int(math.ceil(0.25 * n))
    scores = np.asarray([
        float(r["margin_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)
    order = sorted(
        range(n),
        key=lambda i: (
            -(scores[i] if np.isfinite(scores[i]) else -np.inf),
            int(results[i]["case_index"]),
        ),
    )
    Q = order[:K]
    selected = [results[i] for i in Q]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    all_K_issued = bool(q_issued == K)
    return {
        "n": n,
        "K": K,
        "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": all_K_issued,
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge_0.80": bool(
            all_K_issued and precision >= 0.80
        ),
        "note": "fixed rule unissued=-inf, no top-up; val top-25% descriptive",
    }


def run_cases(
    model: Any,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    val_X: np.ndarray,
    val_meta: list[dict[str, Any]],
    lengths: tuple[int, ...],
) -> tuple[list[dict[str, Any]], int]:
    cfg = BeaconConfig(**CARD_CONFIG_KW, lengths=lengths, seed=CASE_SEED)
    ex = PooledTransportExplainer(
        model, donor_X, donor_y, donor_records=donor_records, config=cfg
    )
    results: list[dict[str, Any]] = []
    n_shortage = 0
    t0 = time.time()
    for ci in range(len(val_meta)):
        meta = val_meta[ci]
        if int(meta["case_index"]) != ci:
            raise RuntimeError("val case_index alignment failure")
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        order = [
            int(c) for c in np.argsort(-probs, kind="stable")
            if int(c) != pred
        ]
        if not order:
            raise RuntimeError("no alternative target class")
        target = int(order[0])  # gate-blind second-most-probable target
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        ex.config.seed = int(CASE_SEED + ci)
        calls0 = ex.model_calls
        t_case = time.time()
        try:
            card = ex.explain(x, target=target, source_id=ci)
        except RuntimeError as exc:
            msg = str(exc)
            if ("eligible held-out donors" in msg
                    or "pooled held-out donors" in msg):
                n_shortage += 1
                results.append({
                    "case_index": ci,
                    "val_index": int(meta["val_index"]),
                    "y": int(meta["y"]),
                    "pred": pred,
                    "target": target,
                    "probs_before": [float(v) for v in probs],
                    "margin_before": margin,
                    "issued": False,
                    "transport_pass": False,
                    "specificity_calibrated": False,
                    "flip_count": None,
                    "flip_rate": None,
                    "pooled_donor_records": [],
                    "n_distinct_pooled_donor_records": 0,
                    "pooled_donor_shortage": True,
                    "L3plus_pool": False,
                    "L4plus_pool": False,
                    "L5plus_pool": False,
                    "level": 0,
                    "failure_reason": "pooled_donor_shortage",
                    "gates": {},
                    "intervals": [],
                    "mask_length": 0,
                    "model_calls": int(ex.model_calls - calls0),
                    "seconds": round(time.time() - t_case, 3),
                })
                continue
            raise
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv),
            {},
        )
        tp = bool(cand.get("transport_pass", False))
        if bool(gates.get("transport_pass", False)) != tp:
            raise RuntimeError(
                f"gate/candidate transport mismatch at case {ci}"
            )
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        donor_recs = [int(v) for v in cand.get(
            "pooled_heldout_donor_records", [])]
        results.append({
            "case_index": ci,
            "val_index": int(meta["val_index"]),
            "y": int(meta["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_records": donor_recs,
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
            "pooled_donor_shortage": False,
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "model_calls": int(cd.get("counts", {}).get(
                "model_calls", ex.model_calls - calls0)),
            "seconds": round(time.time() - t_case, 3),
        })
    return results, n_shortage


def summarize_dataset(
    results: list[dict[str, Any]],
    val_y: np.ndarray,
    n_classes: int,
    *,
    val_acc_all: float | None,
) -> dict[str, Any]:
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    acc = float(np.mean(preds == val_y)) if n else 0.0
    issued = [r for r in results if r["issued"]]
    n_issued = len(issued)
    n_transport = sum(1 for r in issued if r["transport_pass"])
    n_spec = sum(1 for r in issued if r["specificity_calibrated"])
    n_l3 = sum(1 for r in results if r["L3plus_pool"])
    n_l4 = sum(1 for r in results if r["L4plus_pool"])
    n_l5 = sum(1 for r in results if r["L5plus_pool"])
    reasons: dict[str, int] = {}
    for r in results:
        k = r["failure_reason"]
        reasons[k] = reasons.get(k, 0) + 1
    lengths: dict[str, int] = {}
    for r in issued:
        k = str(r["mask_length"])
        lengths[k] = lengths.get(k, 0) + 1
    by_class: dict[str, Any] = {}
    for c in range(n_classes):
        sub = [r for r in results if r["y"] == c]
        by_class[str(c)] = {
            "n": len(sub),
            "issued": sum(1 for r in sub if r["issued"]),
            "L3plus_pool": sum(1 for r in sub if r["L3plus_pool"]),
            "accuracy": (
                float(np.mean([r["pred"] == r["y"] for r in sub]))
                if sub else None
            ),
        }
    issued_fraction = n_issued / n if n else 0.0
    l3_rate = n_l3 / n if n else 0.0
    transport_rate = n_transport / n_issued if n_issued else 0.0
    spec_rate = n_spec / n_issued if n_issued else 0.0
    policy = evaluate_fixed_policy(results)
    gate_checks = {
        "L3plus_pool_ge_0.35": {
            "value": round(l3_rate, 6),
            "threshold": REF_GATE["L3plus_pool_ge"],
            "pass": bool(l3_rate >= REF_GATE["L3plus_pool_ge"]),
        },
        "transport_issued_ge_0.65": {
            "value": round(transport_rate, 6),
            "count": int(n_transport),
            "denom": int(n_issued),
            "threshold": REF_GATE["transport_issued_ge"],
            "pass": bool(n_issued > 0 and transport_rate
                         >= REF_GATE["transport_issued_ge"]),
        },
        "specificity_issued_ge_0.85": {
            "value": round(spec_rate, 6),
            "count": int(n_spec),
            "denom": int(n_issued),
            "threshold": REF_GATE["specificity_issued_ge"],
            "pass": bool(n_issued > 0 and spec_rate
                         >= REF_GATE["specificity_issued_ge"]),
        },
        "issued_count_ge_20": {
            "value": int(n_issued),
            "threshold": REF_GATE["issued_count_ge"],
            "pass": bool(n_issued >= REF_GATE["issued_count_ge"]),
        },
        "issued_fraction_ge_0.50": {
            "value": round(issued_fraction, 6),
            "threshold": REF_GATE["issued_fraction_ge"],
            "pass": bool(issued_fraction >= REF_GATE["issued_fraction_ge"]),
        },
    }
    gate_reference_pass = bool(
        all(v["pass"] for v in gate_checks.values())
    )
    policy_top25_pass = bool(policy["criterion2_descriptive_pass_ge_0.80"])
    return {
        "n_eval": n,
        "accuracy_eval_sample": float(acc),
        "accuracy_full_val_split": (
            float(val_acc_all) if val_acc_all is not None else None
        ),
        "issued_count": int(n_issued),
        "issued_fraction": float(issued_fraction),
        "L3plus_pool_count": int(n_l3),
        "L3plus_pool_rate": float(l3_rate),
        "L4plus_pool_count": int(n_l4),
        "L4plus_pool_rate": float(n_l4 / n) if n else 0.0,
        "L5plus_pool_count": int(n_l5),
        "L5plus_pool_rate": float(n_l5 / n) if n else 0.0,
        "transport_issued_count": int(n_transport),
        "transport_issued_rate": float(transport_rate),
        "specificity_issued_count": int(n_spec),
        "specificity_issued_rate": float(spec_rate),
        "policy_top25": policy,
        "failure_reasons": reasons,
        "mask_length_counts_issued": lengths,
        "by_class": by_class,
        "gate_checks_descriptive_reference": gate_checks,
        "gate_reference_pass_descriptive": gate_reference_pass,
        "policy_top25_pass": policy_top25_pass,
        "full_reference_pass_descriptive": bool(
            gate_reference_pass and policy_top25_pass
        ),
        "note": (
            "Reference gate thresholds are descriptive only; not confirmatory."
        ),
    }


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def aggregate_datasets(datasets: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [d for d in datasets if d.get("status") == "ok"]
    metrics = {
        "accuracy_eval_sample": [d["summary"]["accuracy_eval_sample"] for d in ok],
        "issued_fraction": [d["summary"]["issued_fraction"] for d in ok],
        "L3plus_pool_rate": [d["summary"]["L3plus_pool_rate"] for d in ok],
        "transport_issued_rate": [
            d["summary"]["transport_issued_rate"] for d in ok
            if d["summary"]["issued_count"] > 0
        ],
        "specificity_issued_rate": [
            d["summary"]["specificity_issued_rate"] for d in ok
            if d["summary"]["issued_count"] > 0
        ],
        "policy_top25_precision": [
            d["summary"]["policy_top25"]["precision_hits_over_K"] for d in ok
        ],
        "policy_top25_coverage": [
            d["summary"]["policy_top25"]["coverage_issued_over_n"] for d in ok
        ],
    }
    macro = {k: _stats(v) for k, v in metrics.items()}
    micro_n = sum(d["summary"]["n_eval"] for d in ok)
    micro_issued = sum(d["summary"]["issued_count"] for d in ok)
    micro_l3 = sum(d["summary"]["L3plus_pool_count"] for d in ok)
    micro_transport = sum(
        d["summary"]["transport_issued_count"] for d in ok
    )
    micro_spec = sum(d["summary"]["specificity_issued_count"] for d in ok)
    micro_policy_k = sum(
        d["summary"]["policy_top25"]["K"] for d in ok
    )
    micro_policy_hits = sum(
        d["summary"]["policy_top25"]["selected_hits_L3plus"] for d in ok
    )
    micro_policy_sel_issued = sum(
        d["summary"]["policy_top25"]["selected_issued"] for d in ok
    )
    micro = {
        "n_cases": int(micro_n),
        "accuracy_eval_sample": (
            float(sum(
                d["summary"]["accuracy_eval_sample"] * d["summary"]["n_eval"]
                for d in ok
            ) / micro_n) if micro_n else None
        ),
        "issued_count": int(micro_issued),
        "issued_fraction": (micro_issued / micro_n) if micro_n else None,
        "L3plus_pool_count": int(micro_l3),
        "L3plus_pool_rate": (micro_l3 / micro_n) if micro_n else None,
        "transport_issued_count": int(micro_transport),
        "transport_issued_rate": (
            micro_transport / micro_issued if micro_issued else None
        ),
        "specificity_issued_count": int(micro_spec),
        "specificity_issued_rate": (
            micro_spec / micro_issued if micro_issued else None
        ),
        "policy_top25_K": int(micro_policy_k),
        "policy_top25_selected_issued": int(micro_policy_sel_issued),
        "policy_top25_hits": int(micro_policy_hits),
        "policy_top25_precision_hits_over_K": (
            micro_policy_hits / micro_policy_k if micro_policy_k else None
        ),
        "policy_top25_coverage_selected_issued_over_n": (
            micro_policy_sel_issued / micro_n if micro_n else None
        ),
    }
    pass_counts = {
        "gate_reference_pass_descriptive": sum(
            1 for d in ok if d["summary"]["gate_reference_pass_descriptive"]
        ),
        "policy_top25_pass": sum(
            1 for d in ok if d["summary"]["policy_top25_pass"]
        ),
        "full_reference_pass_descriptive": sum(
            1 for d in ok if d["summary"]["full_reference_pass_descriptive"]
        ),
        "datasets_ok": len(ok),
        "datasets_total": len(datasets),
    }
    return {
        "micro_pooled_cases": micro,
        "macro_dataset_mean_median": macro,
        "pass_counts_descriptive_reference": pass_counts,
    }


def write_candidate_table(path_md: Path, path_json: Path) -> None:
    lines = [
        "# Candidate dataset table (aeon official TRAIN screen)",
        "",
        "TRAIN-only screen; no official TEST arrays loaded. TEST status is from",
        "repository audit (`artifacts/test_usage_audit_2026_12_22.md`,",
        "`artifacts/burned_tests.md`, and TRAIN-only search summaries), not from",
        "reading TEST here. Metadata (N, T, K, min class) observed from guarded",
        "official-TRAIN loads on 2026-12-26. All candidates are univariate",
        "(C=1), T<=500, 2<=K<=6.",
        "",
        "| Dataset | Type/family | T | K | N TRAIN | min class TRAIN | Decision | Reason | Prior TEST status |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    rows_json = []
    for (name, family, T, K, n_train, min_cls, decision, reason,
         test_status) in SCREENED_ROWS:
        lines.append(
            f"| {name} | {family} | {T} | {K} | {n_train} | {min_cls} | "
            f"{decision} | {reason} | {test_status} |"
        )
        rows_json.append({
            "dataset": name,
            "family_type": family,
            "T": T,
            "K": K,
            "n_train_official": n_train,
            "min_class_train": min_cls,
            "decision": decision,
            "reason": reason,
            "prior_test_status": test_status,
            "difficulty_hint": DIFFICULTY_HINT.get(name),
            "selected": name in SELECTED,
        })
    lines += [
        "",
        f"Selected for this bench ({len(SELECTED)}): " + ", ".join(SELECTED),
        "",
        "Difficulty hints are qualitative pre-run heuristics, not an endpoint.",
    ]
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(path_json, {
        "note": "TRAIN-only screen; TEST never loaded",
        "selected": SELECTED,
        "rows": rows_json,
    })


def run_dataset(
    spec: dict[str, Any],
    cache: Path,
    model_name: str,
) -> dict[str, Any]:
    name = spec["dataset"]
    t_start = time.time()
    d = load_official_train(name, cache)
    X, y, classes = d["X"], d["y"], d["classes"]
    T, n_classes = d["T"], len(classes)
    fit_idx, donor_idx, val_idx = stratified_split(y)
    donor_counts = np.bincount(y[donor_idx], minlength=n_classes)
    if int(donor_counts.min()) < MIN_DONOR_PER_CLASS:
        raise RuntimeError(
            f"donor per-class support below {MIN_DONOR_PER_CLASS}: "
            f"{donor_counts.tolist()}"
        )
    val_sample_idx = sample_val(val_idx, y)
    fit_X, fit_y = X[fit_idx], y[fit_idx]
    donor_X, donor_y = X[donor_idx], y[donor_idx]
    val_X, val_y = X[val_idx], y[val_idx]
    eval_X = X[val_sample_idx]
    eval_y = y[val_sample_idx]
    donor_records = list(range(len(donor_y)))  # window-level unique IDs

    t_model = time.time()
    model = make_model(model_name, fit_X, fit_y)
    model_fit_s = time.time() - t_model
    val_pred_all = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc_all = float(np.mean(val_pred_all == val_y))
    eval_pred = np.argmax(model.predict_proba(eval_X), axis=1)
    eval_acc = float(np.mean(eval_pred == eval_y))
    donor_acc = float(np.mean(
        np.argmax(model.predict_proba(donor_X), axis=1) == donor_y
    ))
    lengths = mixed_b25_lengths(T)
    val_meta = [
        {
            "case_index": ci,
            "val_index": int(val_sample_idx[ci]),
            "y": int(eval_y[ci]),
        }
        for ci in range(len(val_sample_idx))
    ]
    t_cards = time.time()
    results, n_shortage = run_cases(
        model, donor_X, donor_y, donor_records, eval_X, val_meta, lengths
    )
    cards_s = time.time() - t_cards
    summary = summarize_dataset(
        results, eval_y, n_classes, val_acc_all=val_acc_all
    )
    summary["pooled_donor_shortage_cases"] = int(n_shortage)
    return {
        "status": "ok",
        "dataset": name,
        "aeon_name": name,
        "family_type": spec["family"],
        "difficulty_hint": DIFFICULTY_HINT.get(name),
        "prior_test_status": spec["test_status"],
        "T": T,
        "C": 1,
        "K": n_classes,
        "classes": classes,
        "n_train_official": d["n_train_official"],
        "class_counts_official_train": np.bincount(
            y, minlength=n_classes
        ).tolist(),
        "split": {
            "level": "window-level stratified (no record IDs available)",
            "fit_fraction": FIT_FRACTION,
            "donor_fraction": DONOR_FRACTION,
            "val_fraction": VAL_FRACTION,
            "fit_n": int(len(fit_idx)),
            "donor_n": int(len(donor_idx)),
            "val_n": int(len(val_idx)),
            "class_counts_fit": np.bincount(
                y[fit_idx], minlength=n_classes
            ).tolist(),
            "class_counts_donor": np.bincount(
                y[donor_idx], minlength=n_classes
            ).tolist(),
            "class_counts_val": np.bincount(
                y[val_idx], minlength=n_classes
            ).tolist(),
            "val_eval_sample_n": int(len(val_sample_idx)),
            "val_eval_sample_cap": VAL_CAP,
            "seeds": {
                "fit": SPLIT_SEED_FIT,
                "donor": SPLIT_SEED_DONOR,
                "val_sample": VAL_SAMPLE_SEED,
                "case_base": CASE_SEED,
            },
        },
        "donor_records": (
            "window-level unique donor index (no record IDs in aeon/UCR "
            "dataset; wrapper's >=2 distinct donor-record check is vacuous)"
        ),
        "model": model_name,
        "card_config": {
            "lengths": list(lengths),
            "gate_version": GATE_VERSION,
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
            **CARD_CONFIG_KW,
            "target_rule": "gate-blind second-most-probable class",
            "config_name": "mixed_b25",
        },
        "model_fit_seconds": round(model_fit_s, 3),
        "val_accuracy_full_split": val_acc_all,
        "val_accuracy_eval_sample": eval_acc,
        "donor_accuracy": donor_acc,
        "summary": summary,
        "cards_seconds": round(cards_s, 3),
        "total_seconds": round(time.time() - t_start, 3),
        "cases": results,
    }


def fmt_pct(x: Any) -> str:
    if x is None:
        return "n/a"
    return f"{100.0 * float(x):.1f}%"


def write_summary(
    report: dict[str, Any],
    candidate_md: Path,
) -> None:
    lines = [
        "# Development bench: TRAIN/validation-only, pooled-transport v2",
        "",
        "**Status:** development bench for architecture iteration, **not confirmatory**.",
        "No official TEST arrays were loaded; only aeon official TRAIN splits were",
        "requested through a guard that rejects any non-`train` split.",
        "",
        "## Protocol fixed before scoring",
        "",
        f"- Model: `{MODEL_NAME}` (FeatureExtraTrees, 300 trees, seed {MODEL_SEED}, "
        "existing 12 time-series features).",
        "- Split: official TRAIN stratified window-level fit/donor/val = "
        f"{FIT_FRACTION:.2f}/{DONOR_FRACTION:.2f}/{VAL_FRACTION:.2f}; "
        "no record IDs available in these aeon/UCR datasets, so split is "
        "window-level (disclosed; not record-disjoint).",
        f"- Val evaluation sample: all val windows if <= {VAL_CAP}, else "
        f"stratified cap {VAL_CAP}.",
        "- Cards: current pooled-transport v2 gate `m=8, k=4` "
        f"(`{GATE_VERSION}`); config `mixed_b25`, budget=25, n_random=100, "
        "specificity_threshold=0.10, selector=ranked_cal, "
        "candidate_selection=length_balanced, max_changed_fraction=0.35, "
        "target = gate-blind second-most-probable class.",
        "- `L3+^pool` = issued AND pooled transport pass (>=4/8 flips) AND "
        "specificity_calibrated; `L4+^pool`/`L5+^pool` reported secondarily.",
        "- Fixed margin policy top25: score = top1-top2 margin before if issued "
        "else -inf; rank descending, tie by case_index; K=ceil(0.25 n); no top-up.",
        "- Reference gate thresholds (descriptive only, from frozen CinC "
        "preflight amendment A1): L3+^pool >=0.35, transport among issued "
        ">=0.65, specificity among issued >=0.85, issued >=20 and >=0.50.",
        "- Donor records: each donor window treated as its own record id "
        "(window-level), so the wrapper's >=2-distinct-record check is vacuous.",
        "",
        "## Per-dataset results",
        "",
        "| Dataset | Family | T | K | Model | n eval | val acc | issued | "
        "L3+^pool | transport (issued) | spec (issued) | policy top25 hits/K (prec) | "
        "ref gate | policy pass |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for rec in report["datasets"]:
        if rec.get("status") != "ok":
            lines.append(
                f"| {rec.get('dataset')} | {rec.get('family_type', '')} | "
                f"{rec.get('T', '')} | {rec.get('K', '')} | {rec.get('model', '')} | "
                f"ERROR | | | | | | | | |"
            )
            continue
        s = rec["summary"]
        p = s["policy_top25"]
        lines.append(
            f"| {rec['dataset']} | {rec['family_type']} | {rec['T']} | "
            f"{rec['K']} | {rec['model']} | {s['n_eval']} | "
            f"{fmt_pct(s['accuracy_eval_sample'])} | "
            f"{s['issued_count']}/{s['n_eval']} ({fmt_pct(s['issued_fraction'])}) | "
            f"{s['L3plus_pool_count']}/{s['n_eval']} ({fmt_pct(s['L3plus_pool_rate'])}) | "
            f"{s['transport_issued_count']}/{s['issued_count']} "
            f"({fmt_pct(s['transport_issued_rate'])}) | "
            f"{s['specificity_issued_count']}/{s['issued_count']} "
            f"({fmt_pct(s['specificity_issued_rate'])}) | "
            f"{p['selected_hits_L3plus']}/{p['K']} "
            f"({fmt_pct(p['precision_hits_over_K'])}) | "
            f"{'PASS' if s['gate_reference_pass_descriptive'] else 'fail'} | "
            f"{'PASS' if s['policy_top25_pass'] else 'fail'} |"
        )
    lines += ["", "## Aggregate (dataset-level macro and pooled cases)", ""]
    agg = report["aggregate"]
    micro = agg["micro_pooled_cases"]
    macro = agg["macro_dataset_mean_median"]
    lines += [
        f"- Datasets completed: {agg['pass_counts_descriptive_reference']['datasets_ok']}"
        f"/{agg['pass_counts_descriptive_reference']['datasets_total']}.",
        f"- Pooled cases: n={micro['n_cases']}, val acc {fmt_pct(micro['accuracy_eval_sample'])}, "
        f"issued {micro['issued_count']} ({fmt_pct(micro['issued_fraction'])}), "
        f"L3+^pool {micro['L3plus_pool_count']} ({fmt_pct(micro['L3plus_pool_rate'])}), "
        f"transport among issued {micro['transport_issued_count']} "
        f"({fmt_pct(micro['transport_issued_rate'])}), specificity among issued "
        f"{micro['specificity_issued_count']} ({fmt_pct(micro['specificity_issued_rate'])}), "
        f"policy top25 {micro['policy_top25_hits']}/{micro['policy_top25_K']} "
        f"({fmt_pct(micro['policy_top25_precision_hits_over_K'])}), "
        f"selected issued {micro['policy_top25_selected_issued']}/"
        f"{micro['policy_top25_K']}.",
        f"- Macro mean/median over datasets: val acc "
        f"{fmt_pct(macro['accuracy_eval_sample']['mean'])}/"
        f"{fmt_pct(macro['accuracy_eval_sample']['median'])}; issued "
        f"{fmt_pct(macro['issued_fraction']['mean'])}/"
        f"{fmt_pct(macro['issued_fraction']['median'])}; L3+^pool "
        f"{fmt_pct(macro['L3plus_pool_rate']['mean'])}/"
        f"{fmt_pct(macro['L3plus_pool_rate']['median'])}; transport among issued "
        f"{fmt_pct(macro['transport_issued_rate']['mean'])}/"
        f"{fmt_pct(macro['transport_issued_rate']['median'])}; specificity among issued "
        f"{fmt_pct(macro['specificity_issued_rate']['mean'])}/"
        f"{fmt_pct(macro['specificity_issued_rate']['median'])}; policy top25 "
        f"{fmt_pct(macro['policy_top25_precision']['mean'])}/"
        f"{fmt_pct(macro['policy_top25_precision']['median'])}.",
        f"- Descriptive reference pass counts: gate {agg['pass_counts_descriptive_reference']['gate_reference_pass_descriptive']}"
        f"/{agg['pass_counts_descriptive_reference']['datasets_ok']}, "
        f"policy top25 {agg['pass_counts_descriptive_reference']['policy_top25_pass']}"
        f"/{agg['pass_counts_descriptive_reference']['datasets_ok']}, "
        f"both {agg['pass_counts_descriptive_reference']['full_reference_pass_descriptive']}"
        f"/{agg['pass_counts_descriptive_reference']['datasets_ok']}.",
        "",
        "## Notes and limitations",
        "",
        "- Development bench only; no confirmatory hypothesis, no TEST read, no retry/tuning.",
        "- Window-level splits on UCR datasets without record/subject IDs; windows within",
        "  a dataset may be correlated (same source series/subject), so effective n is smaller",
        "  than the case count. Do not claim record-level or subject-level generalization.",
        "- Small official TRAIN sets (GunPointAgeSpan n=135, PowerCons n=180, SyntheticControl",
        "  n=300, Yoga n=300) yield fewer than 100 evaluation cases; exact n is reported.",
        "- SyntheticControl donor support is borderline (~12-13 windows/class); any",
        "  `pooled_donor_shortage` refusals are kept as non-issued cases and counted.",
        "- Aeon download cache is `/tmp/opencode/dev_bench_cache`; ZIP downloads may place",
        "  TEST files in that external cache as a side effect, but only the TRAIN `.ts` file",
        "  is opened by `split=\"train\"`; no TEST array was requested or read.",
        "- Candidate screening table: `candidate_datasets.md` (written at run time).",
        "",
        "## Artifact files",
        "",
        "- `report.json` — full per-dataset/per-case metrics and config.",
        "- `summary.md` — this file.",
        "- `candidate_datasets.md` / `candidate_datasets.json` — candidate screen table.",
        "- `run_dev_bench.py`, `pool_transport_wrapper.py` — exact code.",
        "- `run.log` — run log.",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--datasets", default="")
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    selected = SELECTED
    if args.datasets:
        selected = [v for v in args.datasets.split(",") if v]
    rows_by_name = {r[0]: r for r in SCREENED_ROWS}
    specs = []
    for name in selected:
        if name not in rows_by_name:
            raise ValueError(f"unknown dataset spec {name}")
        r = rows_by_name[name]
        specs.append({
            "dataset": name,
            "family": r[1],
            "test_status": r[8],
        })

    # Hard guard self-test (must reject TEST before touching aeon).
    guard_selftest = {"test_split_rejected": False}
    try:
        guarded_load_classification("__never_loaded__", cache, split="test")
    except RuntimeError as exc:
        guard_selftest = {
            "test_split_rejected": True,
            "message": str(exc),
        }

    write_candidate_table(
        HERE / "candidate_datasets.md", HERE / "candidate_datasets.json"
    )
    print(f"[dev_bench] model={args.model} datasets={len(specs)} "
          f"gate={GATE_VERSION}", flush=True)

    t_all = time.time()
    datasets = []
    for i, spec in enumerate(specs, 1):
        name = spec["dataset"]
        print(f"[dev_bench] ({i}/{len(specs)}) {name} ...", flush=True)
        t0 = time.time()
        try:
            rec = run_dataset(spec, cache, args.model)
            datasets.append(rec)
            s = rec["summary"]
            print(
                f"[dev_bench] {name}: n={s['n_eval']} acc={s['accuracy_eval_sample']:.3f} "
                f"issued={s['issued_count']} L3+={s['L3plus_pool_count']} "
                f"trans={s['transport_issued_rate']:.3f} "
                f"spec={s['specificity_issued_rate']:.3f} "
                f"policy={s['policy_top25']['selected_hits_L3plus']}/"
                f"{s['policy_top25']['K']} "
                f"shortage={s['pooled_donor_shortage_cases']} "
                f"sec={rec['total_seconds']:.1f}",
                flush=True,
            )
        except Exception as exc:
            rec = {
                "status": "error",
                "dataset": name,
                "family_type": spec["family"],
                "prior_test_status": spec["test_status"],
                "model": args.model,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "total_seconds": round(time.time() - t0, 3),
            }
            datasets.append(rec)
            print(f"[dev_bench] {name}: ERROR {type(exc).__name__}: {exc}",
                  flush=True)

    report: dict[str, Any] = {
        "status": "DEVELOPMENT_BENCH_ONLY_NOT_CONFIRMATORY",
        "created_date": "2026-12-26",
        "purpose": "architecture iteration; TRAIN/validation-only; pooled-transport v2 m=8 k=4",
        "official_test_arrays_read": False,
        "official_test_requested": False,
        "loader_guard": {
            "allowed_split": "train",
            "guard_selftest": guard_selftest,
            "test_files_may_exist_in_external_aeon_cache_as_download_side_effect": True,
        },
        "model": args.model,
        "gate_version": GATE_VERSION,
        "config": {
            "split": {
                "fit_fraction": FIT_FRACTION,
                "donor_fraction": DONOR_FRACTION,
                "val_fraction": VAL_FRACTION,
                "seeds": {
                    "fit": SPLIT_SEED_FIT,
                    "donor": SPLIT_SEED_DONOR,
                    "val_sample": VAL_SAMPLE_SEED,
                },
            },
            "val_cap": VAL_CAP,
            "card_config": CARD_CONFIG_KW,
            "target_rule": "gate-blind second-most-probable",
            "reference_gate_thresholds_descriptive": REF_GATE,
            "donor_records_rule": "window-level unique donor index",
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
        },
        "cache": str(cache),
        "code_hashes": {
            "run_dev_bench_py": sha256(HERE / "run_dev_bench.py"),
            "pool_transport_wrapper_py": sha256(
                HERE / "pool_transport_wrapper.py"
            ),
            "pool_transport_wrapper_source": (
                "artifacts/external_cinc2017_2026_12_26/pool_transport_wrapper.py"
            ),
            "explainer_py": sha256(ROOT / "beaconxai" / "explainer.py"),
        },
        "runtime_seconds": round(time.time() - t_all, 2),
        "datasets": datasets,
        "aggregate": aggregate_datasets(datasets),
        "candidate_table": "candidate_datasets.md",
    }
    write_json(HERE / "report.json", report)
    write_summary(report, HERE / "candidate_datasets.md")
    print(f"[dev_bench] DONE total={report['runtime_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
