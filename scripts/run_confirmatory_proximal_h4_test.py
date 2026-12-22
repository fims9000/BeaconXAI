#!/usr/bin/env python3
"""Frozen one-shot confirmatory ProximalPhalanxTW TEST for H4 selective policy.

Protocol: artifacts/confirmatory_proximal_h4_test_protocol_2026-12-22.md
Official TRAIN only for preflight; official TEST is opened at most once in
--mode test after protocol/script/reference are committed and git is clean.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = "artifacts/confirmatory_proximal_h4_test_protocol_2026-12-22.md"
REFERENCE = "artifacts/confirmatory_proximal_h4_model_2026-12-22.json"
REFERENCE_SHA_EXPECTED = (
    "ef3744ab2757589c98443797abe8a396f0e2f3469df77789fef49e2a45718b0a"
)
SOURCE_FEATURE = (
    "artifacts/proximal_candidate_2026_12_22/features/"
    "proximal_phalanx_tw__extra_trees_current12__mixed_b25__"
    "length_balanced_120.json"
)
SOURCE_FEATURE_SHA_EXPECTED = (
    "930fc7476368d8c27f89e91882df10a18fc6727d66fde6b27e613ca1d4069406"
)
BURNED_LOG = "artifacts/burned_tests.md"
DEFAULT_OUT = "artifacts/confirmatory_proximal_h4_test_2026_12_22"
AEON_NAME = "ProximalPhalanxTW"
DATASET_KEY = "proximal_phalanx_tw"
MODEL_NAME = "extra_trees_current12"
CONFIG_NAME = "mixed_b25"
TRAIN_SPLIT_SEED = 20262101
DONOR_SPLIT_SEED = 20262102
CASE_SEED = 20262101
TEST_SAMPLE_SEED = 20261222
CAP_PER_CLASS = 20
MIN_PER_CLASS = 5
MIN_TOTAL = 40
LENGTHS = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
H4_FEATURES = (
    "selected_min_target_margin_working",
    "margin_top1_top2_after",
    "p_target_after",
    "cand_margin_std",
    "dist_work_ratio_target_pool",
)

# Strict TRAIN-only guard installed before importing helper modules that use
# aeon's loader. The original loader is retained only for the single
# intentional TEST opening in --mode test.
import aeon.datasets as aeon_datasets  # noqa: E402

_ORIG_LOAD_CLASSIFICATION = aeon_datasets.load_classification
_GUARD_CALL_LOG: list[dict[str, Any]] = []


def _guard_train_only(orig):
    sig = inspect.signature(orig)

    def guarded(*args, **kwargs):
        split = kwargs.get("split", None)
        if split is None:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                split = bound.arguments.get("split", None)
                if split is None and isinstance(
                    bound.arguments.get("kwargs"), dict
                ):
                    split = bound.arguments["kwargs"].get("split", None)
            except TypeError:
                pass
        _GUARD_CALL_LOG.append({"split": repr(split)})
        if split != "train":
            raise RuntimeError(
                f"BLOCKED non-TRAIN aeon split request: split={split!r}"
            )
        return orig(*args, **kwargs)

    return guarded


aeon_datasets.load_classification = _guard_train_only(
    _ORIG_LOAD_CLASSIFICATION
)


def _load_ndev():
    path = ROOT / "artifacts/next_clean_candidate_2026_12_19/run_dev.py"
    spec = importlib.util.spec_from_file_location("prox_ndev_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prox_ndev_module"] = mod
    spec.loader.exec_module(mod)
    return mod


ndev = _load_ndev()

from scripts import run_counterfactual_card_audit as audit  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (
        z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    )
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def _load_official_train(aeon_name: str, split: str, cache: Path):
    if split != "train":
        raise ValueError(
            f"forbidden split {split!r}: only official TRAIN may be loaded"
        )
    x_raw, y_raw = aeon_datasets.load_classification(
        name=aeon_name, split=split, extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return {"windows": windows, "y": y, "classes": classes}


def _load_official_test_once(cache: Path, classes: list[str]):
    x_raw, y_raw = _ORIG_LOAD_CLASSIFICATION(
        name=AEON_NAME, split="test", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TEST arrays")
    mapping = {label: i for i, label in enumerate(classes)}
    labels = [str(v) for v in y_raw.tolist()]
    if any(label not in mapping for label in set(labels)):
        raise ValueError("official TEST contains labels unseen in TRAIN")
    y = np.asarray([mapping[label] for label in labels], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return windows, y


def _load_train_data(cache: Path):
    d = _load_official_train(AEON_NAME, "train", cache)
    if d["windows"].shape[1:] != (80, 1):
        raise ValueError(f"unexpected TRAIN shape {d['windows'].shape}")
    if len(d["classes"]) != 6 or len(d["y"]) != 400:
        raise ValueError(
            f"unexpected TRAIN metadata n={len(d['y'])}, "
            f"classes={d['classes']}"
        )
    return d


def _splits(y: np.ndarray):
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=TRAIN_SPLIT_SEED
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    fit_idx, donor_idx = train_test_split(
        tr, test_size=0.30, stratify=y[tr], random_state=DONOR_SPLIT_SEED
    )
    fit_idx = np.sort(fit_idx.astype(int))
    donor_idx = np.sort(donor_idx.astype(int))
    if (
        len(set(fit_idx) & set(donor_idx))
        or len(set(fit_idx) & set(va))
        or len(set(donor_idx) & set(va))
    ):
        raise AssertionError("fit/donor/val overlap")
    return tr, va, fit_idx, donor_idx


def _config(seed: int = CASE_SEED):
    cfg = BeaconConfig(
        lengths=LENGTHS,
        budget=25,
        n_random=100,
        specificity_threshold=0.10,
        seed=int(seed),
        selector="ranked_cal",
        max_intervals=1,
        beam_width=15,
        max_changed_fraction=0.35,
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=5,
        delay_fraction=0.10,
        candidate_selection="length_balanced",
    )
    cfg.validate()
    return cfg


def _fit_explainer(windows, y, fit_idx, donor_idx):
    model = ndev.make_model(
        MODEL_NAME, windows[fit_idx], y[fit_idx]
    )
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=_config()
    )
    return model, ex


def _load_reference() -> dict[str, Any]:
    if _sha(REFERENCE) != REFERENCE_SHA_EXPECTED:
        raise RuntimeError("frozen H4 model SHA mismatch")
    if _sha(SOURCE_FEATURE) != SOURCE_FEATURE_SHA_EXPECTED:
        raise RuntimeError("frozen source feature SHA mismatch")
    model = json.loads((ROOT / REFERENCE).read_text())
    if tuple(model["features_order"]) != H4_FEATURES:
        raise ValueError("frozen H4 feature order mismatch")
    if model.get("source_sha256") != SOURCE_FEATURE_SHA_EXPECTED:
        raise ValueError("frozen H4 model source SHA mismatch")
    if model.get("has_classifier") is not True:
        raise ValueError("frozen H4 model unexpectedly constant")
    coef = np.asarray(model["coef_standardized"], float)
    if coef.shape != (len(H4_FEATURES),):
        raise ValueError("frozen H4 coefficient shape mismatch")
    return model


def _average_rank01(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks / float(n - 1)


def _predict_h4_transport(
    feat: dict[str, Any], model: dict[str, Any]
) -> float:
    med = np.asarray(model["median"], float)
    mu = np.asarray(model["mean"], float)
    sd = np.asarray(model["sd"], float)
    keep = np.asarray(model["keep"], bool)
    x = np.full(len(H4_FEATURES), np.nan, dtype=float)
    for j, nm in enumerate(H4_FEATURES):
        v = feat.get(nm)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            x[j] = fv
    x = np.where(np.isfinite(x), x, med)
    if not keep.any():
        return float(model.get("constant", 0.5))
    z = float(model["intercept_standardized"]) + float(
        ((x[keep] - mu[keep]) / sd[keep])
        @ np.asarray(model["coef_standardized"], float)
    )
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0))))


def _card_summary(card) -> dict[str, Any]:
    return {
        "predicted_class": int(card.predicted_class),
        "target_class": int(card.target_class),
        "issued": bool(card.issued),
        "intervals": card.intervals,
        "verification_level": int(card.verification_level),
        "strong_except_delay": bool(card.strong_except_delay),
        "strong_with_delay": bool(card.strong_with_delay),
        "working_confidence": card.working_confidence,
        "failure_reason": str(card.failure_reason),
        "gates": dict(card.gates or {}),
        "specificity": dict(card.specificity or {}),
        "audit": dict(card.audit or {}),
        "target_probability_before": card.target_probability_before,
        "target_probability_after": card.target_probability_after,
        "working_donor_indices": list(card.working_donor_indices or []),
        "heldout_donor_indices": list(card.heldout_donor_indices or []),
        "counts": dict(card.counts or {}),
    }


def _make_case(
    *,
    card,
    ex,
    x,
    case_index: int,
    selected_official_index: int,
    true_class: int,
    donor_accuracy: float,
    h4_model: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
    feat = ndev.extract_independent_features(
        card, ex=ex, x=x, bank_dist=bank_dist,
        donor_accuracy=donor_accuracy,
    )
    summary = _card_summary(card)
    W = summary["working_confidence"]
    h4_p_transport = _predict_h4_transport(feat, h4_model)
    h4_W = float(W) if summary["issued"] and W is not None else -1.0
    gates = summary["gates"]
    l3 = bool(
        summary["issued"]
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    l4 = bool(summary["strong_except_delay"])
    l5 = bool(summary["strong_with_delay"])
    row = {
        "case_index": int(case_index),
        "official_test_index": int(selected_official_index),
        "true_class": int(true_class),
        "predicted_class": summary["predicted_class"],
        "target_class": summary["target_class"],
        "issued": summary["issued"],
        "L3plus": l3,
        "L4plus": l4,
        "L5plus": l5,
        "verification_level": summary["verification_level"],
        "strong_except_delay": l4,
        "strong_with_delay": l5,
        "working_confidence": W,
        "h4_p_transport": float(h4_p_transport),
        "h4_W": float(h4_W),
        "h4_score": None,
        "h4_rank_transport": None,
        "h4_rank_W": None,
        "failure_reason": summary["failure_reason"],
        "intervals": summary["intervals"],
        "gates": gates,
        "specificity": summary["specificity"],
        "audit": summary["audit"],
        "features": feat,
        "card": summary,
    }
    attr = {
        "case_index": int(case_index),
        "official_test_index": int(selected_official_index),
        "true_class": int(true_class),
        "predicted_class": summary["predicted_class"],
        "target_class": summary["target_class"],
        "issued": summary["issued"],
        "verification_level": summary["verification_level"],
        "strong_except_delay": l4,
        "strong_with_delay": l5,
        "working_confidence": W,
        "failure_reason": summary["failure_reason"],
        "intervals": summary["intervals"],
        "gates": gates,
        "true_class_label": int(true_class),
    }
    return row, attr


def _assign_h4_scores(rows: list[dict[str, Any]]) -> None:
    pt = np.asarray([float(r["h4_p_transport"]) for r in rows], float)
    w = np.asarray([float(r["h4_W"]) for r in rows], float)
    rt = _average_rank01(pt)
    rw = _average_rank01(w)
    for i, r in enumerate(rows):
        r["h4_rank_transport"] = float(rt[i])
        r["h4_rank_W"] = float(rw[i])
        r["h4_score"] = float(rt[i] + rw[i])


def _select_top_h4(rows: list[dict[str, Any]]):
    n = len(rows)
    k_req = int(math.ceil(0.25 * n))
    issued = np.asarray([bool(r["issued"]) for r in rows], bool)
    scores = np.asarray([float(r["h4_score"]) for r in rows], float)
    cand = [i for i in range(n) if issued[i]]
    order = sorted(cand, key=lambda i: (-float(scores[i]), i))
    chosen = order[: min(k_req, len(order))]
    sel = np.zeros(n, dtype=bool)
    sel[chosen] = True
    return sel, k_req


def _evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    issued = np.asarray([bool(r["issued"]) for r in rows], bool)
    l3 = np.asarray([int(r["L3plus"]) for r in rows], int)
    l4 = np.asarray([int(r["L4plus"]) for r in rows], int)
    l5 = np.asarray([int(r["L5plus"]) for r in rows], int)
    sel, k_req = _select_top_h4(rows)
    issued_n = int(issued.sum())
    l3_hits = int(l3.sum())
    l4_hits = int(l4.sum())
    l5_hits = int(l5.sum())
    p20 = binomtest(l3_hits, n, 0.20, alternative="greater")
    p30 = binomtest(l3_hits, n, 0.30, alternative="greater")
    sel_n = int(sel.sum())
    sel_l3 = int(l3[sel].sum())
    sel_l4 = int(l4[sel].sum())
    sel_l5 = int(l5[sel].sum())
    # W top-25 and W=1 secondary
    w = np.asarray([
        float(r["working_confidence"])
        if r["issued"] and r.get("working_confidence") is not None
        else -1.0
        for r in rows
    ], float)
    cand = [i for i in range(n) if issued[i]]
    w_sel = np.zeros(n, dtype=bool)
    for i in sorted(cand, key=lambda i: (-float(w[i]), i))[:k_req]:
        w_sel[i] = True
    return {
        "n": n,
        "issued_count": issued_n,
        "issued_rate": float(issued_n / n),
        "L3plus_count": l3_hits,
        "L3plus_rate": float(l3_hits / n),
        "L3plus_wilson95": _wilson(l3_hits, n),
        "L3plus_binom_p_gt_020": float(p20.pvalue),
        "L3plus_binom_p_gt_030": float(p30.pvalue),
        "L4plus_count": l4_hits,
        "L4plus_rate": float(l4_hits / n),
        "L4plus_wilson95": _wilson(l4_hits, n),
        "L5plus_count": l5_hits,
        "L5plus_rate": float(l5_hits / n),
        "L5plus_wilson95": _wilson(l5_hits, n),
        "level_counts": {
            str(k): int(sum(
                1 for r in rows if int(r["verification_level"]) == k
            ))
            for k in range(6)
        },
        "failure_reason_counts": dict(sorted(Counter(
            str(r["failure_reason"]) for r in rows
        ).items())),
        "gate_pass_counts_issued": {
            g: int(sum(
                1 for r in rows
                if r["issued"] and r["gates"].get(g, False)
            ))
            for g in (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
        },
        "h4_transport_rank_top25": {
            "policy": "rank(P(transport_pass)) + rank(W), top-25% fixed coverage",
            "n_required": k_req,
            "selected": sel_n,
            "coverage": float(sel_n / n),
            "L3_hits": sel_l3,
            "L3_precision": float(sel_l3 / sel_n) if sel_n else None,
            "L3_precision_wilson95": _wilson(sel_l3, sel_n) if sel_n else None,
            "L4_hits": sel_l4,
            "L4_precision": float(sel_l4 / sel_n) if sel_n else None,
            "L5_hits": sel_l5,
            "L5_precision": float(sel_l5 / sel_n) if sel_n else None,
            "selected_case_indices": [
                int(i) for i in np.flatnonzero(sel)
            ],
            "selected_official_test_indices": [
                int(rows[i]["official_test_index"])
                for i in np.flatnonzero(sel)
            ],
            "selected_scores": [
                float(rows[i]["h4_score"]) for i in np.flatnonzero(sel)
            ],
        },
        "secondary_top25_W_L3": {
            "selected": int(w_sel.sum()),
            "L3_hits": int(l3[w_sel].sum()),
            "L3_precision": (
                float(l3[w_sel].sum() / w_sel.sum())
                if w_sel.sum() else None
            ),
            "L4_hits": int(l4[w_sel].sum()),
            "L4_precision": (
                float(l4[w_sel].sum() / w_sel.sum())
                if w_sel.sum() else None
            ),
        },
        "per_true_class": {
            str(c): {
                "n": int(sum(1 for r in rows if r["true_class"] == c)),
                "issued": int(sum(
                    1 for r in rows if r["true_class"] == c and r["issued"]
                )),
                "L3plus": int(sum(
                    1 for r in rows if r["true_class"] == c and r["L3plus"]
                )),
                "L4plus": int(sum(
                    1 for r in rows if r["true_class"] == c and r["L4plus"]
                )),
                "L5plus": int(sum(
                    1 for r in rows if r["true_class"] == c and r["L5plus"]
                )),
            }
            for c in sorted(set(int(r["true_class"]) for r in rows))
        },
        "mean_seconds": float(np.mean([
            float(r.get("seconds", 0.0)) for r in rows
        ])) if rows else None,
        "mean_model_calls": float(np.mean([
            int(r.get("model_calls", 0)) for r in rows
        ])) if rows else None,
    }


def _select_test_cases(y_test: np.ndarray):
    chosen: list[int] = []
    counts: dict[str, int] = {}
    for c in range(6):
        ids = np.flatnonzero(y_test == c)
        if len(ids) == 0:
            raise ValueError(f"class {c} has zero TEST windows; abort")
        n_c = int(min(CAP_PER_CLASS, len(ids)))
        if n_c < MIN_PER_CLASS:
            raise ValueError(
                f"class {c} has only {len(ids)} TEST windows "
                f"(<{MIN_PER_CLASS}); abort"
            )
        rng = np.random.default_rng(TEST_SAMPLE_SEED + c)
        pick = np.sort(rng.choice(ids, size=n_c, replace=False))
        chosen.extend(int(i) for i in pick)
        counts[str(c)] = int(n_c)
    if len(chosen) < MIN_TOTAL:
        raise ValueError(f"total selected {len(chosen)} < {MIN_TOTAL}; abort")
    return np.asarray(chosen, dtype=int), counts


def train_preflight(cache: Path) -> dict[str, Any]:
    d = _load_train_data(cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    tr, va, fit_idx, donor_idx = _splits(y)
    model, ex = _fit_explainer(windows, y, fit_idx, donor_idx)
    h4_model = _load_reference()
    source = json.loads((ROOT / SOURCE_FEATURE).read_text())
    if source.get("official_test_arrays_read") is not False:
        raise AssertionError("source feature file not TRAIN-only")
    if int(source.get("n_pairs", 0)) != 120:
        raise AssertionError("source feature file n_pairs != 120")
    if tuple(source.get("config", {}).get("lengths", [])) != LENGTHS:
        raise AssertionError("source feature config lengths mismatch")
    if _sha(SOURCE_FEATURE) != SOURCE_FEATURE_SHA_EXPECTED:
        raise AssertionError("source feature SHA mismatch")
    model_info = [
        m for m in source.get("model_info", [])
        if int(m.get("seed")) == TRAIN_SPLIT_SEED
    ]
    if not model_info:
        raise AssertionError("source model_info missing seed 20262101")
    selected = [int(v) for v in model_info[0]["validation_positions"]]
    saved_by_vpos = {
        int(r["validation_position"]): r
        for r in source["rows"] if int(r["seed"]) == TRAIN_SPLIT_SEED
    }
    donor_acc = float(np.mean(
        np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
        == y[donor_idx]
    ))
    mismatches: list[dict[str, Any]] = []
    checked = 0
    for vpos in selected:
        vpos = int(vpos)
        x = windows[va[vpos]]
        ex.config.seed = TRAIN_SPLIT_SEED + vpos
        card = ex.explain_best_target(x, source_id=vpos, selection="working")
        bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
        feat = ndev.extract_independent_features(
            card, ex=ex, x=x, bank_dist=bank_dist,
            donor_accuracy=donor_acc,
        )
        old = saved_by_vpos.get(vpos)
        if old is None:
            mismatches.append({"vpos": vpos, "field": "missing_saved_row"})
            continue
        bad = []
        for field, new_val, old_val in (
            ("issued", bool(card.issued), bool(old["labels"]["issued"])),
            ("verification_level", int(card.verification_level), int(old["labels"]["level"])),
            ("strong_except_delay", bool(card.strong_except_delay), bool(old["labels"]["L4"])),
            ("strong_with_delay", bool(card.strong_with_delay), bool(old["labels"]["L5"])),
            (
                "working_confidence",
                (
                    float(card.working_confidence)
                    if card.issued and card.working_confidence is not None
                    else -1.0
                ),
                float(old["baseline_W"]),
            ),
            ("failure_reason", str(card.failure_reason), str(old["labels"]["failure_reason"])),
            ("target_class", int(card.target_class), int(old["target_class"])),
            ("predicted_class", int(card.predicted_class), int(old["predicted_class"])),
        ):
            if new_val != old_val:
                bad.append(field)
        if dict(card.gates or {}) != dict(old.get("gates") or {}):
            bad.append("gates")
        for nm in H4_FEATURES:
            nv = feat.get(nm)
            ov = old["features"].get(nm)
            if nv is None or ov is None:
                if nv != ov:
                    bad.append(nm)
            elif not math.isclose(float(nv), float(ov), rel_tol=0.0, abs_tol=1e-12):
                bad.append(nm)
        if bad:
            mismatches.append({"vpos": vpos, "fields": bad})
        checked += 1
    val_accuracy = float(np.mean(
        np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
    ))
    return {
        "status": "passed_official_TRAIN_only",
        "official_test_arrays_read": False,
        "checked_seed": TRAIN_SPLIT_SEED,
        "selected_validation_positions": selected,
        "checked_rows": checked,
        "mismatches": mismatches,
        "source_feature_matches": True,
        "h4_model_features_match": tuple(h4_model["features_order"]) == H4_FEATURES,
        "n_fit": int(len(fit_idx)),
        "n_donor": int(len(donor_idx)),
        "n_val": int(len(va)),
        "n_tr": int(len(tr)),
        "classes": [str(c) for c in classes],
        "val_accuracy": val_accuracy,
        "donor_accuracy": donor_acc,
        "guard_calls": list(_GUARD_CALL_LOG),
    }


def _aborted_report(
    out: Path, *, protocol_sha: str, reason: str, started_utc: str,
    git_head: str | None,
) -> dict[str, Any]:
    report = {
        "status": "protocol_aborted_after_opening_test",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "cards_evaluated": 0,
        "reason": reason,
        "git_head_before_test": git_head,
        "run_started_utc": started_utc,
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "aborted_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


def run_test(out: Path, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"output directory already non-empty: {out}")
    protocol_path = ROOT / PROTOCOL
    if not protocol_path.is_file():
        raise FileNotFoundError(PROTOCOL)
    protocol_text = protocol_path.read_text()
    if "Status: **FROZEN" not in protocol_text:
        raise RuntimeError("protocol not marked FROZEN")
    protocol_sha = _sha(PROTOCOL)
    if _sha(REFERENCE) != REFERENCE_SHA_EXPECTED:
        raise RuntimeError("reference SHA mismatch")
    if _sha(SOURCE_FEATURE) != SOURCE_FEATURE_SHA_EXPECTED:
        raise RuntimeError("source feature SHA mismatch")
    burned_text = (ROOT / BURNED_LOG).read_text()
    if "| ProximalPhalanxTW |" in burned_text:
        raise RuntimeError("ProximalPhalanxTW TEST already burned")
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(
            f"working tree not clean before TEST: {status[:300]}"
        )
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    h4_model = _load_reference()
    preflight = train_preflight(cache)
    if preflight["mismatches"]:
        raise AssertionError(f"TRAIN preflight mismatches: {preflight['mismatches']}")

    d = _load_train_data(cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    tr, va, fit_idx, donor_idx = _splits(y)
    test_open_utc = datetime.now(timezone.utc).isoformat()
    try:
        X_test, y_test = _load_official_test_once(cache, classes)
        selected_idx, selected_per_class = _select_test_cases(y_test)
    except ValueError as exc:
        return _aborted_report(
            out, protocol_sha=protocol_sha, reason=str(exc),
            started_utc=started_utc, git_head=git_head,
        )
    subset_sha = hashlib.sha256(
        np.ascontiguousarray(X_test[selected_idx]).tobytes()
    ).hexdigest()
    X_cases, y_cases = X_test[selected_idx], y_test[selected_idx]

    t_fit = time.time()
    model, ex = _fit_explainer(windows, y, fit_idx, donor_idx)
    fit_seconds = time.time() - t_fit
    val_acc = float(np.mean(
        np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
    ))
    donor_acc = float(np.mean(
        np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
        == y[donor_idx]
    ))
    test_acc = float(np.mean(
        np.argmax(model.predict_proba(X_cases), axis=1) == y_cases
    ))
    rows: list[dict[str, Any]] = []
    attrs: list[dict[str, Any]] = []
    for ci in range(len(X_cases)):
        x = X_cases[ci]
        ex.config.seed = CASE_SEED + ci
        calls0 = ex.model_calls
        t0 = time.time()
        card = ex.explain_best_target(x, source_id=ci, selection="working")
        seconds = time.time() - t0
        calls = int(ex.model_calls - calls0)
        row, attr = _make_case(
            card=card, ex=ex, x=x, case_index=ci,
            selected_official_index=int(selected_idx[ci]),
            true_class=int(y_cases[ci]), donor_accuracy=donor_acc, h4_model=h4_model,
        )
        row["source_id"] = int(ci)
        row["model_calls"] = calls
        row["seconds"] = float(seconds)
        rows.append(row)
        attrs.append(attr)
    _assign_h4_scores(rows)
    evaluation = _evaluate(rows)
    n = evaluation["n"]
    crit1 = bool(
        evaluation["L3plus_rate"] >= 0.30 - 1e-12
        and evaluation["L3plus_binom_p_gt_020"] < 0.05
    )
    h4 = evaluation["h4_transport_rank_top25"]
    crit2 = bool(
        h4["selected"] >= h4["n_required"]
        and h4["coverage"] is not None
        and h4["coverage"] >= 0.25 - 1e-12
        and h4["L3_precision"] is not None
        and h4["L3_precision"] >= 0.80 - 1e-12
    )
    report = {
        "status": "complete_confirmatory_one_shot",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()
        ).hexdigest(),
        "frozen_artifacts": {
            "h4_model": {
                "path": REFERENCE,
                "sha256": _sha(REFERENCE),
            },
            "source_feature_file": {
                "path": SOURCE_FEATURE,
                "sha256": _sha(SOURCE_FEATURE),
            },
        },
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "burn_note": (
            "ProximalPhalanxTW official TEST was opened once for this frozen "
            "confirmatory protocol; do not reuse for exploratory tuning."
        ),
        "git_head_before_test": git_head,
        "dataset": DATASET_KEY,
        "aeon_name": AEON_NAME,
        "primary_model": MODEL_NAME,
        "primary_config": CONFIG_NAME,
        "target_selection": "working",
        "candidate_selection": "length_balanced",
        "h4_selective_policy": {
            "name": "H4_decomp_T_W",
            "features_order": list(H4_FEATURES),
            "transport_model": (
                "in-fold logistic regression (C=0.1) predicting training-fold "
                "transport_pass from 5 working features, fitted on issued "
                "TRAIN dev rows; frozen coefficients applied to TEST cards"
            ),
            "score": "average_rank01(P(transport_pass)) + average_rank01(W)",
            "selection_rule": (
                "rank issued cards by score descending; ties by case index; "
                "select ceil(0.25*n); unissued excluded"
            ),
            "model_artifact": REFERENCE,
            "model_sha256": _sha(REFERENCE),
        },
        "config": {
            "lengths": list(LENGTHS),
            "budget": 25,
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_intervals": 1,
            "beam_width": 15,
            "max_changed_fraction": 0.35,
            "taper": 2,
            "noise_std_fraction": 0.10,
            "noise_repeats": 5,
            "delay_fraction": 0.10,
            "candidate_selection": "length_balanced",
            "per_case_seed": "20262101 + case_index",
        },
        "split": {
            "train_split_seed": TRAIN_SPLIT_SEED,
            "donor_split_seed": DONOR_SPLIT_SEED,
            "test_sample_seed": TEST_SAMPLE_SEED,
            "n_official_train": int(len(y)),
            "n_tr": int(len(tr)),
            "n_va": int(len(va)),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_official_test": int(len(y_test)),
            "n_selected_test_cases": int(len(selected_idx)),
            "cap_per_class": CAP_PER_CLASS,
            "min_per_class_abort": MIN_PER_CLASS,
            "min_total_abort": MIN_TOTAL,
            "selected_per_class": selected_per_class,
            "classes_train_order": [str(c) for c in classes],
            "test_class_counts": {
                str(c): int((y_test == c).sum()) for c in range(6)
            },
        },
        "selected_test_indices": selected_idx.tolist(),
        "selected_test_windows_sha256": subset_sha,
        "train_preflight": preflight,
        "test_opened_utc": test_open_utc,
        "model_diagnostics": {
            "val_accuracy": val_acc,
            "donor_accuracy": donor_acc,
            "test_accuracy_on_selected": test_acc,
            "fit_seconds": float(fit_seconds),
        },
        "primary_criteria": {
            "criterion1_L3plus_rate_ge_030_binom_p_lt_005_vs_020": {
                "passed": crit1,
                "L3plus_count": evaluation["L3plus_count"],
                "L3plus_rate": evaluation["L3plus_rate"],
                "L3plus_wilson95": evaluation["L3plus_wilson95"],
                "L3plus_binom_p_gt_020": evaluation["L3plus_binom_p_gt_020"],
            },
            "criterion2_H4_top25_L3plus_precision_ge_080_coverage_ge_025": {
                "passed": crit2,
                "n_required": h4["n_required"],
                "selected": h4["selected"],
                "coverage": h4["coverage"],
                "L3_hits": h4["L3_hits"],
                "L3_precision": h4["L3_precision"],
                "L3_precision_wilson95": h4["L3_precision_wilson95"],
            },
            "both_passed": bool(crit1 and crit2),
        },
        "primary_evaluation": evaluation,
        "primary_rows": rows,
        "primary_attributes": attrs,
        "run_started_utc": started_utc,
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": float(time.time() - t_start),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(
            _json_clean(report), indent=2, ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("train-preflight", "test"),
        default="train-preflight",
    )
    p.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument(
        "--confirm-burn-proximal-test", action="store_true",
        help="required with --mode test; acknowledges TEST burn",
    )
    args = p.parse_args()
    if args.mode == "train-preflight":
        res = train_preflight(args.aeon_cache)
        print(json.dumps(_json_clean(res), indent=2))
        return
    if not args.confirm_burn_proximal_test:
        raise SystemExit(
            "--mode test requires --confirm-burn-proximal-test"
        )
    r = run_test(args.out, args.aeon_cache)
    if r.get("status") == "protocol_aborted_after_opening_test":
        print(json.dumps(r, indent=2))
        return
    print(json.dumps({
        "official_test_arrays_read": r["official_test_arrays_read"],
        "primary_criteria": r["primary_criteria"],
        "L3plus": r["primary_evaluation"]["L3plus_count"],
        "L4plus": r["primary_evaluation"]["L4plus_count"],
        "L5plus": r["primary_evaluation"]["L5plus_count"],
        "h4_top25": r["primary_evaluation"]["h4_transport_rank_top25"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
