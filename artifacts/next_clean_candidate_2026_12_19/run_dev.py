#!/usr/bin/env python3
"""Donor-isolated TRAIN development + working-only feature extraction.

Official TRAIN only. The loader rejects any split other than "train" BEFORE
calling aeon. No official TEST array is requested/loaded. New files only under
artifacts/next_clean_candidate_2026_12_19/.

Explicit corrected defaults:
  explain_best_target(..., selection="working")
  BeaconConfig(..., candidate_selection="length_balanced")
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from aeon.datasets import load_classification

from scripts import build_counterfactual_card as base
from scripts import run_counterfactual_card_audit as audit
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

DEFAULT_OUT = HERE
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")
PROTOCOL = "artifacts/next_clean_candidate_2026_12_19/protocol.md"

SEEDS = (20262101, 20262102, 20262103, 20262104, 20262105)
SHORT7 = (5, 7, 9, 12, 16, 20, 24)
FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)
MODEL_NAMES = ("logreg_flat", "mlp_flat", "extra_trees_current12")
CONFIG_NAMES = ("short7_b25", "mixed_b25")

DATASETS = {
    "Computers": {"key": "computers", "T": 720},
    "MiddlePhalanxOutlineAgeGroup": {"key": "middle_phalanx_outline_age_group", "T": 80},
    "MiddlePhalanxOutlineCorrect": {"key": "middle_phalanx_outline_correct", "T": 80},
    "DistalPhalanxOutlineCorrect": {"key": "distal_phalanx_outline_correct", "T": 80},
    "ProximalPhalanxTW": {"key": "proximal_phalanx_tw", "T": 80},
}


def load_official_split(aeon_name: str, split: str, cache: Path) -> dict[str, Any]:
    """Strict official-TRAIN loader; rejects any non-train split first."""
    if split != "train":
        raise ValueError(
            f"forbidden split {split!r}: only official TRAIN may be loaded"
        )
    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return {"windows": windows, "y": y, "classes": classes, "split": split}


def adaptive_lengths(T: int) -> tuple[int, ...]:
    cap = max(2, int(0.35 * int(T)))
    vals = []
    for f in FRACTIONS:
        L = int(round(float(f) * int(T)))
        vals.append(max(2, min(cap, L)))
    return tuple(sorted(set(int(v) for v in vals)))


def config_lengths(T: int, config_name: str) -> tuple[int, ...]:
    if config_name == "short7_b25":
        return SHORT7
    if config_name == "mixed_b25":
        if int(T) == 720:
            return (5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216)
        return tuple(sorted(set(SHORT7) | set(adaptive_lengths(T))))
    raise ValueError(f"unknown config {config_name}")


def make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "extra_trees_current12":
        return base.FeatureExtraTrees(300, base.SEED).fit(X, y)
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "mlp_flat":
        return SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X, y)
    raise ValueError(f"unknown model {name}")


def _entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p = p / p.sum()
    h = float(-(p * np.log(p)).sum())
    denom = math.log(max(len(p), 2))
    return float(h / denom)


def _f(v: Any) -> float | None:
    if v is None:
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "median": None, "max": None, "min": None, "std": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "std": float(arr.std(ddof=0)),
    }


SC_CORE = [
    "p_max_before",
    "margin_top1_top2_before",
    "p_target_before",
    "p_target_after",
    "margin_top1_top2_after",
    "selected_min_target_margin_working",
    "cand_margin_mean",
    "log1p_n_working_candidates",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]

PROBABILITY_MARGIN_FEATURES = [
    "p_max_before", "p_second_before", "margin_top1_top2_before",
    "entropy_before", "p_target_before", "target_rank_before",
    "target_margin_before", "p_max_after", "p_second_after",
    "margin_top1_top2_after", "entropy_after", "p_target_after",
    "target_margin_after", "delta_p_target", "delta_target_margin",
    "delta_entropy",
]
SEARCH_MARGIN_FEATURES = [
    "n_candidate_masks", "n_working_candidates", "n_audited_candidates",
    "frac_working_masks", "audited_fraction",
    "log1p_n_working_candidates", "log1p_n_audited_candidates",
    "selected_min_target_margin_working", "cand_margin_mean",
    "cand_margin_median", "cand_margin_max", "cand_margin_min",
    "cand_margin_std", "cand_margin_sel_quantile", "cand_margin_sel_gap_max",
    "selected_margin_is_cand_max",
]
GEOMETRY_FEATURES = [
    "total_samples", "interval_len_frac", "n_intervals",
    "interval_start_frac", "interval_center_frac",
    "interval_center_offset", "touches_edge",
]
DONOR_WORKING_FEATURES = [
    "dist_bank_mean", "dist_work_mean", "dist_work_min", "dist_work_max",
    "dist_target_pool_mean", "dist_work_ratio_bank",
    "dist_work_ratio_target_pool", "donor_p_target_work_mean",
    "donor_p_target_work_min", "donor_accuracy", "n_classes",
    "donor_bank_size", "target_class_donor_count", "target_class_pool_size",
    "target_pool_frac_correct", "class_prior_target", "working_donors_n",
]
SC_FULL = PROBABILITY_MARGIN_FEATURES + SEARCH_MARGIN_FEATURES + GEOMETRY_FEATURES + DONOR_WORKING_FEATURES


def _labels(card) -> dict[str, Any]:
    gates = card.gates or {}
    l3 = bool(
        card.issued
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    return {
        "issued": bool(card.issued),
        "L3": l3,
        "L4": bool(card.strong_except_delay),
        "L5": bool(card.strong_with_delay),
        "level": int(card.verification_level),
        "failure_reason": str(card.failure_reason),
    }


def extract_independent_features(
    card,
    *,
    ex: BeaconExplainer,
    x: np.ndarray,
    bank_dist: np.ndarray,
    donor_accuracy: float,
) -> dict[str, Any]:
    """Working-only, gate-free independent features. No gate proxy or heldout
    donor field is read here."""
    T = int(ex.T)
    n_classes = int(ex.n_classes)
    target = int(card.target_class)
    f: dict[str, Any] = {}

    probs_before = np.asarray(card.probabilities_before, dtype=float)
    order = np.argsort(-probs_before, kind="stable")
    p_sorted = probs_before[order]
    target_rank = int(np.where(order == target)[0][0]) + 1
    f.update({
        "p_max_before": float(p_sorted[0]),
        "p_second_before": float(p_sorted[1]) if len(p_sorted) > 1 else 0.0,
        "margin_top1_top2_before": float(p_sorted[0] - (p_sorted[1] if len(p_sorted) > 1 else 0.0)),
        "entropy_before": _entropy(probs_before),
        "p_target_before": _f(card.target_probability_before),
        "target_rank_before": float(target_rank),
        "target_margin_before": _f(card.target_margin_before),
    })
    if card.probabilities_after is not None:
        pa = np.asarray(card.probabilities_after, dtype=float)
        pa_sorted = np.sort(pa)[::-1]
        f.update({
            "p_max_after": float(pa_sorted[0]),
            "p_second_after": float(pa_sorted[1]) if len(pa_sorted) > 1 else 0.0,
            "margin_top1_top2_after": float(pa_sorted[0] - (pa_sorted[1] if len(pa_sorted) > 1 else 0.0)),
            "entropy_after": _entropy(pa),
            "p_target_after": _f(card.target_probability_after),
            "target_margin_after": _f(card.target_margin_after),
        })
        pb, pa_t = f["p_target_before"], f["p_target_after"]
        f["delta_p_target"] = float(pa_t - pb) if pa_t is not None and pb is not None else None
        mb, ma = f["target_margin_before"], f["target_margin_after"]
        f["delta_target_margin"] = float(ma - mb) if ma is not None and mb is not None else None
        f["delta_entropy"] = float(f["entropy_after"] - f["entropy_before"])
    else:
        for k in (
            "p_max_after", "p_second_after", "margin_top1_top2_after",
            "entropy_after", "p_target_after", "target_margin_after",
            "delta_p_target", "delta_target_margin", "delta_entropy",
        ):
            f[k] = None

    counts = card.counts or {}
    n_masks = counts.get("n_candidate_masks")
    n_work = counts.get("n_working_candidates")
    n_aud = counts.get("n_audited_candidates")
    f.update({
        "n_candidate_masks": _f(n_masks),
        "n_working_candidates": _f(n_work),
        "n_audited_candidates": _f(n_aud),
        "frac_working_masks": float(n_work / n_masks) if n_work is not None and n_masks not in (None, 0) else None,
        "audited_fraction": float(n_aud / n_work) if n_aud is not None and n_work not in (None, 0) else None,
        "log1p_n_working_candidates": float(np.log1p(n_work)) if n_work is not None else None,
        "log1p_n_audited_candidates": float(np.log1p(n_aud)) if n_aud is not None else None,
    })
    cands = list(card.candidates or [])
    margins = [
        float(c["min_target_margin_working"]) for c in cands
        if c.get("min_target_margin_working") is not None
    ]
    ms = _stats(margins)
    f.update({
        "cand_margin_mean": ms["mean"], "cand_margin_median": ms["median"],
        "cand_margin_max": ms["max"], "cand_margin_min": ms["min"],
        "cand_margin_std": ms["std"],
    })
    selected_c = None
    if card.issued:
        for c in cands:
            if c.get("intervals") == card.intervals:
                selected_c = c
                break
        if selected_c is None and cands:
            selected_c = cands[0]
    sel_margin = _f(selected_c.get("min_target_margin_working")) if selected_c is not None else None
    if sel_margin is None:
        sel_margin = _f((card.audit or {}).get("min_target_margin_working"))
    f["selected_min_target_margin_working"] = sel_margin
    if margins and sel_margin is not None:
        arr = np.asarray(margins, dtype=float)
        f["cand_margin_sel_quantile"] = float(np.mean(arr <= sel_margin))
        f["cand_margin_sel_gap_max"] = float(arr.max() - sel_margin)
        f["selected_margin_is_cand_max"] = float(np.isclose(sel_margin, arr.max()))
    else:
        f["cand_margin_sel_quantile"] = None
        f["cand_margin_sel_gap_max"] = None
        f["selected_margin_is_cand_max"] = None

    intervals = card.intervals or []
    if card.issued and intervals:
        total = int(sum(int(b) - int(a) for a, b in intervals))
        centers = [0.5 * (int(a) + int(b)) / T for a, b in intervals]
        starts = [int(a) / T for a, b in intervals]
        f.update({
            "total_samples": float(total),
            "interval_len_frac": float(total / T) if T else None,
            "n_intervals": float(len(intervals)),
            "interval_start_frac": float(min(starts)),
            "interval_center_frac": float(np.mean(centers)),
            "interval_center_offset": float(abs(np.mean(centers) - 0.5)),
            "touches_edge": float(int(any(int(a) == 0 or int(b) == T for a, b in intervals))),
        })
    else:
        for k in (
            "total_samples", "interval_len_frac", "n_intervals",
            "interval_start_frac", "interval_center_frac",
            "interval_center_offset", "touches_edge",
        ):
            f[k] = None

    work_ids = [int(v) for v in (card.working_donor_indices or [])]
    target_mask = ex.y_idx == target
    n_target = int(target_mask.sum())
    correct_mask = target_mask & (ex.train_pred == target)
    n_correct = int(correct_mask.sum())
    pool_size = int(n_correct if n_correct >= 4 else n_target)
    f.update({
        "dist_bank_mean": float(bank_dist.mean()) if len(bank_dist) else None,
        "dist_target_pool_mean": float(bank_dist[target_mask].mean()) if n_target > 0 else None,
        "donor_accuracy": float(donor_accuracy),
        "n_classes": float(n_classes),
        "donor_bank_size": float(len(ex.y_idx)),
        "target_class_donor_count": float(n_target),
        "target_class_pool_size": float(pool_size),
        "target_pool_frac_correct": float(n_correct / n_target) if n_target > 0 else None,
        "class_prior_target": float(n_target / len(ex.y_idx)) if len(ex.y_idx) else None,
        "working_donors_n": float(len(work_ids)),
    })
    if work_ids:
        dw = bank_dist[work_ids]
        f["dist_work_mean"] = float(dw.mean())
        f["dist_work_min"] = float(dw.min())
        f["dist_work_max"] = float(dw.max())
        pw = ex.train_prob[work_ids, target]
        f["donor_p_target_work_mean"] = float(pw.mean())
        f["donor_p_target_work_min"] = float(pw.min())
    else:
        for k in ("dist_work_mean", "dist_work_min", "dist_work_max",
                  "donor_p_target_work_mean", "donor_p_target_work_min"):
            f[k] = None
    bank_mean = f["dist_bank_mean"]
    target_mean = f["dist_target_pool_mean"]
    dwm = f["dist_work_mean"]
    f["dist_work_ratio_bank"] = float(dwm / bank_mean) if dwm is not None and bank_mean else None
    f["dist_work_ratio_target_pool"] = float(dwm / target_mean) if dwm is not None and target_mean else None
    # Ensure all pre-specified independent keys exist (None if missing).
    for k in SC_FULL:
        f.setdefault(k, None)
    return {k: f[k] for k in SC_FULL}


def _working_gate_diagnostics(card) -> dict[str, Any]:
    """Working-gate components stored only for diagnostics/circularity notes;
    excluded from all independent feature models."""
    if not card.issued:
        return {}
    sel = None
    for c in (card.candidates or []):
        if c.get("intervals") == card.intervals:
            sel = c
            break
    if sel is None and (card.candidates or []):
        sel = card.candidates[0]
    if sel is None:
        return {}
    return {
        "working_confidence": _f(card.working_confidence),
        "g_spec_rank": int(bool(sel.get("specificity_calibrated_ranking"))),
        "g_seam_work": int(bool(sel.get("seam_working_pass"))),
        "g_minimal": int(bool(sel.get("minimal"))),
        "g_noise_rank_count": _f(sel.get("noise_ranking_both_flip")),
    }


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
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
        return _json_safe(obj.tolist())
    return obj


def run_block(
    *, out: Path, cache: Path, aeon_name: str, dataset_key: str,
    model_name: str, config_name: str, candidate_selection: str,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    block_key = f"{dataset_key}__{model_name}__{config_name}__{candidate_selection}"
    path = out / "features" / f"{block_key}.json"
    if path.exists() and not args_force:
        return {"skipped_existing": block_key}
    d = load_official_split(aeon_name, "train", cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    T = int(windows.shape[1])
    lengths = config_lengths(T, config_name)
    rows: list[dict[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(idx, test_size=0.30, stratify=y, random_state=int(seed))
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr], random_state=int(seed) + 1
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
        if not set(fit_idx.tolist()).isdisjoint(set(donor_idx.tolist())):
            raise AssertionError("fit_idx/donor_idx overlap")
        t_fit = time.time()
        model = make_model(model_name, windows[fit_idx], y[fit_idx])
        fit_seconds = time.time() - t_fit
        donor_pred = np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
        val_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        donor_acc = float(np.mean(donor_pred == y[donor_idx]))
        val_acc = float(np.mean(val_pred == y[va]))
        cfg = BeaconConfig(
            lengths=tuple(int(v) for v in lengths),
            budget=25, n_random=100, specificity_threshold=0.10,
            seed=int(seed), selector="ranked_cal", max_intervals=1,
            beam_width=15, max_changed_fraction=0.35,
            candidate_selection=candidate_selection,
        )
        ex = BeaconExplainer(model, windows[donor_idx], y[donor_idx], config=cfg)
        selected = audit._select_cases(va, y, len(classes), limit=12)
        model_info.append({
            "seed": int(seed),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_val": int(len(va)),
            "donor_accuracy": donor_acc,
            "val_accuracy": val_acc,
            "fit_seconds": float(fit_seconds),
            "validation_positions": [int(v) for v in selected],
        })
        for vpos in selected:
            vpos = int(vpos)
            x = windows[va[vpos]]
            ex.config.seed = int(seed) + vpos
            calls0 = ex.model_calls
            t1 = time.time()
            card = ex.explain_best_target(
                x, source_id=vpos, selection="working"
            )
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
            feats = extract_independent_features(
                card, ex=ex, x=x, bank_dist=bank_dist, donor_accuracy=donor_acc
            )
            labels = _labels(card)
            rows.append({
                "block_key": block_key,
                "dataset": dataset_key,
                "aeon_name": aeon_name,
                "model": model_name,
                "config_name": config_name,
                "candidate_selection": candidate_selection,
                "target_selection": "working",
                "seed": int(seed),
                "validation_position": int(vpos),
                "va_index": int(va[vpos]),
                "source_id": int(vpos),
                "true_class": int(y[va[vpos]]),
                "predicted_class": int(card.predicted_class),
                "target_class": int(card.target_class),
                "seconds": float(dt),
                "model_calls": int(calls),
                "features": feats,
                "labels": labels,
                "baseline_W": (
                    float(card.working_confidence)
                    if card.issued and card.working_confidence is not None else -1.0
                ),
                "gates": dict(card.gates or {}),
                "working_gate_diagnostics": _working_gate_diagnostics(card),
                "target_probability_before": _f(card.target_probability_before),
                "target_probability_after": _f(card.target_probability_after),
                "counts": {
                    "model_calls": int(calls),
                    "selected_target_model_calls": int(card.counts.get("model_calls", 0)),
                    "n_candidate_masks": card.counts.get("n_candidate_masks"),
                    "n_working_candidates": card.counts.get("n_working_candidates"),
                    "n_audited_candidates": card.counts.get("n_audited_candidates"),
                },
            })
        print(json.dumps({
            "block": block_key, "seed": int(seed),
            "donor_acc": round(donor_acc, 3), "val_acc": round(val_acc, 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)

    payload = {
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "block_key": block_key,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "model": model_name,
        "config_name": config_name,
        "candidate_selection": candidate_selection,
        "target_selection": "working",
        "config": {
            "lengths": [int(v) for v in lengths],
            "budget": 25, "n_random": 100, "specificity_threshold": 0.10,
            "selector": "ranked_cal", "max_intervals": 1, "beam_width": 15,
            "max_changed_fraction": 0.35,
            "candidate_selection": candidate_selection,
            "per_case_seed": "seed + validation_position",
            "explain_best_target_selection": "working",
        },
        "seeds": [int(s) for s in seeds],
        "n_pairs": len(rows),
        "T": T,
        "C": int(windows.shape[2]),
        "n_train_official": int(len(y)),
        "classes": [str(c) for c in classes],
        "class_counts_train": {
            str(c): int((y == i).sum()) for i, c in enumerate(classes)
        },
        "feature_groups": {
            "SC_core": SC_CORE,
            "SC_full": SC_FULL,
        },
        "model_info": model_info,
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    n_issued = sum(1 for r in rows if r["labels"]["issued"])
    n_l3 = sum(1 for r in rows if r["labels"]["L3"])
    n_l4 = sum(1 for r in rows if r["labels"]["L4"])
    return {
        "block": block_key, "n": len(rows), "issued": n_issued,
        "L3": n_l3, "L4": n_l4,
        "wall_seconds": round(time.time() - t0, 1), "path": str(path),
    }


def main() -> None:
    global args_force
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    p.add_argument("--configs", nargs="+", default=list(CONFIG_NAMES))
    p.add_argument("--candidate-selection", default="length_balanced",
                   choices=("length_balanced", "margin_top"))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    args_force = bool(args.force)
    out = Path(args.out)
    # Demonstrate strict loader rejection BEFORE any aeon load.
    try:
        load_official_split(args.datasets[0], "test", Path(args.cache))
    except ValueError as exc:
        print(json.dumps({"loader_rejection_self_test": str(exc)}), flush=True)
    else:
        raise AssertionError("loader failed to reject split='test'")
    for aeon_name in args.datasets:
        if aeon_name not in DATASETS:
            raise SystemExit(f"unknown dataset {aeon_name}")
        dkey = DATASETS[aeon_name]["key"]
        for model_name in args.models:
            for config_name in args.configs:
                res = run_block(
                    out=out, cache=Path(args.cache), aeon_name=aeon_name,
                    dataset_key=dkey, model_name=model_name,
                    config_name=config_name,
                    candidate_selection=args.candidate_selection,
                )
                print(json.dumps({"BLOCK_DONE": res}), flush=True)


args_force = False
if __name__ == "__main__":
    main()
