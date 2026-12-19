#!/usr/bin/env python3
"""Extract card-level features on official TRAIN for selective calibration.

Replays the exact donor-isolated benchmark card generation (including the
original explain_best_target target selection) and stores rich card-level
features without ever requesting an aeon split="test" array.

Outputs one JSON file per block under
artifacts/selective_calibration_2026_12_19/features/.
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

from scripts import build_counterfactual_card as base
from scripts import run_counterfactual_card_audit as audit
from scripts.run_beacon_explainer_benchmark import (
    _json_safe,
    _load_train,
)
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/selective_calibration_2026_12_19/protocol.md"
DEFAULT_OUT = Path("artifacts/selective_calibration_2026_12_19")
DEFAULT_CACHE = Path("/tmp/opencode/aeon_cache")

SHORT7 = (5, 7, 9, 12, 16, 20, 24)
ADAPTIVE6 = (36, 58, 79, 115, 158, 216)
MIXED = tuple(sorted(set(SHORT7) | set(ADAPTIVE6)))

REF_SEEDS = (20261259, 20261260, 20261261, 20261262, 20261263)
SCREEN_SEEDS = (20261284, 20261285, 20261286, 20261287, 20261288)
ED_SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
WAFER_SEEDS = (20261321, 20261322, 20261323, 20261324, 20261325)
LK_SEEDS = (20261274, 20261275, 20261276, 20261277, 20261278)

BLOCKS: list[dict[str, Any]] = [
    {
        "key": "refrigeration_devices__mlp_flat__adaptive6_b25",
        "dataset": "refrigeration_devices",
        "aeon_name": "RefrigerationDevices",
        "model": "mlp_flat",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": REF_SEEDS,
        "report_kind": "weak",
    },
    {
        "key": "refrigeration_devices__mlp_flat__mixed_b50",
        "dataset": "refrigeration_devices",
        "aeon_name": "RefrigerationDevices",
        "model": "mlp_flat",
        "config_name": "mixed_b50",
        "lengths": MIXED,
        "budget": 50,
        "seeds": REF_SEEDS,
        "report_kind": "weak",
    },
    {
        "key": "refrigeration_devices__logreg_flat__adaptive6_b25",
        "dataset": "refrigeration_devices",
        "aeon_name": "RefrigerationDevices",
        "model": "logreg_flat",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": REF_SEEDS,
        "report_kind": "weak",
    },
    {
        "key": "screen_type__logreg_flat__adaptive6_b25",
        "dataset": "screen_type",
        "aeon_name": "ScreenType",
        "model": "logreg_flat",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": SCREEN_SEEDS,
        "report_kind": "weak",
    },
    {
        "key": "screen_type__mlp_flat__adaptive6_b25",
        "dataset": "screen_type",
        "aeon_name": "ScreenType",
        "model": "mlp_flat",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": SCREEN_SEEDS,
        "report_kind": "weak",
    },
    {
        "key": "electric_devices__extra_trees_current12__short7_b25",
        "dataset": "electric_devices",
        "aeon_name": "ElectricDevices",
        "model": "extra_trees_current12",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": ED_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_benchmark_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "electric_devices__logreg_flat__short7_b25",
        "dataset": "electric_devices",
        "aeon_name": "ElectricDevices",
        "model": "logreg_flat",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": ED_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_benchmark_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "electric_devices__mlp_flat__short7_b25",
        "dataset": "electric_devices",
        "aeon_name": "ElectricDevices",
        "model": "mlp_flat",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": ED_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_benchmark_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "wafer__extra_trees_current12__short7_b25",
        "dataset": "wafer",
        "aeon_name": "Wafer",
        "model": "extra_trees_current12",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": WAFER_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_wafer_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "wafer__logreg_flat__short7_b25",
        "dataset": "wafer",
        "aeon_name": "Wafer",
        "model": "logreg_flat",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": WAFER_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_wafer_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "wafer__mlp_flat__short7_b25",
        "dataset": "wafer",
        "aeon_name": "Wafer",
        "model": "mlp_flat",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": WAFER_SEEDS,
        "report_kind": "models",
        "report_path": "artifacts/model_agnostic_wafer_2026_12_19/report.json",
        "report_section": "models",
    },
    {
        "key": "large_kitchen_appliances__logreg_flat__short7_b25",
        "dataset": "large_kitchen_appliances",
        "aeon_name": "LargeKitchenAppliances",
        "model": "logreg_flat",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": LK_SEEDS,
        "report_kind": "stage",
        "report_path": "artifacts/model_agnostic_large_kitchen_2026_12_19/report.json",
        "report_section": "primary",
    },
    {
        "key": "large_kitchen_appliances__extra_trees_current12__short7_b25",
        "dataset": "large_kitchen_appliances",
        "aeon_name": "LargeKitchenAppliances",
        "model": "extra_trees_current12",
        "config_name": "short7_b25",
        "lengths": SHORT7,
        "budget": 25,
        "seeds": LK_SEEDS,
        "report_kind": "stage",
        "report_path": "artifacts/model_agnostic_large_kitchen_2026_12_19/report.json",
        "report_section": "primary",
    },
    {
        "key": "large_kitchen_appliances__extra_trees_current12__adaptive6_b25",
        "dataset": "large_kitchen_appliances",
        "aeon_name": "LargeKitchenAppliances",
        "model": "extra_trees_current12",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": LK_SEEDS,
        "report_kind": "stage",
        "report_path": "artifacts/model_agnostic_large_kitchen_2026_12_19/report.json",
        "report_section": "secondary_scale_adaptive",
    },
    {
        "key": "large_kitchen_appliances__logreg_flat__adaptive6_b25",
        "dataset": "large_kitchen_appliances",
        "aeon_name": "LargeKitchenAppliances",
        "model": "logreg_flat",
        "config_name": "adaptive6_b25",
        "lengths": ADAPTIVE6,
        "budget": 25,
        "seeds": LK_SEEDS,
        "report_kind": "stage",
        "report_path": "artifacts/model_agnostic_large_kitchen_2026_12_19/report.json",
        "report_section": "secondary_scale_adaptive",
    },
]

INDEPENDENT_CORE_FEATURES = [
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
    "p_max_before",
    "p_second_before",
    "margin_top1_top2_before",
    "entropy_before",
    "p_target_before",
    "target_rank_before",
    "target_margin_before",
    "p_max_after",
    "p_second_after",
    "margin_top1_top2_after",
    "entropy_after",
    "p_target_after",
    "target_margin_after",
    "delta_p_target",
    "delta_target_margin",
    "delta_entropy",
]
SEARCH_MARGIN_FEATURES = [
    "n_candidate_masks",
    "n_working_candidates",
    "n_audited_candidates",
    "frac_working_masks",
    "audited_fraction",
    "log1p_n_working_candidates",
    "log1p_n_audited_candidates",
    "selected_min_target_margin_working",
    "cand_margin_mean",
    "cand_margin_median",
    "cand_margin_max",
    "cand_margin_min",
    "cand_margin_std",
    "cand_margin_sel_quantile",
    "cand_margin_sel_gap_max",
    "selected_margin_is_cand_max",
]
GEOMETRY_FEATURES = [
    "total_samples",
    "interval_len_frac",
    "n_intervals",
    "interval_start_frac",
    "interval_center_frac",
    "interval_center_offset",
    "touches_edge",
]
DONOR_FEATURES = [
    "dist_bank_mean",
    "dist_work_mean",
    "dist_work_min",
    "dist_work_max",
    "dist_held_mean",
    "dist_target_pool_mean",
    "dist_work_ratio_bank",
    "dist_held_ratio_bank",
    "dist_held_vs_work_ratio",
    "dist_work_ratio_target_pool",
    "dist_held_ratio_target_pool",
    "donor_p_target_work_mean",
    "donor_p_target_work_min",
    "donor_p_target_held_mean",
    "donor_p_target_held_min",
    "donor_accuracy",
    "n_classes",
    "donor_bank_size",
    "target_class_donor_count",
    "target_class_pool_size",
    "target_pool_frac_correct",
    "class_prior_target",
    "working_donors_n",
    "heldout_donors_n",
]
INDEPENDENT_FULL_FEATURES = (
    PROBABILITY_MARGIN_FEATURES + SEARCH_MARGIN_FEATURES
    + GEOMETRY_FEATURES + DONOR_FEATURES
)
GATE_PROXY_WORKING_FEATURES = [
    "W",
    "g_spec_rank",
    "g_seam_work",
    "g_minimal",
    "g_noise_rank_count",
    "g_noise_rank_frac",
    "g_noise_count",
    "g_noise_stable",
    "g_spec_final",
    "g_random_rank_rate",
    "g_random_final_rate",
    "g_wrong_any",
    "g_delay_unchanged",
    "g_delay_equivariant",
    "frac_cand_spec_rank",
    "frac_cand_seam_work",
    "frac_cand_minimal",
    "mean_cand_noise_rank_frac",
    "frac_cand_W1",
    "frac_cand_spec_final",
    "frac_cand_wrong_any",
    "mean_cand_random_rank_rate",
    "mean_cand_random_final_rate",
    "frac_cand_delay_equiv",
]
GATE_DIRECT_LABEL_FEATURES = [
    "g_seam_pass",
    "g_seam_max_ratio_q99",
    "g_range_out_values",
    "lg_transport_pass",
    "lg_specificity_calibrated",
    "lg_minimal",
    "lg_seam_pass",
    "lg_noise_stable",
    "lg_delay_pass_unchanged",
    "lg_strong_except_delay",
    "lg_strong_with_delay",
]


def _make_model(name: str, X: np.ndarray, y: np.ndarray):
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
    if not math.isfinite(out):
        return None
    return out


def _i(v: Any) -> int | None:
    if v is None:
        return None
    return int(bool(v))


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "median": None, "max": None, "min": None,
                "std": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "min": float(arr.min()),
        "std": float(arr.std(ddof=0)),
    }


def _card_labels(card) -> dict[str, Any]:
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


def extract_card_features(
    card,
    *,
    ex: BeaconExplainer,
    x: np.ndarray,
    bank_dist: np.ndarray,
    donor_accuracy: float,
) -> dict[str, Any]:
    """Return flat dictionary of observable card features (except labels)."""
    T = int(ex.T)
    n_classes = int(ex.n_classes)
    target = int(card.target_class)
    pred = int(card.predicted_class)
    f: dict[str, Any] = {}

    probs_before = np.asarray(card.probabilities_before, dtype=float)
    order = np.argsort(-probs_before, kind="stable")
    p_sorted = probs_before[order]
    target_rank = int(np.where(order == target)[0][0]) + 1
    f.update({
        "p_max_before": float(p_sorted[0]),
        "p_second_before": float(p_sorted[1]) if len(p_sorted) > 1 else 0.0,
        "margin_top1_top2_before": float(
            p_sorted[0] - (p_sorted[1] if len(p_sorted) > 1 else 0.0)
        ),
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
            "p_second_after": float(
                pa_sorted[1] if len(pa_sorted) > 1 else 0.0
            ),
            "margin_top1_top2_after": float(
                pa_sorted[0] - (pa_sorted[1] if len(pa_sorted) > 1 else 0.0)
            ),
            "entropy_after": _entropy(pa),
            "p_target_after": _f(card.target_probability_after),
            "target_margin_after": _f(card.target_margin_after),
        })
        pb = f["p_target_before"]
        pa_t = f["p_target_after"]
        f["delta_p_target"] = (
            float(pa_t - pb) if pa_t is not None and pb is not None else None
        )
        mb = f["target_margin_before"]
        ma = f["target_margin_after"]
        f["delta_target_margin"] = (
            float(ma - mb) if ma is not None and mb is not None else None
        )
        f["delta_entropy"] = float(f["entropy_after"] - f["entropy_before"])
    else:
        for k in (
            "p_max_after", "p_second_after", "margin_top1_top2_after",
            "entropy_after", "p_target_after", "target_margin_after",
            "delta_p_target", "delta_target_margin", "delta_entropy",
        ):
            f[k] = None

    # Search / candidates.
    counts = card.counts or {}
    n_masks = counts.get("n_candidate_masks")
    n_work = counts.get("n_working_candidates")
    n_aud = counts.get("n_audited_candidates")
    f.update({
        "n_candidate_masks": _f(n_masks),
        "n_working_candidates": _f(n_work),
        "n_audited_candidates": _f(n_aud),
        "frac_working_masks": (
            float(n_work / n_masks)
            if n_work is not None and n_masks not in (None, 0) else None
        ),
        "audited_fraction": (
            float(n_aud / n_work)
            if n_aud is not None and n_work not in (None, 0) else None
        ),
        "log1p_n_working_candidates": (
            float(np.log1p(n_work)) if n_work is not None else None
        ),
        "log1p_n_audited_candidates": (
            float(np.log1p(n_aud)) if n_aud is not None else None
        ),
    })
    cands = list(card.candidates or [])
    margins = [
        float(c["min_target_margin_working"]) for c in cands
        if c.get("min_target_margin_working") is not None
    ]
    ms = _stats(margins)
    f.update({
        "cand_margin_mean": ms["mean"],
        "cand_margin_median": ms["median"],
        "cand_margin_max": ms["max"],
        "cand_margin_min": ms["min"],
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
    sel_margin = None
    if selected_c is not None:
        sel_margin = _f(selected_c.get("min_target_margin_working"))
    if sel_margin is None:
        sel_margin = _f((card.audit or {}).get("min_target_margin_working"))
    f["selected_min_target_margin_working"] = sel_margin
    if margins and sel_margin is not None:
        arr = np.asarray(margins, dtype=float)
        f["cand_margin_sel_quantile"] = float(np.mean(arr <= sel_margin))
        f["cand_margin_sel_gap_max"] = float(arr.max() - sel_margin)
        f["selected_margin_is_cand_max"] = float(
            np.isclose(sel_margin, arr.max())
        )
    else:
        f["cand_margin_sel_quantile"] = None
        f["cand_margin_sel_gap_max"] = None
        f["selected_margin_is_cand_max"] = None

    # Geometry.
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
            "touches_edge": float(int(any(
                int(a) == 0 or int(b) == T for a, b in intervals
            ))),
        })
    else:
        for k in (
            "total_samples", "interval_len_frac", "n_intervals",
            "interval_start_frac", "interval_center_frac",
            "interval_center_offset", "touches_edge",
        ):
            f[k] = None

    # Donor context.
    work_ids = [int(v) for v in (card.working_donor_indices or [])]
    held_ids = [int(v) for v in (card.heldout_donor_indices or [])]
    target_mask = ex.y_idx == target
    n_target = int(target_mask.sum())
    correct_mask = target_mask & (ex.train_pred == target)
    n_correct = int(correct_mask.sum())
    pool_size = int(n_correct if n_correct >= 4 else n_target)
    f.update({
        "dist_bank_mean": (
            float(bank_dist.mean()) if len(bank_dist) else None
        ),
        "dist_target_pool_mean": (
            float(bank_dist[target_mask].mean())
            if n_target > 0 else None
        ),
        "donor_accuracy": float(donor_accuracy),
        "n_classes": float(n_classes),
        "donor_bank_size": float(len(ex.y_idx)),
        "target_class_donor_count": float(n_target),
        "target_class_pool_size": float(pool_size),
        "target_pool_frac_correct": (
            float(n_correct / n_target) if n_target > 0 else None
        ),
        "class_prior_target": (
            float(n_target / len(ex.y_idx)) if len(ex.y_idx) else None
        ),
        "working_donors_n": float(len(work_ids)),
        "heldout_donors_n": float(len(held_ids)),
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
    if held_ids:
        dh = bank_dist[held_ids]
        f["dist_held_mean"] = float(dh.mean())
        ph = ex.train_prob[held_ids, target]
        f["donor_p_target_held_mean"] = float(ph.mean())
        f["donor_p_target_held_min"] = float(ph.min())
    else:
        for k in ("dist_held_mean", "donor_p_target_held_mean",
                  "donor_p_target_held_min"):
            f[k] = None
    bank_mean = f["dist_bank_mean"]
    target_mean = f["dist_target_pool_mean"]
    dwm = f["dist_work_mean"]
    dhm = f["dist_held_mean"]
    f["dist_work_ratio_bank"] = (
        float(dwm / bank_mean) if dwm is not None and bank_mean else None
    )
    f["dist_held_ratio_bank"] = (
        float(dhm / bank_mean) if dhm is not None and bank_mean else None
    )
    f["dist_held_vs_work_ratio"] = (
        float(dhm / dwm) if dhm is not None and dwm else None
    )
    f["dist_work_ratio_target_pool"] = (
        float(dwm / target_mean) if dwm is not None and target_mean else None
    )
    f["dist_held_ratio_target_pool"] = (
        float(dhm / target_mean) if dhm is not None and target_mean else None
    )

    # Gate fields on selected candidate / card fallback.
    gates = card.gates or {}
    spec = card.specificity or {}
    audit = card.audit or {}

    def cval(key, default=None):
        if selected_c is not None and key in selected_c:
            return selected_c[key]
        return default

    w_val = (
        _f(card.working_confidence)
        if card.issued and card.working_confidence is not None else None
    )
    f["W"] = w_val
    spec_rank = cval("specificity_calibrated_ranking")
    if spec_rank is None:
        spec_rank = (not bool(spec.get("wrong_class_any", True))) and (
            float(spec.get("random_ranking_flip_rate_interval", 1.0))
            <= float(spec.get("threshold", 0.10))
        ) if spec else None
    seam_work = cval("seam_working_pass")
    minimal = cval("minimal", gates.get("minimal"))
    noise_rank_count = cval("noise_ranking_both_flip")
    noise_count = cval("noise_both_flip", audit.get("noise_both_flip"))
    if noise_rank_count is None:
        noise_rank_count = noise_count
    random_rank_rate = cval(
        "random_ranking_flip_rate",
        spec.get("random_ranking_flip_rate_interval"),
    )
    random_final_rate = cval(
        "random_flip_rate", spec.get("random_flip_rate_interval")
    )
    wrong_any = cval("wrong_any", spec.get("wrong_class_any"))
    spec_final = cval("specificity_calibrated", gates.get(
        "specificity_calibrated"
    ))
    seam_pass = cval("seam_pass", gates.get("seam_pass"))
    seam_ratio = cval(
        "seam_max_ratio_q99", audit.get("seam_max_ratio_q99")
    )
    range_out = cval(
        "range_out_values", audit.get("range_out_values")
    )
    delay_unch = cval(
        "delay_pass_unchanged", gates.get("delay_pass_unchanged")
    )
    delay_eq = cval(
        "delay_pass_equivariant", audit.get("delay_pass_equivariant")
    )
    noise_stable = cval("noise_stable", gates.get("noise_stable"))
    f.update({
        "g_spec_rank": _i(spec_rank),
        "g_seam_work": _i(seam_work),
        "g_minimal": _i(minimal),
        "g_noise_rank_count": _f(noise_rank_count),
        "g_noise_rank_frac": (
            float(min(float(noise_rank_count) / 4.0, 1.0))
            if noise_rank_count is not None else None
        ),
        "g_noise_count": _f(noise_count),
        "g_noise_stable": _i(noise_stable),
        "g_spec_final": _i(spec_final),
        "g_random_rank_rate": _f(random_rank_rate),
        "g_random_final_rate": _f(random_final_rate),
        "g_wrong_any": _i(wrong_any),
        "g_delay_unchanged": _i(delay_unch),
        "g_delay_equivariant": _i(delay_eq),
        "g_seam_pass": _i(seam_pass),
        "g_seam_max_ratio_q99": _f(seam_ratio),
        "g_range_out_values": _f(range_out),
    })
    # Candidate aggregates (working-only gate proxies).
    if cands:
        def arr_bool(key):
            return np.asarray([bool(c.get(key)) for c in cands], dtype=float)

        def arr_num(key):
            return np.asarray([float(c.get(key, 0.0)) for c in cands])
        noise_frac = np.minimum(arr_num("noise_ranking_both_flip") / 4.0, 1.0)
        w1 = (
            arr_bool("specificity_calibrated_ranking")
            * arr_bool("seam_working_pass")
            * arr_bool("minimal")
            * (noise_frac >= 1.0 - 1e-12).astype(float)
        )
        f.update({
            "frac_cand_spec_rank": float(arr_bool(
                "specificity_calibrated_ranking"
            ).mean()),
            "frac_cand_seam_work": float(arr_bool(
                "seam_working_pass"
            ).mean()),
            "frac_cand_minimal": float(arr_bool("minimal").mean()),
            "mean_cand_noise_rank_frac": float(noise_frac.mean()),
            "frac_cand_W1": float(w1.mean()),
            "frac_cand_spec_final": float(arr_bool(
                "specificity_calibrated"
            ).mean()),
            "frac_cand_wrong_any": float(arr_bool("wrong_any").mean()),
            "mean_cand_random_rank_rate": float(arr_num(
                "random_ranking_flip_rate"
            ).mean()),
            "mean_cand_random_final_rate": float(arr_num(
                "random_flip_rate"
            ).mean()),
            "frac_cand_delay_equiv": float(arr_bool(
                "delay_pass_equivariant"
            ).mean()),
        })
    else:
        for k in (
            "frac_cand_spec_rank", "frac_cand_seam_work",
            "frac_cand_minimal", "mean_cand_noise_rank_frac",
            "frac_cand_W1", "frac_cand_spec_final",
            "frac_cand_wrong_any", "mean_cand_random_rank_rate",
            "mean_cand_random_final_rate", "frac_cand_delay_equiv",
        ):
            f[k] = None
    # Direct label gates / oracle diagnostic fields (never in independent).
    f.update({
        "lg_transport_pass": _i(gates.get("transport_pass")),
        "lg_specificity_calibrated": _i(gates.get("specificity_calibrated")),
        "lg_minimal": _i(gates.get("minimal")),
        "lg_seam_pass": _i(gates.get("seam_pass")),
        "lg_noise_stable": _i(gates.get("noise_stable")),
        "lg_delay_pass_unchanged": _i(gates.get("delay_pass_unchanged")),
        "lg_strong_except_delay": _i(bool(card.strong_except_delay)),
        "lg_strong_with_delay": _i(bool(card.strong_with_delay)),
    })
    return f


def _best_target_key(card):
    return (
        int(card.verification_level),
        float(card.working_confidence)
        if card.working_confidence is not None else -1.0,
        float(card.target_probability_after)
        if card.target_probability_after is not None else -1e9,
        -int(card.target_class),
    )


def _pretransport_key(card):
    """Working-only target selection key (no transport / final gates)."""
    return (
        int(bool(card.issued)),
        float(card.working_confidence)
        if card.issued and card.working_confidence is not None else -1.0,
        float(card.target_probability_after)
        if card.target_probability_after is not None else -1e9,
        float(card.target_probability_before)
        if card.target_probability_before is not None else -1e9,
        -int(card.target_class),
    )


def _summary_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """Build stored-benchmark-compatible summary for sanity checking."""
    card = row["base_card"]
    return card


def _load_existing_rows(block: dict[str, Any]) -> list[dict[str, Any]] | None:
    kind = block["report_kind"]
    if kind == "weak":
        p = ROOT / "artifacts/weak_t720_exploration_2026_12_19/report.json"
        if not p.exists():
            return None
        r = json.loads(p.read_text())
        ds = r.get("datasets", {}).get(block["dataset"])
        if not ds:
            return None
        run_key = (
            f"{block['config_name']}__{block['model']}__"
            + "_".join(str(s) for s in block["seeds"])
        )
        block_r = ds.get("runs", {}).get(run_key)
        if not block_r:
            return None
        return block_r["rows"]
    p = ROOT / block["report_path"]
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if kind == "models":
        sec = r.get("models", {})
    else:
        sec = r.get(block["report_section"], {}).get("models", {})
    m = sec.get(block["model"])
    if not m:
        return None
    return m["rows"]


def _compare_sanity(
    block: dict[str, Any], rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    existing = _load_existing_rows(block)
    if existing is None:
        return None
    stored = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in existing
    }
    n_compared = 0
    n_missing = 0
    issues: list[str] = []
    failure_reason_mismatches: list[str] = []
    compared_fields = [
        "issued", "verification_level", "strong_except_delay",
        "strong_with_delay",
    ]
    for row in rows:
        key = (int(row["seed"]), int(row["validation_position"]))
        sr = stored.get(key)
        if sr is None:
            n_missing += 1
            continue
        n_compared += 1
        sc = sr["card"]
        oc = row["benchmark_summary"]
        for fld in compared_fields:
            if sc.get(fld) != oc.get(fld):
                issues.append(f"{key}:{fld}: {sc.get(fld)} != {oc.get(fld)}")
        if sc.get("failure_reason") != oc.get("failure_reason"):
            failure_reason_mismatches.append(
                f"{key}: {sc.get('failure_reason')} != "
                f"{oc.get('failure_reason')}"
            )
        # W float tolerance.
        sw = sc.get("working_confidence")
        ow = oc.get("working_confidence")
        if (sw is None) != (ow is None) or (
            sw is not None and abs(float(sw) - float(ow)) > 1e-9
        ):
            issues.append(f"{key}:W: {sw} != {ow}")
        # Gates exact.
        if dict(sc.get("gates") or {}) != dict(oc.get("gates") or {}):
            issues.append(f"{key}:gates mismatch")
        # Probabilities tolerance.
        for fld in ("target_probability_before", "target_probability_after"):
            sv = sc.get(fld)
            ov = oc.get(fld)
            if (sv is None) != (ov is None):
                issues.append(f"{key}:{fld}: None mismatch")
            elif sv is not None and abs(float(sv) - float(ov)) > 1e-7:
                issues.append(f"{key}:{fld}: {sv} != {ov}")
        # Model calls.
        if sc.get("counts") != oc.get("counts"):
            issues.append(f"{key}:counts: {sc.get('counts')} != {oc.get('counts')}")
    return {
        "report_rows": len(existing),
        "compared": n_compared,
        "missing": n_missing,
        "material_issues_count": len(issues),
        "material_issues_sample": issues[:20],
        "failure_reason_mismatch_count": len(failure_reason_mismatches),
        "failure_reason_mismatch_sample": failure_reason_mismatches[:20],
        "matched_on_labels_gates_level_W_probs_counts": (
            len(issues) == 0 and n_missing == 0
        ),
        "matched_including_failure_reason": (
            len(issues) == 0 and len(failure_reason_mismatches) == 0
            and n_missing == 0
        ),
    }


def _write_manifest(out: Path) -> None:
    manifest = {
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "feature_groups": {
            "independent_core": INDEPENDENT_CORE_FEATURES,
            "independent_full": INDEPENDENT_FULL_FEATURES,
            "gate_proxy_working": GATE_PROXY_WORKING_FEATURES,
            "gate_direct_label_oracle": GATE_DIRECT_LABEL_FEATURES,
        },
        "feature_notes": {
            "independent": (
                "Model probabilities/margins, working-search margins/candidate "
                "counts, interval geometry, donor distances/pool quality and "
                "split donor accuracy. No working gate indicator, random-flip "
                "rate, seam/noise/minimal/specificity/transport field."
            ),
            "gate_proxy_working": (
                "Working-only gates used by W and related candidate-level gate "
                "aggregates; partially circular with L3/L4 definitions."
            ),
            "gate_direct_label_oracle": (
                "Final specificity/seam/noise/transport gates and labels; "
                "diagnostic only, never part of an independent confidence."
            ),
        },
        "blocks": [
            {
                "key": b["key"], "dataset": b["dataset"],
                "aeon_name": b["aeon_name"], "model": b["model"],
                "config_name": b["config_name"],
                "lengths": list(b["lengths"]), "budget": b["budget"],
                "seeds": list(b["seeds"]),
            }
            for b in BLOCKS
        ],
    }
    (out / "feature_manifest.json").write_text(json.dumps(
        _json_safe(manifest), indent=2, ensure_ascii=False
    ) + "\n")


def extract_block(
    block: dict[str, Any], cache: Path, out: Path,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    d = _load_train(block["aeon_name"], cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    T = int(windows.shape[1])
    if tuple(block["lengths"]) != tuple(
        int(v) for v in block["lengths"]
    ):
        raise ValueError("lengths must be integers")
    rows: list[dict[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    for seed in block["seeds"]:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=int(seed)
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr],
            random_state=int(seed) + 1,
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
        if not set(fit_idx.tolist()).isdisjoint(set(donor_idx.tolist())):
            raise AssertionError("fit_idx/donor_idx overlap")
        t_fit = time.time()
        model = _make_model(
            block["model"], windows[fit_idx], y[fit_idx]
        )
        fit_seconds = time.time() - t_fit
        donor_pred = np.argmax(
            model.predict_proba(windows[donor_idx]), axis=1
        )
        val_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        donor_acc = float(np.mean(donor_pred == y[donor_idx]))
        val_acc = float(np.mean(val_pred == y[va]))
        cfg = BeaconConfig(
            lengths=tuple(int(v) for v in block["lengths"]),
            budget=int(block["budget"]),
            n_random=100,
            specificity_threshold=0.10,
            seed=int(seed),
            selector="ranked_cal",
            max_intervals=1,
            beam_width=15,
        )
        ex = BeaconExplainer(
            model, windows[donor_idx], y[donor_idx], config=cfg
        )
        selected = audit._select_cases(
            va, y, len(classes), limit=12
        )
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
            t1 = time.time()
            calls0 = ex.model_calls
            # Exact replay of explain_best_target (same _probs call pattern,
            # same selection key), retaining all alternative target cards.
            probs0 = ex._probs(x[None])[0]
            pred0 = int(np.argmax(probs0))
            order = [
                int(c) for c in np.argsort(-probs0, kind="stable")
                if int(c) != pred0
            ]
            alt_cards = [
                ex.explain(x, target=t, source_id=vpos) for t in order
            ]
            best_card = max(alt_cards, key=_best_target_key)
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            bank_dist = np.mean(
                (ex.X_train - x[None]) ** 2, axis=(1, 2)
            )
            features = extract_card_features(
                best_card, ex=ex, x=x, bank_dist=bank_dist,
                donor_accuracy=donor_acc,
            )
            pre_card = max(alt_cards, key=_pretransport_key)
            pre_features = extract_card_features(
                pre_card, ex=ex, x=x, bank_dist=bank_dist,
                donor_accuracy=donor_acc,
            )
            benchmark_counts = {
                "model_calls": int(calls),
                "selected_target_model_calls": int(
                    best_card.counts.get("model_calls", 0)
                ),
            }
            benchmark_summary = {
                "predicted_class": int(best_card.predicted_class),
                "target_class": int(best_card.target_class),
                "issued": bool(best_card.issued),
                "intervals": best_card.intervals,
                "verification_level": int(best_card.verification_level),
                "strong_except_delay": bool(best_card.strong_except_delay),
                "strong_with_delay": bool(best_card.strong_with_delay),
                "working_confidence": best_card.working_confidence,
                "failure_reason": str(best_card.failure_reason),
                "gates": best_card.gates,
                "target_probability_before": best_card.target_probability_before,
                "target_probability_after": best_card.target_probability_after,
                "counts": benchmark_counts,
            }
            labels = _card_labels(best_card)
            pre_labels = _card_labels(pre_card)
            rows.append({
                "block_key": block["key"],
                "dataset": block["dataset"],
                "model": block["model"],
                "config_name": block["config_name"],
                "seed": int(seed),
                "validation_position": int(vpos),
                "va_index": int(va[vpos]),
                "source_id": int(vpos),
                "true_class": int(y[va[vpos]]),
                "predicted_class": int(best_card.predicted_class),
                "target_class": int(best_card.target_class),
                "seconds": float(dt),
                "model_calls": int(calls),
                "features": features,
                "labels": labels,
                "baseline_W": (
                    float(best_card.working_confidence)
                    if best_card.issued
                    and best_card.working_confidence is not None else -1.0
                ),
                "benchmark_summary": benchmark_summary,
                "pretransport_same_target": bool(
                    pre_card.target_class == best_card.target_class
                    and int(pre_card.verification_level)
                    == int(best_card.verification_level)
                ),
                "pretransport_card": {
                    "predicted_class": int(pre_card.predicted_class),
                    "target_class": int(pre_card.target_class),
                    "labels": pre_labels,
                    "features": pre_features,
                    "baseline_W": (
                        float(pre_card.working_confidence)
                        if pre_card.issued
                        and pre_card.working_confidence is not None else -1.0
                    ),
                },
            })
        print(json.dumps({
            "block": block["key"], "seed": int(seed),
            "donor_acc": round(donor_acc, 3),
            "val_acc": round(val_acc, 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    sanity = _compare_sanity(block, rows)
    payload = {
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "block_key": block["key"],
        "dataset": block["dataset"],
        "aeon_name": block["aeon_name"],
        "model": block["model"],
        "config_name": block["config_name"],
        "config": {
            "lengths": [int(v) for v in block["lengths"]],
            "budget": int(block["budget"]),
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_intervals": 1,
            "beam_width": 15,
            "max_changed_fraction": 0.35,
            "per_case_seed": "seed + validation_position",
            "explainer_method_replayed": "explain_best_target",
        },
        "seeds": [int(s) for s in block["seeds"]],
        "n_pairs": len(rows),
        "T": T,
        "n_train_official": int(len(y)),
        "classes": [str(c) for c in classes],
        "feature_groups": {
            "independent_core": INDEPENDENT_CORE_FEATURES,
            "independent_full": INDEPENDENT_FULL_FEATURES,
            "gate_proxy_working": GATE_PROXY_WORKING_FEATURES,
            "gate_direct_label_oracle": GATE_DIRECT_LABEL_FEATURES,
        },
        "model_info": model_info,
        "sanity_check_vs_existing_report": sanity,
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "features" / f"{block['key']}.json"
    path.write_text(json.dumps(
        _json_safe(payload), indent=1, ensure_ascii=False,
        allow_nan=False,
    ) + "\n")
    summary = {
        "block": block["key"],
        "n": len(rows),
        "issued": sum(1 for r in rows if r["labels"]["issued"]),
        "L3": sum(1 for r in rows if r["labels"]["L3"]),
        "L4": sum(1 for r in rows if r["labels"]["L4"]),
        "sanity": sanity,
        "wall_seconds": round(time.time() - t0, 1),
        "path": str(path),
    }
    return payload, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--blocks", nargs="+", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--manifest-only", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_manifest(out)
    if args.manifest_only:
        print(json.dumps({"manifest": str(out / "feature_manifest.json")}))
        return
    wanted = set(args.blocks) if args.blocks else None
    for block in BLOCKS:
        if wanted is not None and block["key"] not in wanted:
            continue
        path = out / "features" / f"{block['key']}.json"
        if path.exists() and not args.force:
            print(json.dumps({"skip_existing": block["key"]}), flush=True)
            continue
        _, summary = extract_block(block, Path(args.cache), out)
        print(json.dumps({"DONE": summary}), flush=True)


if __name__ == "__main__":
    main()
