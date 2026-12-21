#!/usr/bin/env python3
"""Experimental multi-donor working-consensus BEACON search (official TRAIN only).

New prototype under artifacts/multidonor_consensus_2026_12_20/. No existing
repository file is modified. No aeon split other than "train" is ever
requested (strict loader wrapper + imported train-only guard active).

Mechanism: require candidate single-interval masks to flip the target on k
working target donors (k=2 baseline; k=3/4 consensus), with held-out transport
donors pool[k:k+2] strictly independent, all working-donor margins/controls
generalized consistently, length_balanced candidate auditing up to 25 masks,
and a hard per-case model-window budget.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Reuse frozen split/model/donor/gate utilities without modifying them.
diverse = _load_module(
    "run_diverse_audit_consensus_ref",
    ROOT / "artifacts" / "diverse_audit_2026_12_19" / "run_diverse_audit.py",
)
rcb = diverse.rcb
audit = diverse.audit

from scripts import build_counterfactual_card as base  # noqa: E402
from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.explainer import (  # noqa: E402
    BeaconConfig,
    BeaconExplainer,
    _random_interval_mask,
    _shift_edge,
    _splice_intervals,
)
import aeon.datasets as aeon_datasets  # noqa: E402

PROTOCOL_REL = "artifacts/multidonor_consensus_2026_12_20/protocol.md"
SEEDS = (20262101, 20262102, 20262103, 20262104, 20262105)
SCREEN_SEEDS = (20262101,)
SHORT7 = (5, 7, 9, 12, 16, 20, 24)
FRACTIONS = (0.05, 0.08, 0.11, 0.16, 0.22, 0.30)
AUDIT_RESERVE = 550
BUDGET_T100 = 8000
BUDGET_T720 = 30000
CASES_PER_SPLIT = 12
KS = (2, 3, 4)

EXPERIMENTS = [
    {
        "tag": "MPAG-ET-short7",
        "dataset": "middle_phalanx_age_group",
        "aeon_name": "MiddlePhalanxOutlineAgeGroup",
        "model": "extra_trees_current12",
        "config_name": "short7_b25",
    },
    {
        "tag": "COMP-LR-mixed",
        "dataset": "computers",
        "aeon_name": "Computers",
        "model": "logreg_flat",
        "config_name": "mixed_b25",
    },
    {
        "tag": "COMP-MLP-mixed",
        "dataset": "computers",
        "aeon_name": "Computers",
        "model": "mlp_flat",
        "config_name": "mixed_b25",
    },
    {
        "tag": "PROX-ET-mixed",
        "dataset": "proximal_phalanx_tw",
        "aeon_name": "ProximalPhalanxTW",
        "model": "extra_trees_current12",
        "config_name": "mixed_b25",
    },
    {
        "tag": "DPAG-ET-short7",
        "dataset": "distal_phalanx_outline_age_group",
        "aeon_name": "DistalPhalanxOutlineAgeGroup",
        "model": "extra_trees_current12",
        "config_name": "short7_b25",
    },
]

SC6_FEATURES = [
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
SC6_SIGNS = {
    "p_target_after": 1.0,
    "margin_top1_top2_after": 1.0,
    "interval_len_frac": -1.0,
    "dist_work_ratio_bank": 1.0,
    "donor_p_target_work_mean": 1.0,
    "target_pool_frac_correct": 1.0,
}
GATE_KEYS = (
    "transport_pass",
    "specificity_calibrated",
    "minimal",
    "seam_pass",
    "noise_stable",
    "delay_pass_unchanged",
)


# --- Strict TRAIN-only loader ------------------------------------------------
def load_official_train(aeon_name: str, split: str, cache: Path) -> dict[str, Any]:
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


def loader_guard_self_test(cache: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        load_official_train("MiddlePhalanxOutlineAgeGroup", "test", cache)
    except ValueError as exc:
        out["own_wrapper_rejection"] = str(exc)
    else:
        raise AssertionError("own loader failed to reject split='test'")
    try:
        aeon_datasets.load_classification(
            name="MiddlePhalanxOutlineAgeGroup", split="test",
            extract_path=str(cache),
        )
    except RuntimeError as exc:
        out["aeon_guard_rejection"] = str(exc)
    else:
        raise AssertionError("aeon guard failed to reject split='test'")
    return out


# --- Model/config factories (frozen replication definitions) ----------------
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


# --- Budgeted mask evaluation and generalized audit --------------------------
def _eval_masks_budgeted(
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    donors: list[np.ndarray],
    masks: list[tuple[tuple[int, int], ...]],
    target: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not masks or not donors:
        return (
            np.zeros((len(masks), len(donors)), dtype=int),
            np.zeros((len(masks), len(donors)), dtype=float),
        )
    edits = [
        _splice_intervals(x, d, mask, ex.config.taper)
        for mask in masks
        for d in donors
    ]
    probs = budget.probs(np.stack(edits))
    pred = np.argmax(probs, axis=1).reshape(len(masks), len(donors))
    other = probs.copy()
    other[:, target] = -np.inf
    margins = (
        probs[:, target] - other.max(axis=1)
    ).reshape(len(masks), len(donors))
    return pred, margins


def audit_call_cost_k(
    ex: BeaconExplainer,
    candidate_masks: list[tuple[tuple[int, int], ...]],
    wrong_groups: list[list[int]],
    k: int,
) -> int:
    """Exact model-window cost of audit_selected_k for k working donors."""
    cfg = ex.config
    final_lists = []
    rank_lists = []
    for mask in candidate_masks:
        rng_f = np.random.default_rng(cfg.seed + 1000 + len(mask))
        rng_r = np.random.default_rng(cfg.seed + 7000 + len(mask))
        final_lists.append(
            _random_interval_mask(mask, ex.T, rng_f, cfg.n_random)
        )
        rank_lists.append(
            _random_interval_mask(mask, ex.T, rng_r, cfg.n_random)
        )
    unique_final = {m for controls in final_lists for m in controls}
    unique_rank = {m for controls in rank_lists for m in controls}
    cost = len(unique_final) * int(k)
    cost += len(unique_rank) * int(k)
    n_cand = len(candidate_masks)
    cost += n_cand * 2  # held-out transport donors
    cost += n_cand * int(k)  # working margins
    flat_wrong = sum(len(g) for g in wrong_groups)
    cost += n_cand * flat_wrong
    for mask in candidate_masks:
        if len(mask) > 1:
            cost += len(mask) * int(k)  # minimality reductions
    cost += cfg.noise_repeats * n_cand * int(k)
    cost += n_cand * int(k)  # delay unchanged
    cost += n_cand * int(k)  # delay equivariance on all k working donors
    return int(cost)


def audit_selected_k(
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    working_ids: list[int],
    heldout_ids: list[int],
    wrong_groups: list[list[int]],
    target: int,
    candidate_masks: list[tuple[tuple[int, int], ...]],
) -> dict[str, Any]:
    """Generalized BeaconExplainer._audit_selected using all k working donors."""
    cfg = ex.config
    k = len(working_ids)
    working_windows = [ex.X_train[i] for i in working_ids]
    heldout_windows = [ex.X_train[i] for i in heldout_ids]
    n_cand = len(candidate_masks)
    final_lists = []
    rank_lists = []
    for mask in candidate_masks:
        rng_f = np.random.default_rng(cfg.seed + 1000 + len(mask))
        rng_r = np.random.default_rng(cfg.seed + 7000 + len(mask))
        final_lists.append(
            _random_interval_mask(mask, ex.T, rng_f, cfg.n_random)
        )
        rank_lists.append(
            _random_interval_mask(mask, ex.T, rng_r, cfg.n_random)
        )

    def control_rates(lists):
        unique = sorted({
            mask for controls in lists for mask in controls
        })
        if not unique:
            return np.ones(n_cand, dtype=float)
        preds, _ = _eval_masks_budgeted(
            ex, budget, x, working_windows, unique, target
        )
        flips = np.all(preds == target, axis=1)
        flip_map = {
            mask: bool(flips[i])
            for i, mask in enumerate(unique)
        }
        rates = []
        for controls in lists:
            if not controls:
                rates.append(1.0)
                continue
            count = sum(
                1 for mask in controls if flip_map.get(mask, False)
            )
            rates.append(count / len(controls))
        return np.asarray(rates, dtype=float)

    final_rates = control_rates(final_lists)
    rank_rates = control_rates(rank_lists)
    hp, _ = _eval_masks_budgeted(
        ex, budget, x, heldout_windows, candidate_masks, target
    )
    transport = np.all(hp == target, axis=1)
    _, margins = _eval_masks_budgeted(
        ex, budget, x, working_windows, candidate_masks, target
    )
    min_margins = np.min(margins, axis=1)
    wrong_any = np.zeros(n_cand, dtype=bool)
    if wrong_groups:
        flat = [ex.X_train[i] for grp in wrong_groups for i in grp]
        wp, _ = _eval_masks_budgeted(
            ex, budget, x, flat, candidate_masks, target
        )
        for gi in range(len(wrong_groups)):
            cols = [2 * gi, 2 * gi + 1]
            wrong_any |= np.all(wp[:, cols] == target, axis=1)
    edits = [
        [
            _splice_intervals(x, d, mask, cfg.taper)
            for d in (working_windows + heldout_windows)
        ]
        for mask in candidate_masks
    ]
    seam_pass = np.zeros(n_cand, dtype=bool)
    seam_work = np.zeros(n_cand, dtype=bool)
    seam_ratio = np.zeros(n_cand, dtype=float)
    range_out = np.zeros(n_cand, dtype=int)
    for i, mask in enumerate(candidate_masks):
        ok, ratio, rout = ex._seam_range(edits[i], mask)
        seam_pass[i] = ok
        seam_ratio[i] = ratio
        range_out[i] = rout
        okw, _, _ = ex._seam_range(
            edits[i], mask, use_indices=list(range(k))
        )
        seam_work[i] = okw
    minimal = np.ones(n_cand, dtype=bool)
    for i, mask in enumerate(candidate_masks):
        if len(mask) <= 1:
            continue
        reduced = []
        for pos in range(len(mask)):
            red = mask[:pos] + mask[pos + 1:]
            reduced.append(red)
        dp, _ = _eval_masks_budgeted(
            ex, budget, x, working_windows, reduced, target
        )
        if np.any(np.all(dp == target, axis=1)):
            minimal[i] = False
    noise_count = np.zeros(n_cand, dtype=int)
    for s in range(cfg.noise_repeats):
        rr = np.random.default_rng(cfg.seed + 20000 + s)
        xn = x + rr.normal(size=x.shape) * (
            cfg.noise_std_fraction * ex.train_std[None, :]
        )
        npred, _ = _eval_masks_budgeted(
            ex, budget, xn, working_windows, candidate_masks, target
        )
        noise_count += np.all(npred == target, axis=1).astype(int)
    noise_stable = noise_count >= max(1, cfg.noise_repeats - 1)
    shift = max(1, int(round(cfg.delay_fraction * ex.T)))
    x_shift = _shift_edge(x, shift)
    w_shift = [_shift_edge(d, shift) for d in working_windows]
    dp, _ = _eval_masks_budgeted(
        ex, budget, x_shift, w_shift, candidate_masks, target
    )
    delay_unchanged = np.all(dp == target, axis=1)
    eq_edits = []
    for i in range(n_cand):
        for j in range(k):
            eq_edits.append(_shift_edge(edits[i][j], shift))
    eq_probs = budget.probs(np.stack(eq_edits))
    eq_pred = np.argmax(eq_probs, axis=1).reshape(n_cand, k)
    delay_equiv = np.all(eq_pred == target, axis=1)
    candidates = []
    for i, mask in enumerate(candidate_masks):
        spec_cal = (
            (not bool(wrong_any[i]))
            and float(final_rates[i]) <= cfg.specificity_threshold
        )
        spec_rank_cal = (
            (not bool(wrong_any[i]))
            and float(rank_rates[i]) <= cfg.specificity_threshold
        )
        strong_ex = bool(
            transport[i] and minimal[i] and seam_pass[i]
            and noise_stable[i] and spec_cal
        )
        candidates.append({
            "intervals": [[int(a), int(b)] for a, b in mask],
            "total_samples": int(sum(b - a for a, b in mask)),
            "n_intervals": int(len(mask)),
            "min_target_margin_working": float(min_margins[i]),
            "transport_pass": bool(transport[i]),
            "wrong_any": bool(wrong_any[i]),
            "specificity_calibrated": bool(spec_cal),
            "specificity_calibrated_ranking": bool(spec_rank_cal),
            "random_flip_rate": float(final_rates[i]),
            "random_ranking_flip_rate": float(rank_rates[i]),
            "minimal": bool(minimal[i]),
            "seam_pass": bool(seam_pass[i]),
            "seam_working_pass": bool(seam_work[i]),
            "seam_max_ratio_q99": float(seam_ratio[i]),
            "range_out_values": int(range_out[i]),
            "noise_both_flip": int(noise_count[i]),
            "noise_ranking_both_flip": int(noise_count[i]),
            "noise_stable": bool(noise_stable[i]),
            "delay_pass_unchanged": bool(delay_unchanged[i]),
            "delay_pass_equivariant": bool(delay_equiv[i]),
            "strong_except_delay": strong_ex,
            "strong_with_delay": bool(
                strong_ex and delay_unchanged[i]
            ),
            "n_working_donors": int(k),
        })
    return {
        "candidates": candidates,
        "working_windows": working_windows,
    }


def length_balanced_order(
    ex: BeaconExplainer,
    working_success: list[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
) -> list[int]:
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, mask in enumerate(working_success):
        sig = tuple(sorted(int(b - a) for a, b in mask))
        groups.setdefault(sig, []).append(i)
    ordered_groups = [
        sorted(
            groups[sig],
            key=lambda i: (-float(min_margin[i]), int(i)),
        )
        for sig in sorted(groups)
    ]
    return diverse._rr_lists(ordered_groups)


# --- Refusal / card row helpers ---------------------------------------------
def _refusal_row(
    *,
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    seed: int,
    vpos: int,
    method: str,
    k: int,
    predicted_class: int,
    target_class: int,
    work_ids: list[int],
    held_ids: list[int],
    status: str,
    seconds: float,
    notes: dict[str, Any],
    step_cap: int,
    start_counter: int,
    start_ex: int,
    counter: rcb.CountingModel,
) -> dict[str, Any]:
    calls = int(budget.used)
    card = rcb._card_summary_from_fields(
        predicted_class=predicted_class,
        target_class=target_class,
        classes=ex.classes,
        issued=False,
        intervals=[],
        gates={},
        specificity={},
        audit_summary={},
        level=0,
        strong_except_delay=False,
        strong_with_delay=False,
        working_confidence=None,
        failure_reason=status,
        counts={"model_calls": calls},
    )
    row = {
        "method": method,
        "k": int(k),
        "seed": int(seed),
        "validation_position": int(vpos),
        "predicted_class": int(predicted_class),
        "target_class": int(target_class),
        "issued": False,
        "raw_flip": False,
        "intervals": [],
        "selected_donor_id": None,
        "working_donor_indices": list(map(int, work_ids)),
        "heldout_donor_indices": list(map(int, held_ids)),
        "gates": {},
        "specificity": {},
        "audit": {},
        "verification_level": 0,
        "strong_except_delay": False,
        "strong_with_delay": False,
        "working_confidence": None,
        "failure_reason": status,
        "status": status,
        "model_calls": int(calls),
        "search_calls": int(calls),
        "audit_calls": 0,
        "seconds": float(seconds),
        "within_budget": bool(calls <= step_cap),
        "budget_cap": int(step_cap),
        "card": card,
        "metrics": rcb._edit_metrics(x, None, []),
        "notes": notes,
        "target_selection": "fixed_second_best",
        "features": {name: None for name in SC6_FEATURES},
        "probabilities_after": None,
    }
    _check_counters(row, counter, ex, start_counter, start_ex)
    return row


def _check_counters(
    row: dict[str, Any],
    counter: rcb.CountingModel,
    ex: BeaconExplainer,
    start_counter: int,
    start_ex: int,
) -> None:
    used_counter = int(counter.calls) - int(start_counter)
    used_ex = int(ex.model_calls) - int(start_ex)
    if used_counter != used_ex:
        raise AssertionError(
            f"counter mismatch {row.get('method')}: counter={used_counter} ex={used_ex}"
        )
    if int(row["model_calls"]) != used_counter:
        raise AssertionError(
            f"row calls mismatch {row.get('method')}: row={row['model_calls']} actual={used_counter}"
        )
    if not bool(row["within_budget"]):
        raise AssertionError(
            f"budget exceeded {row.get('method')}: {row['model_calls']} > {row.get('budget_cap')}"
        )


# --- Consensus-k case runner ------------------------------------------------
def _extract_sc6_features(
    *,
    ex: BeaconExplainer,
    x: np.ndarray,
    target: int,
    work_ids: list[int],
    intervals: list[list[int]],
    probs_after: np.ndarray | None,
    bank_dist: np.ndarray,
) -> dict[str, float | None]:
    f: dict[str, float | None] = {name: None for name in SC6_FEATURES}
    if probs_after is not None and intervals:
        pa = np.asarray(probs_after, dtype=float)
        order = np.sort(pa)[::-1]
        f["p_target_after"] = float(pa[target])
        f["margin_top1_top2_after"] = (
            float(order[0] - order[1]) if len(order) > 1 else None
        )
        total = int(sum(int(b) - int(a) for a, b in intervals))
        f["interval_len_frac"] = float(total / int(ex.T)) if ex.T else None
    bank_mean = float(np.mean(bank_dist)) if len(bank_dist) else None
    if work_ids and bank_mean not in (None, 0.0):
        f["dist_work_ratio_bank"] = float(
            np.mean(bank_dist[np.asarray(work_ids, dtype=int)]) / bank_mean
        )
    if work_ids:
        f["donor_p_target_work_mean"] = float(
            np.mean(ex.train_prob[np.asarray(work_ids, dtype=int), int(target)])
        )
    target_mask = ex.y_idx == int(target)
    n_target = int(target_mask.sum())
    if n_target > 0:
        correct_mask = target_mask & (ex.train_pred == int(target))
        f["target_pool_frac_correct"] = float(
            int(correct_mask.sum()) / n_target
        )
    return f


def run_k_case(
    *,
    k: int,
    ex: BeaconExplainer,
    counter: rcb.CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
) -> dict[str, Any]:
    method = f"consensus_k{k}"
    ex.config.seed = int(seed) + int(vpos)
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    t0 = time.time()
    budget = rcb.CallBudget(ex, counter, step_cap)
    notes: dict[str, Any] = {
        "policy": method,
        "k": int(k),
        "budget_cap": int(step_cap),
    }
    probs_before = budget.probs(x[None])[0]
    pred, target = rcb._second_target(probs_before)
    pool = ex._donor_indices(target, x)
    notes["target_pool_size"] = int(len(pool))
    work_ids = [int(v) for v in pool[:k]]
    held_ids = [int(v) for v in pool[k:k + 2]]
    wrong_groups = ex._wrong_groups(pred, target, x)
    notes["wrong_groups_n"] = int(len(wrong_groups))
    if len(work_ids) < k or len(held_ids) < 2:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=method,
            k=k, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="insufficient_target_donors",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
            start_counter=start_counter, start_ex=start_ex, counter=counter,
        )

    masks = rcb._beacon_grid_masks(ex)
    notes["grid_size"] = int(len(masks))
    max_masks = max(0, budget.remaining - AUDIT_RESERVE)
    if len(masks) > max_masks:
        notes["truncated_grid_to"] = int(max_masks)
        masks = masks[:max_masks]
    if not masks:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=method,
            k=k, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="no_flip_within_budget",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
            start_counter=start_counter, start_ex=start_ex, counter=counter,
        )
    current = masks
    for j, wid in enumerate(work_ids):
        max_fit = max(0, budget.remaining - AUDIT_RESERVE)
        if len(current) > max_fit:
            notes[f"truncated_stage_{j}_to"] = int(max_fit)
            current = current[:max_fit]
        if not current:
            return _refusal_row(
                ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
                method=method, k=k, predicted_class=pred, target_class=target,
                work_ids=work_ids, held_ids=held_ids,
                status="no_flip_within_budget",
                seconds=time.time() - t0, notes=notes, step_cap=step_cap,
                start_counter=start_counter, start_ex=start_ex, counter=counter,
            )
        w = ex.X_train[int(wid)]
        preds, _ = _eval_masks_budgeted(
            ex, budget, x, [w], current, int(target)
        )
        passed = [
            m for m, p in zip(current, preds[:, 0]) if int(p) == int(target)
        ]
        notes[f"n_stage_{j}_pass"] = int(len(passed))
        if j == 0:
            notes["n_first_pass"] = int(len(passed))
        current = passed
        if not current:
            return _refusal_row(
                ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
                method=method, k=k, predicted_class=pred, target_class=target,
                work_ids=work_ids, held_ids=held_ids,
                status="no_working_interval",
                seconds=time.time() - t0, notes=notes, step_cap=step_cap,
                start_counter=start_counter, start_ex=start_ex, counter=counter,
            )
    working_success = current
    notes["n_working_success"] = int(len(working_success))
    # Budget-safe working margin evaluation on all k working donors.
    max_margin_masks = max(0, (budget.remaining - AUDIT_RESERVE) // int(k))
    if len(working_success) > max_margin_masks:
        notes["truncated_margin_candidates_to"] = int(max_margin_masks)
        working_success = working_success[:max_margin_masks]
    if not working_success:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=method,
            k=k, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="insufficient_budget_for_margins",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
            start_counter=start_counter, start_ex=start_ex, counter=counter,
        )
    work_windows = [ex.X_train[i] for i in work_ids]
    _, margins = _eval_masks_budgeted(
        ex, budget, x, work_windows, working_success, int(target)
    )
    min_margin = np.min(margins, axis=1)
    order = length_balanced_order(ex, working_success, min_margin)
    cap = int(ex.config.budget)
    chosen: list[tuple[tuple[int, int], ...]] = []
    chosen_indices: list[int] = []
    n_skipped_budget = 0
    for idx in order:
        if len(chosen) >= cap:
            break
        mask = working_success[idx]
        trial = chosen + [mask]
        cost = audit_call_cost_k(ex, trial, wrong_groups, int(k))
        if cost + 1 <= budget.remaining:
            chosen.append(mask)
            chosen_indices.append(int(idx))
        else:
            n_skipped_budget += 1
    notes["n_audited_candidates"] = int(len(chosen))
    notes["n_skipped_budget"] = int(n_skipped_budget)
    notes["audited_lengths"] = sorted({
        int(b - a) for m in chosen for a, b in m
    })
    notes["audited_length_counts"] = {
        str(int(L)): int(c) for L, c in sorted(Counter(
            int(m[0][1] - m[0][0]) for m in chosen
        ).items())
    }
    notes["max_working_margin_audited"] = (
        float(max(min_margin[i] for i in chosen_indices))
        if chosen_indices else None
    )
    notes["min_working_margin_audited"] = (
        float(min(min_margin[i] for i in chosen_indices))
        if chosen_indices else None
    )
    notes["median_working_margin_audited"] = (
        float(np.median([min_margin[i] for i in chosen_indices]))
        if chosen_indices else None
    )
    if not chosen:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=method,
            k=k, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="insufficient_budget_for_audit",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
            start_counter=start_counter, start_ex=start_ex, counter=counter,
        )
    calls_before_audit = int(budget.used)
    est = audit_call_cost_k(ex, chosen, wrong_groups, int(k))
    audit_res = audit_selected_k(
        ex, budget, x, work_ids, held_ids, wrong_groups, int(target), chosen
    )
    audit_calls = int(budget.used) - calls_before_audit
    if audit_calls != est:
        raise AssertionError(
            f"audit call estimate mismatch k={k}: est={est} actual={audit_calls}"
        )
    margin_map = {
        working_success[idx]: float(min_margin[idx])
        for idx in chosen_indices
    }
    for c, mask in zip(audit_res["candidates"], chosen):
        c["min_target_margin_working"] = margin_map[mask]
    cand = ex._select_candidate(audit_res["candidates"])
    gates = {
        "transport_pass": bool(cand["transport_pass"]),
        "specificity_calibrated": bool(cand["specificity_calibrated"]),
        "minimal": bool(cand["minimal"]),
        "seam_pass": bool(cand["seam_pass"]),
        "noise_stable": bool(cand["noise_stable"]),
        "delay_pass_unchanged": bool(cand["delay_pass_unchanged"]),
    }
    level, failure = rcb._derive_level(gates)
    w = rcb._working_confidence(cand)
    mask = tuple((int(a), int(b)) for a, b in cand["intervals"])
    donor_id = int(work_ids[0])
    donor = ex.X_train[donor_id]
    edit = _splice_intervals(x, donor, mask, ex.config.taper)
    prob_after = None
    if budget.remaining >= 1:
        prob_after = budget.probs(edit[None])[0]
    intervals = [[int(a), int(b)] for a, b in mask]
    metrics = rcb._edit_metrics(x, edit, intervals)
    raw_flip = bool(
        prob_after is not None
        and int(np.argmax(prob_after)) == int(target)
    )
    calls = int(budget.used)
    specificity = {
        "random_flip_rate_interval": cand["random_flip_rate"],
        "random_ranking_flip_rate_interval": cand[
            "random_ranking_flip_rate"
        ],
        "n_random": int(ex.config.n_random),
        "threshold": float(ex.config.specificity_threshold),
        "wrong_class_any": bool(cand["wrong_any"]),
        "passed": bool(cand["specificity_calibrated"]),
    }
    audit_summary = {
        "min_target_margin_working": float(
            cand["min_target_margin_working"]
        ),
        "seam_max_ratio_q99": float(cand["seam_max_ratio_q99"]),
        "range_out_values": int(cand["range_out_values"]),
        "noise_both_flip": int(cand["noise_both_flip"]),
        "delay_pass_equivariant": bool(cand["delay_pass_equivariant"]),
        "working_all_k_donors_flip": bool(
            float(cand["min_target_margin_working"]) > 0.0
        ),
        "n_working_donors": int(k),
    }
    card = rcb._card_summary_from_fields(
        predicted_class=pred,
        target_class=target,
        classes=ex.classes,
        issued=True,
        intervals=intervals,
        gates=gates,
        specificity=specificity,
        audit_summary=audit_summary,
        level=level,
        strong_except_delay=bool(level >= 4),
        strong_with_delay=bool(level >= 5),
        working_confidence=float(w),
        failure_reason=failure,
        counts={
            "model_calls": calls,
            "n_candidate_masks": int(notes.get("grid_size", 0)),
            "n_working_candidates": int(notes.get("n_working_success", 0)),
            "n_audited_candidates": int(len(chosen)),
        },
    )
    card["target_probability_before"] = float(probs_before[target])
    card["target_probability_after"] = (
        float(prob_after[target]) if prob_after is not None else None
    )
    bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
    features = _extract_sc6_features(
        ex=ex, x=x, target=int(target), work_ids=work_ids,
        intervals=intervals, probs_after=prob_after, bank_dist=bank_dist,
    )
    seconds = time.time() - t0
    row = {
        "method": method,
        "k": int(k),
        "seed": int(seed),
        "validation_position": int(vpos),
        "predicted_class": int(pred),
        "target_class": int(target),
        "true_class": None,  # filled by caller
        "va_index": None,  # filled by caller
        "issued": True,
        "raw_flip": bool(raw_flip),
        "intervals": intervals,
        "selected_donor_id": donor_id,
        "working_donor_indices": work_ids,
        "heldout_donor_indices": held_ids,
        "gates": gates,
        "specificity": specificity,
        "audit": audit_summary,
        "verification_level": int(level),
        "strong_except_delay": bool(level >= 4),
        "strong_with_delay": bool(level >= 5),
        "working_confidence": float(w),
        "failure_reason": failure,
        "status": "flip_found" if raw_flip else "audited_but_not_working_flip",
        "model_calls": int(calls),
        "search_calls": int(calls_before_audit),
        "audit_calls": int(audit_calls),
        "seconds": float(seconds),
        "within_budget": bool(calls <= step_cap),
        "budget_cap": int(step_cap),
        "card": card,
        "metrics": metrics,
        "notes": notes,
        "candidate_record": cand,
        "probabilities_after": prob_after.tolist()
        if prob_after is not None else None,
        "probabilities_before": probs_before.tolist(),
        "target_selection": "fixed_second_best",
        "features": features,
    }
    _check_counters(row, counter, ex, start_counter, start_ex)
    return row


# --- Selective metrics (W + cross-fitted SC6_rankavg) -----------------------
def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(
        p * (1 - p) / n + z * z / (4 * n * n)
    ) / denom
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def _label_flags(rows: list[dict[str, Any]], label: str) -> np.ndarray:
    if label == "L3":
        return np.asarray([
            int(bool(
                r["issued"]
                and r["gates"].get("transport_pass", False)
                and r["gates"].get("specificity_calibrated", False)
            ))
            for r in rows
        ], dtype=int)
    if label == "L4":
        return np.asarray([
            int(bool(r.get("strong_except_delay", False))) for r in rows
        ], dtype=int)
    if label == "L5":
        return np.asarray([
            int(bool(r.get("strong_with_delay", False))) for r in rows
        ], dtype=int)
    raise ValueError(label)


def _selection_metrics(
    sel: np.ndarray,
    rows: list[dict[str, Any]],
    label: str = "L3",
) -> dict[str, Any]:
    n = len(rows)
    sel = np.asarray(sel, dtype=bool)
    y = _label_flags(rows, label)
    y4 = _label_flags(rows, "L4")
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    k = int(sel.sum())
    hits = int((sel & y.astype(bool)).sum())
    hits4 = int((sel & y4.astype(bool)).sum())
    prec = hits / k if k > 0 else None
    prec4 = hits4 / k if k > 0 else None
    per_seed_prec = []
    for s in sorted(set(seeds.tolist())):
        si = seeds == s
        kk = int((sel & si).sum())
        hh = int((sel & si & y.astype(bool)).sum())
        if kk > 0:
            per_seed_prec.append(hh / kk)
    classes = np.asarray([int(r["true_class"]) for r in rows], dtype=int)
    hits_by_class = {}
    selected_by_class = {}
    for c in sorted(set(classes.tolist())):
        ci = classes == c
        selected_by_class[str(c)] = int((sel & ci).sum())
        hits_by_class[str(c)] = int((sel & ci & y.astype(bool)).sum())
    return {
        "selected": k,
        "coverage": float(k / n) if n else None,
        "L3_hits": hits,
        "L3_precision": float(prec) if prec is not None else None,
        "L3_wilson_95": _wilson(hits, k) if k > 0 else None,
        "L4_hits": hits4,
        "L4_precision": float(prec4) if prec4 is not None else None,
        "L4_wilson_95": _wilson(hits4, k) if k > 0 else None,
        "pass_L3": bool(
            k > 0 and prec is not None and prec >= 0.80 - 1e-12
            and (k / n) >= 0.25 - 1e-12
        ),
        "pass_L4": bool(
            k > 0 and prec4 is not None and prec4 >= 0.80 - 1e-12
            and (k / n) >= 0.25 - 1e-12
        ),
        "n_seeds_prec_ge_0.80": int(
            sum(1 for p in per_seed_prec if p >= 0.80 - 1e-12)
        ),
        "per_seed_precision_mean": (
            float(np.mean(per_seed_prec)) if per_seed_prec else None
        ),
        "hits_by_true_class": hits_by_class,
        "selected_by_true_class": selected_by_class,
    }


def _select_top_k(score: np.ndarray, issued: np.ndarray, k: int) -> np.ndarray:
    sel = np.zeros(len(score), dtype=bool)
    cand = np.where(issued & np.isfinite(score))[0]
    if len(cand) == 0 or k <= 0:
        return sel
    order = cand[np.argsort(-score[cand], kind="stable")]
    sel[order[:min(k, len(order))]] = True
    return sel


def _select_top25_seed(
    score: np.ndarray, issued: np.ndarray, seeds: np.ndarray
) -> np.ndarray:
    sel = np.zeros(len(score), dtype=bool)
    for s in sorted(set(seeds.tolist())):
        idx = np.where(seeds == s)[0]
        k = int(math.ceil(0.25 * len(idx)))
        cand = idx[issued[idx] & np.isfinite(score[idx])]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-score[cand], kind="stable")]
        sel[order[:min(k, len(order))]] = True
    return sel


def _outer_splits(rows: list[dict[str, Any]], mode: str):
    n = len(rows)
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    windows = np.asarray([int(r["va_index"]) for r in rows], dtype=int)
    groups = seeds if mode == "loso" else windows
    n_groups = len(set(groups.tolist()))
    if n < 2 or n_groups < 2:
        idx = np.arange(n, dtype=int)
        return [(idx, idx)]
    n_splits = min(5, max(2, n_groups), n)
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(n, dtype=int)
    splits = []
    for tr, te in gkf.split(np.zeros((n, 1)), dummy, groups):
        splits.append((np.asarray(tr, int), np.asarray(te, int)))
    return splits


def _sc6_rankavg_oof(rows: list[dict[str, Any]], mode: str) -> np.ndarray:
    n = len(rows)
    issued = np.asarray([bool(r["issued"]) for r in rows], bool)
    names = list(SC6_SIGNS.keys())
    X = np.asarray([
        [
            float(r["features"][name])
            if r["features"].get(name) is not None
            else np.nan
            for name in names
        ]
        for r in rows
    ], dtype=float)
    score = np.full(n, -np.inf, dtype=float)
    for tr, te in _outer_splits(rows, mode):
        tr_iss = tr[issued[tr]]
        refs = []
        for j in range(len(names)):
            vals = X[tr_iss, j]
            vals = vals[np.isfinite(vals)]
            refs.append(np.sort(vals))
        for idx in (te,):
            out = np.zeros(len(idx), dtype=float)
            cnt = np.zeros(len(idx), dtype=float)
            for j, name in enumerate(names):
                ref = refs[j]
                if len(ref) == 0:
                    continue
                col = X[idx, j]
                finite = np.isfinite(col)
                pc = np.zeros(len(idx), dtype=float)
                if finite.any():
                    pc[finite] = (
                        np.searchsorted(ref, col[finite], side="right")
                        / float(len(ref))
                    )
                out += SC6_SIGNS[name] * pc
                cnt += 1.0
            out = out / np.maximum(cnt, 1.0)
            score[idx] = np.where(
                issued[idx] & np.isfinite(out), out, -np.inf
            )
    return score


def selective_suite(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-block selective metrics: W thresholds/top25 + SC6_rankavg cross-fit."""
    n = len(rows)
    issued = np.asarray([bool(r["issued"]) for r in rows], bool)
    w = np.asarray([
        float(r["working_confidence"])
        if r["issued"] and r.get("working_confidence") is not None
        else -1.0
        for r in rows
    ], dtype=float)
    out: dict[str, Any] = {"n_pairs": n, "issued": int(issued.sum())}
    l3 = _label_flags(rows, "L3")
    l4 = _label_flags(rows, "L4")
    out["W"] = {"thresholds": {}, "top25_pooled": {}, "top25_seed": {}}
    for label_name, y in (("L3", l3), ("L4", l4)):
        ap = None
        if issued.any() and 0 < y[issued].sum() < issued.sum():
            ap = float(average_precision_score(y[issued], w[issued]))
        out["W"][f"ap_{label_name}"] = ap
    for tau in (0.5, 0.75, 1.0):
        sel = issued & (w >= tau - 1e-12)
        out["W"]["thresholds"][str(tau)] = _selection_metrics(
            sel, rows, "L3"
        )
    out["W"]["top25_pooled"] = _selection_metrics(
        _select_top_k(w, issued, int(math.ceil(0.25 * n))), rows, "L3"
    )
    seeds = np.asarray([int(r["seed"]) for r in rows], dtype=int)
    out["W"]["top25_seed"] = _selection_metrics(
        _select_top25_seed(w, issued, seeds), rows, "L3"
    )
    out["SC6_rankavg"] = {}
    for mode in ("loso", "wg"):
        sc = _sc6_rankavg_oof(rows, mode)
        top25 = _select_top_k(sc, issued, int(math.ceil(0.25 * n)))
        top25s = _select_top25_seed(sc, issued, seeds)
        out["SC6_rankavg"][mode] = {
            "top25_pooled": _selection_metrics(top25, rows, "L3"),
            "top25_seed": _selection_metrics(top25s, rows, "L3"),
        }
    return out


def summarize_method(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = dict(rcb.summarize_rows(rows))
    s["n_pairs"] = len(rows)
    s["selective_suite"] = selective_suite(rows)
    s["target_selection"] = "fixed_second_best"
    # Donor/search/budget diagnostics
    s["donor_insufficient_count"] = int(sum(
        1 for r in rows
        if r.get("failure_reason") == "insufficient_target_donors"
    ))
    s["n_pool_sizes"] = {
        "min": int(min(
            (r.get("notes", {}).get("target_pool_size", 0) for r in rows),
            default=0,
        )),
        "mean": float(np.mean([
            r.get("notes", {}).get("target_pool_size", 0) for r in rows
        ])) if rows else None,
    }
    s["n_audited_candidates_mean"] = float(np.mean([
        r.get("notes", {}).get("n_audited_candidates", 0) for r in rows
    ])) if rows else None
    s["n_working_success_median"] = float(np.median([
        r.get("notes", {}).get("n_working_success", 0)
        for r in rows
        if (r.get("notes", {}).get("n_working_success") is not None)
    ])) if any(
        r.get("notes", {}).get("n_working_success") is not None for r in rows
    ) else None
    s["budget_skipped_total"] = int(sum(
        r.get("notes", {}).get("n_skipped_budget", 0) for r in rows
    ))
    s["truncated_rows_count"] = int(sum(
        1 for r in rows
        if any(
            k.startswith("truncated_")
            for k in (r.get("notes") or {}).keys()
        )
    ))
    return s


# --- Paired comparison -------------------------------------------------------
def _mcnemar_exact(b: int, c: int) -> float | None:
    n = int(b) + int(c)
    if n == 0:
        return None
    try:
        from scipy.stats import binomtest
        return float(binomtest(int(b), n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        return None


def paired_comparison(
    rows: list[dict[str, Any]], ref_method: str, method: str
) -> dict[str, Any]:
    def key(r):
        return (
            r.get("dataset"), r.get("model"), int(r["seed"]),
            int(r["validation_position"]),
        )
    by = {}
    for r in rows:
        if r["method"] in (ref_method, method):
            by[(r["method"],) + key(r)] = r
    keys = sorted({
        key(r) for r in rows if r["method"] in (ref_method, method)
    })
    pairs = []
    for kcase in keys:
        rk = (ref_method,) + kcase
        mk = (method,) + kcase
        if rk in by and mk in by:
            pairs.append((by[rk], by[mk]))
    if not pairs:
        return {"n_paired": 0}
    out: dict[str, Any] = {
        "n_paired": len(pairs),
        "ref_method": ref_method,
        "method": method,
    }
    def l3(r):
        return bool(
            r["issued"]
            and r["gates"].get("transport_pass", False)
            and r["gates"].get("specificity_calibrated", False)
        )
    def transp_if_issued(r):
        return bool(r["issued"] and r["gates"].get("transport_pass", False))
    funcs = {
        "issued": lambda r: bool(r["issued"]),
        "raw_flip": lambda r: bool(r["raw_flip"]),
        "L3plus": l3,
        "L4plus": lambda r: bool(r.get("strong_except_delay", False)),
        "L5plus": lambda r: bool(r.get("strong_with_delay", False)),
        "transport_if_issued": transp_if_issued,
        "specificity_if_issued": lambda r: bool(
            r["issued"] and r["gates"].get("specificity_calibrated", False)
        ),
        "noise_stable_if_issued": lambda r: bool(
            r["issued"] and r["gates"].get("noise_stable", False)
        ),
        "delay_unchanged_if_issued": lambda r: bool(
            r["issued"] and r["gates"].get("delay_pass_unchanged", False)
        ),
    }
    for label, fn in funcs.items():
        a = int(sum(fn(r) for r, _ in pairs))
        b = int(sum(fn(m) for _, m in pairs))
        ref_only = int(sum(fn(r) and not fn(m) for r, m in pairs))
        m_only = int(sum(fn(m) and not fn(r) for r, m in pairs))
        out[label] = {
            "ref_count": a,
            "method_count": b,
            "ref_rate": float(a / len(pairs)),
            "method_rate": float(b / len(pairs)),
            "discordant_ref_only": ref_only,
            "discordant_method_only": m_only,
            "difference": int(b - a),
            "mcnemar_exact_p": _mcnemar_exact(ref_only, m_only),
        }
    # Among cases issued under both methods, paired gate discordance.
    both_issued = [(r, m) for r, m in pairs if r["issued"] and m["issued"]]
    out["both_issued_n"] = len(both_issued)
    out["gates_among_both_issued"] = {}
    for g in GATE_KEYS:
        a = int(sum(bool(r["gates"].get(g, False)) for r, _ in both_issued))
        b = int(sum(bool(m["gates"].get(g, False)) for _, m in both_issued))
        ro = int(sum(
            bool(r["gates"].get(g, False))
            and not bool(m["gates"].get(g, False))
            for r, m in both_issued
        ))
        mo = int(sum(
            bool(m["gates"].get(g, False))
            and not bool(r["gates"].get(g, False))
            for r, m in both_issued
        ))
        out["gates_among_both_issued"][g] = {
            "ref_pass": a,
            "method_pass": b,
            "ref_rate": float(a / len(both_issued))
            if both_issued else None,
            "method_rate": float(b / len(both_issued))
            if both_issued else None,
            "discordant_ref_only": ro,
            "discordant_method_only": mo,
            "mcnemar_exact_p": _mcnemar_exact(ro, mo),
        }
    out["mean_calls"] = {
        "ref": float(np.mean([r["model_calls"] for r, _ in pairs])),
        "method": float(np.mean([m["model_calls"] for _, m in pairs])),
    }
    out["median_calls"] = {
        "ref": float(np.median([r["model_calls"] for r, _ in pairs])),
        "method": float(np.median([m["model_calls"] for _, m in pairs])),
    }
    out["max_calls"] = {
        "ref": int(max(r["model_calls"] for r, _ in pairs)),
        "method": int(max(m["model_calls"] for _, m in pairs)),
    }
    out["mean_seconds"] = {
        "ref": float(np.mean([r["seconds"] for r, _ in pairs])),
        "method": float(np.mean([m["seconds"] for _, m in pairs])),
    }
    # per-seed paired totals
    per_seed = {}
    for s in sorted({int(r["seed"]) for r, _ in pairs}):
        sp = [(r, m) for r, m in pairs if int(r["seed"]) == s]
        if not sp:
            continue
        per_seed[str(s)] = {
            "n": len(sp),
            "issued_ref": int(sum(bool(r["issued"]) for r, _ in sp)),
            "issued_method": int(sum(bool(m["issued"]) for _, m in sp)),
            "L3plus_ref": int(sum(l3(r) for r, _ in sp)),
            "L3plus_method": int(sum(l3(m) for _, m in sp)),
            "L3plus_disc_ref_only": int(sum(l3(r) and not l3(m) for r, m in sp)),
            "L3plus_disc_method_only": int(sum(l3(m) and not l3(r) for r, m in sp)),
            "L4plus_ref": int(sum(bool(r.get("strong_except_delay")) for r, _ in sp)),
            "L4plus_method": int(sum(bool(m.get("strong_except_delay")) for _, m in sp)),
            "L4plus_disc_ref_only": int(sum(
                bool(r.get("strong_except_delay"))
                and not bool(m.get("strong_except_delay"))
                for r, m in sp
            )),
            "L4plus_disc_method_only": int(sum(
                bool(m.get("strong_except_delay"))
                and not bool(r.get("strong_except_delay"))
                for r, m in sp
            )),
            "L5plus_ref": int(sum(bool(r.get("strong_with_delay")) for r, _ in sp)),
            "L5plus_method": int(sum(bool(m.get("strong_with_delay")) for _, m in sp)),
        }
    out["per_seed"] = per_seed
    return out


# --- JSON cleaning -----------------------------------------------------------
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


# --- Main run ----------------------------------------------------------------
def run(
    out: Path,
    *,
    cache: Path,
    seeds: tuple[int, ...],
    ks: tuple[int, ...] = KS,
    max_cases: int = CASES_PER_SPLIT,
    experiments: list[dict[str, str]] | None = None,
    report_name: str = "report.json",
    resume: bool = True,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exps = experiments or EXPERIMENTS
    checkpoint_path = out / (report_name + ".checkpoint.json")
    dataset_cache: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    split_info: dict[str, list[dict[str, Any]]] = {}
    completed_blocks: set[str] = set()
    if resume and checkpoint_path.is_file():
        cp = json.loads(checkpoint_path.read_text())
        meta_ok = (
            [int(v) for v in cp.get("seeds", [])] == [int(v) for v in seeds]
            and [int(v) for v in cp.get("ks", [])] == [int(v) for v in ks]
            and cp.get("experiments") == exps
            and int(cp.get("max_cases", -1)) == int(max_cases)
        )
        if meta_ok:
            all_rows = cp.get("rows", [])
            split_info = cp.get("split_info", {})
            completed_blocks = set(cp.get("completed_blocks", []))
            print(json.dumps({
                "resumed_from_checkpoint": str(checkpoint_path),
                "completed_blocks": len(completed_blocks),
                "rows_loaded": len(all_rows),
            }), flush=True)
        else:
            print(json.dumps({
                "checkpoint_ignored_metadata_mismatch": str(checkpoint_path)
            }), flush=True)
    loader_self_test = loader_guard_self_test(cache)
    for exp in exps:
        ds_key = exp["dataset"]
        aeon_name = exp["aeon_name"]
        model_name = exp["model"]
        config_name = exp["config_name"]
        block_prefix = f"{ds_key}::{model_name}::{config_name}"
        if all(
            f"{block_prefix}::{int(seed)}" in completed_blocks
            for seed in seeds
        ):
            print(json.dumps({
                "skipped_completed_experiment": block_prefix,
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)
            continue
        if aeon_name not in dataset_cache:
            dataset_cache[aeon_name] = load_official_train(
                aeon_name, "train", cache
            )
        d = dataset_cache[aeon_name]
        windows, y, classes = d["windows"], d["y"], d["classes"]
        T = int(windows.shape[1])
        lengths = config_lengths(T, config_name)
        budget_cap = BUDGET_T720 if T >= 500 else BUDGET_T100
        per_key = f"{ds_key}::{aeon_name}"
        split_info.setdefault(per_key, [])
        for seed in seeds:
            block_key = f"{block_prefix}::{int(seed)}"
            if block_key in completed_blocks:
                print(json.dumps({
                    "skipped_completed_block": block_key,
                    "elapsed": round(time.time() - t0, 1),
                }), flush=True)
                continue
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
            selected = audit._select_cases(
                va, y, len(classes), limit=CASES_PER_SPLIT
            )[:max_cases]
            t_fit = time.time()
            model = make_model(model_name, windows[fit_idx], y[fit_idx])
            fit_seconds = time.time() - t_fit
            counted = rcb.CountingModel(model)
            donor_acc = float(np.mean(
                np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
                == y[donor_idx]
            ))
            val_acc = float(np.mean(
                np.argmax(model.predict_proba(windows[va]), axis=1)
                == y[va]
            ))
            cfg = BeaconConfig(
                lengths=tuple(int(v) for v in lengths),
                budget=25, n_random=100,
                specificity_threshold=0.10, seed=int(seed),
                selector="ranked_cal", max_intervals=1, beam_width=15,
                max_changed_fraction=0.35,
                candidate_selection="length_balanced",
            )
            ex = BeaconExplainer(
                counted, windows[donor_idx], y[donor_idx], config=cfg
            )
            if int(counted.calls) != int(ex.model_calls):
                raise AssertionError("init counter mismatch")
            split_info[per_key].append({
                "seed": int(seed),
                "dataset": ds_key,
                "aeon_name": aeon_name,
                "model": model_name,
                "config_name": config_name,
                "T": T,
                "C": int(windows.shape[2]),
                "n_classes": int(len(classes)),
                "n_fit": int(len(fit_idx)),
                "n_donor": int(len(donor_idx)),
                "n_val": int(len(va)),
                "n_cases_run": int(len(selected)),
                "donor_accuracy": donor_acc,
                "val_accuracy": val_acc,
                "fit_seconds": float(fit_seconds),
                "budget_cap": int(budget_cap),
                "lengths": [int(v) for v in lengths],
            })
            for vpos in selected:
                vpos = int(vpos)
                x = windows[va[vpos]]
                for k in ks:
                    row = run_k_case(
                        k=int(k), ex=ex, counter=counted, x=x,
                        seed=int(seed), vpos=vpos, step_cap=int(budget_cap),
                    )
                    row.update({
                        "dataset": ds_key,
                        "aeon_name": aeon_name,
                        "model": model_name,
                        "config_name": config_name,
                        "tag": exp.get("tag", ""),
                        "seed": int(seed),
                        "validation_position": int(vpos),
                        "true_class": int(y[va[vpos]]),
                        "va_index": int(va[vpos]),
                    })
                    all_rows.append(row)
                    if int(counted.calls) != int(ex.model_calls):
                        raise AssertionError("global counter mismatch after row")
            completed_blocks.add(block_key)
            cp_payload = _json_clean({
                "seeds": [int(s) for s in seeds],
                "ks": [int(k) for k in ks],
                "experiments": exps,
                "max_cases": int(max_cases),
                "rows": all_rows,
                "split_info": split_info,
                "completed_blocks": sorted(completed_blocks),
            })
            tmp_cp = checkpoint_path.with_suffix(".tmp")
            tmp_cp.write_text(json.dumps(
                cp_payload, indent=1, ensure_ascii=False, allow_nan=False
            ) + "\n")
            tmp_cp.replace(checkpoint_path)
            print(json.dumps({
                "dataset": ds_key,
                "model": model_name,
                "config": config_name,
                "seed": int(seed),
                "cases": len(selected),
                "ks": list(ks),
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)

    methods = [f"consensus_k{k}" for k in ks]
    combos = sorted({(r["dataset"], r["model"], r["config_name"]) for r in all_rows})
    summary: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for ds_key, model_name, config_name in combos:
        combo_key = f"{ds_key}::{model_name}::{config_name}"
        combo_rows = [
            r for r in all_rows
            if r["dataset"] == ds_key
            and r["model"] == model_name
            and r["config_name"] == config_name
        ]
        summary[combo_key] = {}
        paired[combo_key] = {}
        for m in methods:
            mrows = [r for r in combo_rows if r["method"] == m]
            if mrows:
                summary[combo_key][m] = summarize_method(mrows)
        for ref in methods:
            for m in methods:
                if m == ref:
                    continue
                if m == "consensus_k2":
                    continue
                if any(r["method"] == m for r in combo_rows) and any(
                    r["method"] == ref for r in combo_rows
                ):
                    paired[combo_key][f"{m}_vs_{ref}"] = paired_comparison(
                        combo_rows, ref, m
                    )
    pooled_summary = {}
    for m in methods:
        mrows = [r for r in all_rows if r["method"] == m]
        if mrows:
            pooled_summary[m] = summarize_method(mrows)
    pooled_paired = {}
    base_method = "consensus_k2"
    for m in methods:
        if m == base_method:
            continue
        pooled_paired[f"{m}_vs_{base_method}"] = paired_comparison(
            all_rows, base_method, m
        )
    for m in methods:
        if m in (base_method, "consensus_k3"):
            continue
        if "consensus_k3" in methods:
            pooled_paired[f"{m}_vs_consensus_k3"] = paired_comparison(
                all_rows, "consensus_k3", m
            )
    # excluding screening seed 20262101 (if present)
    screen_seed = 20262101
    excl_summary = {}
    excl_paired = {}
    if any(int(r["seed"]) == screen_seed for r in all_rows):
        rows_ex = [r for r in all_rows if int(r["seed"]) != screen_seed]
        for m in methods:
            mrows = [r for r in rows_ex if r["method"] == m]
            if mrows:
                excl_summary[m] = summarize_method(mrows)
        for m in methods:
            if m == base_method:
                continue
            excl_paired[f"{m}_vs_{base_method}"] = paired_comparison(
                rows_ex, base_method, m
            )
    # Validation of k=2 binary Computers against archived frozen TRAIN blocks
    validation = _validate_binary_computers(all_rows, seeds)
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL_REL,
        "official_test_arrays_read": False,
        "loader_guard": (
            "own wrapper rejects split!='train'; imported rcb aeon train-only "
            "monkeypatch active"
        ),
        "loader_self_test": loader_self_test,
        "environment": {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "checks": {
            "protocol_present": (ROOT / PROTOCOL_REL).exists(),
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "within_budget_all_rows": bool(all(
                r["within_budget"] for r in all_rows
            )),
            "independent_counter_agreement": True,
        },
        "target_selection": "fixed_second_best (leak-free, same target across k)",
        "candidate_selection": "length_balanced",
        "budget_caps": {"T_lt_500": BUDGET_T100, "T_ge_500": BUDGET_T720},
        "seeds": [int(s) for s in seeds],
        "cases_per_split_max": int(max_cases),
        "ks": [int(k) for k in ks],
        "methods": methods,
        "experiments": exps,
        "split_info": split_info,
        "validation_k2_binary_vs_archived": validation,
        "pooled_summary": pooled_summary,
        "pooled_paired": pooled_paired,
        "pooled_summary_excluding_screen_seed": excl_summary,
        "pooled_paired_excluding_screen_seed": excl_paired,
        "summary": summary,
        "paired": paired,
        "rows": all_rows,
        "wall_seconds": float(time.time() - t0),
    }
    report = _json_clean(report)
    (out / report_name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return report


def _validate_binary_computers(
    all_rows: list[dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    """Compare k=2 rows on Computers binary blocks to archived TRAIN features.

    Archived blocks used explain_best_target(selection='working'), which for
    binary Computers has exactly one alternative target (same target as our
    fixed second-best). That wrapper evaluates probs_before once before the
    selected target's explain() call, so archived total model_calls are
    expected to be exactly 1 higher than our fixed-target path; all masked
    fields, gates, probabilities, candidate counts and levels should match.
    """
    out: dict[str, Any] = {"available": False, "model_calls_offset_note": (
        "fixed-target path omits explain_best_target's extra pre-explain "
        "probs_before call; expected model_calls = archived - 1"
    )}
    paths = {
        "computers::logreg_flat::mixed_b25": (
            ROOT / "artifacts" / "replication_candidate_2026_12_19"
            / "features"
            / "computers__logreg_flat__mixed_b25__length_balanced.json"
        ),
        "computers::mlp_flat::mixed_b25": (
            ROOT / "artifacts" / "replication_candidate_2026_12_19"
            / "features"
            / "computers__mlp_flat__mixed_b25__length_balanced.json"
        ),
    }
    out["available"] = True
    out["references"] = {}
    for combo_key, path in paths.items():
        if not path.is_file():
            out["references"][combo_key] = {"path_missing": str(path)}
            continue
        ref = json.loads(path.read_text())
        ref_rows = {
            (int(r["seed"]), int(r["validation_position"])): r
            for r in ref["rows"]
        }
        checked = 0
        mismatches = []
        call_deltas = []
        for r in all_rows:
            if r["method"] != "consensus_k2":
                continue
            ck = f"{r['dataset']}::{r['model']}::{r['config_name']}"
            if ck != combo_key:
                continue
            if int(r["seed"]) not in seeds:
                continue
            rk = (int(r["seed"]), int(r["validation_position"]))
            if rk not in ref_rows:
                checked += 1
                mismatches.append({
                    "seed": rk[0], "validation_position": rk[1],
                    "reason": "missing_reference",
                })
                continue
            checked += 1
            rr = ref_rows[rk]
            rl = rr["labels"]
            ref_vals = {
                "issued": rl["issued"],
                "verification_level": rl["level"],
                "failure_reason": rl["failure_reason"],
                "strong_except_delay": rl["L4"],
                "strong_with_delay": rl["L5"],
                "gates": rr["gates"],
                "working_confidence": (
                    rr["baseline_W"] if rl["issued"] else None
                ),
                "predicted_class": rr["predicted_class"],
                "target_class": rr["target_class"],
                "target_probability_before": rr["target_probability_before"],
                "target_probability_after": (
                    rr["target_probability_after"]
                    if rl["issued"] else None
                ),
                "n_candidate_masks": rr["counts"]["n_candidate_masks"],
                "n_working_candidates": rr["counts"]["n_working_candidates"],
                "n_audited_candidates": rr["counts"]["n_audited_candidates"],
            }
            our_vals = {
                "issued": r["issued"],
                "verification_level": r["verification_level"],
                "failure_reason": r["failure_reason"],
                "strong_except_delay": r["strong_except_delay"],
                "strong_with_delay": r["strong_with_delay"],
                "gates": r["gates"],
                "working_confidence": r["working_confidence"],
                "predicted_class": r["predicted_class"],
                "target_class": r["target_class"],
                "target_probability_before": r["card"][
                    "target_probability_before"
                ],
                "target_probability_after": r["card"][
                    "target_probability_after"
                ],
                "n_candidate_masks": r["card"]["counts"].get(
                    "n_candidate_masks"
                ),
                "n_working_candidates": r["card"]["counts"].get(
                    "n_working_candidates"
                ),
                "n_audited_candidates": r["card"]["counts"].get(
                    "n_audited_candidates"
                ),
            }
            diffs = {}
            for k, a in our_vals.items():
                b = ref_vals[k]
                if k == "target_probability_before" and not r["issued"]:
                    # Refusal cards do not store pre-splice probabilities in
                    # this prototype (archived feature rows do).
                    continue
                if isinstance(a, float) and isinstance(b, float):
                    if abs(a - b) > 1e-9:
                        diffs[k] = [a, b]
                elif a != b:
                    diffs[k] = [a, b]
            call_delta = int(r["model_calls"]) - int(rr["model_calls"])
            call_deltas.append(call_delta)
            if call_delta != -1:
                diffs["model_calls_delta_vs_archived"] = [call_delta, -1]
            if diffs:
                mismatches.append({
                    "seed": rk[0], "validation_position": rk[1],
                    "diffs": diffs,
                })
        out["references"][combo_key] = {
            "path": str(path.relative_to(ROOT)),
            "checked": checked,
            "n_mismatch": len(mismatches),
            "mismatches": mismatches[:5],
            "model_calls_delta_counts": {
                str(k): int(v) for k, v in Counter(call_deltas).items()
            },
        }
    return out


# --- Markdown writer (compact summary; full details in report.json) ---------
def _fmt(x, digits=3):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "Y" if x else "N"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def write_summary(report: dict[str, Any], out: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        f"Protocol: `{report['protocol']}`. Exploratory, official **TRAIN only**, "
        f"`official_test_arrays_read: {report['official_test_arrays_read']}`. "
        "All new files under `artifacts/multidonor_consensus_2026_12_20/`; "
        "no existing file modified; no commit/push.",
        "",
        f"- Target selection: `{report['target_selection']}`; candidate selection: `{report['candidate_selection']}`.",
        f"- Seeds: `{report['seeds']}`; cases/split: `{report['cases_per_split_max']}`; ks: `{report['ks']}`.",
        f"- Budget caps: T<500 `{report['budget_caps']['T_lt_500']}`, T>=500 `{report['budget_caps']['T_ge_500']}` model windows/case.",
        f"- Loader guard self-test: `{report.get('loader_self_test')}`.",
        "",
    ]
    validation = report.get("validation_k2_binary_vs_archived", {})
    if validation.get("available"):
        lines.append("## k=2 validation vs archived binary Computers TRAIN blocks")
        lines.append("")
        for ck, v in validation.get("references", {}).items():
            lines.append(
                f"- `{ck}`: checked={v.get('checked')} mismatches={v.get('n_mismatch')}"
            )
        lines.append("")
    lines += [
        "## Pooled results",
        "",
        "| Method | Issued | Raw | L3+ | L4+ | L5+ | Transport/issued | Specificity/issued | Noise/issued | Delay/issued | mean calls | max calls | mean s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, s in report["pooled_summary"].items():
        g = s["gate_pass_rates_issued"]
        lines.append(
            f"| {m} | {s['issued_count']}/{s['n_pairs']} ({s['issued_rate']:.1%}) | "
            f"{s['raw_flip_count']} | "
            f"{s['L3plus_count']}/{s['n_pairs']} ({s['L3plus_rate']:.1%}) | "
            f"{s['L4plus_count']}/{s['n_pairs']} ({s['L4plus_rate']:.1%}) | "
            f"{s['L5plus_count']}/{s['n_pairs']} ({s['L5plus_rate']:.1%}) | "
            f"{_fmt(g.get('transport_pass'))} | "
            f"{_fmt(g.get('specificity_calibrated'))} | "
            f"{_fmt(g.get('noise_stable'))} | "
            f"{_fmt(g.get('delay_pass_unchanged'))} | "
            f"{s['mean_model_calls']:.0f} | {s['cost']['max_model_calls']} | "
            f"{s['mean_seconds_per_card']:.3f} |"
        )
    lines += ["", "### Per combo", "",
              "| Combo | Method | Issued | Raw | L3+ | L4+ | L5+ | Transport/iss | mean/max calls | mean s |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ck, ms in report["summary"].items():
        for m, s in ms.items():
            g = s["gate_pass_rates_issued"]
            lines.append(
                f"| {ck} | {m} | {s['issued_count']}/{s['n_pairs']} | "
                f"{s['raw_flip_count']} | {s['L3plus_count']} | "
                f"{s['L4plus_count']} | {s['L5plus_count']} | "
                f"{_fmt(g.get('transport_pass'))} | "
                f"{s['mean_model_calls']:.0f}/{s['cost']['max_model_calls']} | "
                f"{s['mean_seconds_per_card']:.3f} |"
            )
    lines += ["", "### Selective metrics (per combo)", "",
              "| Combo | Method | W>=1 L3 prec@cov | W>=1 L4 prec@cov | W top25 L3 | W top25 L4 | SC6 LOSO top25 L3 | SC6 WG top25 L3 | SC6 LOSO pass L3/L4 | SC6 WG pass L3/L4 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for ck, ms in report["summary"].items():
        for m, s in ms.items():
            ss = s["selective_suite"]
            w1 = ss["W"]["thresholds"]["1.0"]
            w25 = ss["W"]["top25_pooled"]
            loso = ss["SC6_rankavg"]["loso"]["top25_pooled"]
            wg = ss["SC6_rankavg"]["wg"]["top25_pooled"]
            def fmtprec(d):
                if d.get("L3_precision") is None:
                    return "n/a"
                return f"{d['L3_precision']:.3f}@{d['coverage']:.3f}"
            def fmtprec4(d):
                if d.get("L4_precision") is None:
                    return "n/a"
                return f"{d['L4_precision']:.3f}@{d['coverage']:.3f}"
            lines.append(
                f"| {ck} | {m} | {fmtprec(w1)} | {fmtprec4(w1)} | "
                f"{fmtprec(w25)} | {fmtprec4(w25)} | {fmtprec(loso)} | {fmtprec(wg)} | "
                f"{_fmt(loso['pass_L3'])}/{_fmt(loso['pass_L4'])} | "
                f"{_fmt(wg['pass_L3'])}/{_fmt(wg['pass_L4'])} |"
            )
    lines += ["", "### Paired comparisons vs k=2", "",
              "| Contrast | n | L3+ ref->method (disc ref/meth, p) | L4+ ref->method (disc, p) | L5+ ref->method | Transport among both-issued ref->method (disc, p) | mean calls ref/method | mean s ref/method |",
              "|---|---:|---|---|---|---|---:|---:|"]
    for name, p in report["pooled_paired"].items():
        def cell(lbl):
            d = p[lbl]
            pv = d.get("mcnemar_exact_p")
            return (
                f"{d['ref_count']}->{d['method_count']} "
                f"({d['discordant_ref_only']}/{d['discordant_method_only']}"
                + (f", p={pv:.3g}" if pv is not None else "")
                + ")"
            )
        g = p.get("gates_among_both_issued", {}).get("transport_pass", {})
        lines.append(
            f"| {name} | {p['n_paired']} | {cell('L3plus')} | {cell('L4plus')} | "
            f"{cell('L5plus')} | "
            f"{g.get('ref_pass')}->{g.get('method_pass')} "
            f"({g.get('discordant_ref_only')}/{g.get('discordant_method_only')}"
            + (f", p={g.get('mcnemar_exact_p'):.3g}" if g.get('mcnemar_exact_p') is not None else "")
            + ") | "
            f"{p['mean_calls']['ref']:.0f}/{p['mean_calls']['method']:.0f} | "
            f"{p['mean_seconds']['ref']:.3f}/{p['mean_seconds']['method']:.3f} |"
        )
    lines += ["", "### Per-seed L3+ / L4+ / L5+ (pooled across combos)", "",
              "| Method | " + " | ".join(f"seed {s}" for s in report["seeds"]) + " |",
              "|---|" + "---|" * len(report["seeds"])]
    for m in report["methods"]:
        cells = []
        for s in report["seeds"]:
            rs = [
                r for r in report["rows"]
                if r["method"] == m and int(r["seed"]) == int(s)
            ]
            l3 = sum(
                1 for r in rs
                if r["issued"] and r["gates"].get("transport_pass", False)
                and r["gates"].get("specificity_calibrated", False)
            )
            l4 = sum(1 for r in rs if r.get("strong_except_delay", False))
            l5 = sum(1 for r in rs if r.get("strong_with_delay", False))
            cells.append(f"{l3}/{l4}/{l5}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "### Excluding screening seed 20262101 (pooled)", "",
              "| Method | Issued | L3+ | L4+ | L5+ | Transport/issued | mean calls |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m, s in report.get("pooled_summary_excluding_screen_seed", {}).items():
        g = s["gate_pass_rates_issued"]
        lines.append(
            f"| {m} | {s['issued_count']}/{s['n_pairs']} | {s['L3plus_count']} | "
            f"{s['L4plus_count']} | {s['L5plus_count']} | "
            f"{_fmt(g.get('transport_pass'))} | {s['mean_model_calls']:.0f} |"
        )
    lines += ["", "### Budget / donor / search diagnostics", "",
              "| Method | donor-insuff | mean pool | median working_success | mean audited | budget skipped | truncated rows | within budget |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in report["pooled_summary"].items():
        lines.append(
            f"| {m} | {s['donor_insufficient_count']} | "
            f"{_fmt(s['n_pool_sizes']['mean'],1)} | "
            f"{_fmt(s['n_working_success_median'],1)} | "
            f"{_fmt(s['n_audited_candidates_mean'],2)} | "
            f"{s['budget_skipped_total']} | {s['truncated_rows_count']} | "
            f"{_fmt(s['cost']['within_budget_rate'],3)} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--ks", nargs="+", type=int, default=list(KS))
    p.add_argument("--max-cases", type=int, default=CASES_PER_SPLIT)
    p.add_argument(
        "--experiments", nargs="+", default=None,
        help="Optional subset of experiment tags or dataset::model::config keys",
    )
    p.add_argument("--report-name", type=str, default="report.json")
    p.add_argument("--summary-title", type=str, default="Multi-donor consensus summary")
    p.add_argument("--no-summary", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    exps = EXPERIMENTS
    if args.experiments:
        want = set(args.experiments)
        exps = [
            e for e in EXPERIMENTS
            if e.get("tag") in want
            or f"{e['dataset']}::{e['model']}::{e['config_name']}" in want
        ]
    report = run(
        args.out, cache=args.aeon_cache, seeds=tuple(args.seeds),
        ks=tuple(args.ks), max_cases=args.max_cases,
        experiments=exps, report_name=args.report_name,
        resume=not args.no_resume,
    )
    if not args.no_summary:
        write_summary(report, args.out, args.summary_title)
    print(json.dumps({
        "wall_seconds": round(report["wall_seconds"], 1),
        "n_rows": len(report["rows"]),
        "pooled": {
            m: {
                "issued": s["issued_count"],
                "raw": s["raw_flip_count"],
                "L3": s["L3plus_count"],
                "L4": s["L4plus_count"],
                "L5": s["L5plus_count"],
                "transport_issued": s["gate_pass_rates_issued"].get("transport_pass"),
                "mean_calls": round(s["mean_model_calls"], 1),
                "max_calls": s["cost"]["max_model_calls"],
                "mean_s": round(s["mean_seconds_per_card"], 3),
            }
            for m, s in report["pooled_summary"].items()
        },
        "validation": report["validation_k2_binary_vs_archived"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
