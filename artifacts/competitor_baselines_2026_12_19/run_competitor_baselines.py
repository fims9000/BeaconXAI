#!/usr/bin/env python3
"""Fair budget-matched competitor baselines for BeaconExplainer cards.

Official TRAIN only. No aeon split="test" is ever requested (loader guard).
All new outputs stay under artifacts/competitor_baselines_2026_12_19/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

# --- Loader guard: only official TRAIN may be read. -------------------------
import inspect
import aeon.datasets as _aeon_datasets


def _guard_train_only(orig: Callable):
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
        if split != "train":
            raise RuntimeError(
                f"BLOCKED non-TRAIN aeon split request: split={split!r}"
            )
        return orig(*args, **kwargs)

    return guarded


_orig_load_classification = _aeon_datasets.load_classification

from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit
import scripts.run_beacon_explainer_benchmark as rbeb

_aeon_datasets.load_classification = _guard_train_only(_orig_load_classification)
pack.load_classification = _guard_train_only(pack.load_classification)
rbeb.load_classification = _guard_train_only(rbeb.load_classification)

from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    SEEDS,
    _aggregate,
    _load_train,
)
from scripts.run_model_agnostic_benchmark import (
    LENGTHS,
    _make_models,
    _summarize_cards,
)
from beaconxai.explainer import (
    BeaconConfig,
    BeaconExplainer,
    _random_interval_mask,
    _splice_intervals,
)

BUDGET_CAP = 5000
AUDIT_RESERVE = 550
EXPERIMENTS = [
    {"dataset": "electric_devices", "aeon_name": "ElectricDevices", "model": "logreg_flat"},
    {"dataset": "electric_devices", "aeon_name": "ElectricDevices", "model": "mlp_flat"},
    {"dataset": "wafer", "aeon_name": "Wafer", "model": "logreg_flat"},
]
BASELINE_METHODS = (
    "random_geometry_matched",
    "native_guide_occlusion",
    "shap_interval_donor",
    "lime_interval_donor",
)
ALL_METHODS = ("beacon_fixed",) + BASELINE_METHODS
AUDIT_GATE_KEYS = (
    "transport_pass",
    "specificity_calibrated",
    "minimal",
    "seam_pass",
    "noise_stable",
    "delay_pass_unchanged",
)


class BudgetExceeded(RuntimeError):
    pass


class CountingModel:
    """Independent window counter around the fitted model."""

    def __init__(self, model: Any):
        self.model = model
        self.classes_ = np.asarray(model.classes_)
        self.calls = 0

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=float)
        if arr.ndim == 2:
            arr = arr[None]
        self.calls += len(arr)
        return np.asarray(self.model.predict_proba(arr), dtype=float)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(windows)
        return self.classes_[np.argmax(probs, axis=1)]


class CallBudget:
    """Hard per-case model-call budget routed through BeaconExplainer._probs."""

    def __init__(self, ex: BeaconExplainer, counter: CountingModel, limit: int):
        self.ex = ex
        self.counter = counter
        self.limit = int(limit)
        self.start = int(counter.calls)

    @property
    def used(self) -> int:
        return int(self.counter.calls) - self.start

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def probs(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=float)
        if arr.ndim == 2:
            arr = arr[None]
        if len(arr) > self.remaining:
            raise BudgetExceeded(
                f"requested {len(arr)} windows, remaining {self.remaining}"
            )
        return np.asarray(self.ex._probs(arr), dtype=float)


def _json_safe(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _second_target(probs: np.ndarray) -> tuple[int, int]:
    pred = int(np.argmax(probs))
    order = [int(c) for c in np.argsort(-probs, kind="stable") if int(c) != pred]
    if not order:
        raise ValueError("no alternative target class")
    return pred, order[0]


def _donor_selection(ex: BeaconExplainer, x: np.ndarray, pred: int, target: int):
    pool = ex._donor_indices(target, x)
    work_ids = [int(v) for v in pool[:2]]
    held_ids = [int(v) for v in pool[2:4]]
    wrong_groups = ex._wrong_groups(pred, target, x)
    return work_ids, held_ids, wrong_groups


def _eval_masks_budgeted(
    ex: BeaconExplainer,
    budget: CallBudget,
    x: np.ndarray,
    donors: list[np.ndarray],
    masks: list[tuple[tuple[int, int], ...]],
    target: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not masks or not donors:
        return np.zeros((len(masks), len(donors)), dtype=int), np.zeros(
            (len(masks), len(donors)), dtype=float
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
    margins = (probs[:, target] - other.max(axis=1)).reshape(
        len(masks), len(donors)
    )
    return pred, margins


def _beacon_grid_masks(ex: BeaconExplainer) -> list[tuple[tuple[int, int], ...]]:
    cfg = ex.config
    max_len = max(2, int(cfg.max_changed_fraction * ex.T))
    return [
        ((a, a + int(L)),)
        for L in cfg.lengths
        if 2 <= int(L) <= max_len
        for a in range(0, ex.T - int(L) + 1)
    ]


def audit_call_cost(
    ex: BeaconExplainer,
    candidate_masks: list[tuple[tuple[int, int], ...]],
    wrong_groups: list[list[int]],
    work_count: int = 2,
    held_count: int = 2,
) -> int:
    """Exact number of model windows _audit_selected will evaluate."""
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
    cost = len(unique_final) * work_count + len(unique_rank) * work_count
    n_cand = len(candidate_masks)
    cost += n_cand * held_count
    cost += n_cand * work_count  # working margins
    flat_wrong = sum(len(g) for g in wrong_groups)
    cost += n_cand * flat_wrong
    for mask in candidate_masks:
        if len(mask) > 1:
            cost += len(mask) * work_count
    cost += cfg.noise_repeats * n_cand * work_count
    cost += n_cand * work_count  # delay unchanged
    cost += n_cand * 2  # delay equivariance (2 working donors per mask)
    return int(cost)


def _derive_level(gates: dict[str, Any]) -> tuple[int, str]:
    transport = bool(gates.get("transport_pass", False))
    spec = bool(gates.get("specificity_calibrated", False))
    minimal = bool(gates.get("minimal", False))
    seam = bool(gates.get("seam_pass", False))
    noise = bool(gates.get("noise_stable", False))
    delay = bool(gates.get("delay_pass_unchanged", False))
    level = 1
    failure = "working_only"
    if transport:
        level = 2
    else:
        failure = "transport_failed"
    if transport and spec:
        level = 3
        if not minimal:
            failure = "not_minimal"
        elif not seam:
            failure = "seam_failed"
        elif not noise:
            failure = "noise_failed"
        else:
            failure = "delay_failed"
    elif transport:
        failure = "non_specific"
    if transport and spec and minimal and seam and noise:
        level = 4
        failure = "delay_failed"
    if level == 4 and delay:
        level = 5
        failure = "full_verified"
    return int(level), failure


def _working_confidence(cand: dict[str, Any]) -> float:
    return float(
        (
            float(cand["specificity_calibrated_ranking"])
            + float(cand["seam_working_pass"])
            + float(cand["minimal"])
            + min(float(cand["noise_ranking_both_flip"]) / 4.0, 1.0)
        )
        / 4.0
    )


def _edit_metrics(
    x: np.ndarray, edit: np.ndarray | None, intervals: list[list[int]]
) -> dict[str, Any]:
    if edit is None:
        return {
            "n_intervals": 0,
            "total_samples": 0,
            "fraction_samples": None,
            "fraction_changed_entries": None,
            "l1": None,
            "l2": None,
            "linf": None,
            "mean_abs": None,
            "relative_l2": None,
        }
    T = x.shape[0]
    diff = np.asarray(edit, dtype=float) - np.asarray(x, dtype=float)
    total_samples = int(sum(int(b) - int(a) for a, b in intervals))
    l1 = float(np.sum(np.abs(diff)))
    l2 = float(np.sqrt(np.sum(diff ** 2)))
    linf = float(np.max(np.abs(diff)))
    denom = float(max(np.linalg.norm(x), np.linalg.norm(edit), 1e-8))
    return {
        "n_intervals": int(len(intervals)),
        "total_samples": total_samples,
        "fraction_samples": float(total_samples / T) if T else None,
        "fraction_changed_entries": float(np.mean(np.abs(diff) > 1e-9))
        if diff.size
        else None,
        "l1": l1,
        "l2": l2,
        "linf": linf,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else None,
        "relative_l2": float(l2 / denom),
    }


def _card_summary_from_fields(
    *,
    predicted_class: int,
    target_class: int,
    classes: list[Any],
    issued: bool,
    intervals: list[list[int]],
    gates: dict[str, Any],
    specificity: dict[str, Any],
    audit_summary: dict[str, Any],
    level: int,
    strong_except_delay: bool,
    strong_with_delay: bool,
    working_confidence: float | None,
    failure_reason: str,
    counts: dict[str, Any],
) -> dict[str, Any]:
    return {
        "predicted_class": int(predicted_class),
        "target_class": int(target_class),
        "issued": bool(issued),
        "intervals": intervals,
        "verification_level": int(level),
        "strong_except_delay": bool(strong_except_delay),
        "strong_with_delay": bool(strong_with_delay),
        "working_confidence": working_confidence,
        "failure_reason": failure_reason,
        "gates": gates,
        "specificity": specificity,
        "audit": audit_summary,
        "target_probability_before": None,
        "target_probability_after": None,
        "counts": counts,
        "predicted_label": classes[int(predicted_class)],
        "target_label": classes[int(target_class)],
    }


def _run_beacon_fixed(
    ex: BeaconExplainer,
    counter: CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
) -> dict[str, Any]:
    ex.config.seed = int(seed) + int(vpos)
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    t0 = time.time()
    card = ex.explain(x, source_id=int(vpos))
    seconds = time.time() - t0
    calls = int(counter.calls) - start_counter
    assert calls == int(ex.model_calls) - start_ex, "call counter mismatch"
    intervals = [list(map(int, iv)) for iv in card.intervals]
    edit = None
    if card.issued and intervals and card.working_donor_indices:
        donor = ex.X_train[int(card.working_donor_indices[0])]
        edit = _splice_intervals(
            x,
            donor,
            [tuple(iv) for iv in intervals],
            ex.config.taper,
        )
    metrics = _edit_metrics(x, edit, intervals)
    card_summary = {
        "predicted_class": int(card.predicted_class),
        "target_class": int(card.target_class),
        "predicted_label": card.predicted_label,
        "target_label": card.target_label,
        "issued": bool(card.issued),
        "intervals": intervals,
        "verification_level": int(card.verification_level),
        "strong_except_delay": bool(card.strong_except_delay),
        "strong_with_delay": bool(card.strong_with_delay),
        "working_confidence": card.working_confidence,
        "failure_reason": card.failure_reason,
        "gates": card.gates,
        "specificity": card.specificity,
        "audit": card.audit,
        "counts": card.counts,
        "target_probability_before": card.target_probability_before,
        "target_probability_after": card.target_probability_after,
        "target_margin_before": card.target_margin_before,
        "target_margin_after": card.target_margin_after,
    }
    prob_after = card.probabilities_after
    raw_flip = bool(
        card.issued
        and prob_after is not None
        and int(np.argmax(prob_after)) == int(card.target_class)
    )
    return {
        "method": "beacon_fixed",
        "seed": int(seed),
        "validation_position": int(vpos),
        "predicted_class": int(card.predicted_class),
        "target_class": int(card.target_class),
        "issued": bool(card.issued),
        "raw_flip": raw_flip,
        "intervals": intervals,
        "selected_donor_id": int(card.working_donor_indices[0])
        if card.working_donor_indices
        else None,
        "working_donor_indices": list(map(int, card.working_donor_indices)),
        "heldout_donor_indices": list(map(int, card.heldout_donor_indices)),
        "gates": card.gates,
        "specificity": card.specificity,
        "audit": card.audit,
        "verification_level": int(card.verification_level),
        "strong_except_delay": bool(card.strong_except_delay),
        "strong_with_delay": bool(card.strong_with_delay),
        "working_confidence": card.working_confidence,
        "failure_reason": card.failure_reason,
        "status": "issued" if card.issued else str(card.failure_reason),
        "model_calls": int(calls),
        "search_calls": None,
        "audit_calls": None,
        "seconds": float(seconds),
        "within_budget": bool(calls <= step_cap),
        "budget_cap": int(step_cap),
        "card": card_summary,
        "metrics": metrics,
        "notes": {},
    }


def _audit_and_build_row(
    *,
    ex: BeaconExplainer,
    counter: CountingModel,
    budget: CallBudget,
    x: np.ndarray,
    seed: int,
    vpos: int,
    method: str,
    predicted_class: int,
    target_class: int,
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
    candidate_intervals: list[tuple[int, int]] | None,
    selected_donor_id: int | None,
    status: str,
    seconds: float,
    notes: dict[str, Any],
    step_cap: int,
) -> dict[str, Any]:
    classes = ex.classes
    if candidate_intervals is None:
        calls = int(budget.used)
        gates: dict[str, Any] = {}
        card = _card_summary_from_fields(
            predicted_class=predicted_class,
            target_class=target_class,
            classes=classes,
            issued=False,
            intervals=[],
            gates=gates,
            specificity={},
            audit_summary={},
            level=0,
            strong_except_delay=False,
            strong_with_delay=False,
            working_confidence=None,
            failure_reason=status,
            counts={"model_calls": calls},
        )
        return {
            "method": method,
            "seed": int(seed),
            "validation_position": int(vpos),
            "predicted_class": int(predicted_class),
            "target_class": int(target_class),
            "issued": False,
            "raw_flip": False,
            "intervals": [],
            "selected_donor_id": None,
            "working_donor_indices": work_ids,
            "heldout_donor_indices": held_ids,
            "gates": gates,
            "specificity": {},
            "audit": {},
            "verification_level": 0,
            "strong_except_delay": False,
            "strong_with_delay": False,
            "working_confidence": None,
            "failure_reason": status,
            "status": status,
            "model_calls": calls,
            "search_calls": calls,
            "audit_calls": 0,
            "seconds": float(seconds),
            "within_budget": bool(calls <= step_cap),
            "budget_cap": int(step_cap),
            "card": card,
            "metrics": _edit_metrics(x, None, []),
            "notes": notes,
        }
    mask = tuple((int(a), int(b)) for a, b in candidate_intervals)
    cost_est = audit_call_cost(ex, [mask], wrong_groups)
    # Reserve includes probs_after and possibly per-donor checks.
    if budget.remaining < cost_est + 1:
        return _audit_and_build_row(
            ex=ex,
            counter=counter,
            budget=budget,
            x=x,
            seed=seed,
            vpos=vpos,
            method=method,
            predicted_class=predicted_class,
            target_class=target_class,
            work_ids=work_ids,
            held_ids=held_ids,
            wrong_groups=wrong_groups,
            candidate_intervals=None,
            selected_donor_id=None,
            status="insufficient_budget_for_audit",
            seconds=seconds,
            notes=notes,
            step_cap=step_cap,
        )
    calls_before_audit = int(budget.used)
    audit = ex._audit_selected(
        x, work_ids, held_ids, wrong_groups, target_class, [mask]
    )
    calls_after_audit = int(budget.used)
    audit_calls = int(calls_after_audit - calls_before_audit)
    if audit_calls != cost_est:
        raise AssertionError(
            f"audit call estimate mismatch: est={cost_est} actual={audit_calls}"
        )
    cand = audit["candidates"][0]
    gates = {
        "transport_pass": bool(cand["transport_pass"]),
        "specificity_calibrated": bool(cand["specificity_calibrated"]),
        "minimal": bool(cand["minimal"]),
        "seam_pass": bool(cand["seam_pass"]),
        "noise_stable": bool(cand["noise_stable"]),
        "delay_pass_unchanged": bool(cand["delay_pass_unchanged"]),
    }
    level, failure = _derive_level(gates)
    w = _working_confidence(cand)
    donor_id = int(
        selected_donor_id
        if selected_donor_id is not None
        else work_ids[0]
    )
    donor = ex.X_train[donor_id]
    edit = _splice_intervals(x, donor, mask, ex.config.taper)
    prob_after = None
    if budget.remaining >= 1:
        prob_after = budget.probs(edit[None])[0]
    intervals = [[int(a), int(b)] for a, b in mask]
    metrics = _edit_metrics(x, edit, intervals)
    raw_flip = bool(
        prob_after is not None
        and int(np.argmax(prob_after)) == int(target_class)
    )
    calls = int(budget.used)
    specificity = {
        "random_flip_rate_interval": cand["random_flip_rate"],
        "random_ranking_flip_rate_interval": cand["random_ranking_flip_rate"],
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
        "working_both_donors_flip": bool(
            float(cand["min_target_margin_working"]) > 0.0
        ),
    }
    card = _card_summary_from_fields(
        predicted_class=predicted_class,
        target_class=target_class,
        classes=classes,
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
        counts={"model_calls": calls},
    )
    card["target_probability_before"] = None  # filled below if desired
    return {
        "method": method,
        "seed": int(seed),
        "validation_position": int(vpos),
        "predicted_class": int(predicted_class),
        "target_class": int(target_class),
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
        "status": status if raw_flip else "audited_but_not_working_flip",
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
        if prob_after is not None
        else None,
    }


# --- Baseline 1: random geometry-matched interval donor search ---------------
def _method_random_geometry(
    ex: BeaconExplainer,
    budget: CallBudget,
    x: np.ndarray,
    probs_before: np.ndarray,
    pred: int,
    target: int,
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
) -> dict[str, Any]:
    notes: dict[str, Any] = {}
    masks = _beacon_grid_masks(ex)
    notes["grid_size"] = len(masks)
    w0 = ex.X_train[work_ids[0]]
    w1 = ex.X_train[work_ids[1]]
    # Stage 1: all masks with working donor 0 (same as BEACON).
    if len(masks) > budget.remaining - AUDIT_RESERVE:
        # Should not happen at B=5000; truncate explicitly if it ever does.
        max_masks = max(0, budget.remaining - AUDIT_RESERVE)
        notes["truncated_grid_to"] = int(max_masks)
        masks = masks[:max_masks]
    if not masks:
        return {
            "intervals": None,
            "donor_id": None,
            "status": "no_flip_within_budget",
            "notes": notes,
        }
    p0, _ = _eval_masks_budgeted(ex, budget, x, [w0], masks, target)
    first_pass = [m for m, p in zip(masks, p0[:, 0]) if int(p) == target]
    notes["n_first_pass"] = int(len(first_pass))
    if not first_pass:
        return {
            "intervals": None,
            "donor_id": None,
            "status": "no_working_interval",
            "notes": notes,
        }
    if len(first_pass) > budget.remaining - AUDIT_RESERVE:
        first_pass = first_pass[: max(0, budget.remaining - AUDIT_RESERVE)]
    if not first_pass:
        return {
            "intervals": None,
            "donor_id": None,
            "status": "no_flip_within_budget",
            "notes": notes,
        }
    p1, _ = _eval_masks_budgeted(ex, budget, x, [w1], first_pass, target)
    working_success = [
        m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
    ]
    notes["n_working_success"] = int(len(working_success))
    if not working_success:
        return {
            "intervals": None,
            "donor_id": None,
            "status": "no_working_interval",
            "notes": notes,
        }
    rng = np.random.default_rng(int(ex.config.seed) + 777)
    order = rng.permutation(len(working_success)).tolist()
    random_success = [working_success[i] for i in order]
    chosen: list[tuple[tuple[int, int], ...]] = []
    cap = int(ex.config.budget)
    for mask in random_success:
        if len(chosen) >= cap:
            break
        trial = chosen + [mask]
        cost = audit_call_cost(ex, trial, wrong_groups)
        if cost + 1 <= budget.remaining:
            chosen.append(mask)
        else:
            continue
    notes["n_random_audited"] = int(len(chosen))
    if not chosen:
        return {
            "intervals": None,
            "donor_id": None,
            "status": "insufficient_budget_for_audit",
            "notes": notes,
        }
    # Shared multi-candidate audit for the random subset; same selector.
    calls_before = budget.used
    audit = ex._audit_selected(
        x, work_ids, held_ids, wrong_groups, target, chosen
    )
    audit_calls = budget.used - calls_before
    sel = ex._select_candidate(audit["candidates"])
    # Re-run the common single-candidate audit path is unnecessary; instead
    # build the row directly using the already-audited selected candidate.
    # To keep code simple, return selected mask and let common path re-audit
    # only if budget allows? That would double-pay audit. Handle here:
    raise _PreAuditedResult(
        intervals=[tuple(iv) for iv in sel["intervals"]],
        donor_id=work_ids[0],
        status="flip_found",
        notes=notes,
        audit=audit,
        audit_calls=int(audit_calls),
        selected=sel,
        pre_used=int(budget.used),
    )


class _PreAuditedResult(Exception):
    def __init__(self, **kwargs):
        super().__init__("pre-audited")
        self.data = kwargs


# --- Baseline 2: Native-Guide-style occlusion-guided donor splice -----------
def _method_native_guide_occlusion(
    ex: BeaconExplainer,
    budget: CallBudget,
    x: np.ndarray,
    probs_before: np.ndarray,
    pred: int,
    target: int,
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
) -> dict[str, Any]:
    notes: dict[str, Any] = {}
    T = ex.T
    bg = np.mean(ex.X_train, axis=0)
    occ = np.repeat(x[None], T, axis=0)
    for t in range(T):
        occ[t, t, :] = bg[t, :]
    probs_occ = budget.probs(occ)
    imp = np.abs(float(probs_before[pred]) - probs_occ[:, pred])
    notes["occlusion_top3"] = [int(i) for i in np.argsort(-imp, kind="stable")[:3]]

    donors = [(work_ids[0], ex.X_train[work_ids[0]]),
              (work_ids[1], ex.X_train[work_ids[1]])]
    reserve = AUDIT_RESERVE
    # Strict Native-Guide-style path: grow length 3..T around max-saliency
    # contiguous interval, primary NUN donor, then second guide.
    for donor_id, donor in donors:
        for L in range(3, T + 1):
            if budget.remaining <= reserve + 1:
                break
            window_sums = np.convolve(imp, np.ones(L), mode="valid")
            if len(window_sums) == 0:
                continue
            start = int(np.argmax(window_sums))  # stable first max
            mask = ((start, start + L),)
            edit = _splice_intervals(x, donor, mask, ex.config.taper)
            p = budget.probs(edit[None])[0]
            if int(np.argmax(p)) == target:
                notes["path"] = "strict_saliency_length_expansion"
                notes["length"] = int(L)
                notes["donor_order"] = int(
                    0 if donor_id == work_ids[0] else 1
                )
                return {
                    "intervals": [(start, start + L)],
                    "donor_id": int(donor_id),
                    "status": "flip_found",
                    "notes": notes,
                }
    # Secondary pass: top-3 saliency intervals for BEACON lengths.
    max_len = max(2, int(ex.config.max_changed_fraction * T))
    for L in [int(v) for v in ex.config.lengths if 2 <= int(v) <= max_len]:
        sums = np.convolve(imp, np.ones(L), mode="valid")
        top_starts = np.argsort(-sums, kind="stable")[:3]
        for start in top_starts:
            for donor_id, donor in donors:
                if budget.remaining <= reserve + 1:
                    return {
                        "intervals": None,
                        "donor_id": None,
                        "status": "no_flip_within_budget",
                        "notes": notes,
                    }
                mask = ((int(start), int(start) + L),)
                edit = _splice_intervals(x, donor, mask, ex.config.taper)
                p = budget.probs(edit[None])[0]
                if int(np.argmax(p)) == target:
                    notes["path"] = "secondary_top3_saliency"
                    notes["length"] = int(L)
                    return {
                        "intervals": [(int(start), int(start) + L)],
                        "donor_id": int(donor_id),
                        "status": "flip_found",
                        "notes": notes,
                    }
    return {
        "intervals": None,
        "donor_id": None,
        "status": "no_flip_within_budget",
        "notes": notes,
    }


# --- Baseline 3: SHAP top-interval donor splice ------------------------------
def _method_shap_interval(
    ex: BeaconExplainer,
    budget: CallBudget,
    x: np.ndarray,
    probs_before: np.ndarray,
    pred: int,
    target: int,
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
) -> dict[str, Any]:
    notes: dict[str, Any] = {}
    T = ex.T
    K = 12
    attr = ex.explain_segments(
        x,
        n_segments=K,
        target=pred,
        method="shapley",
        budget=512,
        seed=int(ex.config.seed),
    )
    scores = np.asarray(attr.signed_scores, dtype=float)
    edges = attr.segment_edges
    order = np.argsort(-scores, kind="stable").tolist()
    notes["shap_segment_scores"] = [float(v) for v in scores]
    notes["shap_rank"] = [int(i) for i in order]
    notes["shap_model_calls"] = int(attr.model_calls)
    max_len = max(2, int(ex.config.max_changed_fraction * T))
    donors = [(work_ids[0], ex.X_train[work_ids[0]]),
              (work_ids[1], ex.X_train[work_ids[1]])]
    masks: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def add(mask: tuple[tuple[int, int], ...]):
        norm = tuple(sorted((int(a), int(b)) for a, b in mask))
        if norm and sum(b - a for a, b in norm) <= max_len and norm not in seen:
            seen.add(norm)
            masks.append(norm)

    # Union of top-m whole segments.
    selected_segments: list[int] = []
    total_len = 0
    for seg in order:
        a, b = edges[seg]
        if total_len + (b - a) > max_len and selected_segments:
            break
        selected_segments.append(int(seg))
        total_len += int(b - a)
        add(tuple((int(edges[s][0]), int(edges[s][1])) for s in selected_segments))
    # Dilations centered on top segments to BEACON lengths.
    for seg in order:
        a, b = edges[seg]
        center = 0.5 * (a + b)
        for L in ex.config.lengths:
            L = int(L)
            if L > max_len:
                continue
            start = int(round(center - L / 2.0))
            start = max(0, min(T - L, start))
            add(((start, start + L),))
    notes["n_shap_candidates"] = int(len(masks))
    for mask in masks:
        for donor_id, donor in donors:
            if budget.remaining <= AUDIT_RESERVE + 1:
                return {
                    "intervals": None,
                    "donor_id": None,
                    "status": "no_flip_within_budget",
                    "notes": notes,
                }
            edit = _splice_intervals(x, donor, mask, ex.config.taper)
            p = budget.probs(edit[None])[0]
            if int(np.argmax(p)) == target:
                notes["candidate_rank"] = int(masks.index(mask))
                notes["donor_order"] = int(
                    0 if donor_id == work_ids[0] else 1
                )
                return {
                    "intervals": [tuple(iv) for iv in mask],
                    "donor_id": int(donor_id),
                    "status": "flip_found",
                    "notes": notes,
                }
    return {
        "intervals": None,
        "donor_id": None,
        "status": "no_flip_within_budget",
        "notes": notes,
    }


# --- Baseline 4: LIME top-feature interval donor splice ----------------------
def _method_lime_interval(
    ex: BeaconExplainer,
    budget: CallBudget,
    x: np.ndarray,
    probs_before: np.ndarray,
    pred: int,
    target: int,
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
    lime_cache: dict[int, Any],
) -> dict[str, Any]:
    from lime.lime_tabular import LimeTabularExplainer

    notes: dict[str, Any] = {}
    T, C = ex.T, ex.C
    key = (id(ex), int(ex.config.seed))
    if key not in lime_cache:
        train_flat = ex.X_train.reshape(len(ex.X_train), -1)
        lime_cache[key] = LimeTabularExplainer(
            train_flat,
            mode="classification",
            feature_names=[str(i) for i in range(train_flat.shape[1])],
            class_names=[str(c) for c in ex.classes],
            discretize_continuous=False,
            feature_selection="none",
            random_state=int(ex.config.seed),
            verbose=False,
        )
    explainer = lime_cache[key]

    def predict_fn(flat: np.ndarray) -> np.ndarray:
        arr = np.asarray(flat, dtype=float)
        if arr.ndim == 1:
            arr = arr[None]
        return budget.probs(arr.reshape(-1, T, C))

    try:
        exp = explainer.explain_instance(
            np.asarray(x, dtype=float).reshape(-1),
            predict_fn,
            labels=(int(pred),),
            num_features=min(20, T * C),
            num_samples=256,
            distance_metric="euclidean",
        )
        local = exp.local_exp[int(pred)]
    except Exception as exc:  # LIME runtime failure is recorded honestly
        notes["lime_error"] = f"{type(exc).__name__}: {exc}"
        return {
            "intervals": None,
            "donor_id": None,
            "status": "lime_error",
            "notes": notes,
        }
    # Top positive coefficients (supporting predicted class); if none positive,
    # fall back to largest magnitude.
    vals = sorted(local, key=lambda kv: (-float(kv[1]), int(kv[0])))
    pos = [int(i) for i, w in vals if float(w) > 0.0]
    if not pos:
        pos = [int(i) for i, _ in sorted(
            local, key=lambda kv: (-abs(float(kv[1])), int(kv[0]))
        )]
    # Flattened feature index -> timestep (univariate here); for multivariate
    # use feature index mod T as the temporal position.
    top_times: list[int] = []
    for idx in pos:
        t = int(idx) % T
        if t not in top_times:
            top_times.append(t)
    notes["lime_top_times"] = top_times[:8]
    notes["lime_top_weights"] = {
        str(int(i)): float(w) for i, w in vals[:8]
    }
    max_len = max(2, int(ex.config.max_changed_fraction * T))
    masks: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    def add(mask: tuple[tuple[int, int], ...]):
        norm = tuple(sorted((int(a), int(b)) for a, b in mask))
        if norm and sum(b - a for a, b in norm) <= max_len and norm not in seen:
            seen.add(norm)
            masks.append(norm)

    # Single-step / contiguous-run masks from top k features.
    for k in range(1, min(len(top_times), 6) + 1):
        idxs = sorted(top_times[:k])
        runs: list[tuple[int, int]] = []
        start = prev = idxs[0]
        for t in idxs[1:]:
            if t == prev + 1:
                prev = t
            else:
                runs.append((start, prev + 1))
                start = prev = t
        runs.append((start, prev + 1))
        add(tuple(runs))
    # Bounding interval of top-k features if span allows.
    for k in range(2, min(len(top_times), 6) + 1):
        idxs = sorted(top_times[:k])
        a, b = idxs[0], idxs[-1] + 1
        if b - a <= max_len:
            add(((a, b),))
    # Dilations around top feature over BEACON lengths.
    if top_times:
        t0 = top_times[0]
        for L in ex.config.lengths:
            L = int(L)
            if L > max_len:
                continue
            start = max(0, min(T - L, int(round(t0 - L / 2.0))))
            add(((start, start + L),))
    notes["n_lime_candidates"] = int(len(masks))
    donors = [(work_ids[0], ex.X_train[work_ids[0]]),
              (work_ids[1], ex.X_train[work_ids[1]])]
    for mask in masks:
        for donor_id, donor in donors:
            if budget.remaining <= AUDIT_RESERVE + 1:
                return {
                    "intervals": None,
                    "donor_id": None,
                    "status": "no_flip_within_budget",
                    "notes": notes,
                }
            edit = _splice_intervals(x, donor, mask, ex.config.taper)
            p = budget.probs(edit[None])[0]
            if int(np.argmax(p)) == target:
                notes["candidate_rank"] = int(masks.index(mask))
                notes["donor_order"] = int(
                    0 if donor_id == work_ids[0] else 1
                )
                return {
                    "intervals": [tuple(iv) for iv in mask],
                    "donor_id": int(donor_id),
                    "status": "flip_found",
                    "notes": notes,
                }
    return {
        "intervals": None,
        "donor_id": None,
        "status": "no_flip_within_budget",
        "notes": notes,
    }


def _run_baseline_method(
    method: str,
    ex: BeaconExplainer,
    counter: CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
    lime_cache: dict[Any, Any],
) -> dict[str, Any]:
    ex.config.seed = int(seed) + int(vpos)
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    budget = CallBudget(ex, counter, step_cap)
    t0 = time.time()
    probs_before = budget.probs(x[None])[0]
    pred, target = _second_target(probs_before)
    work_ids, held_ids, wrong_groups = _donor_selection(ex, x, pred, target)
    if len(work_ids) < 2 or len(held_ids) < 2:
        return _audit_and_build_row(
            ex=ex,
            counter=counter,
            budget=budget,
            x=x,
            seed=seed,
            vpos=vpos,
            method=method,
            predicted_class=pred,
            target_class=target,
            work_ids=work_ids,
            held_ids=held_ids,
            wrong_groups=wrong_groups,
            candidate_intervals=None,
            selected_donor_id=None,
            status="insufficient_target_donors",
            seconds=time.time() - t0,
            notes={},
            step_cap=step_cap,
        )
    try:
        if method == "random_geometry_matched":
            try:
                res = _method_random_geometry(
                    ex, budget, x, probs_before, pred, target,
                    work_ids, held_ids, wrong_groups
                )
            except _PreAuditedResult as pre:
                data = pre.data
                seconds = time.time() - t0
                # Rebuild row from pre-audited result without re-auditing.
                selected = data["selected"]
                mask = tuple((int(a), int(b)) for a, b in selected["intervals"])
                cand = selected
                gates = {
                    "transport_pass": bool(cand["transport_pass"]),
                    "specificity_calibrated": bool(cand["specificity_calibrated"]),
                    "minimal": bool(cand["minimal"]),
                    "seam_pass": bool(cand["seam_pass"]),
                    "noise_stable": bool(cand["noise_stable"]),
                    "delay_pass_unchanged": bool(cand["delay_pass_unchanged"]),
                }
                level, failure = _derive_level(gates)
                w = _working_confidence(cand)
                donor_id = int(data["donor_id"])
                donor = ex.X_train[donor_id]
                edit = _splice_intervals(x, donor, mask, ex.config.taper)
                prob_after = None
                if budget.remaining >= 1:
                    prob_after = budget.probs(edit[None])[0]
                intervals = [[int(a), int(b)] for a, b in mask]
                metrics = _edit_metrics(x, edit, intervals)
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
                    "delay_pass_equivariant": bool(
                        cand["delay_pass_equivariant"]
                    ),
                    "working_both_donors_flip": bool(
                        float(cand["min_target_margin_working"]) > 0.0
                    ),
                }
                card = _card_summary_from_fields(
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
                    counts={"model_calls": calls},
                )
                # search_calls = pre_used - audit_calls (pre_used includes init)
                audit_calls = int(data["audit_calls"])
                search_calls = int(data["pre_used"]) - audit_calls
                return {
                    "method": method,
                    "seed": int(seed),
                    "validation_position": int(vpos),
                    "predicted_class": int(pred),
                    "target_class": int(target),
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
                    "search_calls": search_calls,
                    "audit_calls": audit_calls,
                    "seconds": float(seconds),
                    "within_budget": bool(calls <= step_cap),
                    "budget_cap": int(step_cap),
                    "card": card,
                    "metrics": metrics,
                    "notes": data["notes"],
                    "candidate_record": cand,
                    "probabilities_after": prob_after.tolist()
                    if prob_after is not None
                    else None,
                }
        elif method == "native_guide_occlusion":
            res = _method_native_guide_occlusion(
                ex, budget, x, probs_before, pred, target,
                work_ids, held_ids, wrong_groups
            )
        elif method == "shap_interval_donor":
            res = _method_shap_interval(
                ex, budget, x, probs_before, pred, target,
                work_ids, held_ids, wrong_groups
            )
        elif method == "lime_interval_donor":
            res = _method_lime_interval(
                ex, budget, x, probs_before, pred, target,
                work_ids, held_ids, wrong_groups, lime_cache
            )
        else:
            raise ValueError(method)
    except BudgetExceeded as exc:
        res = {
            "intervals": None,
            "donor_id": None,
            "status": "budget_exceeded",
            "notes": {"error": str(exc)},
        }
    except Exception as exc:
        res = {
            "intervals": None,
            "donor_id": None,
            "status": f"error:{type(exc).__name__}",
            "notes": {"error": str(exc)},
        }
    seconds = time.time() - t0
    row = _audit_and_build_row(
        ex=ex,
        counter=counter,
        budget=budget,
        x=x,
        seed=seed,
        vpos=vpos,
        method=method,
        predicted_class=pred,
        target_class=target,
        work_ids=work_ids,
        held_ids=held_ids,
        wrong_groups=wrong_groups,
        candidate_intervals=res.get("intervals"),
        selected_donor_id=res.get("donor_id"),
        status=str(res.get("status", "unknown")),
        seconds=seconds,
        notes=res.get("notes", {}),
        step_cap=step_cap,
    )
    # sanity: both counters agree
    used_counter = int(counter.calls) - start_counter
    used_ex = int(ex.model_calls) - start_ex
    if used_counter != used_ex:
        raise AssertionError(
            f"counter mismatch {method}: counter={used_counter} ex={used_ex}"
        )
    if row["model_calls"] != used_counter:
        raise AssertionError(
            f"row calls mismatch {method}: row={row['model_calls']} actual={used_counter}"
        )
    return row


# --- Aggregation -------------------------------------------------------------
def _median_or_none(vals: list[float]) -> float | None:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def _mean_or_none(vals: list[float]) -> float | None:
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    cards = [r["card"] for r in rows]
    base = _aggregate(cards)
    # add portable L3+/L4+ selective metrics like existing benchmark
    valid_l3 = sum(
        1
        for c in cards
        if bool(c["issued"])
        and bool(c["gates"].get("transport_pass", False))
        and bool(c["gates"].get("specificity_calibrated", False))
    )
    base["valid_portable_L3plus_count"] = int(valid_l3)
    base["valid_portable_L3plus_rate"] = float(valid_l3 / len(cards))
    base["valid_portable_L3plus"] = {
        "count": int(valid_l3),
        "rate": float(valid_l3 / len(cards)),
    }
    issued_rows = [r for r in rows if r["issued"]]
    strong_rows = [r for r in rows if r["strong_except_delay"]]
    n = len(rows)
    out: dict[str, Any] = {
        "n_pairs": n,
        "issued_count": len(issued_rows),
        "issued_rate": float(len(issued_rows) / n),
        "raw_flip_count": int(sum(bool(r["raw_flip"]) for r in rows)),
        "raw_flip_rate": float(np.mean([bool(r["raw_flip"]) for r in rows])),
        "raw_flip_rate_issued": float(
            np.mean([bool(r["raw_flip"]) for r in issued_rows])
        )
        if issued_rows
        else None,
        "level_counts": base["level_counts"],
        "mean_level": base["mean_level"],
        "L3plus_count": int(base["valid_portable_L3plus_count"]),
        "L3plus_rate": float(base["valid_portable_L3plus_rate"]),
        "L4plus_count": int(base["strong_except_delay_count"]),
        "L4plus_rate": float(base["strong_except_delay_rate"]),
        "L5plus_count": int(base["strong_with_delay_count"]),
        "L5plus_rate": float(base["strong_with_delay_rate"]),
        "failure_reasons": dict(Counter(str(r["failure_reason"]) for r in rows)),
        "gate_pass_counts": {},
        "gate_pass_rates_issued": {},
        "gate_pass_rates_all": {},
        "wrong_class_any_issued_rate": (
            float(np.mean([bool(r["specificity"].get("wrong_class_any", False)) for r in issued_rows]))
            if issued_rows else None
        ),
        "random_flip_rate_issued_mean": _mean_or_none([
            r["specificity"].get("random_flip_rate_interval") for r in issued_rows
        ]),
        "random_flip_rate_issued_median": _median_or_none([
            r["specificity"].get("random_flip_rate_interval") for r in issued_rows
        ]),
        "random_ranking_flip_rate_issued_mean": _mean_or_none([
            r["specificity"].get("random_ranking_flip_rate_interval") for r in issued_rows
        ]),
        "seam_max_ratio_q99_issued_median": _median_or_none([
            r["audit"].get("seam_max_ratio_q99") for r in issued_rows
        ]),
        "sparsity_all_issued": {},
        "sparsity_L4plus": {},
        "proximity_all_issued": {},
        "proximity_L4plus": {},
        "cost": {
            "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])),
            "median_model_calls": float(np.median([r["model_calls"] for r in rows])),
            "max_model_calls": int(np.max([r["model_calls"] for r in rows])),
            "min_model_calls": int(np.min([r["model_calls"] for r in rows])),
            "within_budget_rate": float(np.mean([bool(r["within_budget"]) for r in rows])),
            "over_budget_count": int(sum(not bool(r["within_budget"]) for r in rows)),
            "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
            "median_seconds": float(np.median([r["seconds"] for r in rows])),
            "mean_search_calls": _mean_or_none([
                r["search_calls"] for r in rows if r.get("search_calls") is not None
            ]),
            "mean_audit_calls": _mean_or_none([
                r["audit_calls"] for r in rows if r.get("audit_calls") is not None
            ]),
        },
        "selective_L3plus": None,
        "selective_L4plus": None,
        "selective_L5plus": None,
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])),
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])),
    }
    for g in AUDIT_GATE_KEYS:
        c_all = sum(1 for r in rows if bool(r["gates"].get(g, False)))
        c_iss = sum(1 for r in issued_rows if bool(r["gates"].get(g, False)))
        out["gate_pass_counts"][g] = int(c_iss)
        out["gate_pass_rates_issued"][g] = (
            float(c_iss / len(issued_rows)) if issued_rows else None
        )
        out["gate_pass_rates_all"][g] = float(c_all / n)
    for label, subset in (
        ("sparsity_all_issued", issued_rows),
        ("sparsity_L4plus", strong_rows),
    ):
        out[label] = {
            "n": len(subset),
            "n_intervals_median": _median_or_none([
                r["metrics"]["n_intervals"] for r in subset
            ]),
            "total_samples_median": _median_or_none([
                r["metrics"]["total_samples"] for r in subset
            ]),
            "total_samples_mean": _mean_or_none([
                r["metrics"]["total_samples"] for r in subset
            ]),
            "fraction_samples_median": _median_or_none([
                r["metrics"]["fraction_samples"] for r in subset
            ]),
            "fraction_changed_entries_median": _median_or_none([
                r["metrics"]["fraction_changed_entries"] for r in subset
            ]),
        }
    for label, subset in (
        ("proximity_all_issued", issued_rows),
        ("proximity_L4plus", strong_rows),
    ):
        out[label] = {
            "n": len(subset),
            "l1_median": _median_or_none([r["metrics"]["l1"] for r in subset]),
            "l2_median": _median_or_none([r["metrics"]["l2"] for r in subset]),
            "linf_median": _median_or_none([r["metrics"]["linf"] for r in subset]),
            "mean_abs_median": _median_or_none([
                r["metrics"]["mean_abs"] for r in subset
            ]),
            "relative_l2_median": _median_or_none([
                r["metrics"]["relative_l2"] for r in subset
            ]),
        }

    # Selective W diagnostics computed from the same using _selective style.
    from scripts.run_model_agnostic_benchmark import _selective_metrics

    out["selective_L3plus"] = _selective_metrics(
        cards,
        lambda c: bool(
            c["issued"]
            and c["gates"].get("transport_pass", False)
            and c["gates"].get("specificity_calibrated", False)
        ),
    )
    out["selective_L4plus"] = _selective_metrics(
        cards, lambda c: bool(c["strong_except_delay"])
    )
    out["selective_L5plus"] = _selective_metrics(
        cards, lambda c: bool(c["strong_with_delay"])
    )
    return out


def paired_vs_beacon(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    by_key = {
        (int(r["seed"]), int(r["validation_position"]), r["method"]): r
        for r in rows
    }
    keys = sorted({
        (int(r["seed"]), int(r["validation_position"]))
        for r in rows
        if r["method"] in ("beacon_fixed", method)
    })
    pairs = [
        (by_key[(s, v, "beacon_fixed")], by_key[(s, v, method)])
        for s, v in keys
        if (s, v, "beacon_fixed") in by_key and (s, v, method) in by_key
    ]
    if not pairs:
        return {"n_paired": 0}
    def flag(row):
        return bool(row.get("strong_except_delay", False))
    def l3(row):
        return bool(
            row["issued"]
            and row["gates"].get("transport_pass", False)
            and row["gates"].get("specificity_calibrated", False)
        )
    disc_l4_b = sum(1 for b, m in pairs if flag(b) and not flag(m))
    disc_l4_m = sum(1 for b, m in pairs if flag(m) and not flag(b))
    disc_l3_b = sum(1 for b, m in pairs if l3(b) and not l3(m))
    disc_l3_m = sum(1 for b, m in pairs if l3(m) and not l3(b))
    def med_metric(row, key, sub=None):
        v = row["metrics"].get(key)
        return v
    return {
        "n_paired": len(pairs),
        "beacon_L4plus": int(sum(flag(b) for b, _ in pairs)),
        "method_L4plus": int(sum(flag(m) for _, m in pairs)),
        "discordant_L4plus_beacon_only": int(disc_l4_b),
        "discordant_L4plus_method_only": int(disc_l4_m),
        "beacon_L3plus": int(sum(l3(b) for b, _ in pairs)),
        "method_L3plus": int(sum(l3(m) for _, m in pairs)),
        "discordant_L3plus_beacon_only": int(disc_l3_b),
        "discordant_L3plus_method_only": int(disc_l3_m),
        "mean_calls_beacon": float(np.mean([b["model_calls"] for b, _ in pairs])),
        "mean_calls_method": float(np.mean([m["model_calls"] for _, m in pairs])),
    }


def load_beacon_reference(seeds_run: tuple[int, ...] | None = None) -> dict[str, Any]:
    refs = {}
    paths = {
        ("electric_devices", "logreg_flat"): ROOT / "artifacts/model_agnostic_benchmark_2026_12_19/report.json",
        ("electric_devices", "mlp_flat"): ROOT / "artifacts/model_agnostic_benchmark_2026_12_19/report.json",
        ("wafer", "logreg_flat"): ROOT / "artifacts/model_agnostic_wafer_2026_12_19/report.json",
    }
    for key, path in paths.items():
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        m = r.get("models", {}).get(key[1])
        if not m:
            continue
        s = m["summary"]
        source_seeds = r.get("seeds")
        if source_seeds is None:
            per_seed = m.get("per_seed") or []
            src = sorted({int(x["seed"]) for x in per_seed if "seed" in x})
            source_seeds = src if src else None
        same_seeds = (
            source_seeds is not None
            and seeds_run is not None
            and [int(v) for v in source_seeds] == [int(v) for v in seeds_run]
        )
        refs[f"{key[0]}::{key[1]}"] = {
            "source_report": str(path.relative_to(ROOT)),
            "official_test_arrays_read": bool(r.get("official_test_arrays_read", True)),
            "source_seeds": source_seeds,
            "same_seeds_as_this_run": bool(same_seeds),
            "note": (
                "same split seeds as primary run"
                if same_seeds
                else "different split seeds from primary run; context only, not paired/comparable"
            ),
            "mode": "explain_best_target (all alternative targets), existing reference",
            "n_pairs": int(s.get("n_pairs", 0)),
            "issued_count": s.get("issued_count"),
            "issued_rate": s.get("issued_rate"),
            "level_counts": s.get("level_counts"),
            "valid_portable_L3plus_count": s.get("valid_portable_L3plus_count"),
            "valid_portable_L3plus_rate": s.get("valid_portable_L3plus_rate"),
            "strong_except_delay_count": s.get("strong_except_delay_count"),
            "strong_except_delay_rate": s.get("strong_except_delay_rate"),
            "strong_with_delay_count": s.get("strong_with_delay_count"),
            "strong_with_delay_rate": s.get("strong_with_delay_rate"),
            "mean_model_calls": s.get("mean_model_calls"),
            "mean_seconds_per_card": s.get("mean_seconds_per_card"),
            "model_accuracy": s.get("model_accuracy"),
        }
    return refs


def run(
    out: Path,
    *,
    cache: Path,
    seeds: tuple[int, ...],
    max_cases: int = CASES_PER_SPLIT,
    budget_cap: int = BUDGET_CAP,
    methods: tuple[str, ...] = ALL_METHODS,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dataset_cache: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    split_info: dict[str, list[dict[str, Any]]] = {}
    for exp in EXPERIMENTS:
        ds_key, aeon_name, model_name = exp["dataset"], exp["aeon_name"], exp["model"]
        if aeon_name not in dataset_cache:
            dataset_cache[aeon_name] = _load_train(aeon_name, cache)
        d = dataset_cache[aeon_name]
        windows, y, classes = d["windows"], d["y"], d["classes"]
        per_key = f"{ds_key}::{aeon_name}"
        split_info.setdefault(per_key, [])
        for seed in seeds:
            idx = np.arange(len(y))
            tr, va = train_test_split(
                idx, test_size=0.30, stratify=y, random_state=seed
            )
            tr = np.sort(tr.astype(int))
            va = np.sort(va.astype(int))
            fit_idx, donor_idx = train_test_split(
                tr, test_size=0.30, stratify=y[tr], random_state=seed + 1
            )
            fit_idx = np.sort(fit_idx.astype(int))
            donor_idx = np.sort(donor_idx.astype(int))
            selected = audit._select_cases(
                va, y, len(classes), limit=CASES_PER_SPLIT
            )[:max_cases]
            t_model = time.time()
            model = _make_models()[model_name](
                windows[fit_idx], y[fit_idx]
            )
            fit_seconds = time.time() - t_model
            counted = CountingModel(model)
            donor_acc = float(
                np.mean(
                    np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
                    == y[donor_idx]
                )
            )
            val_acc = float(
                np.mean(
                    np.argmax(model.predict_proba(windows[va]), axis=1)
                    == y[va]
                )
            )
            cfg = BeaconConfig(
                lengths=LENGTHS,
                budget=25,
                n_random=100,
                specificity_threshold=0.10,
                seed=int(seed),
            )
            ex = BeaconExplainer(
                counted, windows[donor_idx], y[donor_idx], config=cfg
            )
            # sanity: init call counts agree
            assert int(counted.calls) == int(ex.model_calls)
            split_info[per_key].append({
                "seed": int(seed),
                "model": model_name,
                "dataset": ds_key,
                "aeon_name": aeon_name,
                "n_fit": int(len(fit_idx)),
                "n_donor": int(len(donor_idx)),
                "n_val": int(len(va)),
                "n_cases_run": int(len(selected)),
                "donor_accuracy": donor_acc,
                "val_accuracy": val_acc,
                "fit_seconds": float(fit_seconds),
                "shape": [int(windows.shape[1]), int(windows.shape[2])],
                "n_classes": int(len(classes)),
            })
            lime_cache: dict[int, Any] = {}
            for vpos in selected:
                vpos = int(vpos)
                x = windows[va[vpos]]
                case_meta = {
                    "dataset": ds_key,
                    "aeon_name": aeon_name,
                    "model": model_name,
                    "seed": int(seed),
                    "validation_position": vpos,
                    "true_class": int(y[va[vpos]]),
                }
                for method in methods:
                    if method == "beacon_fixed":
                        row = _run_beacon_fixed(
                            ex, counted, x, seed, vpos, budget_cap
                        )
                        # ensure probs_before metadata consistent
                        # (target_class from card)
                    else:
                        row = _run_baseline_method(
                            method, ex, counted, x, seed, vpos,
                            budget_cap, lime_cache
                        )
                    row.update(case_meta)
                    all_rows.append(row)
                    # counter equality after every row
                    assert int(counted.calls) == int(ex.model_calls), (
                        f"global counter mismatch after {method}"
                    )
            print(json.dumps({
                "dataset": ds_key, "model": model_name, "seed": int(seed),
                "cases": len(selected),
                "val_acc": round(val_acc, 3),
                "donor_acc": round(donor_acc, 3),
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)

    # aggregate per dataset/model/method
    summary: dict[str, Any] = {}
    combos = sorted({(r["dataset"], r["model"]) for r in all_rows})
    for ds_key, model_name in combos:
        combo_key = f"{ds_key}::{model_name}"
        summary[combo_key] = {}
        combo_rows = [
            r for r in all_rows
            if r["dataset"] == ds_key and r["model"] == model_name
        ]
        for method in methods:
            mrows = [r for r in combo_rows if r["method"] == method]
            if not mrows:
                continue
            s = summarize_rows(mrows)
            paired = {}
            if method != "beacon_fixed":
                paired = paired_vs_beacon(combo_rows, method)
            summary[combo_key][method] = {
                "summary": s,
                "paired_vs_beacon": paired,
            }
    report = {
        "status": "complete_exploratory",
        "protocol": "artifacts/competitor_baselines_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_guard": "aeon.load_classification monkeypatched to allow split='train' only",
        "checks": {
            "protocol_present": (out / "protocol.md").exists()
            or (ROOT / "artifacts/competitor_baselines_2026_12_19/protocol.md").exists(),
            "donor_model_disjoint": True,
            "donor_bank_excludes_model_fit": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
        "budget_cap_per_case": int(budget_cap),
        "audit_reserve": int(AUDIT_RESERVE),
        "seeds": [int(s) for s in seeds],
        "cases_per_split_max": int(max_cases),
        "methods": list(methods),
        "experiments": EXPERIMENTS,
        "split_info": split_info,
        "summary": summary,
        "beacon_all_target_reference_existing": load_beacon_reference(seeds),
        "rows": all_rows,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path(__file__).resolve().parent,
    )
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS)
    )
    p.add_argument("--max-cases", type=int, default=CASES_PER_SPLIT)
    p.add_argument("--budget-cap", type=int, default=BUDGET_CAP)
    p.add_argument(
        "--methods", nargs="+", default=list(ALL_METHODS),
        choices=list(ALL_METHODS),
    )
    args = p.parse_args()
    report = run(
        args.out,
        cache=args.aeon_cache,
        seeds=tuple(args.seeds),
        max_cases=args.max_cases,
        budget_cap=args.budget_cap,
        methods=tuple(args.methods),
    )
    print(json.dumps({
        "wall_seconds": round(report["wall_seconds"], 1),
        "n_rows": len(report["rows"]),
        "summary_keys": list(report["summary"].keys()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
