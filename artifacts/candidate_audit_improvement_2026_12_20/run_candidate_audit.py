#!/usr/bin/env python3
"""Candidate-audit improvement experiments on official TRAIN only.

Reuses the frozen diverse_audit/competitor_baselines harness, models, splits,
gates, selector and 5000-window budget. Adds deterministic working-only
candidate-audit policies under artifacts/candidate_audit_improvement_2026_12_20/.

No existing repository file is modified. No aeon split other than "train" is
requested (rcb loader guard active).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.model_selection import train_test_split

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


diverse = _load_module(
    "run_diverse_audit_ref",
    ROOT / "artifacts" / "diverse_audit_2026_12_19" / "run_diverse_audit.py",
)
rcb = diverse.rcb
audit = diverse.audit

from beaconxai.explainer import (  # noqa: E402
    BeaconConfig,
    BeaconExplainer,
    _splice_intervals,
)

BUDGET_CAP = diverse.BUDGET_CAP
EXPERIMENTS = diverse.EXPERIMENTS
SEEDS = diverse.SEEDS
CASES_PER_SPLIT = diverse.CASES_PER_SPLIT
LENGTHS = diverse.LENGTHS

CONTROL_POLICIES = ("margin_top25", "random_matched")
REFERENCE_POLICIES = ("margin_top25", "random_matched", "length_balanced")
NEW_POLICIES = (
    "short_weighted_invsqrt",
    "short_weighted_inv",
    "margin_length_penalty_half",
    "pos_diverse_balanced",
    "targetprob_balanced",
    "stable_balanced",
    "stable_blend_balanced",
    "stable_short_invsqrt",
)
ALL_POLICIES = REFERENCE_POLICIES + NEW_POLICIES

# Fixed a priori policy constants (protocol.md).
POSITION_BINS = 4
STABILITY_POOL_PER_LENGTH = 8
STABILITY_MAX_EXTRA_DONORS = 2
STABILITY_CALL_BUFFER = 128
WEIGHT_EXPONENT = {
    "short_weighted_invsqrt": 0.5,
    "short_weighted_inv": 1.0,
    "stable_short_invsqrt": 0.5,
}


# --- Shared evaluation/budget helpers --------------------------------------
def _eval_masks_budgeted_full(
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    donors: list[np.ndarray],
    masks: list[tuple[tuple[int, int], ...]],
    target: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact same calls/order as rcb._eval_masks_budgeted, also returns p(target)."""
    if not masks or not donors:
        z = np.zeros((len(masks), len(donors)), dtype=float)
        return (
            np.zeros((len(masks), len(donors)), dtype=int),
            z,
            z,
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
    tprobs = probs[:, target].reshape(len(masks), len(donors))
    return pred, margins, tprobs


def _valid_lengths(ex: BeaconExplainer) -> list[int]:
    cfg = ex.config
    max_len = max(2, int(cfg.max_changed_fraction * ex.T))
    return [int(L) for L in cfg.lengths if 2 <= int(L) <= max_len]


def _groups_by_length(
    working_success: list[tuple[tuple[int, int], ...]],
) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for i, mask in enumerate(working_success):
        L = int(mask[0][1] - mask[0][0])
        groups.setdefault(L, []).append(i)
    return groups


def _sorted_by_key(indices: list[int], key: Callable[[int], Any]) -> list[int]:
    return sorted(indices, key=key)


def _margin_sort(indices: list[int], min_margin: np.ndarray) -> list[int]:
    return sorted(indices, key=lambda i: (-float(min_margin[i]), int(i)))


def _equal_length_order(
    sorted_groups: dict[int, list[int]],
    valid_lengths: list[int],
) -> list[int]:
    ordered_groups = [
        sorted_groups[L]
        for L in valid_lengths
        if L in sorted_groups and sorted_groups[L]
    ]
    return diverse._rr_lists(ordered_groups)


def _weighted_quotas(
    present: list[int],
    weight_fn: Callable[[int], float],
    total: int,
    capacities: dict[int, int],
) -> dict[int, int]:
    if not present:
        return {}
    weights = {L: float(weight_fn(L)) for L in present}
    sumw = float(sum(weights.values()))
    raw = {L: float(total) * weights[L] / sumw for L in present}
    q = {L: min(int(np.floor(raw[L])), int(capacities[L])) for L in present}
    remaining = int(total) - int(sum(q.values()))
    while remaining > 0:
        cands = [L for L in present if q[L] < capacities[L]]
        if not cands:
            break
        cands.sort(
            key=lambda L: (
                -(raw[L] - float(q[L])),
                -weights[L],
                int(L),
            )
        )
        q[cands[0]] += 1
        remaining -= 1
    return q


def _weighted_length_order(
    sorted_groups: dict[int, list[int]],
    valid_lengths: list[int],
    weight_fn: Callable[[int], float],
    total: int = 25,
) -> tuple[list[int], dict[int, int]]:
    present = [
        L for L in valid_lengths
        if L in sorted_groups and sorted_groups[L]
    ]
    capacities = {L: len(sorted_groups[L]) for L in present}
    q = _weighted_quotas(present, weight_fn, total, capacities)
    ptr = {L: 0 for L in present}
    order: list[int] = []
    maxq = max(q.values()) if q else 0
    for r in range(maxq):
        for L in present:
            if r < q[L]:
                order.append(sorted_groups[L][ptr[L]])
                ptr[L] += 1
    while True:
        progressed = False
        for L in present:
            if ptr[L] < len(sorted_groups[L]):
                order.append(sorted_groups[L][ptr[L]])
                ptr[L] += 1
                progressed = True
        if not progressed:
            break
    total_n = sum(len(g) for g in sorted_groups.values())
    if len(order) != total_n or len(set(order)) != total_n:
        raise AssertionError("weighted order must be a full permutation")
    return order, q


def _length_weights(ex: BeaconExplainer, exponent: float):
    valid = _valid_lengths(ex)
    min_len = float(min(valid)) if valid else 1.0

    def w(L: int) -> float:
        return (min_len / float(L)) ** float(exponent)

    return w


def _simulate_chosen(
    order: list[int],
    working_success: list[tuple[tuple[int, int], ...]],
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    wrong_groups: list[list[int]],
) -> tuple[list[int], int]:
    cap = int(ex.config.budget)
    chosen_idx: list[int] = []
    chosen_masks: list[tuple[tuple[int, int], ...]] = []
    for idx in order:
        if len(chosen_idx) >= cap:
            break
        mask = working_success[idx]
        trial = chosen_masks + [mask]
        cost = rcb.audit_call_cost(ex, trial, wrong_groups)
        if cost + 1 <= budget.remaining:
            chosen_masks.append(mask)
            chosen_idx.append(int(idx))
    cost = (
        rcb.audit_call_cost(ex, chosen_masks, wrong_groups)
        if chosen_masks else 0
    )
    return chosen_idx, int(cost)


def _order_from_groups_weighted(
    sorted_groups: dict[int, list[int]],
    valid_lengths: list[int],
    weight_fn: Callable[[int], float],
    total: int = 25,
) -> tuple[list[int], dict[int, int]]:
    return _weighted_length_order(sorted_groups, valid_lengths, weight_fn, total)


# --- Working-only extra-donor stability prefilter --------------------------
def _stability_order(
    policy: str,
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    target: int,
    pool: list[int],
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
    working_success: list[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
    notes: dict[str, Any],
) -> list[int]:
    valid = _valid_lengths(ex)
    groups = _groups_by_length(working_success)
    sorted_margin_groups = {
        L: _margin_sort(groups[L], min_margin) for L in groups
    }
    present = [L for L in valid if L in sorted_margin_groups]

    allocation_kind = (
        "weighted" if policy == "stable_short_invsqrt" else "equal"
    )
    if allocation_kind == "weighted":
        weights = _length_weights(ex, WEIGHT_EXPONENT[policy])
        base_order, base_quotas = _weighted_length_order(
            sorted_margin_groups, valid, weights
        )
        notes["length_quotas"] = {
            str(k): int(v) for k, v in sorted(base_quotas.items())
        }
    else:
        base_order = _equal_length_order(sorted_margin_groups, valid)
        notes["length_quotas"] = None

    if len(working_success) <= int(ex.config.budget):
        notes["stability_prefilter"] = "skipped_all_candidates_selected"
        return base_order

    work_held = set(int(v) for v in list(work_ids) + list(held_ids))
    extra_ids = [
        int(v) for v in pool[4:4 + STABILITY_MAX_EXTRA_DONORS]
        if int(v) not in work_held
    ]
    notes["extra_donor_ids"] = [int(v) for v in extra_ids]
    notes["n_extra_donors"] = int(len(extra_ids))
    if not extra_ids:
        notes["stability_prefilter"] = "skipped_no_extra_donors"
        return base_order

    base_chosen_idx, base_cost = _simulate_chosen(
        base_order, working_success, ex, budget, wrong_groups
    )
    notes["stability_base_audit_cost"] = int(base_cost)
    notes["stability_base_n_chosen"] = int(len(base_chosen_idx))
    if not base_chosen_idx:
        notes["stability_prefilter"] = "skipped_no_base_choice"
        return base_order

    # Safe budget for extra working-donor prefilter calls.
    safe_extra = int(
        budget.remaining - (base_cost + 1 + STABILITY_CALL_BUFFER)
    )
    notes["stability_safe_extra_calls"] = int(safe_extra)
    n_ex = len(extra_ids)
    min_nodes = len(base_chosen_idx)
    if safe_extra < n_ex * min_nodes:
        notes["stability_prefilter"] = "skipped_budget"
        return base_order

    q_eff: dict[int, int] = {L: 0 for L in present}
    for idx in base_chosen_idx:
        L = int(
            working_success[idx][0][1] - working_success[idx][0][0]
        )
        q_eff[L] = q_eff.get(L, 0) + 1
    desired_k: dict[int, int] = {}
    for L in present:
        desired_k[L] = min(
            len(sorted_margin_groups[L]),
            max(int(q_eff.get(L, 0)), STABILITY_POOL_PER_LENGTH),
        )
    desired_nodes = int(sum(desired_k.values()))
    if n_ex * desired_nodes <= safe_extra:
        k_per_length = dict(desired_k)
        allocated_mode = "full_desired"
    else:
        max_nodes = int(safe_extra // n_ex)
        k_per_length = {
            L: min(
                len(sorted_margin_groups[L]), int(q_eff.get(L, 0))
            )
            for L in present
        }
        base_nodes = int(sum(k_per_length.values()))
        remaining_nodes = max_nodes - base_nodes
        if remaining_nodes <= 0:
            notes["stability_prefilter"] = "skipped_budget_no_swap_room"
            return base_order
        while remaining_nodes > 0:
            progressed = False
            for L in present:
                if remaining_nodes <= 0:
                    break
                if (
                    k_per_length[L] < len(sorted_margin_groups[L])
                    and k_per_length[L] < desired_k[L]
                ):
                    k_per_length[L] += 1
                    remaining_nodes -= 1
                    progressed = True
            if not progressed:
                break
        allocated_mode = "budget_capped_round_robin"
    notes["stability_allocation_mode"] = allocated_mode
    notes["stability_pool_k_per_length"] = {
        str(L): int(k_per_length[L]) for L in present
    }

    eval_indices: list[int] = []
    for L in present:
        eval_indices.extend(sorted_margin_groups[L][: k_per_length[L]])
    extra_cost = int(len(eval_indices) * n_ex)
    if extra_cost > budget.remaining:
        notes["stability_prefilter"] = "skipped_budget_actual_check"
        return base_order
    eval_masks = [working_success[i] for i in eval_indices]
    extra_windows = [ex.X_train[j] for j in extra_ids]
    pred_extra, _, _ = _eval_masks_budgeted_full(
        ex, budget, x, extra_windows, eval_masks, target
    )
    pass_rate_local = np.mean(pred_extra == int(target), axis=1)
    pass_rate = {
        int(idx): float(pass_rate_local[pos])
        for pos, idx in enumerate(eval_indices)
    }
    notes["stability_prefilter"] = "applied"
    notes["n_extra_eval_candidates"] = int(len(eval_indices))
    notes["extra_prefilter_calls"] = int(extra_cost)
    notes["n_extra_pass_all"] = int(
        sum(1 for i in eval_indices if pass_rate[i] >= 1.0 - 1e-12)
    )
    notes["n_extra_pass_any"] = int(
        sum(1 for i in eval_indices if pass_rate[i] > 0.0)
    )

    new_groups: dict[int, list[int]] = {}
    for L in present:
        K = int(k_per_length[L])
        evaluated = list(sorted_margin_groups[L][:K])
        rest = list(sorted_margin_groups[L][K:])
        if policy in ("stable_balanced", "stable_short_invsqrt"):
            evaluated.sort(
                key=lambda i: (
                    -float(pass_rate[i]),
                    -float(min_margin[i]),
                    int(i),
                )
            )
        elif policy == "stable_blend_balanced":
            evaluated.sort(
                key=lambda i: (
                    -float(min_margin[i] * (1.0 + pass_rate[i])),
                    -float(pass_rate[i]),
                    -float(min_margin[i]),
                    int(i),
                )
            )
        else:
            raise ValueError(policy)
        new_groups[L] = evaluated + rest

    if allocation_kind == "weighted":
        new_order, _ = _order_from_groups_weighted(
            new_groups, valid, _length_weights(ex, WEIGHT_EXPONENT[policy])
        )
    else:
        new_order = _equal_length_order(new_groups, valid)

    # Safety: verify proposed order still fits the post-extra budget; if not,
    # fall back to the budget-safe baseline order (extra calls already spent,
    # but safe_extra reserved 128 calls above base audit cost).
    new_chosen_idx, new_cost = _simulate_chosen(
        new_order, working_success, ex, budget, wrong_groups
    )
    notes["stability_new_audit_cost"] = int(new_cost)
    if new_cost + 1 > budget.remaining:
        notes["stability_prefilter"] = "fallback_new_cost_overflow"
        notes["stability_fallback_reason"] = (
            f"new_cost={new_cost} remaining={budget.remaining}"
        )
        return base_order
    return new_order


def _new_policy_order(
    policy: str,
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    target: int,
    pool: list[int],
    work_ids: list[int],
    held_ids: list[int],
    wrong_groups: list[list[int]],
    working_success: list[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
    margins: np.ndarray,
    tprobs: np.ndarray,
    notes: dict[str, Any],
) -> list[int]:
    N = len(working_success)
    T = ex.T
    valid = _valid_lengths(ex)
    groups = _groups_by_length(working_success)
    sorted_margin_groups = {
        L: _margin_sort(groups[L], min_margin) for L in groups
    }

    if policy in ("short_weighted_invsqrt", "short_weighted_inv"):
        weights = _length_weights(ex, WEIGHT_EXPONENT[policy])
        order, quotas = _weighted_length_order(
            sorted_margin_groups, valid, weights
        )
        notes["length_weights_exponent"] = float(WEIGHT_EXPONENT[policy])
        notes["length_quotas"] = {
            str(k): int(v) for k, v in sorted(quotas.items())
        }
        return order

    if policy == "margin_length_penalty_half":
        min_len = float(min(valid)) if valid else 1.0
        lengths = np.asarray([
            int(mask[0][1] - mask[0][0]) for mask in working_success
        ], dtype=float)
        scores = min_margin * (min_len / lengths) ** 0.5
        notes["length_weights_exponent"] = 0.5
        return np.argsort(-scores, kind="stable").tolist()

    if policy == "pos_diverse_balanced":
        ordered_groups: list[list[int]] = []
        for L in valid:
            if L not in sorted_margin_groups or not sorted_margin_groups[L]:
                continue
            bins: dict[int, list[int]] = {}
            for i in sorted_margin_groups[L]:
                b = diverse._midpoint_bin(working_success[i], T, POSITION_BINS)
                bins.setdefault(b, []).append(i)
            bin_lists = [
                _margin_sort(bins[b], min_margin)
                for b in sorted(bins.keys())
            ]
            ordered_groups.append(diverse._rr_lists(bin_lists))
        return diverse._rr_lists(ordered_groups)

    if policy == "targetprob_balanced":
        mean_tprob = np.mean(tprobs, axis=1)
        groups_tp: dict[int, list[int]] = {}
        for L in valid:
            if L not in groups:
                continue
            groups_tp[L] = sorted(
                groups[L],
                key=lambda i: (
                    -float(mean_tprob[i]),
                    -float(min_margin[i]),
                    int(i),
                ),
            )
        return _equal_length_order(groups_tp, valid)

    if policy in (
        "stable_balanced",
        "stable_blend_balanced",
        "stable_short_invsqrt",
    ):
        return _stability_order(
            policy, ex, budget, x, target, pool, work_ids, held_ids,
            wrong_groups, working_success, min_margin, notes,
        )

    raise ValueError(f"unknown policy {policy}")


def _run_new_policy(
    policy: str,
    ex: BeaconExplainer,
    counter: rcb.CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
) -> dict[str, Any]:
    """Mirror of diverse._run_policy with new working-only policy orders."""
    ex.config.seed = int(seed) + int(vpos)
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    t0 = time.time()
    budget = rcb.CallBudget(ex, counter, step_cap)
    notes: dict[str, Any] = {"policy": policy}
    probs_before = budget.probs(x[None])[0]
    pred, target = rcb._second_target(probs_before)
    pool = ex._donor_indices(target, x)
    work_ids = [int(v) for v in pool[:2]]
    held_ids = [int(v) for v in pool[2:4]]
    wrong_groups = ex._wrong_groups(pred, target, x)
    if len(work_ids) < 2 or len(held_ids) < 2:
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="insufficient_target_donors",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )

    masks = rcb._beacon_grid_masks(ex)
    notes["grid_size"] = int(len(masks))
    w0 = ex.X_train[work_ids[0]]
    w1 = ex.X_train[work_ids[1]]
    if len(masks) > budget.remaining - rcb.AUDIT_RESERVE:
        max_masks = max(0, budget.remaining - rcb.AUDIT_RESERVE)
        notes["truncated_grid_to"] = int(max_masks)
        masks = masks[:max_masks]
    if not masks:
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="no_flip_within_budget",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    p0, _, _ = _eval_masks_budgeted_full(
        ex, budget, x, [w0], masks, target
    )
    first_pass = [m for m, p in zip(masks, p0[:, 0]) if int(p) == target]
    notes["n_first_pass"] = int(len(first_pass))
    if not first_pass:
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="no_working_interval",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    if len(first_pass) > budget.remaining - rcb.AUDIT_RESERVE:
        first_pass = first_pass[: max(0, budget.remaining - rcb.AUDIT_RESERVE)]
    if not first_pass:
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="no_flip_within_budget",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    p1, _, _ = _eval_masks_budgeted_full(
        ex, budget, x, [w1], first_pass, target
    )
    working_success = [
        m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
    ]
    notes["n_working_success"] = int(len(working_success))
    if not working_success:
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="no_working_interval",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    _, margins, tprobs = _eval_masks_budgeted_full(
        ex, budget, x, [w0, w1], working_success, target
    )
    min_margin = np.min(margins, axis=1)
    order = _new_policy_order(
        policy, ex, budget, x, target, pool, work_ids, held_ids,
        wrong_groups, working_success, min_margin, margins, tprobs, notes,
    )
    cap = int(ex.config.budget)
    chosen: list[tuple[tuple[int, int], ...]] = []
    chosen_indices: list[int] = []
    n_skipped_budget = 0
    for idx in order:
        if len(chosen) >= cap:
            break
        mask = working_success[idx]
        trial = chosen + [mask]
        cost = rcb.audit_call_cost(ex, trial, wrong_groups)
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
    notes["audited_pos_bins"] = sorted({
        diverse._midpoint_bin(m, ex.T, diverse.STRATA_POSITION_BINS)
        for m in chosen
    })
    notes["audited_strata_count"] = int(len({
        (int(m[0][1] - m[0][0]),
         diverse._midpoint_bin(m, ex.T, diverse.STRATA_POSITION_BINS))
        for m in chosen
    }))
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
        return diverse._refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos,
            method=policy, predicted_class=pred, target_class=target,
            work_ids=work_ids, held_ids=held_ids,
            status="insufficient_budget_for_audit",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    calls_before_audit = int(budget.used)
    est = rcb.audit_call_cost(ex, chosen, wrong_groups)
    audit_res = ex._audit_selected(
        x, work_ids, held_ids, wrong_groups, target, chosen
    )
    audit_calls = int(budget.used) - calls_before_audit
    if audit_calls != est:
        raise AssertionError(
            f"audit call estimate mismatch: est={est} actual={audit_calls}"
        )
    margin_map = {
        working_success[idx]: float(min_margin[idx])
        for idx in chosen_indices
    }
    for c, mask in zip(audit_res["candidates"], chosen):
        c["min_target_margin_working"] = margin_map[mask]
    selected = ex._select_candidate(audit_res["candidates"])
    cand = selected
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
    mask = tuple((int(a), int(b)) for a, b in selected["intervals"])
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
        "working_both_donors_flip": bool(
            float(cand["min_target_margin_working"]) > 0.0
        ),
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
        counts={"model_calls": calls},
    )
    seconds = time.time() - t0
    row = {
        "method": policy,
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
    }
    used_counter = int(counter.calls) - start_counter
    used_ex = int(ex.model_calls) - start_ex
    if used_counter != used_ex:
        raise AssertionError(
            f"counter mismatch {policy}: counter={used_counter} ex={used_ex}"
        )
    if row["model_calls"] != used_counter:
        raise AssertionError(
            f"row calls mismatch {policy}: row={row['model_calls']} actual={used_counter}"
        )
    return row


def _run_one(
    policy: str,
    ex: BeaconExplainer,
    counter: rcb.CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
) -> dict[str, Any]:
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    if policy in REFERENCE_POLICIES:
        row = diverse._run_one(
            policy, ex, counter, x, seed, vpos, step_cap
        )
    else:
        row = _run_new_policy(
            policy, ex, counter, x, seed, vpos, step_cap
        )
    if int(counter.calls) != int(ex.model_calls):
        raise AssertionError(f"global counter mismatch after {policy}")
    used_counter = int(counter.calls) - start_counter
    used_ex = int(ex.model_calls) - start_ex
    if used_counter != used_ex:
        raise AssertionError(
            f"counter mismatch {policy}: counter={used_counter} ex={used_ex}"
        )
    if row["model_calls"] != used_counter:
        raise AssertionError(
            f"row calls mismatch {policy}: row={row['model_calls']} actual={used_counter}"
        )
    if not row["within_budget"]:
        raise AssertionError(
            f"budget exceeded {policy}: {row['model_calls']} > {step_cap}"
        )
    return row


# --- Validation against existing reports ------------------------------------
def _validate_against_report(
    rows: list[dict[str, Any]],
    existing_path: Path,
    mapping: dict[str, str],
) -> dict[str, Any]:
    if not existing_path.is_file():
        return {"available": False, "path": str(existing_path)}
    ref = json.loads(existing_path.read_text())
    ref_rows = {
        (
            r["dataset"], r["model"], int(r["seed"]),
            int(r["validation_position"]), r["method"],
        ): r
        for r in ref.get("rows", [])
    }
    out: dict[str, Any] = {
        "available": True,
        "path": str(existing_path.relative_to(ROOT)),
    }
    keys_to_check = (
        "issued", "raw_flip", "verification_level", "intervals",
        "selected_donor_id", "model_calls", "failure_reason",
        "strong_except_delay", "strong_with_delay", "gates",
        "working_confidence",
    )
    for our_method, ref_method in mapping.items():
        mismatches = []
        checked = 0
        for r in rows:
            if r["method"] != our_method:
                continue
            key = (
                r["dataset"], r["model"], int(r["seed"]),
                int(r["validation_position"]), ref_method,
            )
            if key not in ref_rows:
                continue
            checked += 1
            rr = ref_rows[key]
            diffs = {}
            for k in keys_to_check:
                if r.get(k) != rr.get(k):
                    diffs[k] = [r.get(k), rr.get(k)]
            if diffs:
                mismatches.append({
                    "seed": r["seed"],
                    "validation_position": r["validation_position"],
                    "dataset": r["dataset"],
                    "model": r["model"],
                    "diffs": diffs,
                })
        out[our_method] = {
            "reference_method": ref_method,
            "checked": checked,
            "n_mismatch": len(mismatches),
            "mismatches": mismatches[:10],
        }
    return out


def _paired_all(
    rows: list[dict[str, Any]],
    policies: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    refs = [p for p in REFERENCE_POLICIES if p in policies]
    for ref in refs:
        for p in policies:
            if p == ref:
                continue
            if not any(r["method"] == p for r in rows):
                continue
            if not any(r["method"] == ref for r in rows):
                continue
            key = f"{p}_vs_{ref}"
            if key not in out:
                out[key] = diverse.paired_comparison(rows, ref, p)
    # also explicit control pairing if both present
    if "margin_top25" in policies and "random_matched" in policies:
        out.setdefault(
            "random_matched_vs_margin_top25",
            diverse.paired_comparison(
                rows, "margin_top25", "random_matched"
            ),
        )
    return out


def run(
    out: Path,
    *,
    cache: Path,
    seeds: tuple[int, ...],
    max_cases: int = CASES_PER_SPLIT,
    budget_cap: int = BUDGET_CAP,
    policies: tuple[str, ...] = ALL_POLICIES,
    experiments: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    exps = experiments or EXPERIMENTS
    dataset_cache: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    split_info: dict[str, list[dict[str, Any]]] = {}
    for exp in exps:
        ds_key, aeon_name, model_name = (
            exp["dataset"], exp["aeon_name"], exp["model"]
        )
        if aeon_name not in dataset_cache:
            dataset_cache[aeon_name] = rcb._load_train(aeon_name, cache)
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
            model = rcb._make_models()[model_name](
                windows[fit_idx], y[fit_idx]
            )
            fit_seconds = time.time() - t_model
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
                lengths=LENGTHS,
                budget=25,
                n_random=100,
                specificity_threshold=0.10,
                seed=int(seed),
                # Historical competitor/diverse runs used the margin_top top-25
                # explain() path for the fixed-target control; the repo default
                # was later switched to length_balanced (2026-12-19 16:19).
                candidate_selection="margin_top",
            )
            ex = BeaconExplainer(
                counted, windows[donor_idx], y[donor_idx], config=cfg
            )
            if int(counted.calls) != int(ex.model_calls):
                raise AssertionError("init call counter mismatch")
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
                for policy in policies:
                    row = _run_one(
                        policy, ex, counted, x, seed, vpos, budget_cap
                    )
                    row.update(case_meta)
                    all_rows.append(row)
                    if int(counted.calls) != int(ex.model_calls):
                        raise AssertionError(
                            f"global counter mismatch after {policy}"
                        )
            print(json.dumps({
                "dataset": ds_key,
                "model": model_name,
                "seed": int(seed),
                "cases": len(selected),
                "policies": list(policies),
                "elapsed": round(time.time() - t0, 1),
            }), flush=True)

    combos = sorted({(r["dataset"], r["model"]) for r in all_rows})
    summary: dict[str, Any] = {}
    paired: dict[str, Any] = {}
    for ds_key, model_name in combos:
        combo_key = f"{ds_key}::{model_name}"
        combo_rows = [
            r for r in all_rows
            if r["dataset"] == ds_key and r["model"] == model_name
        ]
        summary[combo_key] = {}
        for policy in policies:
            mrows = [r for r in combo_rows if r["method"] == policy]
            if mrows:
                summary[combo_key][policy] = diverse._pooled_method_summary(
                    mrows
                )
        paired[combo_key] = _paired_all(combo_rows, list(policies))

    pooled_summary: dict[str, Any] = {}
    for policy in policies:
        mrows = [r for r in all_rows if r["method"] == policy]
        if mrows:
            pooled_summary[policy] = diverse._pooled_method_summary(mrows)
    pooled_paired = _paired_all(all_rows, list(policies))

    validation_competitor = _validate_against_report(
        all_rows,
        ROOT / "artifacts" / "competitor_baselines_2026_12_19" / "report.json",
        {
            "margin_top25": "beacon_fixed",
            "random_matched": "random_geometry_matched",
        },
    )
    validation_diverse = _validate_against_report(
        all_rows,
        ROOT / "artifacts" / "diverse_audit_2026_12_19" / "report.json",
        {"length_balanced": "length_balanced"},
    )
    validation_diverse_screen = _validate_against_report(
        all_rows,
        ROOT / "artifacts" / "diverse_audit_2026_12_19" / "screening_report.json",
        {"length_balanced": "length_balanced"},
    )

    report = {
        "status": "complete_exploratory",
        "protocol": (
            "artifacts/candidate_audit_improvement_2026_12_20/protocol.md"
        ),
        "official_test_arrays_read": False,
        "loader_guard": (
            "aeon.load_classification monkeypatched to allow split='train' only"
        ),
        "checks": {
            "protocol_present": (
                ROOT / "artifacts" / "candidate_audit_improvement_2026_12_20"
                / "protocol.md"
            ).exists(),
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "within_budget_all_rows": bool(all(
                r["within_budget"] for r in all_rows
            )),
            "independent_counter_agreement": True,
        },
        "budget_cap_per_case": int(budget_cap),
        "seeds": [int(s) for s in seeds],
        "cases_per_split_max": int(max_cases),
        "policies": list(policies),
        "experiments": exps,
        "split_info": split_info,
        "control_validation_vs_competitor_report": validation_competitor,
        "length_balanced_validation_vs_diverse_report": validation_diverse,
        "length_balanced_validation_vs_diverse_screening": (
            validation_diverse_screen
        ),
        "summary": summary,
        "paired": paired,
        "pooled_summary": pooled_summary,
        "pooled_paired": pooled_paired,
        "rows": all_rows,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(
        json.dumps(
            rcb._json_safe(report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--max-cases", type=int, default=CASES_PER_SPLIT)
    p.add_argument("--budget-cap", type=int, default=BUDGET_CAP)
    p.add_argument(
        "--policies", nargs="+", default=list(ALL_POLICIES),
        choices=list(ALL_POLICIES),
    )
    p.add_argument(
        "--experiments", nargs="+", default=None,
        help="Optional subset combo ids: electric_devices::logreg_flat etc",
    )
    args = p.parse_args()
    exps = EXPERIMENTS
    if args.experiments:
        want = set(args.experiments)
        exps = [
            e for e in EXPERIMENTS
            if f"{e['dataset']}::{e['model']}" in want
        ]
    report = run(
        args.out,
        cache=args.aeon_cache,
        seeds=tuple(args.seeds),
        max_cases=args.max_cases,
        budget_cap=args.budget_cap,
        policies=tuple(args.policies),
        experiments=exps,
    )
    print(json.dumps({
        "wall_seconds": round(report["wall_seconds"], 1),
        "n_rows": len(report["rows"]),
        "validation_competitor": (
            report["control_validation_vs_competitor_report"]
        ),
        "validation_diverse": (
            report["length_balanced_validation_vs_diverse_report"]
        ),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
