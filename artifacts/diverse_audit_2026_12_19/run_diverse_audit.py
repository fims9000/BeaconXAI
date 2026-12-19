#!/usr/bin/env python3
"""Diversity-aware working-only candidate auditing on official TRAIN only.

This script reuses the frozen split/model/donor/search/audit setup from
artifacts/competitor_baselines_2026_12_19/run_competitor_baselines.py and
compares candidate-audit-subset policies under the identical 5000-window
per-case budget and exact BeaconExplainer gates/level/W derivation.

No existing file is modified. No aeon split other than "train" is requested.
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
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")


def _load_rcb():
    path = (
        ROOT
        / "artifacts"
        / "competitor_baselines_2026_12_19"
        / "run_competitor_baselines.py"
    )
    spec = importlib.util.spec_from_file_location("competitor_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["competitor_baselines"] = mod
    spec.loader.exec_module(mod)
    return mod


rcb = _load_rcb()

from beaconxai.explainer import (  # noqa: E402
    BeaconConfig,
    BeaconExplainer,
    _splice_intervals,
)
from scripts import run_counterfactual_card_audit as audit  # noqa: E402

BUDGET_CAP = 5000
EXPERIMENTS = rcb.EXPERIMENTS
SEEDS = rcb.SEEDS
CASES_PER_SPLIT = rcb.CASES_PER_SPLIT
LENGTHS = rcb.LENGTHS

POLICIES = (
    "margin_top25",
    "random_matched",
    "length_balanced",
    "position_balanced",
    "geometry_strata",
    "seam_margin_top25",
)

POSITION_BINS = 6
STRATA_POSITION_BINS = 4


def _midpoint_bin(mask: tuple[tuple[int, int], ...], T: int, bins: int) -> int:
    a, b = mask[0]
    center = 0.5 * (float(a) + float(b))
    return int(min(bins - 1, max(0, int(bins * center / float(T)))))


def _sorted_group(indices: list[int], min_margin: np.ndarray) -> list[int]:
    return sorted(indices, key=lambda i: (-float(min_margin[i]), int(i)))


def _policy_order(
    policy: str,
    ex: BeaconExplainer,
    x: np.ndarray,
    working_success: list[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
    margins: np.ndarray,
    work_ids: list[int],
    notes: dict[str, Any],
) -> list[int]:
    T = ex.T
    cfg = ex.config
    N = len(working_success)
    if policy == "margin_top25":
        return np.argsort(-min_margin, kind="stable").tolist()
    if policy == "length_balanced":
        groups: dict[int, list[int]] = {}
        for i, mask in enumerate(working_success):
            L = int(mask[0][1] - mask[0][0])
            groups.setdefault(L, []).append(i)
        # Round-robin across interval lengths; within each length best margin.
        ordered_groups: list[list[int]] = []
        valid_lengths = [
            int(L) for L in cfg.lengths
            if 2 <= int(L) <= max(2, int(cfg.max_changed_fraction * T))
        ]
        for L in valid_lengths:
            if L in groups:
                ordered_groups.append(_sorted_group(groups[L], min_margin))
        return _rr_lists(ordered_groups)
    if policy == "position_balanced":
        groups: dict[int, list[int]] = {}
        for i, mask in enumerate(working_success):
            b = _midpoint_bin(mask, T, POSITION_BINS)
            groups.setdefault(b, []).append(i)
        ordered_groups = [
            _sorted_group(groups[b], min_margin)
            for b in sorted(groups.keys())
        ]
        return _rr_lists(ordered_groups)
    if policy == "geometry_strata":
        groups: dict[tuple[int, int], list[int]] = {}
        for i, mask in enumerate(working_success):
            L = int(mask[0][1] - mask[0][0])
            b = _midpoint_bin(mask, T, STRATA_POSITION_BINS)
            groups.setdefault((L, b), []).append(i)
        sorted_groups = {
            k: _sorted_group(v, min_margin) for k, v in groups.items()
        }
        pointers = {k: 0 for k in sorted_groups}
        keys = sorted(sorted_groups.keys())
        order: list[int] = []
        while len(order) < N:
            active = [k for k in keys if pointers[k] < len(sorted_groups[k])]
            if not active:
                break
            items = []
            for k in active:
                idx = sorted_groups[k][pointers[k]]
                items.append((float(min_margin[idx]), k, idx))
            items.sort(key=lambda t: (-t[0], t[1]))
            if not items:
                break
            for _, k, idx in items:
                order.append(idx)
                pointers[k] += 1
        notes["n_nonempty_strata"] = int(len(sorted_groups))
        return order
    if policy == "seam_margin_top25":
        # Working-only proxy ranking: seam proxy has priority, then margin.
        w0 = ex.X_train[work_ids[0]]
        w1 = ex.X_train[work_ids[1]]
        seam_work = np.zeros(N, dtype=bool)
        seam_ratios = np.zeros(N, dtype=float)
        for i, mask in enumerate(working_success):
            edits = [
                _splice_intervals(x, d, mask, cfg.taper)
                for d in (w0, w1)
            ]
            ok, ratio, _ = ex._seam_range(edits, mask, use_indices=[0, 1])
            seam_work[i] = bool(ok)
            seam_ratios[i] = float(ratio)
        notes["n_seam_working_pass"] = int(np.sum(seam_work))
        order = sorted(
            range(N),
            key=lambda i: (
                -int(seam_work[i]),
                -float(min_margin[i]),
                int(i),
            ),
        )
        return order
    raise ValueError(policy)


def _rr_lists(ordered_groups: list[list[int]]) -> list[int]:
    """Round-robin over per-stratum lists already sorted by margin desc."""
    pointers = [0] * len(ordered_groups)
    order: list[int] = []
    total = sum(len(g) for g in ordered_groups)
    while len(order) < total:
        progressed = False
        for gi, group in enumerate(ordered_groups):
            if pointers[gi] < len(group):
                order.append(group[pointers[gi]])
                pointers[gi] += 1
                progressed = True
        if not progressed:
            break
    return order


def _refusal_row(
    *,
    ex: BeaconExplainer,
    budget: rcb.CallBudget,
    x: np.ndarray,
    seed: int,
    vpos: int,
    method: str,
    predicted_class: int,
    target_class: int,
    work_ids: list[int],
    held_ids: list[int],
    status: str,
    seconds: float,
    notes: dict[str, Any],
    step_cap: int,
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
        "gates": {},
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
        "metrics": rcb._edit_metrics(x, None, []),
        "notes": notes,
    }


def _run_policy(
    policy: str,
    ex: BeaconExplainer,
    counter: rcb.CountingModel,
    x: np.ndarray,
    seed: int,
    vpos: int,
    step_cap: int,
) -> dict[str, Any]:
    ex.config.seed = int(seed) + int(vpos)
    start_counter = int(counter.calls)
    start_ex = int(ex.model_calls)
    t0 = time.time()
    budget = rcb.CallBudget(ex, counter, step_cap)
    notes: dict[str, Any] = {"policy": policy}
    probs_before = budget.probs(x[None])[0]
    pred, target = rcb._second_target(probs_before)
    work_ids, held_ids, wrong_groups = rcb._donor_selection(
        ex, x, pred, target
    )
    if len(work_ids) < 2 or len(held_ids) < 2:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="insufficient_target_donors",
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
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="no_flip_within_budget",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    p0, _ = rcb._eval_masks_budgeted(
        ex, budget, x, [w0], masks, target
    )
    first_pass = [m for m, p in zip(masks, p0[:, 0]) if int(p) == target]
    notes["n_first_pass"] = int(len(first_pass))
    if not first_pass:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="no_working_interval",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    if len(first_pass) > budget.remaining - rcb.AUDIT_RESERVE:
        first_pass = first_pass[: max(0, budget.remaining - rcb.AUDIT_RESERVE)]
    if not first_pass:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="no_flip_within_budget",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    p1, _ = rcb._eval_masks_budgeted(
        ex, budget, x, [w1], first_pass, target
    )
    working_success = [
        m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
    ]
    notes["n_working_success"] = int(len(working_success))
    if not working_success:
        return _refusal_row(
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="no_working_interval",
            seconds=time.time() - t0, notes=notes, step_cap=step_cap,
        )
    _, margins = rcb._eval_masks_budgeted(
        ex, budget, x, [w0, w1], working_success, target
    )
    min_margin = np.min(margins, axis=1)
    order = _policy_order(
        policy, ex, x, working_success, min_margin, margins,
        work_ids, notes,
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
        _midpoint_bin(m, ex.T, STRATA_POSITION_BINS) for m in chosen
    })
    notes["audited_strata_count"] = int(len({
        (int(m[0][1] - m[0][0]), _midpoint_bin(m, ex.T, STRATA_POSITION_BINS))
        for m in chosen
    }))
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
            ex=ex, budget=budget, x=x, seed=seed, vpos=vpos, method=policy,
            predicted_class=pred, target_class=target, work_ids=work_ids,
            held_ids=held_ids, status="insufficient_budget_for_audit",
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
    # Match explain() semantics: overwrite selected-candidate margins from the
    # shared working-donor margin computation (identical values expected).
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
        "delay_pass_equivariant": bool(
            cand["delay_pass_equivariant"]
        ),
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
    if policy == "margin_top25":
        row = rcb._run_beacon_fixed(
            ex, counter, x, seed, vpos, step_cap
        )
        row = dict(row)
        row["method"] = "margin_top25"
        row["notes"] = dict(row.get("notes", {}), policy=policy)
    elif policy == "random_matched":
        row = rcb._run_baseline_method(
            "random_geometry_matched", ex, counter, x, seed, vpos,
            step_cap, {},
        )
        row = dict(row)
        row["method"] = "random_matched"
        row["notes"] = dict(row.get("notes", {}), policy=policy)
    else:
        row = _run_policy(policy, ex, counter, x, seed, vpos, step_cap)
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


# --- Paired / aggregate helpers ---------------------------------------------
def _l3(row: dict[str, Any]) -> bool:
    return bool(
        row["issued"]
        and row["gates"].get("transport_pass", False)
        and row["gates"].get("specificity_calibrated", False)
    )


def _l4(row: dict[str, Any]) -> bool:
    return bool(row.get("strong_except_delay", False))


def _l5(row: dict[str, Any]) -> bool:
    return bool(row.get("strong_with_delay", False))


def paired_comparison(
    rows: list[dict[str, Any]], ref_method: str, method: str
) -> dict[str, Any]:
    def pair_key(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            r.get("dataset"), r.get("model"),
            int(r["seed"]), int(r["validation_position"]), r["method"],
        )

    by_key = {pair_key(r): r for r in rows}
    case_keys = sorted({
        (r.get("dataset"), r.get("model"), int(r["seed"]),
         int(r["validation_position"]))
        for r in rows
        if r["method"] in (ref_method, method)
    })
    pairs = []
    for ds, model, s, v in case_keys:
        ref_k = (ds, model, s, v, ref_method)
        m_k = (ds, model, s, v, method)
        if ref_k in by_key and m_k in by_key:
            pairs.append((by_key[ref_k], by_key[m_k]))
    if not pairs:
        return {"n_paired": 0}
    out: dict[str, Any] = {
        "n_paired": len(pairs),
        "ref_method": ref_method,
        "method": method,
    }
    for label, fn in (
        ("issued", lambda r: bool(r["issued"])),
        ("raw_flip", lambda r: bool(r["raw_flip"])),
        ("L3plus", _l3),
        ("L4plus", _l4),
        ("L5plus", _l5),
    ):
        ref_count = int(sum(fn(r) for r, _ in pairs))
        m_count = int(sum(fn(m) for _, m in pairs))
        ref_only = int(sum(fn(r) and not fn(m) for r, m in pairs))
        m_only = int(sum(fn(m) and not fn(r) for r, m in pairs))
        out[label] = {
            "ref_count": ref_count,
            "method_count": m_count,
            "ref_rate": float(ref_count / len(pairs)),
            "method_rate": float(m_count / len(pairs)),
            "discordant_ref_only": ref_only,
            "discordant_method_only": m_only,
            "difference": int(m_count - ref_count),
        }
    out["mean_calls"] = {
        "ref": float(np.mean([r["model_calls"] for r, _ in pairs])),
        "method": float(np.mean([m["model_calls"] for _, m in pairs])),
    }
    out["mean_seconds"] = {
        "ref": float(np.mean([r["seconds"] for r, _ in pairs])),
        "method": float(np.mean([m["seconds"] for _, m in pairs])),
    }
    # Per-seed paired totals
    per_seed: dict[str, Any] = {}
    for s in sorted({int(r["seed"]) for r, _ in pairs}):
        sp = [(r, m) for r, m in pairs if int(r["seed"]) == s]
        if not sp:
            continue
        per_seed[str(s)] = {
            "n": len(sp),
            "L3plus_ref": int(sum(_l3(r) for r, _ in sp)),
            "L3plus_method": int(sum(_l3(m) for _, m in sp)),
            "L3plus_disc_ref_only": int(sum(_l3(r) and not _l3(m) for r, m in sp)),
            "L3plus_disc_method_only": int(sum(_l3(m) and not _l3(r) for r, m in sp)),
            "L4plus_ref": int(sum(_l4(r) for r, _ in sp)),
            "L4plus_method": int(sum(_l4(m) for _, m in sp)),
            "L4plus_disc_ref_only": int(sum(_l4(r) and not _l4(m) for r, m in sp)),
            "L4plus_disc_method_only": int(sum(_l4(m) and not _l4(r) for r, m in sp)),
            "L5plus_ref": int(sum(_l5(r) for r, _ in sp)),
            "L5plus_method": int(sum(_l5(m) for _, m in sp)),
        }
    out["per_seed"] = per_seed
    return out


def _pooled_method_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = rcb.summarize_rows(rows)
    # add compact top-level affordable numbers
    s = dict(s)
    s["n_pairs"] = len(rows)
    s["L3plus_count"] = int(sum(_l3(r) for r in rows))
    s["L4plus_count"] = int(sum(_l4(r) for r in rows))
    s["L5plus_count"] = int(sum(_l5(r) for r in rows))
    s["issued_count"] = int(sum(bool(r["issued"]) for r in rows))
    s["raw_flip_count"] = int(sum(bool(r["raw_flip"]) for r in rows))
    return s


def _validate_against_existing(
    rows: list[dict[str, Any]],
    existing_path: Path,
) -> dict[str, Any]:
    if not existing_path.is_file():
        return {"available": False}
    ref = json.loads(existing_path.read_text())
    ref_rows = {
        (
            r["dataset"], r["model"], int(r["seed"]),
            int(r["validation_position"]), r["method"],
        ): r
        for r in ref.get("rows", [])
    }
    mapping = {
        "margin_top25": "beacon_fixed",
        "random_matched": "random_geometry_matched",
    }
    out: dict[str, Any] = {"available": True}
    keys_to_check = (
        "issued", "raw_flip", "verification_level", "intervals",
        "selected_donor_id", "model_calls", "failure_reason",
        "strong_except_delay", "strong_with_delay",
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


def run(
    out: Path,
    *,
    cache: Path,
    seeds: tuple[int, ...],
    max_cases: int = CASES_PER_SPLIT,
    budget_cap: int = BUDGET_CAP,
    policies: tuple[str, ...] = POLICIES,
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

    # summaries per combo and pooled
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
        paired[combo_key] = {}
        for policy in policies:
            mrows = [r for r in combo_rows if r["method"] == policy]
            if not mrows:
                continue
            summary[combo_key][policy] = _pooled_method_summary(mrows)
        for ref in ("margin_top25", "random_matched"):
            for policy in policies:
                if policy == ref:
                    continue
                if any(r["method"] == policy for r in combo_rows) and any(
                    r["method"] == ref for r in combo_rows
                ):
                    paired[combo_key][f"{policy}_vs_{ref}"] = (
                        paired_comparison(combo_rows, ref, policy)
                    )
    pooled_summary: dict[str, Any] = {}
    pooled_paired: dict[str, Any] = {}
    for policy in policies:
        mrows = [r for r in all_rows if r["method"] == policy]
        if mrows:
            pooled_summary[policy] = _pooled_method_summary(mrows)
    for ref in ("margin_top25", "random_matched"):
        for policy in policies:
            if policy == ref:
                continue
            if any(r["method"] == policy for r in all_rows) and any(
                r["method"] == ref for r in all_rows
            ):
                pooled_paired[f"{policy}_vs_{ref}"] = paired_comparison(
                    all_rows, ref, policy
                )
    # pair the controls against each other too
    if all(
        any(r["method"] == p for r in all_rows)
        for p in ("margin_top25", "random_matched")
    ):
        pooled_paired["random_matched_vs_margin_top25"] = paired_comparison(
            all_rows, "margin_top25", "random_matched"
        )

    existing_path = (
        ROOT / "artifacts" / "competitor_baselines_2026_12_19" / "report.json"
    )
    validation = _validate_against_existing(all_rows, existing_path)
    report = {
        "status": "complete_exploratory",
        "protocol": "artifacts/diverse_audit_2026_12_19/protocol.md",
        "official_test_arrays_read": False,
        "loader_guard": (
            "aeon.load_classification monkeypatched to allow split='train' only"
        ),
        "checks": {
            "protocol_present": (
                ROOT
                / "artifacts"
                / "diverse_audit_2026_12_19"
                / "protocol.md"
            ).exists(),
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "within_budget_all_rows": bool(all(
                r["within_budget"] for r in all_rows
            )),
        },
        "budget_cap_per_case": int(budget_cap),
        "seeds": [int(s) for s in seeds],
        "cases_per_split_max": int(max_cases),
        "policies": list(policies),
        "experiments": exps,
        "split_info": split_info,
        "control_validation_vs_competitor_report": validation,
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
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent
    )
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--max-cases", type=int, default=CASES_PER_SPLIT)
    p.add_argument("--budget-cap", type=int, default=BUDGET_CAP)
    p.add_argument(
        "--policies", nargs="+", default=list(POLICIES),
        choices=list(POLICIES),
    )
    p.add_argument(
        "--experiments", nargs="+", default=None,
        help="Optional subset of combo ids: electric_devices::logreg_flat etc",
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
        "validation": report["control_validation_vs_competitor_report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
