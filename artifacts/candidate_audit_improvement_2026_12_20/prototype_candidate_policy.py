#!/usr/bin/env python3
"""Standalone prototype of the pre-specified working-only candidate policies.

This module is intentionally not imported by the package and does not modify any
existing BeaconXAI file. It provides integration-ready pure helper functions
mirroring `run_candidate_audit.py`:

  * `weighted_length_order_order(...)` / `short_weighted_order(...)`:
    length-prioritized allocation with weights w(L) = (min_L / L)^0.5.
  * `stability_score_candidates(...)`:
    working-only extra-donor pass rates for a shortlist of candidates.
  * `stable_short_order(...)`:
    combined short-weighted allocation + extra-donor stability ranking.

All ordering inputs are working-only: working-success masks, minimum working
margins, interval geometry, and (for the stability variant) additional
target-class-correct donor-bank windows strictly disjoint from held-out
verification donors. No held-out gate/donor outcome is read.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


def weighted_quotas(
    lengths: Sequence[int],
    weights: dict[int, float],
    total: int,
    capacities: dict[int, int],
) -> dict[int, int]:
    """Deterministic largest-remainder allocation capped by capacities."""
    present = [int(L) for L in lengths if capacities.get(int(L), 0) > 0]
    if not present:
        return {}
    sumw = float(sum(weights[L] for L in present))
    raw = {L: float(total) * weights[L] / sumw for L in present}
    quotas = {
        L: min(int(np.floor(raw[L])), int(capacities[L]))
        for L in present
    }
    remaining = int(total) - sum(quotas.values())
    while remaining > 0:
        candidates = [
            L for L in present if quotas[L] < capacities[L]
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda L: (
                -(raw[L] - float(quotas[L])),
                -weights[L],
                L,
            )
        )
        quotas[candidates[0]] += 1
        remaining -= 1
    return quotas


def short_weighted_order(
    working_success: Sequence[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
    valid_lengths: Sequence[int],
    *,
    total: int = 25,
    exponent: float = 0.5,
) -> tuple[list[int], dict[int, int]]:
    """Return full candidate index order and per-length quotas.

    `working_success` contains single-interval masks in mask-grid order.
    `valid_lengths` is the frozen config length list in config order.
    """
    groups: dict[int, list[int]] = {}
    for i, mask in enumerate(working_success):
        L = int(mask[0][1] - mask[0][0])
        groups.setdefault(L, []).append(i)
    present = [
        int(L) for L in valid_lengths if int(L) in groups and groups[int(L)]
    ]
    sorted_groups = {
        L: sorted(groups[L], key=lambda i: (-float(min_margin[i]), int(i)))
        for L in present
    }
    min_len = float(min(present)) if present else 1.0
    weights = {
        L: (min_len / float(L)) ** float(exponent) for L in present
    }
    capacities = {L: len(sorted_groups[L]) for L in present}
    quotas = weighted_quotas(present, weights, total, capacities)
    ptr = {L: 0 for L in present}
    order: list[int] = []
    maxq = max(quotas.values()) if quotas else 0
    for r in range(maxq):
        for L in present:
            if r < quotas[L]:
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
    return order, quotas


def stability_score_candidates(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    masks: Sequence[tuple[tuple[int, int], ...]],
    donor_windows: Sequence[np.ndarray],
    target: int,
    *,
    taper: int = 2,
    splice_fn: Callable[..., np.ndarray] | None = None,
) -> np.ndarray:
    """Return [n_masks, n_extra_donors] target-flip indicators.

    Count model windows used = len(masks) * len(donor_windows), matching the
    candidate-audit budget accounting. Caller must own budget checks and pass a
    batch predict_proba function that increments its own window counter.
    """
    if splice_fn is None:
        # Local copy of taper splice to keep module standalone.
        def splice_fn(window, donor, intervals, taper):
            out = np.asarray(window, dtype=float).copy()
            donor_arr = np.asarray(donor, dtype=float)
            for a, b in intervals:
                a, b = int(a), int(b)
                n = b - a
                w = np.ones(n, dtype=float)
                edge = min(int(taper), n // 2)
                if edge > 0:
                    w[:edge] = np.linspace(0, 1, edge + 2)[1:-1]
                    w[-edge:] = np.linspace(1, 0, edge + 2)[1:-1]
                out[a:b] = (
                    out[a:b] * (1 - w[:, None])
                    + donor_arr[a:b] * w[:, None]
                )
            return out

    edits = [
        splice_fn(x, donor, mask, taper)
        for mask in masks
        for donor in donor_windows
    ]
    if not edits:
        return np.zeros((len(masks), len(donor_windows)), dtype=bool)
    probs = np.asarray(predict_proba_fn(np.stack(edits)), dtype=float)
    pred = np.argmax(probs, axis=1).reshape(len(masks), len(donor_windows))
    return pred == int(target)


def stable_short_order(
    working_success: Sequence[tuple[tuple[int, int], ...]],
    min_margin: np.ndarray,
    valid_lengths: Sequence[int],
    extra_pass_rate: dict[int, float],
    *,
    total: int = 25,
    exponent: float = 0.5,
) -> tuple[list[int], dict[int, int]]:
    """Final full order after reranking evaluated candidates by extra-donor pass."""
    base_order, quotas = short_weighted_order(
        working_success, min_margin, valid_lengths,
        total=total, exponent=exponent,
    )
    del base_order
    groups: dict[int, list[int]] = {}
    for i, mask in enumerate(working_success):
        L = int(mask[0][1] - mask[0][0])
        groups.setdefault(L, []).append(i)
    present = [
        int(L) for L in valid_lengths if int(L) in groups and groups[int(L)]
    ]
    ordered_groups: dict[int, list[int]] = {}
    for L in present:
        indices = list(groups[L])
        evaluated = [i for i in indices if i in extra_pass_rate]
        unevaluated = [i for i in indices if i not in extra_pass_rate]
        evaluated.sort(
            key=lambda i: (
                -float(extra_pass_rate[i]),
                -float(min_margin[i]),
                int(i),
            )
        )
        unevaluated.sort(
            key=lambda i: (-float(min_margin[i]), int(i))
        )
        ordered_groups[L] = evaluated + unevaluated
    min_len = float(min(present)) if present else 1.0
    weights = {
        L: (min_len / float(L)) ** float(exponent) for L in present
    }
    capacities = {L: len(ordered_groups[L]) for L in present}
    quotas = weighted_quotas(present, weights, total, capacities)
    ptr = {L: 0 for L in present}
    order: list[int] = []
    maxq = max(quotas.values()) if quotas else 0
    for r in range(maxq):
        for L in present:
            if r < quotas[L]:
                order.append(ordered_groups[L][ptr[L]])
                ptr[L] += 1
    while True:
        progressed = False
        for L in present:
            if ptr[L] < len(ordered_groups[L]):
                order.append(ordered_groups[L][ptr[L]])
                ptr[L] += 1
                progressed = True
        if not progressed:
            break
    return order, quotas
