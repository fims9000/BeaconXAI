#!/usr/bin/env python3
"""ElectricDevices sample-level boundary refinement of baseline selected masks."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_boundary_refinement_protocol_2026-12-18.md"
DATASET = "electric_devices"
REFERENCE_REPORT = Path(
    "artifacts/card_audit_ablation_2026_12_18/report.json"
)
TAPER = 2
TIME_BINS = 10
MAX_SHIFT = 2
MIN_LEN = 4


def _json_safe(v: Any) -> Any:
    return ab._json_safe(v)


def _mask_intervals_from_bins(
    bins: list[int], edges: np.ndarray
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(edges[int(b)]), int(edges[int(b) + 1]))
        for b in sorted(int(v) for v in bins)
    )


def _local_variants(
    intervals: tuple[tuple[int, int], ...],
    time_len: int,
) -> set[tuple[tuple[int, int], ...]]:
    out = {tuple(intervals)}
    k = len(intervals)
    for i in range(k):
        t0, t1 = intervals[i]
        others = intervals[:i] + intervals[i + 1:]
        for ds in range(-MAX_SHIFT, MAX_SHIFT + 1):
            for de in range(-MAX_SHIFT, MAX_SHIFT + 1):
                if ds == 0 and de == 0:
                    continue
                a, b = t0 + ds, t1 + de
                if a < 0 or b > time_len or (b - a) < MIN_LEN:
                    continue
                if any(not (b <= o0 or a >= o1) for o0, o1 in others):
                    continue
                cand = list(others) + [(a, b)]
                out.add(tuple(sorted(cand)))
    return out


def _random_bin_masks(
    intervals: tuple[tuple[int, int], ...],
    edges: np.ndarray,
    rng: np.random.Generator,
    n_attempts: int = 10,
) -> list[tuple[tuple[int, int], ...]]:
    """Baseline specificity control: same number of random 10-bin bins."""
    k = len(intervals)
    n_bins = len(edges) - 1
    out: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for _ in range(n_attempts):
        rb = tuple(sorted(
            rng.choice(n_bins, size=k, replace=False).tolist()
        ))
        cand = tuple((int(edges[b]), int(edges[b + 1])) for b in rb)
        if cand == tuple(sorted(intervals)) or cand in seen:
            continue
        seen.add(cand)
        out.append(cand)
    return out


def _random_interval_masks(
    intervals: tuple[tuple[int, int], ...],
    time_len: int,
    rng: np.random.Generator,
    n_draw: int = 10,
) -> list[tuple[tuple[int, int], ...]]:
    lengths = [int(t1 - t0) for t0, t1 in intervals]
    out: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    attempts = 0
    while len(out) < n_draw and attempts < 500:
        attempts += 1
        starts = [
            int(rng.integers(0, time_len - length + 1))
            for length in lengths
        ]
        cand = tuple(sorted(
            (s, s + length)
            for s, length in zip(starts, lengths)
        ))
        if any(
            cand[i][1] > cand[i + 1][0]
            for i in range(len(cand) - 1)
        ):
            continue
        if cand == tuple(sorted(intervals)) or cand in seen:
            continue
        seen.add(cand)
        out.append(cand)
    return out


def _outcome(c: dict[str, Any]) -> str:
    if not c["transport_pass"]:
        return "transport_failed"
    if not c["specificity_pass"]:
        return "non_specific"
    if not c["minimal"]:
        return "not_minimal"
    if not c["seam_pass"]:
        return "seam_inadmissible"
    if not c["noise_stable"]:
        return "noise_unstable"
    if c["strong_except_delay"]:
        return "strong_except_delay"
    return "other"


def _rank_key(c: dict[str, Any]) -> tuple:
    return (
        int(c["specificity_ranking_pass"]),
        int(c["seam_working_pass"]),
        int(c["minimal"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["mask_size"]),
        -int(c["total_changed_samples"]),
    )


def _audit_local_pair(
    *,
    model: base.FeatureExtraTrees,
    x: np.ndarray,
    working_windows: list[np.ndarray],
    heldout_windows: list[np.ndarray],
    wrong_groups: list[list[np.ndarray]],
    train_std: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    q99: np.ndarray,
    seed: int,
    validation_position: int,
    pred: int,
    target: int,
    classes: list[str],
    orig_ff_intervals: tuple[tuple[int, int], ...],
    orig_rk_intervals: tuple[tuple[int, int], ...],
    edges: np.ndarray,
    include_interval_controls: bool = False,
) -> dict[str, Any]:
    calls0 = int(model.n_calls_windows)
    time_len, channels = x.shape
    local_masks = _local_variants(orig_ff_intervals, time_len)
    local_masks |= _local_variants(orig_rk_intervals, time_len)
    local_masks_sorted = sorted(
        local_masks,
        key=lambda m: (
            len(m), sum(b - a for a, b in m), m
        ),
    )
    # Final and ranking random controls: same number of random 10-bin bins
    # as the baseline card audit (so original masks reproduce baseline gates).
    final_random: dict[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]] = {}
    rank_random: dict[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]] = {}
    final_interval_random: dict[
        tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]
    ] = {}
    rank_interval_random: dict[
        tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]
    ] = {}
    all_intervals: set[tuple[int, int]] = set()
    for m in local_masks_sorted:
        all_intervals.update(m)
        rng_f = np.random.default_rng(seed + validation_position)
        rng_r = np.random.default_rng(seed + validation_position + 7000)
        fl = _random_bin_masks(m, edges, rng_f)
        rl = _random_bin_masks(m, edges, rng_r)
        final_random[m] = fl
        rank_random[m] = rl
        for rm in fl:
            all_intervals.update(rm)
        for rm in rl:
            all_intervals.update(rm)
        if include_interval_controls:
            rng_if = np.random.default_rng(seed + validation_position)
            rng_ir = np.random.default_rng(
                seed + validation_position + 7000
            )
            fil = _random_interval_masks(m, time_len, rng_if)
            ril = _random_interval_masks(m, time_len, rng_ir)
            final_interval_random[m] = fil
            rank_interval_random[m] = ril
            for rm in fil:
                all_intervals.update(rm)
            for rm in ril:
                all_intervals.update(rm)
    intervals_sorted = sorted(all_intervals)
    interval_to_idx = {
        iv: i for i, iv in enumerate(intervals_sorted)
    }
    components = [
        SimpleNamespace(t0=a, t1=b, c0=0, c1=channels)
        for a, b in intervals_sorted
    ]

    def to_idx_mask(m: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
        return tuple(sorted(interval_to_idx[iv] for iv in m))

    local_idx_masks = [to_idx_mask(m) for m in local_masks_sorted]
    pred0, _ = ab._batch_evals(
        model, x, [working_windows[0]], components,
        local_idx_masks, target,
    )
    pred0 = pred0[:, 0]
    cand_pos = [
        i for i, p in enumerate(pred0) if int(p) == target
    ]
    succ_mask_intervals = [local_masks_sorted[i] for i in cand_pos]
    succ_masks = [local_idx_masks[i] for i in cand_pos]
    if not succ_masks:
        return {
            "seed": seed,
            "validation_position": validation_position,
            "predicted": pred,
            "target": target,
            "issued": False,
            "status": "local_refusal",
            "n_local_masks": len(local_masks_sorted),
            "n_candidates": 0,
            "model_calls": int(model.n_calls_windows - calls0),
        }
    pred1, _ = ab._batch_evals(
        model, x, [working_windows[1]], components,
        succ_masks, target,
    )
    pred1 = pred1[:, 0]
    keep = [i for i, p in enumerate(pred1) if int(p) == target]
    succ_mask_intervals = [succ_mask_intervals[i] for i in keep]
    succ_masks = [succ_masks[i] for i in keep]
    n_cand = len(succ_masks)
    _, marg2 = ab._batch_evals(
        model, x, working_windows, components, succ_masks, target
    )
    min_margin_work = np.min(marg2, axis=1)
    # Held-out transport.
    if len(heldout_windows) == 2:
        hp, _ = ab._batch_evals(
            model, x, heldout_windows, components, succ_masks, target
        )
        transport = np.all(hp == target, axis=1)
    else:
        transport = np.zeros(n_cand, dtype=bool)
    # Wrong-class donors.
    wrong_any = np.zeros(n_cand, dtype=bool)
    wrong_count = np.zeros(n_cand, dtype=int)
    if wrong_groups:
        flat_wrong = [w for grp in wrong_groups for w in grp]
        wp, _ = ab._batch_evals(
            model, x, flat_wrong, components, succ_masks, target
        )
        for gi in range(len(wrong_groups)):
            cols = [2 * gi, 2 * gi + 1]
            both = np.all(wp[:, cols] == target, axis=1)
            wrong_any |= both
            wrong_count += both.astype(int)

    def random_maps(
        random_lists: dict[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]],
    ) -> tuple[dict[tuple[tuple[int, int], ...], bool], dict[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]]]:
        unique: set[tuple[tuple[int, int], ...]] = set()
        per_cand: dict[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]] = {}
        for m in succ_mask_intervals:
            items = random_lists.get(m, [])
            per_cand[m] = items
            unique.update(items)
        if not unique:
            return {}, per_cand
        unique_sorted = sorted(unique)
        idx_masks = [to_idx_mask(m) for m in unique_sorted]
        rp, _ = ab._batch_evals(
            model, x, working_windows, components, idx_masks, target
        )
        mp = {
            m: bool(np.all(rp[i] == target))
            for i, m in enumerate(unique_sorted)
        }
        return mp, per_cand

    final_rand_map, final_per_cand = random_maps(final_random)
    rank_rand_map, rank_per_cand = random_maps(rank_random)
    if include_interval_controls:
        final_int_map, final_int_per_cand = random_maps(
            final_interval_random
        )
        rank_int_map, rank_int_per_cand = random_maps(
            rank_interval_random
        )
    else:
        final_int_map, final_int_per_cand = {}, {}
        rank_int_map, rank_int_per_cand = {}, {}
    # Minimality by deleting each interval.
    deletions = []
    del_map = []
    for i, m_idx in enumerate(succ_masks):
        if len(m_idx) == 1:
            del_map.append(None)
            continue
        idxs = []
        for pos in range(len(m_idx)):
            red = m_idx[:pos] + m_idx[pos + 1:]
            pos0 = len(deletions)
            deletions.append(red)
            idxs.append(pos0)
        del_map.append(idxs)
    if deletions:
        dp, _ = ab._batch_evals(
            model, x, working_windows, components, deletions, target
        )
        del_both = np.all(dp == target, axis=1)
    else:
        del_both = np.zeros(0, dtype=bool)
    minimal = np.ones(n_cand, dtype=bool)
    for i, idxs in enumerate(del_map):
        if idxs and any(bool(del_both[j]) for j in idxs):
            minimal[i] = False
    # Seam/range edits on all four donors.
    edits_by_cand = [
        [
            base.splice(x, d, components, list(m_idx), taper=TAPER)
            for d in (working_windows + heldout_windows)
        ]
        for m_idx in succ_masks
    ]
    seam_final_pass = np.zeros(n_cand, dtype=bool)
    seam_working_pass = np.zeros(n_cand, dtype=bool)
    seam_ratio = np.zeros(n_cand, dtype=float)
    range_out = np.zeros(n_cand, dtype=int)
    for i, m_idx in enumerate(succ_masks):
        comps = [components[b] for b in m_idx]
        ok, ratio, rout = ab._seam_range(
            edits_by_cand[i], x.shape, comps, q99,
            train_min, train_max,
        )
        seam_final_pass[i] = ok
        seam_ratio[i] = ratio
        range_out[i] = rout
        okw, _, _ = ab._seam_range(
            edits_by_cand[i], x.shape, comps, q99,
            train_min, train_max, use_donor_indices=[0, 1],
        )
        seam_working_pass[i] = okw
    # Noise final and ranking.
    noise_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 1000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, components, succ_masks, target
        )
        noise_count += np.all(npred == target, axis=1).astype(int)
    noise_stable = noise_count >= 4
    noise_rank_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 20000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, components, succ_masks, target
        )
        noise_rank_count += np.all(npred == target, axis=1).astype(int)
    # Delay unchanged and equivariant.
    shift = max(1, int(round(0.10 * x.shape[0])))
    x_shift = base._shift_edge(x, shift)
    w_shift = [base._shift_edge(d, shift) for d in working_windows]
    dp_unch, _ = ab._batch_evals(
        model, x_shift, w_shift, components, succ_masks, target
    )
    delay_unchanged = np.all(dp_unch == target, axis=1)
    equiv_edits = []
    for i in range(n_cand):
        for j in range(2):
            equiv_edits.append(
                base._shift_edge(edits_by_cand[i][j], shift)
            )
    eq_probs = model.predict_proba(np.stack(equiv_edits))
    eq_pred = model.classes_[
        np.argmax(eq_probs, axis=1)
    ].reshape(n_cand, 2)
    delay_equivariant = np.all(eq_pred == target, axis=1)

    candidates = []
    for i, m in enumerate(succ_mask_intervals):
        rand_any = any(
            final_rand_map.get(rm, False)
            for rm in final_per_cand.get(m, [])
        )
        spec_final = (not bool(wrong_any[i])) and (not rand_any)
        strong_ex = bool(
            transport[i] and minimal[i] and spec_final
            and seam_final_pass[i] and noise_stable[i]
        )
        strong_delay = bool(strong_ex and delay_unchanged[i])
        rank_rand_any = any(
            rank_rand_map.get(rm, False)
            for rm in rank_per_cand.get(m, [])
        )
        spec_ranking = (
            (not bool(wrong_any[i])) and (not rank_rand_any)
        )
        if include_interval_controls:
            int_rand_any = any(
                final_int_map.get(rm, False)
                for rm in final_int_per_cand.get(m, [])
            )
            spec_interval = (
                (not bool(wrong_any[i])) and (not int_rand_any)
            )
            rank_int_any = any(
                rank_int_map.get(rm, False)
                for rm in rank_int_per_cand.get(m, [])
            )
            spec_ranking_interval = (
                (not bool(wrong_any[i])) and (not rank_int_any)
            )
        else:
            int_rand_any = False
            spec_interval = bool(spec_final)
            spec_ranking_interval = bool(spec_ranking)
        strong_interval = bool(
            transport[i] and minimal[i] and spec_interval
            and seam_final_pass[i] and noise_stable[i]
        )
        strong_robust = bool(strong_ex and spec_interval)
        extra = {}
        if include_interval_controls:
            extra = {
                "specificity_interval_pass": bool(spec_interval),
                "specificity_ranking_interval_pass": bool(
                    spec_ranking_interval
                ),
                "random_interval_both_flip": int(sum(
                    bool(final_int_map.get(rm, False))
                    for rm in final_int_per_cand.get(m, [])
                )),
                "random_interval_tested": int(
                    len(final_int_per_cand.get(m, []))
                ),
                "random_ranking_interval_both_flip": int(sum(
                    bool(rank_int_map.get(rm, False))
                    for rm in rank_int_per_cand.get(m, [])
                )),
                "random_ranking_interval_tested": int(
                    len(rank_int_per_cand.get(m, []))
                ),
                "strong_except_delay_interval": bool(strong_interval),
                "strong_except_delay_robust": bool(strong_robust),
                "strong_with_delay_interval": bool(
                    strong_interval and delay_unchanged[i]
                ),
                "strong_with_delay_robust": bool(
                    strong_robust and delay_unchanged[i]
                ),
            }
        candidates.append({
            "intervals": [[int(a), int(b)] for a, b in m],
            "mask_size": int(len(m)),
            "total_changed_samples": int(sum(b - a for a, b in m)),
            "is_original_first_fit": bool(m == orig_ff_intervals),
            "is_original_ranked": bool(m == orig_rk_intervals),
            "transport_pass": bool(transport[i]),
            "wrong_any": bool(wrong_any[i]),
            "wrong_flip_classes": int(wrong_count[i]),
            "random_any_size": bool(rand_any),
            "random_both_flip": int(sum(
                bool(final_rand_map.get(rm, False))
                for rm in final_per_cand.get(m, [])
            )),
            "random_tested": int(len(final_per_cand.get(m, []))),
            "specificity_pass": bool(spec_final),
            "specificity_ranking_pass": bool(spec_ranking),
            "random_ranking_both_flip": int(sum(
                bool(rank_rand_map.get(rm, False))
                for rm in rank_per_cand.get(m, [])
            )),
            "random_ranking_tested": int(
                len(rank_per_cand.get(m, []))
            ),
            "minimal": bool(minimal[i]),
            "seam_pass": bool(seam_final_pass[i]),
            "seam_working_pass": bool(seam_working_pass[i]),
            "seam_max_ratio_q99": float(seam_ratio[i]),
            "range_out_values": int(range_out[i]),
            "noise_both_flip": int(noise_count[i]),
            "noise_ranking_both_flip": int(noise_rank_count[i]),
            "noise_stable": bool(noise_stable[i]),
            "delay_pass_unchanged": bool(delay_unchanged[i]),
            "delay_pass_equivariant": bool(delay_equivariant[i]),
            "min_target_margin_working": float(min_margin_work[i]),
            "strong_except_delay": strong_ex,
            "strong_with_delay": strong_delay,
            **extra,
        })

    def as_selection(c: dict[str, Any]) -> dict[str, Any]:
        return {
            **{k: c[k] for k in (
                "intervals", "mask_size", "total_changed_samples",
                "transport_pass", "specificity_pass", "minimal",
                "seam_pass", "noise_stable", "strong_except_delay",
                "strong_with_delay", "delay_pass_unchanged",
                "delay_pass_equivariant", "wrong_flip_classes",
                "random_both_flip",
            )},
            "status": _outcome(c),
            "issued": True,
        }

    def find(m: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        for c in candidates:
            if tuple(tuple(iv) for iv in c["intervals"]) == m:
                return c
        raise RuntimeError("original mask not found in candidates")

    orig_ff = find(orig_ff_intervals)
    orig_rk = find(orig_rk_intervals)
    refined_ff = candidates[0]
    refined_rk = candidates[0]
    best_key = _rank_key(refined_rk)
    for c in candidates[1:]:
        key = _rank_key(c)
        if key > best_key:
            best_key = key
            refined_rk = c
    oracle_ex = any(c["strong_except_delay"] for c in candidates)
    oracle_delay = any(c["strong_with_delay"] for c in candidates)
    record = {
        "seed": seed,
        "validation_position": validation_position,
        "predicted": pred,
        "target": target,
        "issued": True,
        "n_local_masks": len(local_masks_sorted),
        "n_candidates": n_cand,
        "original_first_fit": as_selection(orig_ff),
        "original_ranked": as_selection(orig_rk),
        "refined_first_fit": as_selection(refined_ff),
        "refined_ranked": as_selection(refined_rk),
        "oracle_except_delay": bool(oracle_ex),
        "oracle_with_delay": bool(oracle_delay),
        "candidates": candidates,
        "model_calls": int(model.n_calls_windows - calls0),
    }
    return record


def _summarize_selection(records: list[dict[str, Any]], method: str) -> dict[str, Any]:
    n = len(records)
    sel_recs = []
    for r in records:
        if not r.get("issued"):
            sel_recs.append({
                "issued": False, "status": r.get("status", "reference_refusal"),
                "strong_except_delay": False, "strong_with_delay": False,
                "transport_pass": False, "specificity_pass": False,
                "minimal": False, "seam_pass": False, "noise_stable": False,
                "delay_pass_unchanged": False, "delay_pass_equivariant": False,
                "mask_size": 0, "total_changed_samples": 0,
            })
            continue
        c = r[method]
        sel_recs.append({**c, "issued": True})
    issued = [r for r in sel_recs if r["issued"]]
    n_issued = len(issued)
    strong = sum(bool(r["strong_except_delay"]) for r in issued)
    strong_delay = sum(bool(r["strong_with_delay"]) for r in issued)
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "strong_except_delay_count": strong,
        "strong_except_delay_rate_all": strong / n if n else None,
        "strong_except_delay_rate_issued": (
            strong / n_issued if n_issued else None
        ),
        "strong_with_delay_count": strong_delay,
        "strong_with_delay_rate_all": strong_delay / n if n else None,
        "status_counts": dict(sorted(Counter(
            r["status"] for r in sel_recs
        ).items())),
        "transport_rate_issued": float(np.mean(
            [bool(r["transport_pass"]) for r in issued]
        )) if issued else None,
        "specificity_rate_issued": float(np.mean(
            [bool(r["specificity_pass"]) for r in issued]
        )) if issued else None,
        "minimal_rate_issued": float(np.mean(
            [bool(r["minimal"]) for r in issued]
        )) if issued else None,
        "seam_rate_issued": float(np.mean(
            [bool(r["seam_pass"]) for r in issued]
        )) if issued else None,
        "noise_rate_issued": float(np.mean(
            [bool(r["noise_stable"]) for r in issued]
        )) if issued else None,
        "delay_unchanged_rate_issued": float(np.mean(
            [bool(r["delay_pass_unchanged"]) for r in issued]
        )) if issued else None,
        "delay_equivariant_rate_issued": float(np.mean(
            [bool(r["delay_pass_equivariant"]) for r in issued]
        )) if issued else None,
        "mean_mask_size_issued": float(np.mean(
            [int(r["mask_size"]) for r in issued]
        )) if issued else None,
        "mean_total_changed_samples_issued": float(np.mean(
            [int(r["total_changed_samples"]) for r in issued]
        )) if issued else None,
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in records
            if r.get("issued") and r[method]["strong_except_delay"]
        ],
    }


def _paired_compare(
    records: list[dict[str, Any]],
    base_method: str,
    var_method: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    n = len(records)
    b = np.asarray([
        1.0 if (
            r.get("issued") and r[base_method]["strong_except_delay"]
        ) else 0.0
        for r in records
    ])
    v = np.asarray([
        1.0 if (
            r.get("issued") and r[var_method]["strong_except_delay"]
        ) else 0.0
        for r in records
    ])
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(records), size=len(records))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    return {
        "n_pairs": n,
        "base_count": int(b.sum()),
        "variant_count": int(v.sum()),
        "gained": int(((v == 1) & (b == 0)).sum()),
        "lost": int(((v == 0) & (b == 1)).sum()),
        "delta_pp": float((v - b).mean() * 100.0),
        "ci95_low_pp": float(np.percentile(boot, 2.5)),
        "ci95_high_pp": float(np.percentile(boot, 97.5)),
    }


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
    reference = json.loads((ROOT / REFERENCE_REPORT).read_text())
    ref_records = reference["records"]
    ref_by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in ref_records:
        ref_by_seed.setdefault(int(r["seed"]), []).append(r)
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    edges = np.linspace(0, windows.shape[1], TIME_BINS + 1, dtype=int)
    records: list[dict[str, Any]] = []
    for seed in sorted(ref_by_seed):
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        candidates_by_class = _donor_candidates_for_model(
            model, windows, tr, y
        )
        val_probs = model.predict_proba(windows[va])
        val_pred = model.classes_[np.argmax(val_probs, axis=1)]
        train_std = windows[tr].std(axis=(0, 1))
        train_min = windows[tr].min(axis=(0, 1))
        train_max = windows[tr].max(axis=(0, 1))
        q99 = train_adjacent_q99(windows[tr])
        for r in ref_by_seed[seed]:
            vpos = int(r["validation_position"])
            if int(val_pred[vpos]) != int(r["predicted"]):
                raise RuntimeError("prediction mismatch")
            if not r.get("issued"):
                records.append({
                    "seed": seed,
                    "validation_position": vpos,
                    "predicted": int(r["predicted"]),
                    "target": int(r["target"]),
                    "issued": False,
                    "status": "reference_refusal",
                    "n_local_masks": 0,
                    "n_candidates": 0,
                    "model_calls": 0,
                })
                continue
            x = windows[int(r["official_train_index"])]
            target = int(r["target"])
            pred = int(r["predicted"])
            working = [int(v) for v in r["working_donors"]]
            heldout = [int(v) for v in r["heldout_donors"]]
            working_windows = [windows[i] for i in working]
            heldout_windows = [windows[i] for i in heldout]
            wrong_groups = []
            for c in range(len(classes)):
                if c in {pred, target}:
                    continue
                w, _ = audit_pick_donors(
                    x, windows, candidates_by_class[c]
                )
                if len(w) >= 2:
                    wrong_groups.append([windows[i] for i in w[:2]])
            orig_ff = _mask_intervals_from_bins(
                r["first_fit"]["mask_bins"], edges
            )
            orig_rk = _mask_intervals_from_bins(
                r["ranked"]["mask_bins"], edges
            )
            rec = _audit_local_pair(
                model=model, x=x,
                working_windows=working_windows,
                heldout_windows=heldout_windows,
                wrong_groups=wrong_groups,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=vpos,
                pred=pred, target=target, classes=classes,
                orig_ff_intervals=orig_ff,
                orig_rk_intervals=orig_rk,
                edges=edges,
            )
            records.append(rec)
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)
    ref_by_key = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in ref_records
    }
    original_reproduces = True
    for r in records:
        if not r.get("issued"):
            continue
        ref_r = ref_by_key[(int(r["seed"]), int(r["validation_position"]))]
        for method in ("first_fit", "ranked"):
            sel = r[f"original_{method}"]
            ref_sel = ref_r[method]
            for field in (
                "transport_pass", "specificity_pass", "minimal",
                "seam_pass", "noise_stable", "strong_except_delay",
                "strong_with_delay", "delay_pass_unchanged",
                "delay_pass_equivariant",
            ):
                if bool(sel[field]) != bool(ref_sel[field]):
                    original_reproduces = False
                    break
            if not original_reproduces:
                break
        if not original_reproduces:
            break
    if not original_reproduces:
        raise RuntimeError(
            "original masks do not reproduce baseline gates under "
            "bin-grid random controls"
        )
    methods = [
        "original_first_fit", "original_ranked",
        "refined_first_fit", "refined_ranked",
    ]
    selections = {
        m: _summarize_selection(records, m) for m in methods
    }
    issued_recs = [r for r in records if r.get("issued")]
    oracle_ex = [r for r in issued_recs if r.get("oracle_except_delay")]
    oracle_delay = [r for r in issued_recs if r.get("oracle_with_delay")]
    selections["local_oracle_except_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_except_delay_count": len(oracle_ex),
        "strong_except_delay_rate_all": len(oracle_ex) / len(records),
        "strong_except_delay_rate_issued": (
            len(oracle_ex) / len(issued_recs) if issued_recs else None
        ),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in oracle_ex
        ],
    }
    selections["local_oracle_with_delay"] = {
        "n_pairs": len(records),
        "n_issued": len(issued_recs),
        "strong_with_delay_count": len(oracle_delay),
        "strong_with_delay_rate_all": len(oracle_delay) / len(records),
        "strong_pairs": [
            [int(r["seed"]), int(r["validation_position"])]
            for r in oracle_delay
        ],
    }
    all_candidates = [
        c for r in issued_recs for c in r.get("candidates", [])
    ]
    candidate_tiers = {
        "total": len(all_candidates),
        "transport_pass": sum(
            1 for c in all_candidates if c["transport_pass"]
        ),
        "specificity_pass": sum(
            1 for c in all_candidates if c["specificity_pass"]
        ),
        "minimal": sum(1 for c in all_candidates if c["minimal"]),
        "seam_pass": sum(
            1 for c in all_candidates if c["seam_pass"]
        ),
        "noise_stable": sum(
            1 for c in all_candidates if c["noise_stable"]
        ),
        "strong_except_delay": sum(
            1 for c in all_candidates if c["strong_except_delay"]
        ),
        "strong_with_delay": sum(
            1 for c in all_candidates if c["strong_with_delay"]
        ),
    }
    paired = {
        "refined_first_fit_vs_original_first_fit": _paired_compare(
            records, "original_first_fit", "refined_first_fit"
        ),
        "refined_ranked_vs_original_ranked": _paired_compare(
            records, "original_ranked", "refined_ranked"
        ),
        "refined_first_fit_vs_refined_ranked": _paired_compare(
            records, "refined_first_fit", "refined_ranked"
        ),
    }
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "reference_report": str(REFERENCE_REPORT),
        "n_pairs": len(records),
        "n_issued_reference": len(issued_recs),
        "max_shift_samples": MAX_SHIFT,
        "min_interval_length": MIN_LEN,
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "same_issued_pairs_as_reference": len(issued_recs) == sum(
                1 for r in ref_records if r.get("issued")
            ),
            "original_masks_reproduce_baseline_gates": original_reproduces,
        },
        "selections": selections,
        "candidate_tiers_local": candidate_tiers,
        "paired": paired,
        "records": records,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


# Local wrapper to keep the donor-picking call visible in this script.
def audit_pick_donors(x, windows, candidates):
    from scripts import run_counterfactual_card_audit as audit
    return audit._pick_donors(x, windows, candidates)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_boundary_refinement_2026_12_18"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "candidate_tiers_local": r["candidate_tiers_local"],
        "selections": {
            k: {
                "issued": v.get("n_issued"),
                "strong_ex": v.get("strong_except_delay_count"),
                "strong_delay": v.get("strong_with_delay_count"),
                "strong_pairs": v.get("strong_pairs"),
            }
            for k, v in r["selections"].items()
        },
        "paired": r["paired"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
