#!/usr/bin/env python3
"""ElectricDevices ablation: first-fit vs ranked vs oracle card selection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from beaconxai.verified_counterfactual import splice
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit

PROTOCOL = "artifacts/card_audit_ablation_protocol_2026-12-18.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
DATASET = "electric_devices"
CASES_PER_SPLIT = 12
TIME_BINS = 10
TAPER = 2


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _preds_and_margins(
    model: base.FeatureExtraTrees,
    x: np.ndarray,
    donor_windows: list[np.ndarray],
    components,
    mask: tuple[int, ...],
    target: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not donor_windows:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=float)
    edits = [
        splice(x, d, components, list(mask), taper=TAPER)
        for d in donor_windows
    ]
    probs = model.predict_proba(np.stack(edits))
    pred = model.classes_[np.argmax(probs, axis=1)]
    other = probs.copy()
    other[:, int(target)] = -np.inf
    margins = probs[:, int(target)] - other.max(axis=1)
    return np.asarray(pred, dtype=int), np.asarray(margins, dtype=float)


def _batch_evals(
    model: base.FeatureExtraTrees,
    x: np.ndarray,
    donor_windows: list[np.ndarray],
    components,
    masks: list[tuple[int, ...]],
    target: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate all masks x donor_windows; shape [len(masks), len(donors)]."""
    M = len(masks)
    D = len(donor_windows)
    if M == 0 or D == 0:
        return np.zeros((M, D), dtype=int), np.zeros((M, D), dtype=float)
    edits = [
        splice(x, d, components, list(m), taper=TAPER)
        for m in masks
        for d in donor_windows
    ]
    probs = model.predict_proba(np.stack(edits))
    pred = model.classes_[np.argmax(probs, axis=1)].reshape(M, D)
    other = probs.copy()
    other[:, int(target)] = -np.inf
    margins = (probs[:, int(target)] - other.max(axis=1)).reshape(M, D)
    return np.asarray(pred, dtype=int), np.asarray(margins, dtype=float)


def _seam_range(
    edits: list[np.ndarray],
    x_shape: tuple[int, int],
    selected_components,
    q99: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    use_donor_indices: list[int] | None = None,
) -> tuple[bool, float, int]:
    seams = sorted({
        int(c.t0) for c in selected_components
        if 1 < int(c.t0) < x_shape[0]
    } | {
        int(c.t1) for c in selected_components
        if 1 < int(c.t1) < x_shape[0]
    })
    chosen = edits if use_donor_indices is None else [
        edits[i] for i in use_donor_indices
    ]
    exceeds = False
    max_ratio = 0.0
    for edit in chosen:
        if seams:
            sa = np.asarray(seams, dtype=int)
            jumps = np.abs(edit[sa] - edit[sa - 1])
            ratios = jumps / q99[None, :]
            max_ratio = max(max_ratio, float(ratios.max()))
            if bool(np.any(jumps > q99[None, :])):
                exceeds = True
    sel_time = np.zeros(x_shape[0], dtype=bool)
    for c in selected_components:
        sel_time[c.t0:c.t1] = True
    vals = np.concatenate([e[sel_time] for e in chosen], axis=0)
    range_out = int(np.sum(
        (vals < train_min[None, :]) | (vals > train_max[None, :])
    ))
    return (not exceeds and range_out == 0), max_ratio, range_out


def _summary_for_selection(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build explicit pass/fail/skip funnel for a selection method."""
    n = len(records)
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)
    def gate(xs, key):
        passed = [r for r in xs if bool(r.get(key))]
        return {
            "pass": len(passed),
            "fail": len(xs) - len(passed),
            "skip": n - len(xs),
            "pass_rate_evaluated": (
                float(len(passed) / len(xs)) if xs else None
            ),
            "pass_rate_all": float(len(passed) / n) if n else None,
        }
    after_transport = [r for r in issued if r.get("transport_pass")]
    after_minimal = [r for r in after_transport if r.get("minimal")]
    after_spec = [r for r in after_minimal if r.get("specificity_pass")]
    after_seam = [r for r in after_spec if r.get("seam_pass")]
    after_noise = [r for r in after_seam if r.get("noise_stable")]
    after_delay = [r for r in after_noise if r.get("delay_pass_unchanged")]
    status_counts: dict[str, int] = {}
    for r in records:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": float(n_issued / n) if n else None,
        "funnel": {
            "pairs": {"total": n},
            "issued": {
                "pass": n_issued, "fail": n - n_issued, "skip": 0,
                "pass_rate": float(n_issued / n) if n else None,
            },
            "transport": gate(issued, "transport_pass"),
            "minimal": gate(after_transport, "minimal"),
            "specificity": gate(after_minimal, "specificity_pass"),
            "seam_range": gate(after_spec, "seam_pass"),
            "noise": gate(after_seam, "noise_stable"),
            "strong_except_delay": {
                "pass": len(after_noise), "fail": 0,
                "skip": n - len(after_noise),
                "pass_rate_all": float(len(after_noise) / n) if n else None,
            },
            "delay_unchanged": gate(after_noise, "delay_pass_unchanged"),
            "strong_with_delay": {
                "pass": len(after_delay),
                "fail": len(after_noise) - len(after_delay),
                "skip": n - len(after_noise),
                "pass_rate_all": float(len(after_delay) / n) if n else None,
            },
        },
        "status_counts": status_counts,
        "strong_except_delay_rate_all": (
            float(len(after_noise) / n) if n else None
        ),
        "strong_except_delay_rate_issued": (
            float(len(after_noise) / n_issued) if n_issued else None
        ),
        "strong_with_delay_rate_all": (
            float(len(after_delay) / n) if n else None
        ),
        "strong_with_delay_rate_issued": (
            float(len(after_delay) / n_issued) if n_issued else None
        ),
        "transport_rate_issued": (
            float(len(after_transport) / n_issued) if n_issued else None
        ),
        "specificity_rate_issued": (
            float(np.mean([bool(r.get("specificity_pass")) for r in issued]))
            if issued else None
        ),
        "minimal_rate_issued": (
            float(np.mean([bool(r.get("minimal")) for r in issued]))
            if issued else None
        ),
        "seam_pass_rate_issued": (
            float(np.mean([bool(r.get("seam_pass")) for r in issued]))
            if issued else None
        ),
        "noise_stable_rate_issued": (
            float(np.mean([bool(r.get("noise_stable")) for r in issued]))
            if issued else None
        ),
        "delay_unchanged_rate_issued": (
            float(np.mean([bool(r.get("delay_pass_unchanged")) for r in issued]))
            if issued else None
        ),
        "delay_equivariant_rate_issued": (
            float(np.mean([bool(r.get("delay_pass_equivariant")) for r in issued]))
            if issued else None
        ),
        "delay_recomputed_rate_issued": (
            float(np.mean([bool(r.get("delay_recomputed_pass")) for r in issued]))
            if issued else None
        ),
        "mean_candidates": (
            float(np.mean([r.get("n_candidates", 0) for r in records]))
            if records else None
        ),
        "strong_except_delay_count": int(len(after_noise)),
        "strong_with_delay_count": int(len(after_delay)),
    }


def _audit_all_candidates(
    *,
    model: base.FeatureExtraTrees,
    windows: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    components,
    masks: list[tuple[int, ...]],
    train_candidates_by_class: dict[int, np.ndarray],
    train_std: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    q99: np.ndarray,
    seed: int,
    validation_position: int,
    pred: int,
    target: int,
    probs_base: np.ndarray,
    classes: list[str],
    rng: np.random.Generator,
    fixed_working: list[int] | None = None,
    fixed_heldout: list[int] | None = None,
) -> dict[str, Any]:
    official_index = int(va[validation_position])
    x = windows[official_index]
    calls0 = int(model.n_calls_windows)
    if fixed_working is not None and fixed_heldout is not None:
        working = list(fixed_working)
        heldout = list(fixed_heldout)
    else:
        working, heldout = audit._pick_donors(
            x, windows, train_candidates_by_class[target]
        )
    base_rec: dict[str, Any] = {
        "seed": seed, "dataset": DATASET,
        "validation_position": validation_position,
        "official_train_index": official_index,
        "predicted": pred, "target": target,
        "true_label": int(y[official_index]),
        "issued": False,
        "n_candidates": 0,
        "status": "refusal",
        "model_calls": 0,
    }
    if len(working) < 2:
        base_rec["reason"] = "insufficient_target_donors"
        base_rec["model_calls"] = int(model.n_calls_windows - calls0)
        return base_rec
    working_windows = [windows[i] for i in working]
    heldout_windows = [windows[i] for i in heldout]
    # 1) Evaluate all masks on both working donors.
    masks_sorted = sorted(masks, key=lambda m: (len(m), m))
    pred0, _ = _batch_evals(
        model, x, [working_windows[0]], components, masks_sorted, target
    )
    pred0 = pred0[:, 0]
    cand_idx = [i for i, p in enumerate(pred0) if int(p) == target]
    if not cand_idx:
        base_rec["reason"] = "no_working_mask"
        base_rec["model_calls"] = int(model.n_calls_windows - calls0)
        return base_rec
    cand_masks = [masks_sorted[i] for i in cand_idx]
    pred1, _ = _batch_evals(
        model, x, [working_windows[1]], components, cand_masks, target
    )
    pred1 = pred1[:, 0]
    succ_mask = [m for m, p in zip(cand_masks, pred1) if int(p) == target]
    if not succ_mask:
        base_rec["reason"] = "no_working_mask"
        base_rec["model_calls"] = int(model.n_calls_windows - calls0)
        return base_rec
    n_cand = len(succ_mask)
    # Working margins from both working donors (pos target probability).
    _, marg2 = _batch_evals(
        model, x, working_windows, components, succ_mask, target
    )
    min_margin_work = np.min(marg2, axis=1)
    # 2) Held-out transport.
    if len(heldout_windows) == 2:
        hp, _ = _batch_evals(
            model, x, heldout_windows, components, succ_mask, target
        )
        transport = np.all(hp == target, axis=1)
    else:
        transport = np.zeros(n_cand, dtype=bool)
    # 3) Wrong-class donors (all classes except A and B, two working donors).
    wrong_groups = []
    for c in range(len(classes)):
        if c in {pred, target}:
            continue
        w, _ = audit._pick_donors(
            x, windows, train_candidates_by_class[c]
        )
        if len(w) >= 2:
            wrong_groups.append([windows[i] for i in w[:2]])
    wrong_any = np.zeros(n_cand, dtype=bool)
    wrong_count = np.zeros(n_cand, dtype=int)
    if wrong_groups:
        flat_wrong = [w for grp in wrong_groups for w in grp]
        wp, _ = _batch_evals(
            model, x, flat_wrong, components, succ_mask, target
        )
        for gi in range(len(wrong_groups)):
            cols = [2 * gi, 2 * gi + 1]
            both = np.all(wp[:, cols] == target, axis=1)
            wrong_any |= both
            wrong_count += both.astype(int)
    # 4) Random same-size mask controls, using the same RNG/procedure as
    # the audit benchmark: fresh rng(seed+vpos) per candidate mask, 10 draws,
    # skipping duplicates and the candidate mask itself. All unique random
    # masks are evaluated once on the working donors.
    random_lists: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    all_random: set[tuple[int, ...]] = set()
    for m in succ_mask:
        rr = np.random.default_rng(seed + validation_position)
        rms = []
        seen = set()
        for _ in range(10):
            rb = tuple(sorted(rr.choice(
                TIME_BINS, size=len(m), replace=False
            ).tolist()))
            if rb == m or rb in seen:
                continue
            seen.add(rb)
            rms.append(rb)
        random_lists[m] = rms
        all_random.update(rms)
    if all_random:
        all_random_list = sorted(all_random, key=lambda m: (len(m), m))
        rp, _ = _batch_evals(
            model, x, working_windows, components,
            all_random_list, target
        )
        random_both_map = {
            rb: bool(np.all(rp[i] == target))
            for i, rb in enumerate(all_random_list)
        }
    else:
        random_both_map = {}

    def random_control(mask: tuple[int, ...]) -> tuple[bool, int, int]:
        controls = random_lists.get(mask, [])
        n_both = sum(
            1 for rb in controls if random_both_map.get(rb, False)
        )
        return bool(n_both > 0), int(n_both), len(controls)

    # Separate random controls for working-only ranking (disjoint seed).
    rank_random_lists: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    all_rank_random: set[tuple[int, ...]] = set()
    for m in succ_mask:
        rr = np.random.default_rng(
            seed + validation_position + 7000
        )
        rms = []
        seen = set()
        for _ in range(10):
            rb = tuple(sorted(rr.choice(
                TIME_BINS, size=len(m), replace=False
            ).tolist()))
            if rb == m or rb in seen:
                continue
            seen.add(rb)
            rms.append(rb)
        rank_random_lists[m] = rms
        all_rank_random.update(rms)
    if all_rank_random:
        all_rank_list = sorted(
            all_rank_random, key=lambda m: (len(m), m)
        )
        rp_rank, _ = _batch_evals(
            model, x, working_windows, components,
            all_rank_list, target
        )
        rank_random_both_map = {
            rb: bool(np.all(rp_rank[i] == target))
            for i, rb in enumerate(all_rank_list)
        }
    else:
        rank_random_both_map = {}

    def ranking_random_control(
        mask: tuple[int, ...]
    ) -> tuple[bool, int, int]:
        controls = rank_random_lists.get(mask, [])
        n_both = sum(
            1 for rb in controls
            if rank_random_both_map.get(rb, False)
        )
        return bool(n_both > 0), int(n_both), len(controls)
    # 5) Clean edits for seams/range and equivariant delay.
    edits_by_cand = [
        [splice(x, d, components, list(m), taper=TAPER)
         for d in (working_windows + heldout_windows)]
        for m in succ_mask
    ]
    seam_final_pass = np.zeros(n_cand, dtype=bool)
    seam_working_pass = np.zeros(n_cand, dtype=bool)
    seam_ratio = np.zeros(n_cand, dtype=float)
    range_out = np.zeros(n_cand, dtype=int)
    for i, m in enumerate(succ_mask):
        comps = [components[b] for b in m]
        ok, ratio, rout = _seam_range(
            edits_by_cand[i], x.shape, comps, q99,
            train_min, train_max,
        )
        seam_final_pass[i] = ok
        seam_ratio[i] = ratio
        range_out[i] = rout
        okw, _, _ = _seam_range(
            edits_by_cand[i], x.shape, comps, q99,
            train_min, train_max, use_donor_indices=[0, 1],
        )
        seam_working_pass[i] = okw
    # 6) Minimality by single-bin deletion (working donors).
    deletions = []
    del_map = []
    for i, m in enumerate(succ_mask):
        if len(m) == 1:
            del_map.append(None)
            continue
        idxs = []
        for b in m:
            red = tuple(v for v in m if v != b)
            pos0 = len(deletions)
            deletions.append((i, red))
            idxs.append(pos0)
        del_map.append(idxs)
    if deletions:
        del_masks = [red for _, red in deletions]
        dp, _ = _batch_evals(
            model, x, working_windows, components, del_masks, target
        )
        del_both = np.all(dp == target, axis=1)
    else:
        del_both = np.zeros(0, dtype=bool)
    minimal = np.ones(n_cand, dtype=bool)
    for i, idxs in enumerate(del_map):
        if idxs and any(bool(del_both[j]) for j in idxs):
            minimal[i] = False
    # 7) Noise stability on working donors (5 seeds).
    noise_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 1000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = _batch_evals(
            model, xn, working_windows, components, succ_mask, target
        )
        noise_count += np.all(npred == target, axis=1).astype(int)
    noise_stable = noise_count >= 4
    # Separate noise controls for working-only ranking (disjoint seeds).
    noise_rank_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 20000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = _batch_evals(
            model, xn, working_windows, components, succ_mask, target
        )
        noise_rank_count += np.all(npred == target, axis=1).astype(int)
    # 8) Delay modes.
    shift = max(1, int(round(0.10 * x.shape[0])))
    x_shift = base._shift_edge(x, shift)
    w_shift = [base._shift_edge(d, shift) for d in working_windows]
    dp_unch, _ = _batch_evals(
        model, x_shift, w_shift, components, succ_mask, target
    )
    delay_unchanged = np.all(dp_unch == target, axis=1)
    # Equivariant: shift clean edited working windows (signal+mask together).
    equiv_edits = []
    for i in range(n_cand):
        for j in range(2):
            equiv_edits.append(base._shift_edge(edits_by_cand[i][j], shift))
    eq_probs = model.predict_proba(np.stack(equiv_edits))
    eq_pred = model.classes_[np.argmax(eq_probs, axis=1)].reshape(n_cand, 2)
    delay_equivariant = np.all(eq_pred == target, axis=1)
    # Recomputed on shifted working donors, tested on shifted heldout.
    recomputed_mask, _ = base._search_mask(
        model, x_shift, w_shift, components, target, masks
    )
    if recomputed_mask is not None and len(heldout_windows) == 2:
        h_shift = [base._shift_edge(d, shift) for d in heldout_windows]
        rp, _ = _batch_evals(
            model, x_shift, h_shift, components,
            [recomputed_mask], target
        )
        delay_recomputed = bool(np.all(rp == target))
    else:
        delay_recomputed = False
    # 9) Candidate metrics and selections.
    candidates = []
    for i, m in enumerate(succ_mask):
        sz = len(m)
        rand_any, rand_both, rand_tested = random_control(m)
        spec_final = (
            (not bool(wrong_any[i]))
            and (not bool(rand_any))
        )
        strong_ex = bool(
            transport[i] and minimal[i] and spec_final
            and seam_final_pass[i] and noise_stable[i]
        )
        strong_delay = bool(strong_ex and delay_unchanged[i])
        rank_rand_any, rank_rand_both, rank_rand_tested = (
            ranking_random_control(m)
        )
        spec_ranking = (
            (not bool(wrong_any[i]))
            and (not bool(rank_rand_any))
        )
        candidates.append({
            "mask_bins": [int(v) for v in m],
            "mask_size": int(sz),
            "transport_pass": bool(transport[i]),
            "wrong_any": bool(wrong_any[i]),
            "wrong_flip_classes": int(wrong_count[i]),
            "random_any_size": bool(rand_any),
            "random_both_flip": int(rand_both),
            "random_tested": int(rand_tested),
            "specificity_pass": bool(spec_final),
            "specificity_ranking_pass": bool(spec_ranking),
            "random_ranking_both_flip": int(rank_rand_both),
            "random_ranking_tested": int(rank_rand_tested),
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
        })

    def outcome(c: dict[str, Any]) -> str:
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

    first_c = candidates[0]
    # Ranked selection uses working-only key (no heldout/delay).
    def rank_key(i: int):
        c = candidates[i]
        return (
            int(c["specificity_ranking_pass"]),
            int(c["seam_working_pass"]),
            int(c["minimal"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["mask_size"]),
        )
    ranked_idx = max(range(n_cand), key=rank_key)
    ranked_c = candidates[ranked_idx]
    oracle_ex = any(c["strong_except_delay"] for c in candidates)
    oracle_delay = any(c["strong_with_delay"] for c in candidates)
    # Pair-level delay recomputed independent of selected candidate.
    def as_record(c: dict[str, Any]) -> dict[str, Any]:
        return {
            **{k: c[k] for k in (
                "mask_bins", "mask_size", "transport_pass",
                "specificity_pass", "minimal", "seam_pass",
                "noise_stable", "strong_except_delay",
                "strong_with_delay",
            )},
            "wrong_flip_classes": c["wrong_flip_classes"],
            "random_both_flip": int(c["random_any_size"]),
            "delay_pass_unchanged": c["delay_pass_unchanged"],
            "delay_pass_equivariant": c["delay_pass_equivariant"],
            "delay_recomputed_pass": bool(delay_recomputed),
            "status": outcome(c),
            "issued": True,
        }
    record = {
        "seed": seed, "dataset": DATASET,
        "validation_position": validation_position,
        "official_train_index": official_index,
        "predicted": pred, "target": target,
        "true_label": int(y[official_index]),
        "issued": True,
        "n_candidates": int(n_cand),
        "working_donors": working,
        "heldout_donors": heldout,
        "delay_recomputed_mask_bins": (
            None if recomputed_mask is None
            else [int(v) for v in recomputed_mask]
        ),
        "delay_recomputed_pass": bool(delay_recomputed),
        "first_fit": as_record(first_c),
        "ranked": as_record(ranked_c),
        "oracle_except_delay": bool(oracle_ex),
        "oracle_with_delay": bool(oracle_delay),
        "candidates": candidates,
        "model_calls": int(model.n_calls_windows - calls0),
    }
    return record


def run(
    out: Path,
    *,
    cache: Path,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    records: list[dict[str, Any]] = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[tr], y[tr]
        )
        train_pred = model.predict(windows[tr])
        candidates: dict[int, np.ndarray] = {}
        for c in range(len(classes)):
            ids = tr[y[tr] == c]
            if len(ids) == 0:
                candidates[c] = np.zeros(0, dtype=int)
                continue
            correct_positions = [
                p for p in np.flatnonzero(y[tr] == c)
                if int(train_pred[p]) == c
            ]
            correct_ids = tr[correct_positions]
            candidates[c] = (
                correct_ids if len(correct_ids) >= 4 else ids
            )
        val_probs = model.predict_proba(windows[va])
        val_pred = model.classes_[np.argmax(val_probs, axis=1)]
        train_std = windows[tr].std(axis=(0, 1))
        train_min = windows[tr].min(axis=(0, 1))
        train_max = windows[tr].max(axis=(0, 1))
        q99 = train_adjacent_q99(windows[tr])
        selected = audit._select_cases(
            va, y, len(classes), limit=CASES_PER_SPLIT
        )
        for vpos in selected:
            probs = val_probs[vpos]
            pred = int(val_pred[vpos])
            order = [int(c) for c in np.argsort(
                -probs, kind="stable"
            ) if int(c) != pred]
            if not order:
                continue
            target = order[0]
            rec = _audit_all_candidates(
                model=model, windows=windows, y=y, tr=tr, va=va,
                components=components, masks=masks,
                train_candidates_by_class=candidates,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                pred=pred, target=target, probs_base=probs,
                classes=classes,
                rng=np.random.default_rng(seed + 700 + int(vpos)),
            )
            records.append(rec)
        print(json.dumps({
            "seed": seed,
            "n_pairs": sum(1 for r in records if r["seed"] == seed),
            "elapsed": round(time.time() - t0, 1),
        }, ensure_ascii=False), flush=True)

    def pick_records(which: str) -> list[dict[str, Any]]:
        out_recs = []
        for r in records:
            if not r.get("issued"):
                out_recs.append({
                    **r,
                    "strong_except_delay": False,
                    "strong_with_delay": False,
                    "transport_pass": False,
                    "specificity_pass": False,
                    "minimal": False,
                    "seam_pass": False,
                    "noise_stable": False,
                    "delay_pass_unchanged": False,
                    "delay_pass_equivariant": False,
                    "delay_recomputed_pass": False,
                })
                continue
            if which == "oracle_except_delay":
                c = {
                    "status": (
                        "strong_except_delay"
                        if r["oracle_except_delay"] else "no_strong_candidate"
                    ),
                    "strong_except_delay": r["oracle_except_delay"],
                    "strong_with_delay": r["oracle_with_delay"],
                    "transport_pass": True,
                    "specificity_pass": True,
                    "minimal": True,
                    "seam_pass": True,
                    "noise_stable": True,
                    "delay_pass_unchanged": r["delay_recomputed_pass"],
                    "issued": True,
                    "dataset": DATASET,
                    "seed": r["seed"],
                    "validation_position": r["validation_position"],
                    "n_candidates": r["n_candidates"],
                    "model_calls": r["model_calls"],
                    "delay_pass_equivariant": r["delay_recomputed_pass"],
                    "delay_recomputed_pass": r["delay_recomputed_pass"],
                }
                out_recs.append(c)
            else:
                sel = r[which]
                out_recs.append({
                    **{k: v for k, v in r.items() if k != "candidates"},
                    **sel,
                    "seed": r["seed"],
                    "dataset": DATASET,
                    "validation_position": r["validation_position"],
                    "n_candidates": r["n_candidates"],
                    "model_calls": r["model_calls"],
                    "delay_pass_equivariant":
                        sel.get("delay_pass_equivariant", False),
                    "delay_recomputed_pass": r["delay_recomputed_pass"],
                })
        return out_recs

    selections = {
        "first_fit": _summary_for_selection(pick_records("first_fit")),
        "ranked": _summary_for_selection(pick_records("ranked")),
    }
    # Oracle summaries over non-refusal pairs.
    oracle_ex_pairs = [
        r for r in records if r.get("issued") and r.get("oracle_except_delay")
    ]
    oracle_delay_pairs = [
        r for r in records if r.get("issued") and r.get("oracle_with_delay")
    ]
    n = len(records)
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)
    selections["oracle_except_delay"] = {
        "n_pairs": n,
        "n_issued": n_issued,
        "strong_except_delay_count": len(oracle_ex_pairs),
        "strong_except_delay_rate_all": len(oracle_ex_pairs) / n if n else None,
        "strong_except_delay_rate_issued": (
            len(oracle_ex_pairs) / n_issued if n_issued else None
        ),
    }
    selections["oracle_with_delay"] = {
        "n_pairs": n,
        "n_issued": n_issued,
        "strong_with_delay_count": len(oracle_delay_pairs),
        "strong_with_delay_rate_all": (
            len(oracle_delay_pairs) / n if n else None
        ),
        "strong_with_delay_rate_issued": (
            len(oracle_delay_pairs) / n_issued if n_issued else None
        ),
    }
    all_candidates = [
        c for r in records if r.get("issued")
        for c in r.get("candidates", [])
    ]
    gate_oracle = {
        "any_transport": sum(
            1 for r in issued if any(c["transport_pass"] for c in r["candidates"])
        ),
        "any_specificity": sum(
            1 for r in issued if any(c["specificity_pass"] for c in r["candidates"])
        ),
        "any_minimal": sum(
            1 for r in issued if any(c["minimal"] for c in r["candidates"])
        ),
        "any_seam": sum(
            1 for r in issued if any(c["seam_pass"] for c in r["candidates"])
        ),
        "any_noise": sum(
            1 for r in issued if any(c["noise_stable"] for c in r["candidates"])
        ),
        "any_strong_except_delay": sum(
            1 for r in issued
            if any(c["strong_except_delay"] for c in r["candidates"])
        ),
        "any_strong_with_delay": sum(
            1 for r in issued
            if any(c["strong_with_delay"] for c in r["candidates"])
        ),
        "any_all_except_minimality": sum(
            1 for r in issued
            if any(
                c["transport_pass"] and c["specificity_pass"]
                and c["seam_pass"] and c["noise_stable"]
                for c in r["candidates"]
            )
        ),
        "n_issued": n_issued,
        "nonminimal_candidates_except_minimality": sum(
            1 for c in all_candidates
            if c["transport_pass"] and c["specificity_pass"]
            and c["seam_pass"] and c["noise_stable"]
            and not c["minimal"]
        ),
    }
    candidate_analysis = {
        "total_flip_candidates": len(all_candidates),
        "mean_flip_candidates_all_pairs": (
            len(all_candidates) / n if n else None
        ),
        "mean_flip_candidates_issued_pairs": (
            len(all_candidates) / n_issued if n_issued else None
        ),
        "candidate_tiers": {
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
        },
        "gate_oracle_pairs": gate_oracle,
    }
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "seeds": list(seeds),
        "cases_per_split": CASES_PER_SPLIT,
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "selections": selections,
        "candidate_analysis": candidate_analysis,
        "records": records,
        "wall_seconds": float(time.time() - t0),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    rows = []
    for r in records:
        for method in ("first_fit", "ranked"):
            if not r.get("issued"):
                continue
            c = r[method]
            rows.append({
                "seed": r["seed"],
                "validation_position": r["validation_position"],
                "method": method,
                "predicted": r["predicted"],
                "target": r["target"],
                "n_candidates": r["n_candidates"],
                "mask_bins": c.get("mask_bins"),
                "status": c.get("status"),
                "strong_except_delay": c.get("strong_except_delay"),
                "strong_with_delay": c.get("strong_with_delay"),
                "transport_pass": c.get("transport_pass"),
                "specificity_pass": c.get("specificity_pass"),
                "minimal": c.get("minimal"),
                "seam_pass": c.get("seam_pass"),
                "noise_stable": c.get("noise_stable"),
                "delay_unchanged": c.get("delay_pass_unchanged"),
                "delay_equivariant": c.get("delay_pass_equivariant"),
                "delay_recomputed": c.get("delay_recomputed_pass"),
                "model_calls": r["model_calls"],
            })
    if rows:
        fields = list(rows[0].keys())
        with (out / "summary.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_audit_ablation_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "n_pairs": r["n_pairs"],
        "n_issued": r["n_issued"],
        "coverage": r["coverage"],
        "selections": {
            k: {
                key: v.get(key)
                for key in (
                    "strong_except_delay_rate_all",
                    "strong_with_delay_rate_all",
                    "strong_except_delay_rate_issued",
                    "strong_with_delay_rate_issued",
                    "strong_except_delay_count",
                    "strong_with_delay_count",
                    "delay_unchanged_rate_issued",
                    "delay_equivariant_rate_issued",
                    "delay_recomputed_rate_issued",
                    "mean_candidates",
                )
            }
            for k, v in r["selections"].items()
        },
        "wall_seconds": r["wall_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
