#!/usr/bin/env python3
"""Prototype-donor BEACON cards ablation on ElectricDevices (TRAIN only)."""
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
from scripts import run_counterfactual_card_audit as audit
from scripts.run_card_boundary_refinement import (
    _random_bin_masks,
    _random_interval_masks,
)
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_prototype_donor_protocol_2026-12-19.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
TIME_BINS = 10
N_DRAW = 30
K_PROTO = 10


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _sort_ids_by_dist(x, windows, ids):
    if len(ids) == 0:
        return []
    dist = np.mean((windows[ids] - x[None]) ** 2, axis=(1, 2))
    order = np.argsort(dist, kind="stable")
    return [int(v) for v in ids[order]]


def _groups(n_items, n_groups, max_group):
    if n_items < n_groups * 2:
        return None
    g = min(max_group, n_items // n_groups)
    if g < 2:
        return None
    return [
        list(range(i * g, (i + 1) * g))
        for i in range(n_groups)
    ]


def _make_proto_bank(
    model,
    x,
    windows,
    target,
    pred,
    classes,
    candidates_by_class,
):
    target_ids = _sort_ids_by_dist(
        x, windows, candidates_by_class[target]
    )
    if len(target_ids) < 8:
        return None
    k = min(K_PROTO, len(target_ids) // 4)
    if k < 2:
        return None
    # Use up to 4*k nearest target donors; contiguous groups preserve
    # independent donor batches.
    chosen = target_ids[: 4 * k]
    groups = [
        chosen[i * k:(i + 1) * k] for i in range(4)
    ]
    working = [
        np.mean(windows[groups[0]], axis=0),
        np.mean(windows[groups[1]], axis=0),
    ]
    heldout = [
        np.mean(windows[groups[2]], axis=0),
        np.mean(windows[groups[3]], axis=0),
    ]
    wrong_groups = []
    for c in range(len(classes)):
        if c in {pred, target}:
            continue
        ids = _sort_ids_by_dist(
            x, windows, candidates_by_class[c]
        )
        if len(ids) < 4:
            continue
        kk = min(K_PROTO, len(ids) // 2)
        if kk < 2:
            continue
        g1 = ids[:kk]
        g2 = ids[kk:2 * kk]
        wrong_groups.append([
            np.mean(windows[g1], axis=0),
            np.mean(windows[g2], axis=0),
        ])
    return {
        "working_windows": working,
        "heldout_windows": heldout,
        "wrong_groups": wrong_groups,
        "n_target_donors": len(target_ids),
        "k_proto": k,
    }


def _audit_pool(
    *,
    model,
    x,
    working_windows,
    heldout_windows,
    wrong_groups,
    train_std,
    train_min,
    train_max,
    q99,
    seed,
    validation_position,
    pred,
    target,
    classes,
    components,
    masks,
    edges,
    n_draw=N_DRAW,
) -> dict[str, Any]:
    calls0 = int(model.n_calls_windows)
    masks_sorted = sorted(masks, key=lambda m: (len(m), m))
    pred0, _ = ab._batch_evals(
        model, x, [working_windows[0]], components,
        masks_sorted, target,
    )
    cand_masks = [
        m for m, p in zip(masks_sorted, pred0[:, 0])
        if int(p) == target
    ]
    if not cand_masks:
        return {
            "issued": False, "reason": "no_working_mask",
            "n_candidates": 0,
            "model_calls": int(model.n_calls_windows - calls0),
        }
    pred1, _ = ab._batch_evals(
        model, x, [working_windows[1]], components,
        cand_masks, target,
    )
    succ_masks = [
        m for m, p in zip(cand_masks, pred1[:, 0])
        if int(p) == target
    ]
    if not succ_masks:
        return {
            "issued": False, "reason": "no_working_mask",
            "n_candidates": 0,
            "model_calls": int(model.n_calls_windows - calls0),
        }
    n_cand = len(succ_masks)
    _, marg = ab._batch_evals(
        model, x, working_windows, components, succ_masks, target
    )
    min_margin = np.min(marg, axis=1)
    hp, _ = ab._batch_evals(
        model, x, heldout_windows, components, succ_masks, target
    )
    transport = np.all(hp == target, axis=1)
    wrong_any = np.zeros(n_cand, dtype=bool)
    wrong_count = np.zeros(n_cand, dtype=int)
    if wrong_groups:
        flat = [d for grp in wrong_groups for d in grp]
        wp, _ = ab._batch_evals(
            model, x, flat, components, succ_masks, target
        )
        for gi in range(len(wrong_groups)):
            cols = [2 * gi, 2 * gi + 1]
            both = np.all(wp[:, cols] == target, axis=1)
            wrong_any |= both
            wrong_count += both.astype(int)
    # Candidate intervals and union component set for random controls.
    cand_interval_list = [
        tuple(
            (int(edges[int(b)]), int(edges[int(b) + 1]))
            for b in m
        )
        for m in succ_masks
    ]
    bin_final_lists = []
    bin_rank_lists = []
    int_final_lists = []
    int_rank_lists = []
    all_intervals = set()
    for m, m_int in zip(succ_masks, cand_interval_list):
        all_intervals.update(m_int)
        rng_f = np.random.default_rng(seed + validation_position)
        rng_r = np.random.default_rng(seed + validation_position + 7000)
        bf = _random_bin_masks(m_int, edges, rng_f, n_attempts=n_draw)
        br = _random_bin_masks(m_int, edges, rng_r, n_attempts=n_draw)
        rng_if = np.random.default_rng(seed + validation_position)
        rng_ir = np.random.default_rng(seed + validation_position + 7000)
        inf = _random_interval_masks(
            m_int, x.shape[0], rng_if, n_draw=n_draw
        )
        inr = _random_interval_masks(
            m_int, x.shape[0], rng_ir, n_draw=n_draw
        )
        for rm in bf + br + inf + inr:
            all_intervals.update(rm)
        bin_final_lists.append(bf)
        bin_rank_lists.append(br)
        int_final_lists.append(inf)
        int_rank_lists.append(inr)
    # Evaluate random interval controls (arbitrary intervals need union comps).
    all_intervals.update(
        iv for m_int in cand_interval_list for iv in m_int
    )
    intervals_sorted = sorted(all_intervals)
    comps = [
        SimpleNamespace(
            t0=a, t1=b, c0=0, c1=x.shape[1]
        )
        for a, b in intervals_sorted
    ]
    iv_idx = {iv: i for i, iv in enumerate(intervals_sorted)}

    def to_idx(m):
        return tuple(sorted(iv_idx[iv] for iv in m))

    def eval_interval_lists(lists_by_cand):
        unique = sorted({
            rm for lst in lists_by_cand for rm in lst
        })
        if not unique:
            return {}
        idx_masks = [to_idx(rm) for rm in unique]
        pr, _ = ab._batch_evals(
            model, x, working_windows, comps, idx_masks, target
        )
        both = np.all(pr == target, axis=1)
        return {rm: bool(both[i]) for i, rm in enumerate(unique)}
    int_final_map = eval_interval_lists(int_final_lists)
    int_rank_map = eval_interval_lists(int_rank_lists)

    # Bin-grid random controls can be evaluated directly with components.
    def eval_bin_lists(lists_by_cand):
        unique = set()
        for lst in lists_by_cand:
            for ivs in lst:
                unique.add(tuple(
                    int(np.flatnonzero(edges[:-1] == a)[0])
                    for a, _ in ivs
                ))
        if not unique:
            return {}
        unique_sorted = sorted(unique, key=lambda m: (len(m), m))
        pr, _ = ab._batch_evals(
            model, x, working_windows, components,
            unique_sorted, target,
        )
        both = np.all(pr == target, axis=1)
        mp = {
            m: bool(both[i]) for i, m in enumerate(unique_sorted)
        }
        out = []
        for lst in lists_by_cand:
            out.append([
                mp[tuple(
                    int(np.flatnonzero(edges[:-1] == a)[0])
                    for a, _ in ivs
                )]
                for ivs in lst
            ])
        return out
    bin_final_flags = eval_bin_lists(bin_final_lists)
    bin_rank_flags = eval_bin_lists(bin_rank_lists)
    # Minimality by single-bin deletion on working donors.
    deletions = []
    del_map = []
    for i, m in enumerate(succ_masks):
        if len(m) == 1:
            del_map.append(None)
            continue
        idxs = []
        for pos in range(len(m)):
            red = m[:pos] + m[pos + 1:]
            pos0 = len(deletions)
            deletions.append(red)
            idxs.append(pos0)
        del_map.append(idxs)
    if deletions:
        dp, _ = ab._batch_evals(
            model, x, working_windows, components,
            deletions, target,
        )
        del_both = np.all(dp == target, axis=1)
    else:
        del_both = np.zeros(0, dtype=bool)
    minimal = np.ones(n_cand, dtype=bool)
    for i, idxs in enumerate(del_map):
        if idxs and any(bool(del_both[j]) for j in idxs):
            minimal[i] = False
    # Seam/range and delay equivariant.
    edits_by_cand = [
        [
            base.splice(x, d, components, list(m), taper=ab.TAPER)
            for d in (working_windows + heldout_windows)
        ]
        for m in succ_masks
    ]
    seam_pass = np.zeros(n_cand, dtype=bool)
    seam_work = np.zeros(n_cand, dtype=bool)
    seam_ratio = np.zeros(n_cand, dtype=float)
    range_out = np.zeros(n_cand, dtype=int)
    for i, m in enumerate(succ_masks):
        comps_m = [components[b] for b in m]
        ok, ratio, rout = ab._seam_range(
            edits_by_cand[i], x.shape, comps_m, q99,
            train_min, train_max,
        )
        seam_pass[i] = ok
        seam_ratio[i] = ratio
        range_out[i] = rout
        okw, _, _ = ab._seam_range(
            edits_by_cand[i], x.shape, comps_m, q99,
            train_min, train_max, use_donor_indices=[0, 1],
        )
        seam_work[i] = okw
    noise_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 1000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, components,
            succ_masks, target,
        )
        noise_count += np.all(npred == target, axis=1).astype(int)
    noise_stable = noise_count >= 4
    noise_rank_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 20000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, components,
            succ_masks, target,
        )
        noise_rank_count += np.all(npred == target, axis=1).astype(int)
    shift = max(1, int(round(0.10 * x.shape[0])))
    x_shift = base._shift_edge(x, shift)
    w_shift = [base._shift_edge(d, shift) for d in working_windows]
    dp_unch, _ = ab._batch_evals(
        model, x_shift, w_shift, components,
        succ_masks, target,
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
    delay_equiv = np.all(eq_pred == target, axis=1)

    candidates = []
    for i, m in enumerate(succ_masks):
        wrong = bool(wrong_any[i])
        spec_bin = (not wrong) and not any(bin_final_flags[i])
        spec_int = (
            (not wrong)
            and not any(
                int_final_map.get(rm, False)
                for rm in int_final_lists[i]
            )
        )
        rank_bin = (not wrong) and not any(bin_rank_flags[i])
        rank_int = (
            (not wrong)
            and not any(
                int_rank_map.get(rm, False)
                for rm in int_rank_lists[i]
            )
        )

        def se(spec):
            return bool(
                transport[i] and minimal[i] and spec
                and seam_pass[i] and noise_stable[i]
            )
        c = {
            "mask_bins": [int(v) for v in m],
            "intervals": [
                [int(a), int(b)] for a, b in cand_interval_list[i]
            ],
            "mask_size": int(len(m)),
            "total_changed_samples": int(sum(
                b - a for a, b in cand_interval_list[i]
            )),
            "transport_pass": bool(transport[i]),
            "wrong_any": wrong,
            "wrong_flip_classes": int(wrong_count[i]),
            "specificity_bin30": bool(spec_bin),
            "specificity_interval30": bool(spec_int),
            "specificity_dual30": bool(spec_bin and spec_int),
            "specificity_ranking_bin30": bool(rank_bin),
            "specificity_ranking_interval30": bool(rank_int),
            "bin_random_both_flip": int(sum(bin_final_flags[i])),
            "bin_random_tested": int(len(bin_final_flags[i])),
            "bin_ranking_both_flip": int(sum(bin_rank_flags[i])),
            "bin_ranking_tested": int(len(bin_rank_flags[i])),
            "int_random_both_flip": int(sum(
                int_final_map.get(rm, False)
                for rm in int_final_lists[i]
            )),
            "int_random_tested": int(len(int_final_lists[i])),
            "int_ranking_both_flip": int(sum(
                int_rank_map.get(rm, False)
                for rm in int_rank_lists[i]
            )),
            "int_ranking_tested": int(len(int_rank_lists[i])),
            "minimal": bool(minimal[i]),
            "seam_pass": bool(seam_pass[i]),
            "seam_working_pass": bool(seam_work[i]),
            "seam_max_ratio_q99": float(seam_ratio[i]),
            "range_out_values": int(range_out[i]),
            "noise_both_flip": int(noise_count[i]),
            "noise_ranking_both_flip": int(noise_rank_count[i]),
            "noise_stable": bool(noise_stable[i]),
            "delay_pass_unchanged": bool(delay_unchanged[i]),
            "delay_pass_equivariant": bool(delay_equiv[i]),
            "min_target_margin_working": float(min_margin[i]),
        }
        for ep, spec in (
            ("bin30", spec_bin),
            ("interval30", spec_int),
            ("dual30", spec_bin and spec_int),
        ):
            s = se(spec)
            c[f"strong_except_delay_{ep}"] = s
            c[f"strong_with_delay_{ep}"] = bool(
                s and delay_unchanged[i]
            )
        candidates.append(c)
    return {
        "issued": True,
        "n_candidates": n_cand,
        "candidates": candidates,
        "model_calls": int(model.n_calls_windows - calls0),
    }


def _select_rank(cands, ep):
    def key(c):
        if ep == "dual30":
            spec = int(
                c["specificity_ranking_bin30"]
                and c["specificity_ranking_interval30"]
            )
        else:
            spec = int(c[f"specificity_ranking_{ep}"])
        return (
            spec,
            int(c["seam_working_pass"]),
            int(c["minimal"]),
            int(c["noise_ranking_both_flip"]),
            float(c["min_target_margin_working"]),
            -int(c["mask_size"]),
            -int(c["total_changed_samples"]),
        )
    return max(cands, key=key)


def _summary(
    records: list[dict[str, Any]],
    method: str,
    endpoint: str,
) -> dict[str, Any]:
    method_name, sel_name = method.split("__")
    spec_field = {
        "bin30": "specificity_bin30",
        "interval30": "specificity_interval30",
        "dual30": "specificity_dual30",
    }[endpoint]
    out = []
    strong_pairs = []
    for r in records:
        block = r.get(method_name, {})
        if not block.get("issued"):
            out.append({
                "issued": False, "status": "refusal",
                "strong_except_delay": False,
                "strong_with_delay": False,
                "transport_pass": False, "specificity_pass": False,
                "minimal": False, "seam_pass": False,
                "noise_stable": False, "delay_pass_unchanged": False,
            })
            continue
        cands = block["candidates"]
        c = cands[0] if sel_name == "first_fit" else _select_rank(
            cands, endpoint
        )
        status = (
            "transport_failed" if not c["transport_pass"] else
            "non_specific" if not c[spec_field] else
            "not_minimal" if not c["minimal"] else
            "seam_inadmissible" if not c["seam_pass"] else
            "noise_unstable" if not c["noise_stable"] else
            "strong_except_delay"
            if c[f"strong_except_delay_{endpoint}"] else "other"
        )
        out.append({
            **c,
            "issued": True,
            "specificity_pass": c[spec_field],
            "strong_except_delay": c[
                f"strong_except_delay_{endpoint}"
            ],
            "strong_with_delay": c[
                f"strong_with_delay_{endpoint}"
            ],
            "status": status,
        })
        if c[f"strong_except_delay_{endpoint}"]:
            strong_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
    issued = [r for r in out if r["issued"]]
    n = len(out)
    n_issued = len(issued)
    strong = sum(bool(r["strong_except_delay"]) for r in issued)
    delay_strong = sum(bool(r["strong_with_delay"]) for r in issued)
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "strong_except_delay_count": strong,
        "strong_except_delay_rate_all": strong / n if n else None,
        "strong_except_delay_rate_issued": (
            strong / n_issued if n_issued else None
        ),
        "strong_with_delay_count": delay_strong,
        "status_counts": dict(sorted(Counter(
            r["status"] for r in out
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
        "strong_pairs": strong_pairs,
    }


def _paired_summary(
    records, base_method, var_method, endpoint
):
    # selected masks functions duplicated for paired count.
    def sel(r, method):
        block = r.get(method, {})
        if not block.get("issued"):
            return None
        cands = block["candidates"]
        if method.endswith("__first_fit"):
            return cands[0]
        return _select_rank(cands, endpoint)
    b = []
    v = []
    for r in records:
        cb = sel(r, base_method)
        cv = sel(r, var_method)
        b.append(1.0 if cb and cb[f"strong_except_delay_{endpoint}"] else 0.0)
        v.append(1.0 if cv and cv[f"strong_except_delay_{endpoint}"] else 0.0)
    b = np.asarray(b); v = np.asarray(v)
    rng = np.random.default_rng(20261219)
    boot = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(records), size=len(records))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    return {
        "n_pairs": len(records),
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
    d = pack._load_dataset("electric_devices", Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    edges = np.linspace(
        0, windows.shape[1], TIME_BINS + 1, dtype=int
    )
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    records = []
    for seed in SEEDS:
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
        selected = audit._select_cases(
            va, y, len(classes), limit=CASES_PER_SPLIT
        )
        for vpos in selected:
            probs = val_probs[vpos]
            pred = int(val_pred[vpos])
            order = [
                int(c) for c in np.argsort(-probs, kind="stable")
                if int(c) != pred
            ]
            if not order:
                continue
            target = order[0]
            x = windows[va[vpos]]
            # Baseline donor bank.
            base_donors = audit._pick_donors(
                x, windows, candidates_by_class[target]
            )
            b_working_ids, b_heldout_ids = base_donors
            if len(b_working_ids) < 2 or len(b_heldout_ids) < 2:
                base_block = {
                    "issued": False, "reason": "insufficient_donors",
                    "n_candidates": 0, "model_calls": 0,
                }
            else:
                b_working = [windows[i] for i in b_working_ids]
                b_heldout = [windows[i] for i in b_heldout_ids]
                b_wrong = []
                for c in range(len(classes)):
                    if c in {pred, target}:
                        continue
                    w, _ = audit._pick_donors(
                        x, windows, candidates_by_class[c]
                    )
                    if len(w) >= 2:
                        b_wrong.append([windows[i] for i in w[:2]])
                base_block = _audit_pool(
                    model=model, x=x,
                    working_windows=b_working,
                    heldout_windows=b_heldout,
                    wrong_groups=b_wrong,
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    seed=seed, validation_position=int(vpos),
                    pred=pred, target=target, classes=classes,
                    components=components, masks=masks, edges=edges,
                )
            proto_bank = _make_proto_bank(
                model, x, windows, target, pred, classes,
                candidates_by_class,
            )
            if proto_bank is None:
                proto_block = {
                    "issued": False, "reason": "insufficient_proto_donors",
                    "n_candidates": 0, "model_calls": 0,
                }
            else:
                proto_block = _audit_pool(
                    model=model, x=x,
                    working_windows=proto_bank["working_windows"],
                    heldout_windows=proto_bank["heldout_windows"],
                    wrong_groups=proto_bank["wrong_groups"],
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    seed=seed, validation_position=int(vpos),
                    pred=pred, target=target, classes=classes,
                    components=components, masks=masks, edges=edges,
                )
            records.append({
                "seed": seed,
                "validation_position": int(vpos),
                "predicted": pred,
                "target": target,
                "baseline": base_block,
                "prototype": proto_block,
            })
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)
    methods = {
        "baseline__first_fit": "baseline",
        "baseline__ranked": "baseline",
        "prototype__first_fit": "prototype",
        "prototype__ranked": "prototype",
    }
    endpoints = ("bin30", "interval30", "dual30")
    summaries = {}
    for ep in endpoints:
        summaries[ep] = {}
        for key, meth in methods.items():
            summaries[ep][key] = _summary(records, key, ep)
        # oracles
        for meth in ("baseline", "prototype"):
            pairs = []
            delay_pairs = []
            for r in records:
                block = r.get(meth, {})
                if not block.get("issued"):
                    continue
                if any(
                    c[f"strong_except_delay_{ep}"]
                    for c in block["candidates"]
                ):
                    pairs.append([r["seed"], r["validation_position"]])
                if any(
                    c[f"strong_with_delay_{ep}"]
                    for c in block["candidates"]
                ):
                    delay_pairs.append([r["seed"], r["validation_position"]])
            summaries[ep][f"{meth}__oracle"] = {
                "n_pairs": len(records),
                "n_issued": sum(
                    1 for r in records
                    if r.get(meth, {}).get("issued")
                ),
                "strong_except_delay_count": len(pairs),
                "strong_pairs": pairs,
                "strong_with_delay_count": len(delay_pairs),
                "strong_with_delay_pairs": delay_pairs,
            }
    paired = {}
    for ep in endpoints:
        paired[ep] = {
            "prototype_ranked_vs_baseline_ranked": _paired_summary(
                records, "baseline__ranked",
                "prototype__ranked", ep,
            ),
            "prototype_first_fit_vs_baseline_first_fit": _paired_summary(
                records, "baseline__first_fit",
                "prototype__first_fit", ep,
            ),
        }
    all_c = {
        meth: [
            c for r in records
            if r.get(meth, {}).get("issued")
            for c in r[meth]["candidates"]
        ]
        for meth in ("baseline", "prototype")
    }
    tiers = {
        meth: {
            "total": len(cs),
            "transport_pass": sum(bool(c["transport_pass"]) for c in cs),
            "specificity_bin30": sum(
                bool(c["specificity_bin30"]) for c in cs
            ),
            "specificity_interval30": sum(
                bool(c["specificity_interval30"]) for c in cs
            ),
            "specificity_dual30": sum(
                bool(c["specificity_dual30"]) for c in cs
            ),
            "minimal": sum(bool(c["minimal"]) for c in cs),
            "seam_pass": sum(bool(c["seam_pass"]) for c in cs),
            "noise_stable": sum(bool(c["noise_stable"]) for c in cs),
            "strong_except_delay_interval30": sum(
                bool(c["strong_except_delay_interval30"]) for c in cs
            ),
            "strong_with_delay_interval30": sum(
                bool(c["strong_with_delay_interval30"]) for c in cs
            ),
        }
        for meth, cs in all_c.items()
    }
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": "electric_devices",
        "seeds": list(SEEDS),
        "n_pairs": len(records),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "k_proto_requested": K_PROTO,
            "n_draw": N_DRAW,
        },
        "primary_comparison": {
            "endpoint": "strong_interval30",
            "selector": "prototype_ranked_vs_baseline_ranked",
            "comparison": paired["interval30"][
                "prototype_ranked_vs_baseline_ranked"
            ],
        },
        "selections_by_endpoint": summaries,
        "paired_by_endpoint": paired,
        "candidate_tiers": tiers,
        "records": records,
        "wall_seconds": float(time.time() - t0),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_prototype_donor_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "primary": r["primary_comparison"],
        "candidate_tiers": r["candidate_tiers"],
        "selections_by_endpoint": {
            ep: {
                k: {
                    "issued": v.get("n_issued"),
                    "strong_ex": v.get("strong_except_delay_count"),
                    "strong_delay": v.get("strong_with_delay_count"),
                }
                for k, v in vals.items()
            }
            for ep, vals in r["selections_by_endpoint"].items()
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
