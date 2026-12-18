#!/usr/bin/env python3
"""Motif-scale single-interval counterfactual cards (TRAIN only)."""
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
from aeon.datasets import load_classification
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
    _random_interval_masks,
)
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_motif_intervals_protocol_2026-12-19.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
LENGTHS = (5, 7, 9, 12, 16, 20, 24)
BUDGET = 25
N_DRAW = 100
THRESHOLD = 0.10


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _rate(c, key_flip, key_tested):
    n = int(c.get(key_tested, 0))
    return int(c.get(key_flip, 0)) / n if n > 0 else 1.0


def _audit_motif_selected(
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
    target,
    candidates,
    edges,
):
    n_cand = len(candidates)
    intervals = [tuple(c) for c in candidates]
    time_len = x.shape[0]
    all_ivals = set(intervals)
    int_final, int_rank = [], []
    for m in intervals:
        rng_if = np.random.default_rng(seed + validation_position)
        rng_ir = np.random.default_rng(
            seed + validation_position + 7000
        )
        inf = _random_interval_masks(
            (m,), time_len, rng_if, n_draw=N_DRAW
        )
        inr = _random_interval_masks(
            (m,), time_len, rng_ir, n_draw=N_DRAW
        )
        for rm in inf + inr:
            all_ivals.update(rm)
        int_final.append(inf)
        int_rank.append(inr)
    intervals_sorted = sorted(all_ivals)
    comps = [
        SimpleNamespace(t0=a, t1=b, c0=0, c1=x.shape[1])
        for a, b in intervals_sorted
    ]
    iv_idx = {iv: i for i, iv in enumerate(intervals_sorted)}

    def to_idx(m):
        return tuple(sorted(iv_idx[iv] for iv in m))

    def interval_map(lists):
        unique = sorted({rm for lst in lists for rm in lst})
        if not unique:
            return {}
        pr, _ = ab._batch_evals(
            model, x, working_windows, comps,
            [to_idx(rm) for rm in unique], target,
        )
        both = np.all(pr == target, axis=1)
        return {rm: bool(both[i]) for i, rm in enumerate(unique)}
    final_int_map = interval_map(int_final)
    rank_int_map = interval_map(int_rank)
    # The rest: wrong-class, seam, noise, delay, transport.
    cand_components = [
        SimpleNamespace(t0=a, t1=b, c0=0, c1=x.shape[1])
        for a, b in intervals
    ]
    cand_idx_masks = [(i,) for i in range(n_cand)]
    hp, _ = ab._batch_evals(
        model, x, heldout_windows, cand_components,
        cand_idx_masks, target,
    )
    transport = np.all(hp == target, axis=1)
    wrong_any = np.zeros(n_cand, dtype=bool)
    wrong_count = np.zeros(n_cand, dtype=int)
    if wrong_groups:
        flat = [d for grp in wrong_groups for d in grp]
        wp, _ = ab._batch_evals(
            model, x, flat, cand_components,
            cand_idx_masks, target,
        )
        for gi in range(len(wrong_groups)):
            cols = [2 * gi, 2 * gi + 1]
            both = np.all(wp[:, cols] == target, axis=1)
            wrong_any |= both
            wrong_count += both.astype(int)
    edits = [
        [
            base.splice(x, d, cand_components, [i], taper=ab.TAPER)
            for d in (working_windows + heldout_windows)
        ]
        for i in range(n_cand)
    ]
    seam_pass = np.zeros(n_cand, dtype=bool)
    seam_work = np.zeros(n_cand, dtype=bool)
    seam_ratio = np.zeros(n_cand, dtype=float)
    range_out = np.zeros(n_cand, dtype=int)
    for i in range(n_cand):
        comp = [cand_components[i]]
        ok, ratio, rout = ab._seam_range(
            edits[i], x.shape, comp, q99, train_min, train_max
        )
        seam_pass[i] = ok
        seam_ratio[i] = ratio
        range_out[i] = rout
        okw, _, _ = ab._seam_range(
            edits[i], x.shape, comp, q99, train_min, train_max,
            use_donor_indices=[0, 1],
        )
        seam_work[i] = okw
    noise_count = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 1000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, cand_components,
            cand_idx_masks, target,
        )
        noise_count += np.all(npred == target, axis=1).astype(int)
    noise_stable = noise_count >= 4
    noise_rank = np.zeros(n_cand, dtype=int)
    for s in range(5):
        rr = np.random.default_rng(seed + 20000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        npred, _ = ab._batch_evals(
            model, xn, working_windows, cand_components,
            cand_idx_masks, target,
        )
        noise_rank += np.all(npred == target, axis=1).astype(int)
    shift = max(1, int(round(0.10 * x.shape[0])))
    x_shift = base._shift_edge(x, shift)
    w_shift = [base._shift_edge(d, shift) for d in working_windows]
    dp_unch, _ = ab._batch_evals(
        model, x_shift, w_shift, cand_components,
        cand_idx_masks, target,
    )
    delay_unch = np.all(dp_unch == target, axis=1)
    eq_edits = []
    for i in range(n_cand):
        for j in range(2):
            eq_edits.append(base._shift_edge(edits[i][j], shift))
    eq_probs = model.predict_proba(np.stack(eq_edits))
    eq_pred = model.classes_[
        np.argmax(eq_probs, axis=1)
    ].reshape(n_cand, 2)
    delay_equiv = np.all(eq_pred == target, axis=1)
    out = []
    for i, m in enumerate(intervals):
        a, b = m
        wrong = bool(wrong_any[i])
        rate_int = (
            sum(int(final_int_map.get(rm, False)) for rm in int_final[i])
            / len(int_final[i]) if int_final[i] else 1.0
        )
        rate_rank = (
            sum(int(rank_int_map.get(rm, False)) for rm in int_rank[i])
            / len(int_rank[i]) if int_rank[i] else 1.0
        )
        spec_cal = (not wrong) and rate_int <= THRESHOLD
        spec_rank_cal = (not wrong) and rate_rank <= THRESHOLD
        strong = bool(
            transport[i] and seam_pass[i] and noise_stable[i] and spec_cal
        )
        out.append({
            "start": int(a), "end": int(b), "length": int(b - a),
            "transport_pass": bool(transport[i]),
            "wrong_any": wrong,
            "wrong_flip_classes": int(wrong_count[i]),
            "random_flip_rate_interval": float(rate_int),
            "random_ranking_flip_rate_interval": float(rate_rank),
            "specificity_calibrated": bool(spec_cal),
            "specificity_calibrated_ranking": bool(spec_rank_cal),
            "seam_pass": bool(seam_pass[i]),
            "seam_working_pass": bool(seam_work[i]),
            "seam_max_ratio_q99": float(seam_ratio[i]),
            "range_out_values": int(range_out[i]),
            "noise_both_flip": int(noise_count[i]),
            "noise_ranking_both_flip": int(noise_rank[i]),
            "noise_stable": bool(noise_stable[i]),
            "delay_pass_unchanged": bool(delay_unch[i]),
            "delay_pass_equivariant": bool(delay_equiv[i]),
            "minimal": True,
            "strong_except_delay": strong,
            "strong_with_delay": bool(strong and delay_unch[i]),
        })
    return out


def _select(cands, selector):
    if selector == "first_fit":
        return min(cands, key=lambda c: (c["length"], c["start"], c["end"]))
    def key(c):
        return (
            int(c["specificity_calibrated_ranking"]),
            int(c["seam_working_pass"]),
            int(c["noise_ranking_both_flip"]),
            float(c.get("min_target_margin_working", 0.0)),
            -int(c["length"]),
        )
    return max(cands, key=key)


def _summary(records, selector, strong_field="strong_except_delay"):
    out = []
    strong_pairs = []
    delay_pairs = []
    for r in records:
        if not r.get("issued"):
            out.append({
                "issued": False, "status": "refusal",
                strong_field: False, "strong_with_delay": False,
                "transport_pass": False, "specificity_calibrated": False,
                "seam_pass": False, "noise_stable": False,
                "delay_pass_unchanged": False,
            })
            continue
        cands = r["candidates"]
        if selector == "first_fit":
            c = min(cands, key=lambda c: (
                c["length"], c["start"], c["end"]
            ))
        elif selector == "ranked_cal":
            c = max(cands, key=lambda c: (
                int(c["specificity_calibrated_ranking"]),
                int(c["seam_working_pass"]),
                int(c["noise_ranking_both_flip"]),
                float(c.get("min_target_margin_working", 0.0)),
                -int(c["length"]),
            ))
        else:
            raise ValueError(selector)
        status = (
            "transport_failed" if not c["transport_pass"] else
            "non_specific" if not c["specificity_calibrated"] else
            "seam_inadmissible" if not c["seam_pass"] else
            "noise_unstable" if not c["noise_stable"] else
            "strong_except_delay" if c[strong_field] else "other"
        )
        out.append({
            **c,
            "issued": True,
            "status": status,
        })
        if c[strong_field]:
            strong_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
        if c[strong_field] and c["delay_pass_unchanged"]:
            delay_pairs.append([
                int(r["seed"]), int(r["validation_position"])
            ])
    issued = [r for r in out if r["issued"]]
    n = len(out)
    n_issued = len(issued)
    strong = sum(bool(r[strong_field]) for r in issued)
    delay_strong = sum(
        bool(r[strong_field] and r["delay_pass_unchanged"])
        for r in issued
    )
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
        "strong_pairs": strong_pairs,
        "strong_with_delay_pairs": delay_pairs,
        "status_counts": dict(sorted(Counter(
            r["status"] for r in out
        ).items())),
        "transport_rate_issued": float(np.mean(
            [bool(r["transport_pass"]) for r in issued]
        )) if issued else None,
        "specificity_rate_issued": float(np.mean(
            [bool(r["specificity_calibrated"]) for r in issued]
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
    }


def _load_train(aeon_name: str, cache: Path) -> dict[str, Any]:
    if aeon_name == "ElectricDevices":
        d = pack._load_dataset("electric_devices", cache)
        return {
            "windows": d["windows"], "y": d["y"],
            "classes": d["classes"],
        }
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
    return {"windows": windows, "y": y, "classes": classes}


def run(
    out: Path,
    *,
    cache: Path,
    aeon_name: str = "ElectricDevices",
    dataset_key: str = "electric_devices",
    protocol: str = PROTOCOL,
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / protocol
    protocol_sha = (
        hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        if protocol_path.is_file() else None
    )
    d = _load_train(aeon_name, Path(cache))
    windows, y, classes = d["windows"], d["y"], d["classes"]
    edges = np.linspace(
        0, windows.shape[1], 10 + 1, dtype=int
    )
    T = windows.shape[1]
    all_intervals = [
        (a, a + L)
        for L in LENGTHS
        for a in range(0, T - L + 1)
    ]
    comps_all = [
        SimpleNamespace(t0=a, t1=b, c0=0, c1=windows.shape[2])
        for a, b in all_intervals
    ]
    idx_all = [(i,) for i in range(len(all_intervals))]
    records = []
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
            working_ids, heldout_ids = audit._pick_donors(
                x, windows, candidates_by_class[target]
            )
            if len(working_ids) < 2 or len(heldout_ids) < 2:
                records.append({
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "reason": "insufficient_donors",
                    "n_candidates": 0,
                    "model_calls": 0,
                })
                continue
            ww = [windows[i] for i in working_ids]
            hh = [windows[i] for i in heldout_ids]
            calls0 = int(model.n_calls_windows)
            p0, _ = ab._batch_evals(
                model, x, [ww[0]], comps_all, idx_all, target
            )
            c0 = [
                i for i, p in enumerate(p0[:, 0])
                if int(p) == target
            ]
            if not c0:
                records.append({
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "reason": "no_working_mask",
                    "n_candidates": 0,
                    "model_calls": int(model.n_calls_windows - calls0),
                })
                continue
            p1, _ = ab._batch_evals(
                model, x, [ww[1]], comps_all,
                [idx_all[i] for i in c0], target,
            )
            succ_idx = [
                c0[j] for j, p in enumerate(p1[:, 0])
                if int(p) == target
            ]
            if not succ_idx:
                records.append({
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "reason": "no_working_mask",
                    "n_candidates": 0,
                    "model_calls": int(model.n_calls_windows - calls0),
                })
                continue
            succ_masks = [idx_all[i] for i in succ_idx]
            _, margins = ab._batch_evals(
                model, x, ww, comps_all, succ_masks, target
            )
            min_m = np.min(margins, axis=1)
            order_c = np.argsort(-min_m, kind="stable")
            chosen_pos = order_c[:BUDGET]
            chosen_intervals = [
                all_intervals[succ_idx[j]] for j in chosen_pos
            ]
            chosen_min_margin = {
                all_intervals[succ_idx[j]]: float(min_m[j])
                for j in chosen_pos
            }
            wrong_groups = []
            for c in range(len(classes)):
                if c in {pred, target}:
                    continue
                w, _ = audit._pick_donors(
                    x, windows, candidates_by_class[c]
                )
                if len(w) >= 2:
                    wrong_groups.append([windows[i] for i in w[:2]])
            cands = _audit_motif_selected(
                model=model, x=x,
                working_windows=ww, heldout_windows=hh,
                wrong_groups=wrong_groups,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                target=target, candidates=chosen_intervals,
                edges=edges,
            )
            for c in cands:
                c["min_target_margin_working"] = chosen_min_margin[
                    (c["start"], c["end"])
                ]
            records.append({
                "seed": seed,
                "validation_position": int(vpos),
                "predicted": pred,
                "target": target,
                "issued": True,
                "n_working_candidates": len(succ_idx),
                "n_candidates": len(cands),
                "candidates": cands,
                "model_calls": int(model.n_calls_windows - calls0),
            })
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)
    selections = {
        "first_fit": _summary(records, "first_fit"),
        "ranked_cal": _summary(records, "ranked_cal"),
    }
    all_c = [
        c for r in records if r.get("issued") for c in r["candidates"]
    ]
    oracle_pairs = [
        [r["seed"], r["validation_position"]]
        for r in records
        if r.get("issued") and any(
            c["strong_except_delay"] for c in r["candidates"]
        )
    ]
    delay_oracle_pairs = [
        [r["seed"], r["validation_position"]]
        for r in records
        if r.get("issued") and any(
            c["strong_with_delay"] for c in r["candidates"]
        )
    ]
    selections["oracle"] = {
        "n_pairs": len(records),
        "n_issued": sum(1 for r in records if r.get("issued")),
        "strong_except_delay_count": len(oracle_pairs),
        "strong_pairs": oracle_pairs,
        "strong_with_delay_count": len(delay_oracle_pairs),
        "strong_with_delay_pairs": delay_oracle_pairs,
    }
    tiers = {
        "total": len(all_c),
        "transport_pass": sum(bool(c["transport_pass"]) for c in all_c),
        "wrong_clear": sum(not bool(c["wrong_any"]) for c in all_c),
        "specificity_calibrated": sum(
            bool(c["specificity_calibrated"]) for c in all_c
        ),
        "seam_pass": sum(bool(c["seam_pass"]) for c in all_c),
        "noise_stable": sum(bool(c["noise_stable"]) for c in all_c),
        "strong_except_delay": sum(
            bool(c["strong_except_delay"]) for c in all_c
        ),
        "strong_with_delay": sum(
            bool(c["strong_with_delay"]) for c in all_c
        ),
    }
    # correlation with baseline? report reference counts.
    ref = None
    if aeon_name == "ElectricDevices" and dataset_key == "electric_devices":
        ref_path = ROOT / (
            "artifacts/card_calibrated_specificity_2026_12_19/"
            "electric_devices_main.json"
        )
        if ref_path.is_file():
            ref_obj = json.loads(ref_path.read_text())
            ref = {
                "first_fit": ref_obj["selections"]["first_fit"][
                    "strong_except_delay_count"
                ],
                "ranked_cal": ref_obj["selections"]["ranked_cal"][
                    "strong_except_delay_count"
                ],
                "oracle": ref_obj["oracles"]["strong_calibrated"][
                    "strong_except_delay_count"
                ],
            }
    report = {
        "status": "complete_exploratory",
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "seeds": list(seeds),
        "lengths": list(LENGTHS),
        "budget": BUDGET,
        "n_draw": N_DRAW,
        "threshold": THRESHOLD,
        "n_pairs": len(records),
        "n_issued": sum(1 for r in records if r.get("issued")),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "n_draw": N_DRAW,
            "threshold": THRESHOLD,
        },
        "reference_current12_calibrated": ref,
        "selections": selections,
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
        default=Path("artifacts/card_motif_intervals_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--dataset", type=str, default="electric_devices")
    p.add_argument("--aeon-name", type=str, default="ElectricDevices")
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = p.parse_args()
    r = run(
        args.out, cache=args.aeon_cache,
        aeon_name=args.aeon_name,
        dataset_key=args.dataset,
        protocol=args.protocol,
        seeds=tuple(args.seeds),
    )
    print(json.dumps({
        "checks": r["checks"],
        "reference": r["reference_current12_calibrated"],
        "selections": {
            k: {
                "issued": v.get("n_issued"),
                "strong_ex": v.get("strong_except_delay_count"),
                "strong_delay": v.get("strong_with_delay_count"),
                "strong_pairs": v.get("strong_pairs"),
            }
            for k, v in r["selections"].items()
        },
        "tiers": r["candidate_tiers"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
