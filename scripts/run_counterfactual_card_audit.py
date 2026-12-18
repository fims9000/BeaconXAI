#!/usr/bin/env python3
"""Audit distribution benchmark for executable counterfactual cards.

Official TRAIN only; official TEST is never loaded.
"""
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
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from beaconxai.verified_counterfactual import splice
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack

PROTOCOL = "artifacts/counterfactual_card_audit_protocol_2026-12-18.md"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
DATASETS = ("cricket", "japanese_vowels_eq", "electric_devices")
CASES_PER_SPLIT = 12
TIME_BINS = 10
TAPER = 2


def _json_safe(value: Any) -> Any:
    return base._json_safe(value)


def _select_cases(
    val_idx: np.ndarray, y: np.ndarray, n_classes: int,
    limit: int = CASES_PER_SPLIT,
) -> list[int]:
    """Choose validation positions: one per true class, then fill in order."""
    chosen: list[int] = []
    for c in range(n_classes):
        for pos, idx in enumerate(val_idx):
            if int(y[idx]) == c:
                if pos not in chosen:
                    chosen.append(pos)
                break
    for pos in range(len(val_idx)):
        if len(chosen) >= limit:
            break
        if pos not in chosen:
            chosen.append(pos)
    return chosen[:limit]


def _pick_donors(
    x: np.ndarray, windows: np.ndarray, candidates: np.ndarray,
) -> tuple[list[int], list[int]]:
    if len(candidates) == 0:
        return [], []
    dist = np.mean(
        (windows[candidates] - x[None]) ** 2, axis=(1, 2)
    )
    order = np.argsort(dist, kind="stable")[:100]
    chosen = candidates[order]
    working = [int(v) for v in chosen[:2]]
    heldout = [int(v) for v in chosen[2:4]]
    return working, heldout


def _eval_edits(
    model: base.FeatureExtraTrees, x: np.ndarray,
    donors: list[np.ndarray], components, mask: tuple[int, ...],
) -> np.ndarray:
    if not donors:
        return np.zeros(0, dtype=int)
    edits = [splice(x, d, components, list(mask), taper=TAPER)
             for d in donors]
    probs = model.predict_proba(np.stack(edits))
    return np.asarray(model.classes_[np.argmax(probs, axis=1)], dtype=int)


def _prune_and_minimal(
    model: base.FeatureExtraTrees,
    x: np.ndarray,
    working_windows: list[np.ndarray],
    components,
    mask: tuple[int, ...],
    target: int,
) -> tuple[tuple[int, ...], bool]:
    current = list(mask)
    while len(current) > 1:
        removed = False
        for b in list(current):
            reduced = tuple(v for v in current if v != b)
            pred = _eval_edits(model, x, working_windows, components, reduced)
            if bool(np.all(pred == target)):
                current = list(reduced)
                removed = True
                break
        if not removed:
            break
    final = tuple(sorted(current))
    if len(final) == 1:
        minimal = True  # cannot remove the only bin
    else:
        minimal = True
        for b in final:
            reduced = tuple(v for v in final if v != b)
            pred = _eval_edits(model, x, working_windows, components, reduced)
            if bool(np.all(pred == target)):
                minimal = False
                break
    return final, minimal


def _audit_pair(
    *,
    dataset_key: str,
    seed: int,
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
    validation_position: int,
    pred: int,
    target: int,
    probs: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    official_index = int(va[validation_position])
    x = windows[official_index]
    calls0 = int(model.n_calls_windows)
    working, heldout = _pick_donors(
        x, windows, train_candidates_by_class[target]
    )
    if len(working) < 2:
        return {
            "seed": seed, "dataset": dataset_key,
            "validation_position": validation_position,
            "official_train_index": official_index,
            "predicted": pred, "target": target,
            "status": "refusal",
            "reason": "insufficient_target_donors",
            "issued": False,
            "strong_except_delay": False,
            "strong_with_delay": False,
            "model_calls": int(model.n_calls_windows - calls0),
        }
    working_windows = [windows[i] for i in working]
    mask, _ = base._search_mask(
        model, x, working_windows, components, target, masks
    )
    if mask is None:
        return {
            "seed": seed, "dataset": dataset_key,
            "validation_position": validation_position,
            "official_train_index": official_index,
            "predicted": pred, "target": target,
            "status": "refusal",
            "reason": "no_working_mask",
            "issued": False,
            "strong_except_delay": False,
            "strong_with_delay": False,
            "model_calls": int(model.n_calls_windows - calls0),
        }
    final_mask, minimal = _prune_and_minimal(
        model, x, working_windows, components, tuple(mask), target
    )
    # Transport on held-out donors.
    heldout_windows = [windows[i] for i in heldout]
    if len(heldout_windows) == 2:
        held_pred = _eval_edits(
            model, x, heldout_windows, components, final_mask
        )
        transport_pass = bool(np.all(held_pred == target))
    else:
        transport_pass = False
    # Wrong-class specificity: all classes other than predicted/target.
    wrong_flip_classes = 0
    wrong_classes_tested = 0
    for c in range(len(np.unique(y))):
        if c in {pred, target}:
            continue
        w, _ = _pick_donors(x, windows, train_candidates_by_class[c])
        if len(w) < 2:
            continue
        wrong_classes_tested += 1
        pred_w = _eval_edits(
            model, x, [windows[i] for i in w], components, final_mask
        )
        if bool(np.all(pred_w == target)):
            wrong_flip_classes += 1
    # Random same-size mask controls.
    random_both = 0
    random_tested = 0
    tried = set()
    for _ in range(10):
        rb = tuple(sorted(rng.choice(
            TIME_BINS, size=len(final_mask), replace=False
        ).tolist()))
        if rb == final_mask or rb in tried:
            continue
        tried.add(rb)
        random_tested += 1
        pred_r = _eval_edits(
            model, x, working_windows, components, rb
        )
        if bool(np.all(pred_r == target)):
            random_both += 1
    # Seam and range checks over working + heldout edits.
    all_donor_indices = working + heldout
    edits = [splice(x, windows[i], components, list(final_mask), taper=TAPER)
             for i in all_donor_indices]
    selected_components = [components[i] for i in final_mask]
    seams = sorted({
        int(c.t0) for c in selected_components if 1 < int(c.t0) < x.shape[0]
    } | {
        int(c.t1) for c in selected_components if 1 < int(c.t1) < x.shape[0]
    })
    seam_exceeds = False
    max_ratio = 0.0
    for edit in edits:
        if seams:
            sa = np.asarray(seams, dtype=int)
            jumps = np.abs(edit[sa] - edit[sa - 1])
            ratios = jumps / q99[None, :]
            max_ratio = max(max_ratio, float(ratios.max()))
            if bool(np.any(jumps > q99[None, :])):
                seam_exceeds = True
    sel_time = np.zeros(x.shape[0], dtype=bool)
    for c in selected_components:
        sel_time[c.t0:c.t1] = True
    vals = np.concatenate([e[sel_time] for e in edits], axis=0)
    range_out = int(np.sum(
        (vals < train_min[None, :]) | (vals > train_max[None, :])
    ))
    # Noise stability.
    noise_both = 0
    for s in range(5):
        rr = np.random.default_rng(seed + 1000 + s)
        xn = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        pred_n = _eval_edits(
            model, xn, working_windows, components, final_mask
        )
        if bool(np.all(pred_n == target)):
            noise_both += 1
    noise_stable = bool(noise_both >= 4)  # >=0.8 of 5
    # 10% edge-fill delay (unchanged mask).
    shift = max(1, int(round(0.10 * x.shape[0])))
    x_shift = base._shift_edge(x, shift)
    w_shift = [base._shift_edge(d, shift) for d in working_windows]
    pred_shift = _eval_edits(
        model, x_shift, w_shift, components, final_mask
    )
    delay_pass = bool(len(pred_shift) == 2 and np.all(pred_shift == target))

    wrong_any = wrong_flip_classes > 0
    random_any = random_both > 0
    specificity_pass = not wrong_any and not random_any
    seam_pass = (not seam_exceeds) and (range_out == 0)
    strong_except_delay = bool(
        transport_pass and minimal and specificity_pass
        and seam_pass and noise_stable
    )
    strong_with_delay = bool(strong_except_delay and delay_pass)
    if strong_except_delay:
        outcome = "strong_except_delay"
    elif not transport_pass:
        outcome = "transport_failed"
    elif not specificity_pass:
        outcome = "non_specific"
    elif not minimal:
        outcome = "not_minimal"
    elif not seam_pass:
        outcome = "seam_inadmissible"
    elif not noise_stable:
        outcome = "noise_unstable"
    else:
        outcome = "other"
    return {
        "seed": seed,
        "dataset": dataset_key,
        "validation_position": validation_position,
        "official_train_index": official_index,
        "predicted": pred,
        "target": target,
        "true_label": int(y[official_index]),
        "mask_bins": [int(v) for v in final_mask],
        "mask_size": len(final_mask),
        "working_donors": working,
        "heldout_donors": heldout,
        "issued": True,
        "transport_pass": transport_pass,
        "specificity_pass": specificity_pass,
        "wrong_flip_classes": wrong_flip_classes,
        "wrong_classes_tested": wrong_classes_tested,
        "random_both_flip": random_both,
        "random_tested": random_tested,
        "minimal": minimal,
        "seam_pass": seam_pass,
        "seam_exceeds": seam_exceeds,
        "seam_max_ratio_q99": max_ratio,
        "range_out_values": range_out,
        "noise_both_flip": noise_both,
        "noise_stable": noise_stable,
        "delay_pass": delay_pass,
        "strong_except_delay": strong_except_delay,
        "strong_with_delay": strong_with_delay,
        "status": outcome,
        "model_calls": int(model.n_calls_windows - calls0),
        "baseline_probability": float(np.max(probs)),
    }


def run(
    out: Path,
    *,
    cache: Path,
    datasets: tuple[str, ...] = DATASETS,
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
    all_records: list[dict[str, Any]] = []
    per_dataset: dict[str, Any] = {}
    for key in datasets:
        d = pack._load_dataset(key, Path(cache))
        windows, y = d["windows"], d["y"]
        classes = d["classes"]
        components = make_components(
            windows.shape[1:], TIME_BINS, group_mode="all_channels"
        )
        masks = base._all_masks()
        dataset_records = []
        for seed in seeds:
            # Rebuild split with the audit seed (same 70/30 stratified).
            from sklearn.model_selection import train_test_split
            idx = np.arange(len(y))
            tr, va = train_test_split(
                idx, test_size=0.30, stratify=y, random_state=seed
            )
            tr = np.sort(tr.astype(int))
            va = np.sort(va.astype(int))
            # Model seed is fixed at 20261219 in the protocol; only the
            # split seed changes across repeats.
            model = base.FeatureExtraTrees(300, base.SEED).fit(
                windows[tr], y[tr]
            )
            train_pred = model.predict(windows[tr])
            # Cache candidate donor windows per class.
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
            chosen_positions = _select_cases(va, y, len(classes))
            for vpos in chosen_positions:
                probs = val_probs[vpos]
                pred = int(val_pred[vpos])
                order = [int(c) for c in np.argsort(
                    -probs, kind="stable"
                ) if int(c) != pred]
                if not order:
                    continue
                target = order[0]
                rec = _audit_pair(
                    dataset_key=key, seed=seed, model=model,
                    windows=windows, y=y, tr=tr, va=va,
                    components=components, masks=masks,
                    train_candidates_by_class=candidates,
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    validation_position=int(vpos), pred=pred,
                    target=target, probs=probs,
                    rng=np.random.default_rng(seed + vpos),
                )
                dataset_records.append(rec)
                all_records.append(rec)
            print(json.dumps({
                "dataset": key, "seed": seed,
                "n_pairs": sum(1 for r in dataset_records
                               if r["seed"] == seed),
                "elapsed": round(time.time() - t0, 1),
            }, ensure_ascii=False), flush=True)
        per_dataset[key] = _aggregate(dataset_records)

    overall = _aggregate(all_records)
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "datasets": list(datasets),
        "seeds": list(seeds),
        "cases_per_split": CASES_PER_SPLIT,
        "n_records": len(all_records),
        "overall": overall,
        "per_dataset": per_dataset,
        "records": all_records,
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
    rows = all_records
    if rows:
        fields = [
            "dataset", "seed", "validation_position",
            "official_train_index", "predicted", "target",
            "true_label", "status", "issued", "transport_pass",
            "specificity_pass", "wrong_flip_classes",
            "wrong_classes_tested", "random_both_flip",
            "minimal", "seam_pass", "seam_exceeds",
            "seam_max_ratio_q99", "range_out_values",
            "noise_both_flip", "noise_stable", "delay_pass",
            "strong_except_delay", "strong_with_delay",
            "mask_size", "model_calls",
        ]
        with (out / "summary.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            for r in rows:
                wr.writerow({k: r.get(k) for k in fields})
    return report


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)
    status_counts: dict[str, int] = {}
    for r in records:
        status = r.get("status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    def rate(xs, key):
        return float(np.mean([bool(r.get(key)) for r in xs])) if xs else None
    def gate(xs, key):
        passed = [r for r in xs if bool(r.get(key))]
        return {
            "pass": len(passed),
            "fail": len(xs) - len(passed),
            "skip": n - len(xs),
            "pass_rate_among_evaluated": (
                float(len(passed) / len(xs)) if xs else None
            ),
        }
    # Ordered funnel: pairs -> issued -> transport -> minimal ->
    # specificity -> seam -> noise -> strong_except_delay -> delay ->
    # strong_with_delay. Each gate records pass/fail/skip explicitly.
    after_transport = [r for r in issued if r.get("transport_pass")]
    after_minimal = [r for r in after_transport if r.get("minimal")]
    after_specificity = [
        r for r in after_minimal if r.get("specificity_pass")
    ]
    after_seam = [r for r in after_specificity if r.get("seam_pass")]
    after_noise = [r for r in after_seam if r.get("noise_stable")]
    after_delay = [r for r in after_noise if r.get("delay_pass")]
    funnel = {
        "pairs": {"total": n},
        "issued": {
            "pass": n_issued,
            "fail": n - n_issued,
            "skip": 0,
            "pass_rate": float(n_issued / n) if n else None,
        },
        "transport": gate(issued, "transport_pass"),
        "minimal": gate(after_transport, "minimal"),
        "specificity": gate(after_minimal, "specificity_pass"),
        "seam_range": gate(after_specificity, "seam_pass"),
        "noise": gate(after_seam, "noise_stable"),
        "strong_except_delay": {
            "pass": len(after_noise),
            "fail": 0,
            "skip": n - len(after_noise),
            "pass_rate_all": float(len(after_noise) / n) if n else None,
        },
        "delay": gate(after_noise, "delay_pass"),
        "strong_with_delay": {
            "pass": len(after_delay),
            "fail": len(after_noise) - len(after_delay),
            "skip": n - len(after_noise),
            "pass_rate_all": float(len(after_delay) / n) if n else None,
        },
    }
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": float(n_issued / n) if n else None,
        "funnel": funnel,
        "status_counts": status_counts,
        "status_rates": {
            k: (float(v / n) if n else None)
            for k, v in status_counts.items()
        },
        "transport_rate_issued": rate(issued, "transport_pass"),
        "specificity_rate_issued": rate(issued, "specificity_pass"),
        "minimal_rate_issued": rate(issued, "minimal"),
        "seam_pass_rate_issued": rate(issued, "seam_pass"),
        "noise_stable_rate_issued": rate(issued, "noise_stable"),
        "delay_pass_rate_issued": rate(issued, "delay_pass"),
        "strong_except_delay_rate_all": rate(records, "strong_except_delay"),
        "strong_except_delay_rate_issued": rate(
            issued, "strong_except_delay"
        ),
        "strong_with_delay_rate_all": rate(records, "strong_with_delay"),
        "strong_with_delay_rate_issued": rate(
            issued, "strong_with_delay"
        ),
        "wrong_class_any_rate_issued": (
            float(np.mean([int(r.get("wrong_flip_classes", 0)) > 0
                           for r in issued])) if issued else None
        ),
        "random_any_rate_issued": (
            float(np.mean([int(r.get("random_both_flip", 0)) > 0
                           for r in issued])) if issued else None
        ),
        "mean_model_calls_all": (
            float(np.mean([r["model_calls"] for r in records]))
            if records else None
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/counterfactual_card_audit_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "n_records": r["n_records"],
        "overall": {
            k: v for k, v in r["overall"].items()
            if k not in {"status_counts"}
        },
        "per_dataset": {
            k: {
                "n_pairs": v["n_pairs"],
                "strong_except_delay_rate_all":
                    v["strong_except_delay_rate_all"],
                "strong_with_delay_rate_all":
                    v["strong_with_delay_rate_all"],
                "coverage": v["coverage"],
                "status_counts": v["status_counts"],
            }
            for k, v in r["per_dataset"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
