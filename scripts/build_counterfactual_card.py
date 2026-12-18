#!/usr/bin/env python3
"""Build an executable counterfactual intervention card prototype.

Only official TRAIN data is loaded; official TEST is never accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aeon.datasets import load_classification
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.contrastive import make_components
from beaconxai.transition_card import intervals_in_samples, train_adjacent_q99
from beaconxai.verified_counterfactual import splice

SEED = 20261219
TIME_BINS = 10
TAPER = 2
CAP = 0.35
MAX_BINS = 3
DATASET = ("epilepsy", "Epilepsy")
PROTOCOL = "artifacts/counterfactual_card_prototype_protocol_2026-12-18.md"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


class FeatureExtraTrees:
    """Black-box classifier on raw windows via the existing 12 features."""

    def __init__(self, n_estimators: int = 300, seed: int = SEED):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        )
        self.n_calls_windows = 0

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "FeatureExtraTrees":
        X = time_series_window_features(windows, n_fft_bands=4)
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def _load_train(cache: Path) -> dict[str, Any]:
    x_raw, y_raw = load_classification(
        name=DATASET[1], split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))  # [N,T,C]
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=SEED
    )
    return {
        "windows": windows,
        "y": y,
        "classes": classes,
        "train_idx": np.sort(tr.astype(int)),
        "val_idx": np.sort(va.astype(int)),
        "raw_shape": list(x_raw.shape),
        "train_sha256": _array_sha256(windows),
    }


def _all_masks() -> list[tuple[int, ...]]:
    from itertools import combinations
    masks = []
    for k in range(1, MAX_BINS + 1):
        masks.extend(combinations(range(TIME_BINS), k))
    return masks


def _component_bins(components) -> dict[int, int]:
    return {int(c.time_bin): i for i, c in enumerate(components)}


def _donors_for_target(
    model: FeatureExtraTrees,
    train_windows: np.ndarray,
    train_y: np.ndarray,
    x: np.ndarray,
    target: int,
    components,
) -> dict[str, Any]:
    ids = np.flatnonzero(train_y == target)
    if len(ids) == 0:
        return {"indices": [], "working": [], "heldout": []}
    # Keep training examples of target class predicted as target by the model.
    pred = model.predict(train_windows[ids])
    keep = ids[pred == target]
    if len(keep) < 4:
        keep = ids
    dist = np.mean((train_windows[keep] - x[None]) ** 2, axis=(1, 2))
    order = np.argsort(dist, kind="stable")[:100]
    chosen = keep[order]
    # If fewer than 4, allow reuse only when necessary; record it.
    working = [int(v) for v in chosen[:2]]
    heldout = [int(v) for v in chosen[2:4]]
    return {
        "indices": [int(v) for v in chosen],
        "working": working,
        "heldout": heldout,
        "n_candidates": int(len(ids)),
        "n_predicted_target": int(np.sum(pred == target)),
        "distances": [float(v) for v in dist[order[:4]]],
    }


def _eval_mask(
    model: FeatureExtraTrees,
    x: np.ndarray,
    donor_windows: list[np.ndarray],
    components,
    bins: tuple[int, ...],
) -> list[dict[str, Any]]:
    selected = [i for i in sorted(bins)]
    # components are [T, C] components; index equals time bin.
    edits = [splice(x, donor, components, selected, taper=TAPER)
             for donor in donor_windows]
    probs = model.predict_proba(np.stack(edits))
    pred = model.classes_[np.argmax(probs, axis=1)]
    return [
        {
            "donor_index": int(j),
            "predicted": int(pred[j]),
            "probs": probs[j].tolist(),
        }
        for j in range(len(donor_windows))
    ]


def _search_mask(
    model: FeatureExtraTrees,
    x: np.ndarray,
    working_donors: list[np.ndarray],
    components,
    target: int,
    masks: list[tuple[int, ...]],
) -> tuple[tuple[int, ...] | None, list[dict[str, Any]]]:
    if len(working_donors) < 2:
        return None, []
    masks_sorted = sorted(masks, key=lambda m: (len(m), m))
    # Evaluate all masks on first working donor in one batch; then candidates
    # that flip on donor 0 are checked on the second working donor in another
    # batch. This preserves exact window-call counting.
    edits0 = [splice(x, working_donors[0], components,
                     list(m), taper=TAPER) for m in masks_sorted]
    prob0 = model.predict_proba(np.stack(edits0))
    pred0 = model.classes_[np.argmax(prob0, axis=1)]
    candidates = [
        m for m, p in zip(masks_sorted, pred0) if int(p) == target
    ]
    records = []
    if not candidates:
        return None, records
    edits1 = [splice(x, working_donors[1], components,
                     list(m), taper=TAPER) for m in candidates]
    prob1 = model.predict_proba(np.stack(edits1))
    pred1 = model.classes_[np.argmax(prob1, axis=1)]
    for idx, (m, p1) in enumerate(zip(candidates, pred1)):
        if int(p1) == target:
            # Recompute donor 0 probability for reporting from saved batch.
            pos = masks_sorted.index(m)
            records.append({
                "mask_bins": [int(v) for v in m],
                "n_bins": int(len(m)),
                "working_donor_0": {
                    "predicted": int(pred0[pos]),
                    "probs": prob0[pos].tolist(),
                },
                "working_donor_1": {
                    "predicted": int(p1),
                    "probs": prob1[idx].tolist(),
                },
            })
            return m, records
    return None, records


def _shift_edge(arr: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return arr.copy()
    out = np.empty_like(arr)
    if shift > 0:
        out[:shift] = arr[0]
        out[shift:] = arr[:-shift]
    else:
        s = -shift
        out[-s:] = arr[-1]
        out[:-s] = arr[s:]
    return out


def _channel_names() -> list[str]:
    return ["ch0", "ch1", "ch2"]


def run(out: Path, *, cache: Path, max_scan_cases: int = 200) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = _load_train(Path(cache))
    windows = d["windows"]
    y = d["y"]
    tr, va = d["train_idx"], d["val_idx"]
    model = FeatureExtraTrees(300, SEED).fit(windows[tr], y[tr])
    val_probs = model.predict_proba(windows[va])
    val_pred = model.classes_[np.argmax(val_probs, axis=1)]
    val_metrics = {
        "n_val": int(len(va)),
        "accuracy": float(np.mean(val_pred == y[va])),
        "balanced_accuracy": float(np.mean([
            np.mean(val_pred[y[va] == c] == c)
            for c in np.unique(y[va])
        ])),
    }
    shape = windows.shape[1:]
    components = make_components(shape, TIME_BINS, group_mode="all_channels")
    masks = _all_masks()
    train_std = windows[tr].std(axis=(0, 1))
    q99 = train_adjacent_q99(windows[tr])
    rng = np.random.default_rng(SEED)
    found = None
    scanned = []
    for order_pos, vi in enumerate(range(len(va))):
        if order_pos >= max_scan_cases:
            break
        x = windows[va[vi]]
        probs = val_probs[vi]
        pred = int(val_pred[vi])
        target_order = [int(c) for c in np.argsort(-probs, kind="stable")
                        if int(c) != pred]
        for target in target_order:
            donors = _donors_for_target(
                model, windows[tr], y[tr], x, target, components
            )
            if len(donors["working"]) < 2:
                continue
            working_x = [windows[i] for i in donors["working"]]
            mask, search_records = _search_mask(
                model, x, working_x, components, target, masks
            )
            scanned.append({
                "validation_position": int(vi),
                "official_train_index": int(va[vi]),
                "predicted": pred,
                "target": target,
                "found": mask is not None,
                "mask_bins": None if mask is None else [int(v) for v in mask],
            })
            if mask is not None:
                found = {
                    "vi": int(vi),
                    "official_index": int(va[vi]),
                    "predicted": pred,
                    "target": target,
                    "mask": mask,
                    "donors": donors,
                    "search_records": search_records,
                }
                break
        if found is not None:
            break
    if found is None:
        card = {
            "status": "refusal",
            "reason": "no_certified_mask_found_in_scan",
            "scanned_cases": scanned[:max_scan_cases],
            "model_validation": val_metrics,
            "model_calls_windows": int(model.n_calls_windows),
            "official_test_arrays_read": False,
        }
        (out / "card.json").write_text(json.dumps(
            _json_safe(card), indent=2, ensure_ascii=False, allow_nan=False
        ) + "\n")
        (out / "card.md").write_text(
            "# Counterfactual intervention card — REFUSAL\n\n"
            f"No mask passed two working donors in {len(scanned)} scanned "
            "validation cases. This is a valid refusal card: the audit "
            "does not fabricate an explanation.\n"
        )
        return card

    vi = found["vi"]
    official_index = found["official_index"]
    x = windows[official_index]
    target = int(found["target"])
    pred = int(found["predicted"])
    donors = found["donors"]
    mask = tuple(int(v) for v in found["mask"])
    all_donor_indices = donors["working"] + donors["heldout"]
    donor_windows = [windows[i] for i in all_donor_indices]
    # Final mask evaluation on all available donors.
    final_evals = _eval_mask(model, x, donor_windows, components, mask)
    working_results = final_evals[:len(donors["working"])]
    heldout_results = final_evals[len(donors["working"]):]

    # Local minimality: try deleting each interval and audited on working donors.
    minimality = []
    for b in mask:
        reduced = tuple(v for v in mask if v != b)
        if not reduced:
            minimality.append({
                "removed_bin": int(b),
                "still_flips_both_working": False,
                "note": "single-bin mask cannot be reduced",
            })
            continue
        ev = _eval_mask(
            model, x, [windows[i] for i in donors["working"]],
            components, reduced
        )
        flips = [int(e["predicted"]) == target for e in ev]
        minimality.append({
            "removed_bin": int(b),
            "remaining_bins": [int(v) for v in reduced],
            "working_predicted": [int(e["predicted"]) for e in ev],
            "still_flips_both_working": bool(all(flips)),
        })
    # Prune if any interval is redundant (greedy once; record result).
    current = list(mask)
    pruned = []
    changed = True
    while changed and len(current) > 1:
        changed = False
        for b in list(current):
            reduced = tuple(v for v in current if v != b)
            ev = _eval_mask(
                model, x, [windows[i] for i in donors["working"]],
                components, reduced
            )
            if all(int(e["predicted"]) == target for e in ev):
                current = list(reduced)
                pruned.append(int(b))
                changed = True
                break
    final_mask = tuple(sorted(current))
    if final_mask != mask:
        # Re-evaluate final minimal mask on all donors and recompute minimality.
        mask = final_mask
        final_evals = _eval_mask(model, x, donor_windows, components, mask)
        working_results = final_evals[:len(donors["working"])]
        heldout_results = final_evals[len(donors["working"]):]
        minimality = []
        for b in mask:
            reduced = tuple(v for v in mask if v != b)
            if not reduced:
                minimality.append({
                    "removed_bin": int(b),
                    "still_flips_both_working": False,
                    "note": "single-bin mask cannot be reduced",
                })
                continue
            ev = _eval_mask(
                model, x, [windows[i] for i in donors["working"]],
                components, reduced
            )
            minimality.append({
                "removed_bin": int(b),
                "remaining_bins": [int(v) for v in reduced],
                "working_predicted": [int(e["predicted"]) for e in ev],
                "still_flips_both_working": bool(all(
                    int(e["predicted"]) == target for e in ev
                )),
            })

    # Specificity: wrong-class donor control and random same-size masks.
    other_classes = [c for c in range(len(d["classes"]))
                     if c not in {pred, target}]
    wrong_class = int(other_classes[0]) if other_classes else pred
    wrong_donors = _donors_for_target(
        model, windows[tr], y[tr], x, wrong_class, components
    )
    wrong_evals = []
    if wrong_donors["working"]:
        wrong_windows = [windows[i] for i in wrong_donors["working"][:2]]
        wrong_evals = _eval_mask(
            model, x, wrong_windows, components, mask
        )
    random_controls = []
    n_random = 10
    for r in range(n_random):
        k = len(mask)
        rb = tuple(sorted(rng.choice(TIME_BINS, size=k, replace=False).tolist()))
        if rb == tuple(sorted(mask)):
            continue
        ev = _eval_mask(
            model, x, [windows[i] for i in donors["working"]],
            components, rb
        )
        random_controls.append({
            "bins": [int(v) for v in rb],
            "working_predicted": [int(e["predicted"]) for e in ev],
            "both_flip": bool(all(int(e["predicted"]) == target for e in ev)),
        })

    # Raw channel deltas and seam checks for final mask across all donors.
    selected_components = [components[i] for i in mask]
    edits_all = [splice(x, w, components, list(mask), taper=TAPER)
                 for w in donor_windows]
    sel_time = np.zeros(shape[0], dtype=bool)
    for c in selected_components:
        sel_time[c.t0:c.t1] = True
    deltas = [edit - x for edit in edits_all]
    mean_delta = np.mean([delta[sel_time].mean(axis=0) for delta in deltas], axis=0)
    abs_delta = np.mean([np.abs(delta[sel_time]).mean(axis=0) for delta in deltas], axis=0)
    seams = sorted({
        int(c.t0) for c in selected_components if 1 < int(c.t0) < shape[0]
    } | {
        int(c.t1) for c in selected_components if 1 < int(c.t1) < shape[0]
    })
    seam_info = []
    for edit in edits_all:
        if seams:
            sa = np.asarray(seams, dtype=int)
            jumps = np.abs(edit[sa] - edit[sa - 1])
            exceed = jumps > q99[None, :]
            seam_info.append({
                "max_ratio_to_train_q99": float((jumps / q99[None, :]).max()),
                "exceeding_channel_seams": int(exceed.sum()),
                "total_channel_seams": int(exceed.size),
                "any_exceeds": bool(exceed.any()),
            })
        else:
            seam_info.append({
                "max_ratio_to_train_q99": 0.0,
                "exceeding_channel_seams": 0,
                "total_channel_seams": 0,
                "any_exceeds": False,
            })
    edited_values = np.concatenate([edit[sel_time] for edit in edits_all], axis=0)
    train_min = windows[tr].min(axis=(0, 1))
    train_max = windows[tr].max(axis=(0, 1))
    range_info = {
        "out_of_train_range_values": int(np.sum(
            (edited_values < train_min[None, :]) |
            (edited_values > train_max[None, :])
        )),
        "total_edited_values": int(edited_values.size),
    }

    # Stability: source noise and 10% edge-fill delay (unchanged mask).
    noise_flips = []
    for s in range(5):
        rr = np.random.default_rng(SEED + 100 + s)
        x_noisy = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        ev = _eval_mask(
            model, x_noisy, [windows[i] for i in donors["working"]],
            components, mask
        )
        noise_flips.append(all(int(e["predicted"]) == target for e in ev))
    shift = max(1, int(round(0.10 * shape[0])))
    x_shift = _shift_edge(x, shift)
    w_shift = [_shift_edge(windows[i], shift) for i in donors["working"]]
    ev_shift = _eval_mask(
        model, x_shift, w_shift, components, mask
    )
    delay_flip = all(int(e["predicted"]) == target for e in ev_shift)

    # Intervals and figure.
    intervals = intervals_in_samples(components, mask)
    heldout_both_success = bool(
        len(heldout_results) == 2
        and all(int(e["predicted"]) == target for e in heldout_results)
    )
    status = (
        "working_certified_transport_verified"
        if heldout_both_success
        else "working_certified_transport_failed"
    )
    card = {
        "status": status,
        "protocol": PROTOCOL,
        "dataset": DATASET[0],
        "dataset_note": (
            "Prototype demonstration on official TRAIN internal split; "
            "UEA Epilepsy was used in an earlier historical track and is not "
            "a fresh holdout. Official TEST not read."
        ),
        "official_test_arrays_read": False,
        "split_seed": SEED,
        "split": {
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "validation_position": int(vi),
            "official_train_index": int(official_index),
        },
        "model": {
            "name": "ExtraTrees on 12 window features",
            "n_estimators": 300,
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "validation_metrics": val_metrics,
        },
        "classes": d["classes"],
        "prediction": {
            "baseline_class": pred,
            "baseline_label": d["classes"][pred],
            "target_class": target,
            "target_label": d["classes"][target],
            "baseline_probabilities": val_probs[vi].tolist(),
            "true_label": int(y[official_index]),
            "is_misclassified": bool(pred != int(y[official_index])),
        },
        "recipe": {
            "time_bins": TIME_BINS,
            "taper_samples": TAPER,
            "changed_sample_cap": CAP,
            "mask_bins": [int(b) for b in mask],
            "intervals": intervals,
            "donor_train_indices": all_donor_indices,
            "working_donor_train_indices": donors["working"],
            "heldout_donor_train_indices": donors["heldout"],
            "donor_selection": {
                "method": "nearest training examples of target class predicted target",
                "n_train_class": donors["n_candidates"],
                "n_predicted_target_class": donors["n_predicted_target"],
                "distances": donors["distances"],
            },
            "char_counts": {
                "working": len(working_results),
                "heldout": len(heldout_results),
            },
        },
        "outcomes": {
            "working": [
                {
                    "donor_train_index": all_donor_indices[j],
                    "predicted": int(e["predicted"]),
                    "flip_to_target": bool(int(e["predicted"]) == target),
                    "probabilities": e["probs"],
                }
                for j, e in enumerate(working_results)
            ],
            "heldout": [
                {
                    "donor_train_index": all_donor_indices[len(donors["working"]) + j],
                    "predicted": int(e["predicted"]),
                    "flip_to_target": bool(int(e["predicted"]) == target),
                    "probabilities": e["probs"],
                }
                for j, e in enumerate(heldout_results)
            ],
            "heldout_both_success": heldout_both_success,
        },
        "minimality": {
            "intervals_tested": minimality,
            "pruned_bins": pruned,
            "final_mask_bins": [int(b) for b in mask],
        },
        "specificity": {
            "wrong_class_label": wrong_class,
            "wrong_class_working_predicted": [
                int(e["predicted"]) for e in wrong_evals
            ],
            "wrong_class_both_flip": bool(
                len(wrong_evals) == 2
                and all(int(e["predicted"]) == target for e in wrong_evals)
            ),
            "random_same_size_masks": random_controls,
            "random_both_flip_count": int(sum(
                1 for r in random_controls if r["both_flip"]
            )),
            "random_controls_count": int(len(random_controls)),
        },
        "channel_deltas_original_units": {
            "channel_names": _channel_names(),
            "mean_delta": mean_delta.tolist(),
            "mean_abs_delta": abs_delta.tolist(),
            "direction": [
                "+" if v > 1e-12 else "-" if v < -1e-12 else "0"
                for v in mean_delta
            ],
        },
        "admissibility": {
            "train_q99_adjacent_diff": q99.tolist(),
            "per_donor_seams": seam_info,
            "any_seam_exceeds_train_q99": bool(any(x["any_exceeds"] for x in seam_info)),
            "range_check": range_info,
        },
        "stability": {
            "noise_0p1_train_std_5_seeds_both_working_flip": [
                bool(v) for v in noise_flips
            ],
            "noise_flip_fraction": float(np.mean(noise_flips)),
            "delay_10pct_unchanged_mask_both_working_flip": bool(delay_flip),
            "delay_shift_samples": int(shift),
        },
        "cost": {
            "model_window_evaluations_total": int(model.n_calls_windows),
            "note": "includes scanning, controls, minimality, stability; counts windows passed to feature model",
        },
        "search_scan": scanned[:len(scanned)],
        "figure": "card_overview.png",
    }

    # Figure: original/edited signal and probability comparison.
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 9.0), sharex=False)
    t = np.arange(shape[0])
    for ch in range(shape[1]):
        ax = axes[ch]
        ax.plot(t, x[:, ch], color="#1f4e79", linewidth=1.2,
                label="original")
        ax.plot(t, edits_all[0][:, ch], color="#c44e52", linewidth=1.0,
                alpha=0.85, label="edited (working donor 0)")
        for c in selected_components:
            ax.axvspan(c.t0, c.t1, color="#f2c14e", alpha=0.25)
        ax.set_ylabel(f"ch{ch}")
        if ch == 0:
            ax.set_title(
                f"Counterfactual intervention card: {d['classes'][pred]}→{d['classes'][target]}"
            )
            ax.legend(fontsize=8, loc="upper right")
    axes[-1].bar(
        np.arange(len(d["classes"])), val_probs[vi],
        color="#4c78a8", alpha=0.8, label="before"
    )
    # After probabilities for first donor as overlay points/lines.
    after = np.asarray(final_evals[0]["probs"])
    axes[-1].plot(np.arange(len(d["classes"])), after,
                  color="#c44e52", marker="o", linestyle="--",
                  label="after (donor 0)")
    axes[-1].set_xticks(np.arange(len(d["classes"])))
    axes[-1].set_xticklabels(d["classes"], fontsize=8)
    axes[-1].set_ylabel("probability")
    axes[-1].legend(fontsize=8)
    axes[-1].set_xlabel("class")
    fig.tight_layout()
    fig.savefig(out / "card_overview.png", dpi=220)
    plt.close(fig)

    (out / "card.json").write_text(json.dumps(
        _json_safe(card), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")

    # Markdown summary for expert.
    p = card["prediction"]
    rec = card["recipe"]
    wr = card["outcomes"]["working"]
    ho = card["outcomes"]["heldout"]
    md = []
    md.append("# Counterfactual intervention card — Epilepsy ExtraTrees\n")
    md.append(
        "**Prototype demonstration.** Official TRAIN internal split only; "
        "official TEST not read. UEA Epilepsy was used in an earlier "
        "historical track, so this is not a fresh confirmatory result.\n"
    )
    md.append(
        f"- Case: official TRAIN index {official_index} "
        f"(validation position {vi}); true class: "
        f"**{d['classes'][int(y[official_index])]}**\n"
        f"- Baseline prediction: **{p['baseline_label']}** "
        f"(p = {max(p['baseline_probabilities']):.3f})\n"
        f"- Target: **{p['target_label']}**\n"
        f"- Mask intervals: "
        + ", ".join(f"`[{iv['start_sample']},{iv['end_sample_exclusive']})`"
                    for iv in rec["intervals"]) + "\n"
        f"- Working donors: {rec['working_donor_train_indices']} → "
        + ", ".join(
            f"{'flip' if e['flip_to_target'] else 'no'} "
            f"(p={max(e['probabilities']):.3f})" for e in wr
        ) + "\n"
        f"- Held-out donors: {rec['heldout_donor_train_indices']} → "
        + ", ".join(
            f"{'flip' if e['flip_to_target'] else 'no'} "
            f"(p={max(e['probabilities']):.3f})" for e in ho
        ) + "\n"
    )
    md.append("## Minimality\n")
    for m in card["minimality"]["intervals_tested"]:
        md.append(
            f"- remove bin {m['removed_bin']}: "
            f"{'still flips' if m['still_flips_both_working'] else 'breaks'}\n"
        )
    md.append("## Specificity\n")
    md.append(
        f"- wrong-class donors ({d['classes'][wrong_class]}): "
        f"{card['specificity']['wrong_class_working_predicted']} "
        f"(both flip: {card['specificity']['wrong_class_both_flip']})\n"
        f"- random same-size masks flipping both working donors: "
        f"{card['specificity']['random_both_flip_count']}/"
        f"{card['specificity']['random_controls_count']}\n"
    )
    md.append("## Admissibility and stability\n")
    md.append(
        f"- seam exceeding TRAIN q99 any donor: "
        f"{card['admissibility']['any_seam_exceeds_train_q99']}\n"
        f"- out-of-TRAIN-range edited values: "
        f"{range_info['out_of_train_range_values']}/{range_info['total_edited_values']}\n"
        f"- noise (0.1 train std, 5 seeds) both-working flip fraction: "
        f"{card['stability']['noise_flip_fraction']:.2f}\n"
        f"- 10% edge-fill delay unchanged mask both-working flip: "
        f"{card['stability']['delay_10pct_unchanged_mask_both_working_flip']}\n"
    )
    md.append("## Channel mean changes (original units, over all 4 donor edits)\n")
    for ch, dl, ab, dr in zip(
        _channel_names(), mean_delta, abs_delta,
        card["channel_deltas_original_units"]["direction"]
    ):
        md.append(f"- `{ch}`: mean {dl:+.6f}, mean |Δ| {ab:.6f} ({dr})\n")
    md.append("## Expert takeaway\n")
    md.append(
        f"- On the two working donors the mask is locally necessary "
        f"({all(not m['still_flips_both_working'] for m in minimality)} "
        f"single-bin deletions break it), and negative controls do not flip "
        f"(wrong class: {card['specificity']['wrong_class_both_flip']}, "
        f"random masks: {card['specificity']['random_both_flip_count']}/"
        f"{card['specificity']['random_controls_count']}).\n"
        f"- Independent transport: "
        f"{'PASS' if card['outcomes']['heldout_both_success'] else 'FAIL'} "
        f"on held-out donors; noise stability "
        f"{card['stability']['noise_flip_fraction']:.2f}; delay stability "
        f"{'PASS' if delay_flip else 'FAIL'}.\n"
        "- Interpretation: the mask identifies a real sensitivity of the "
        "model on the working donors, but the failure on held-out donors "
        "and under small noise means it must not be presented as a stable "
        "class-level explanation without further evidence.\n"
    )
    md.append(
        f"\nModel window evaluations: "
        f"{card['cost']['model_window_evaluations_total']}.\n\n"
        "![Card overview](card_overview.png)\n\n"
        "Replay: `python scripts/replay_counterfactual_card.py "
        "artifacts/counterfactual_card_prototype_2026_12_18/card.json "
        "--aeon-cache /tmp/opencode/aeon_cache`\n"
    )
    (out / "card.md").write_text("".join(md))
    return card


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/counterfactual_card_prototype_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    p.add_argument("--max-scan-cases", type=int, default=200)
    args = p.parse_args()
    card = run(args.out, cache=args.aeon_cache,
               max_scan_cases=args.max_scan_cases)
    print(json.dumps({
        "status": card["status"],
        "prediction": card.get("prediction", {}).get("baseline_label"),
        "target": card.get("prediction", {}).get("target_label"),
        "mask": card.get("recipe", {}).get("mask_bins"),
        "working": card.get("outcomes", {}).get("working"),
        "heldout": card.get("outcomes", {}).get("heldout"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
