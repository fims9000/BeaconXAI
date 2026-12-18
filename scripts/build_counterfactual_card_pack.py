#!/usr/bin/env python3
"""Build a pack of three executable counterfactual cards on demographic data.

Dataset: Cricket (official TRAIN only). Produces full_verified,
transport_failed and refusal cards. Official TEST is never loaded.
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import intervals_in_samples, train_adjacent_q99
from beaconxai.verified_counterfactual import splice
from scripts import build_counterfactual_card as base

SEED = 20261219
TIME_BINS = 10
TAPER = 2
CAP = 0.35
MAX_BINS = 3
PROTOCOL = "artifacts/counterfactual_card_pack_protocol_2026-12-18.md"
PROTOCOL_ELECTRIC = (
    "artifacts/counterfactual_card_pack_electric_devices_protocol_2026-12-18.md"
)
PROTOCOL_JAPANESE = (
    "artifacts/counterfactual_card_pack_japanese_vowels_protocol_2026-12-18.md"
)
DATASET_KEY = "cricket"
AEON_NAME = "Cricket"
DATASET_SPECS = {
    "cricket": {
        "aeon_name": "Cricket",
        "protocol": PROTOCOL,
        "note": (
            "UEA Cricket official TRAIN internal 70/30 split, prototype only; "
            "official TEST not read. Cricket was not used in the BEACON-R/"
            "class-description series."
        ),
        "channels": lambda n: [
            f"acc{i // 3 + 1}_{'xyz'[i % 3]}" for i in range(n)
        ],
    },
    "electric_devices": {
        "aeon_name": "ElectricDevices",
        "protocol": PROTOCOL_ELECTRIC,
        "note": (
            "UCR ElectricDevices official TRAIN internal 70/30 split, "
            "prototype only; official TEST not read. ElectricDevices was "
            "not used in the BEACON-R/class-description series."
        ),
        "channels": lambda n: [f"ch{i}" for i in range(n)],
    },
    "japanese_vowels_eq": {
        "aeon_name": "JapaneseVowels_eq",
        "protocol": PROTOCOL_JAPANESE,
        "note": (
            "JapaneseVowels_eq (equal-length variant shipped with aeon 1.5.0, "
            "derived from UEA JapaneseVowels) official TRAIN internal 70/30 "
            "split, prototype only; official TEST not read. Not used in the "
            "BEACON-R/class-description series."
        ),
        "channels": lambda n: [f"lpc{i}" for i in range(n)],
    },
}


def _json_safe(value: Any) -> Any:
    return base._json_safe(value)


def _load_dataset(key: str, cache: Path) -> dict[str, Any]:
    spec = DATASET_SPECS[key]
    x_raw, y_raw = load_classification(
        name=spec["aeon_name"], split="train", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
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
    }


def _load_cricket(cache: Path) -> dict[str, Any]:
    return _load_dataset("cricket", cache)


def _channel_names(dataset_key: str = "cricket", n_channels: int = 6) -> list[str]:
    return DATASET_SPECS[dataset_key]["channels"](n_channels)


def _save_figure(
    path: Path, x, edits, selected_components, probs_before, probs_after,
    classes, title, channel_names
):
    T, C = x.shape
    nrows = (C + 1) // 2
    fig = plt.figure(figsize=(11.0, 2.2 * nrows + 2.2))
    gs = fig.add_gridspec(nrows + 1, 2, height_ratios=[1.0] * nrows + [1.0])
    t = np.arange(T)
    if C == 1:
        axmain = fig.add_subplot(gs[0, :])
        axmain.plot(t, x[:, 0], color="#1f4e79", linewidth=1.0,
                    label="original")
        if edits is not None:
            axmain.plot(t, edits[:, 0], color="#c44e52", linewidth=0.8,
                        alpha=0.8, label="edited (donor 0)")
        for c in selected_components:
            axmain.axvspan(c.t0, c.t1, color="#f2c14e", alpha=0.25)
        axmain.set_title(channel_names[0], fontsize=8)
        axmain.tick_params(labelsize=7)
        axmain.legend(fontsize=7, loc="upper right")
        axp_row = nrows
    else:
        for ch in range(C):
            ax = fig.add_subplot(gs[ch // 2, ch % 2])
            ax.plot(t, x[:, ch], color="#1f4e79", linewidth=1.0,
                    label="original")
            if edits is not None:
                ax.plot(t, edits[:, ch], color="#c44e52", linewidth=0.8,
                        alpha=0.8, label="edited (donor 0)")
            for c in selected_components:
                ax.axvspan(c.t0, c.t1, color="#f2c14e", alpha=0.25)
            ax.set_title(channel_names[ch], fontsize=8)
            ax.tick_params(labelsize=7)
            if ch == 0:
                ax.legend(fontsize=7, loc="upper right")
        axp_row = nrows
    axp = fig.add_subplot(gs[axp_row, :])
    axp.bar(np.arange(len(classes)), probs_before, color="#4c78a8",
            alpha=0.8, label="before")
    if probs_after is not None:
        axp.plot(np.arange(len(classes)), probs_after, color="#c44e52",
                 marker="o", linestyle="--", label="after (donor 0)")
    axp.set_xticks(np.arange(len(classes)))
    axp.set_xticklabels(classes, fontsize=7, rotation=45, ha="right")
    axp.set_ylabel("probability")
    axp.legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _card_details(
    *,
    out_dir: Path,
    d: dict[str, Any],
    tr: np.ndarray,
    va: np.ndarray,
    model: base.FeatureExtraTrees,
    vi: int,
    x: np.ndarray,
    pred: int,
    target: int,
    probs_base: np.ndarray,
    donors: dict[str, Any],
    mask: tuple[int, ...],
    components,
    val_metrics: dict[str, float],
    search_scan: list[dict[str, Any]],
    dataset_key: str,
    protocol: str,
    dataset_note: str,
    channels: list[str],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    official_index = int(va[vi])
    all_donor_indices = donors["working"] + donors["heldout"]
    donor_windows = [d["windows"][i] for i in all_donor_indices]
    final_evals = base._eval_mask(model, x, donor_windows, components, mask)
    n_work = len(donors["working"])
    working_results = final_evals[:n_work]
    heldout_results = final_evals[n_work:]

    # Local minimality + greedy pruning on working donors.
    def working_flips(mbins):
        ev = base._eval_mask(
            model, x, [d["windows"][i] for i in donors["working"]],
            components, mbins
        )
        return ev

    pruned = []
    current = list(mask)
    changed = True
    while changed and len(current) > 1:
        changed = False
        for b in list(current):
            reduced = tuple(v for v in current if v != b)
            ev = working_flips(reduced)
            if all(int(e["predicted"]) == target for e in ev):
                current = list(reduced)
                pruned.append(int(b))
                changed = True
                break
    mask = tuple(sorted(current))
    final_evals = base._eval_mask(model, x, donor_windows, components, mask)
    working_results = final_evals[:n_work]
    heldout_results = final_evals[n_work:]
    minimality = []
    for b in mask:
        reduced = tuple(v for v in mask if v != b)
        if not reduced:
            minimality.append({
                "removed_bin": int(b),
                "still_flips_both_working": False,
                "note": "single-bin mask cannot be reduced",
            })
        else:
            ev = working_flips(reduced)
            minimality.append({
                "removed_bin": int(b),
                "remaining_bins": [int(v) for v in reduced],
                "working_predicted": [int(e["predicted"]) for e in ev],
                "still_flips_both_working": bool(all(
                    int(e["predicted"]) == target for e in ev
                )),
            })

    # Specificity controls.
    other_classes = [c for c in range(len(d["classes"]))
                     if c not in {pred, target}]
    wrong_class = int(other_classes[0]) if other_classes else pred
    wrong_donors = base._donors_for_target(
        model, d["windows"][tr], d["y"][tr], x, wrong_class, components
    )
    wrong_evals = []
    if wrong_donors["working"]:
        wrong_evals = base._eval_mask(
            model, x, [d["windows"][i] for i in wrong_donors["working"][:2]],
            components, mask
        )
    rng = np.random.default_rng(SEED)
    random_controls = []
    for _ in range(10):
        rb = tuple(sorted(rng.choice(
            TIME_BINS, size=len(mask), replace=False
        ).tolist()))
        if rb == mask:
            continue
        ev = working_flips(rb)
        random_controls.append({
            "bins": [int(v) for v in rb],
            "working_predicted": [int(e["predicted"]) for e in ev],
            "both_flip": bool(all(int(e["predicted"]) == target for e in ev)),
        })

    # Admissibility and channel deltas.
    selected_components = [components[i] for i in mask]
    edits_all = [splice(x, w, components, list(mask), taper=TAPER)
                 for w in donor_windows]
    sel_time = np.zeros(x.shape[0], dtype=bool)
    for c in selected_components:
        sel_time[c.t0:c.t1] = True
    deltas = [edit - x for edit in edits_all]
    mean_delta = np.mean([delta[sel_time].mean(axis=0) for delta in deltas], axis=0)
    abs_delta = np.mean([np.abs(delta[sel_time]).mean(axis=0) for delta in deltas], axis=0)
    q99 = train_adjacent_q99(d["windows"][tr])
    seams = sorted({
        int(c.t0) for c in selected_components if 1 < int(c.t0) < x.shape[0]
    } | {
        int(c.t1) for c in selected_components if 1 < int(c.t1) < x.shape[0]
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
    train_min = d["windows"][tr].min(axis=(0, 1))
    train_max = d["windows"][tr].max(axis=(0, 1))
    range_info = {
        "out_of_train_range_values": int(np.sum(
            (edited_values < train_min[None, :]) |
            (edited_values > train_max[None, :])
        )),
        "total_edited_values": int(edited_values.size),
    }

    # Stability.
    train_std = d["windows"][tr].std(axis=(0, 1))
    noise_flips = []
    for s in range(5):
        rr = np.random.default_rng(SEED + 100 + s)
        x_noisy = x + rr.normal(size=x.shape) * (0.1 * train_std[None, :])
        ev = working_flips(mask) if False else base._eval_mask(
            model, x_noisy, [d["windows"][i] for i in donors["working"]],
            components, mask
        )
        noise_flips.append(all(int(e["predicted"]) == target for e in ev))
    shift = max(1, int(round(0.10 * x.shape[0])))
    ev_shift = base._eval_mask(
        model, base._shift_edge(x, shift),
        [base._shift_edge(d["windows"][i], shift)
         for i in donors["working"]],
        components, mask
    )
    delay_flip = all(int(e["predicted"]) == target for e in ev_shift)

    intervals = intervals_in_samples(components, mask)
    heldout_ok = bool(
        len(heldout_results) == 2
        and all(int(e["predicted"]) == target for e in heldout_results)
    )
    status = ("working_certified_transport_verified" if heldout_ok
              else "working_certified_transport_failed")
    card = {
        "status": status,
        "protocol": protocol,
        "dataset": dataset_key,
        "dataset_note": dataset_note,
        "official_test_arrays_read": False,
        "split_seed": SEED,
        "split": {
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "validation_position": int(vi),
            "official_train_index": official_index,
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
            "baseline_probabilities": [float(v) for v in probs_base],
            "true_label": int(d["y"][official_index]),
            "is_misclassified": bool(pred != int(d["y"][official_index])),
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
        },
        "outcomes": {
            "working": [{
                "donor_train_index": all_donor_indices[j],
                "predicted": int(e["predicted"]),
                "flip_to_target": bool(int(e["predicted"]) == target),
                "probabilities": e["probs"],
            } for j, e in enumerate(working_results)],
            "heldout": [{
                "donor_train_index": all_donor_indices[n_work + j],
                "predicted": int(e["predicted"]),
                "flip_to_target": bool(int(e["predicted"]) == target),
                "probabilities": e["probs"],
            } for j, e in enumerate(heldout_results)],
            "heldout_both_success": heldout_ok,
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
            "channel_names": channels,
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
            "any_seam_exceeds_train_q99": bool(any(
                x["any_exceeds"] for x in seam_info
            )),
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
            "note": "cumulative over the pack search; per-card search scan recorded separately",
        },
        "search_scan_tail": search_scan[-5:],
        "figure": "card_overview.png",
    }
    (out_dir / "card.json").write_text(json.dumps(
        _json_safe(card), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")

    title = (
        f"{dataset_key} ExtraTrees: {d['classes'][pred]}→"
        f"{d['classes'][target]} ({status})"
    )
    _save_figure(
        out_dir / "card_overview.png", x, edits_all[0], selected_components,
        probs_base, final_evals[0]["probs"], d["classes"], title, channels
    )

    md = [
        f"# Counterfactual intervention card — {dataset_key} "
        f"{d['classes'][pred]}→{d['classes'][target]}\n",
        f"**Prototype demonstration on official TRAIN only; TEST not read.** "
        f"{dataset_note}\n",
        f"- Validation case {vi} (official TRAIN index {official_index}); "
        f"true class: **{d['classes'][int(d['y'][official_index])]}**\n",
        f"- Baseline prediction: **{d['classes'][pred]}** "
        f"(p = {max(probs_base):.3f}); target: **{d['classes'][target]}**\n",
        "- Mask intervals: " + ", ".join(
            f"`[{iv['start_sample']},{iv['end_sample_exclusive']})`"
            for iv in intervals
        ) + "\n",
        f"- Working donors {donors['working']}: "
        + ", ".join(
            f"{'flip' if e['flip_to_target'] else 'no'}"
            for e in card["outcomes"]["working"]
        )
        + f"\n- Held-out donors {donors['heldout']}: "
        + ", ".join(
            f"{'flip' if e['flip_to_target'] else 'no'}"
            for e in card["outcomes"]["heldout"]
        ) + "\n",
        "## Minimality\n",
        *[f"- remove bin {m['removed_bin']}: "
          f"{'still flips' if m['still_flips_both_working'] else 'breaks'}\n"
          for m in minimality],
        "## Specificity\n",
        f"- wrong-class donor: both flip = "
        f"{card['specificity']['wrong_class_both_flip']}\n",
        f"- random same-size masks both flip: "
        f"{card['specificity']['random_both_flip_count']}/"
        f"{card['specificity']['random_controls_count']}\n",
        "## Admissibility and stability\n",
        f"- seam exceeds TRAIN q99: "
        f"{card['admissibility']['any_seam_exceeds_train_q99']}\n",
        f"- out-of-range values: "
        f"{range_info['out_of_train_range_values']}/"
        f"{range_info['total_edited_values']}\n",
        f"- noise flip fraction: "
        f"{card['stability']['noise_flip_fraction']:.2f}\n",
        f"- delay flip: "
        f"{card['stability']['delay_10pct_unchanged_mask_both_working_flip']}\n",
    ]
    minimal_all_required = bool(all(
        not m["still_flips_both_working"] for m in minimality
    ))
    wrong_ok = not bool(card["specificity"]["wrong_class_both_flip"])
    random_ok = card["specificity"]["random_both_flip_count"] == 0
    seam_ok = not bool(card["admissibility"]["any_seam_exceeds_train_q99"])
    md.append("## Expert takeaway\n")
    md.append(
        f"- **Working donors:** PASS; "
        f"**held-out transport:** {'PASS' if heldout_ok else 'FAIL'}; "
        f"**minimality:** {'PASS' if minimal_all_required else 'FAIL'}; "
        f"**wrong-class control:** {'PASS' if wrong_ok else 'FAIL'}; "
        f"**random masks:** {'PASS' if random_ok else 'FAIL'} "
        f"({card['specificity']['random_both_flip_count']}/"
        f"{card['specificity']['random_controls_count']}); "
        f"**seam q99:** {'PASS' if seam_ok else 'FAIL'}; "
        f"**noise stability:** "
        f"{card['stability']['noise_flip_fraction']:.2f}; "
        f"**delay:** {'PASS' if delay_flip else 'FAIL'}.\n"
    )
    clean = bool(
        heldout_ok and minimal_all_required and wrong_ok and random_ok
        and card["stability"]["noise_flip_fraction"] >= 0.8
    )
    if clean:
        verdict = (
            "All core checks pass: transportable, specific, locally minimal "
            "and noise-stable on this validation case. Domain plausibility "
            "still requires expert review."
        )
    else:
        reasons = []
        if not heldout_ok:
            reasons.append("held-out transport failed")
        if not minimal_all_required:
            reasons.append("not locally minimal")
        if not wrong_ok:
            reasons.append("wrong-class donor also flips")
        if not random_ok:
            reasons.append(
                f"{card['specificity']['random_both_flip_count']}/"
                f"{card['specificity']['random_controls_count']} random "
                "masks also flip"
            )
        if card["stability"]["noise_flip_fraction"] < 0.8:
            reasons.append("noise-sensitive")
        verdict = (
            "Do not treat as a stable class rule without further evidence: "
            + "; ".join(reasons) + "."
        )
    md.append(f"- **Verdict:** {verdict}\n")
    md.append(
        "- This is an audit artifact, not a causal claim or replacement for "
        "model prediction.\n"
    )
    md.append("![Card overview](card_overview.png)\n")
    (out_dir / "card.md").write_text("".join(md))
    return card


def _refusal_stats(model, x, working_windows, components, target, masks):
    # Evaluate all masks on both working donors for refusal reporting.
    edits0 = [splice(x, working_windows[0], components, list(m), taper=TAPER)
              for m in masks]
    edits1 = [splice(x, working_windows[1], components, list(m), taper=TAPER)
              for m in masks]
    p0 = model.predict_proba(np.stack(edits0))
    p1 = model.predict_proba(np.stack(edits1))
    pred0 = model.classes_[np.argmax(p0, axis=1)]
    pred1 = model.classes_[np.argmax(p1, axis=1)]
    return {
        "n_masks": len(masks),
        "donor0_flip_count": int(np.sum(pred0 == target)),
        "donor1_flip_count": int(np.sum(pred1 == target)),
        "both_flip_count": int(np.sum(
            (pred0 == target) & (pred1 == target)
        )),
        "best_target_probability_donor0": float(np.max(p0[:, target])),
        "best_target_probability_donor1": float(np.max(p1[:, target])),
    }


def run(
    out: Path,
    *,
    cache: Path,
    max_pairs: int = 300,
    dataset: str = "cricket",
) -> dict[str, Any]:
    if dataset not in DATASET_SPECS:
        raise ValueError(f"unknown dataset {dataset!r}")
    spec = DATASET_SPECS[dataset]
    protocol = spec["protocol"]
    dataset_note = spec["note"]
    out = Path(out)
    cards_root = out / "cards"
    cards_root.mkdir(parents=True, exist_ok=True)
    d = _load_dataset(dataset, Path(cache))
    channels = _channel_names(dataset, d["windows"].shape[2])
    windows, y = d["windows"], d["y"]
    tr, va = d["train_idx"], d["val_idx"]
    model = base.FeatureExtraTrees(300, SEED).fit(windows[tr], y[tr])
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
    components = make_components(windows.shape[1:], TIME_BINS,
                                 group_mode="all_channels")
    masks = base._all_masks()
    found: dict[str, Any] = {}
    scan: list[dict[str, Any]] = []
    n_pairs = 0
    for vi in range(len(va)):
        if len(found) == 3 or n_pairs >= max_pairs:
            break
        x = windows[va[vi]]
        probs = val_probs[vi]
        pred = int(val_pred[vi])
        targets = [int(c) for c in np.argsort(-probs, kind="stable")
                   if int(c) != pred]
        for target in targets:
            if n_pairs >= max_pairs or len(found) == 3:
                break
            donors = base._donors_for_target(
                model, windows[tr], y[tr], x, target, components
            )
            if len(donors["working"]) < 2:
                continue
            working_windows = [windows[i] for i in donors["working"]]
            mask, _ = base._search_mask(
                model, x, working_windows, components, target, masks
            )
            n_pairs += 1
            scan.append({
                "validation_position": int(vi),
                "official_train_index": int(va[vi]),
                "predicted": pred,
                "target": target,
                "found_working_mask": mask is not None,
                "mask_bins": None if mask is None else [int(v) for v in mask],
            })
            if mask is None:
                if "refusal" not in found:
                    stats = _refusal_stats(
                        model, x, working_windows, components, target, masks
                    )
                    found["refusal"] = {
                        "vi": vi, "pred": pred, "target": target,
                        "donors": donors, "stats": stats,
                    }
                continue
            heldout_windows = [windows[i] for i in donors["heldout"]]
            if len(heldout_windows) == 2:
                ev = base._eval_mask(
                    model, x, heldout_windows, components, mask
                )
                transport_ok = all(
                    int(e["predicted"]) == target for e in ev
                )
            else:
                transport_ok = False
            category = "full_verified" if transport_ok else "transport_failed"
            if category not in found:
                found[category] = {
                    "vi": vi, "pred": pred, "target": target,
                    "mask": mask, "donors": donors,
                }
            if len(found) == 3:
                break

    summary = {
        "status": "complete",
        "protocol": protocol,
        "official_test_arrays_read": False,
        "dataset": dataset,
        "dataset_note": dataset_note,
        "split_seed": SEED,
        "model_validation_metrics": val_metrics,
        "n_pairs_scanned": n_pairs,
        "categories": {},
        "model_calls_windows": int(model.n_calls_windows),
        "search_scan": scan[:max_pairs],
    }
    for category, info in found.items():
        vi = info["vi"]
        x = windows[va[vi]]
        card_dir = cards_root / category
        if category == "refusal":
            card_dir.mkdir(parents=True, exist_ok=True)
            donors = info["donors"]
            stats = info["stats"]
            pred, target = info["pred"], info["target"]
            card = {
                "status": "refusal",
                "protocol": protocol,
                "dataset": dataset,
                "dataset_note": dataset_note,
                "official_test_arrays_read": False,
                "split_seed": SEED,
                "split": {
                    "n_train": int(len(tr)),
                    "n_val": int(len(va)),
                    "validation_position": int(vi),
                    "official_train_index": int(va[vi]),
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
                    "baseline_probabilities": [
                        float(v) for v in val_probs[vi]
                    ],
                    "true_label": int(y[va[vi]]),
                },
                "donors": {
                    "working": donors["working"],
                    "heldout": donors["heldout"],
                },
                "refusal_evidence": stats,
                "reason": (
                    "no mask of 1-3 of 10 bins flipped both working donors "
                    "within the changed-sample cap"
                ),
                "cost": {
                    "model_window_evaluations_total":
                        int(model.n_calls_windows),
                },
            }
            (card_dir / "card.json").write_text(json.dumps(
                _json_safe(card), indent=2, ensure_ascii=False,
                allow_nan=False
            ) + "\n")
            _save_figure(
                card_dir / "card_overview.png", x, None, [],
                val_probs[vi], None, d["classes"],
                f"Refusal card: {dataset} "
                f"{d['classes'][pred]}→{d['classes'][target]}",
                channels,
            )
            md = [
                f"# Counterfactual intervention card — REFUSAL "
                f"{dataset} {d['classes'][pred]}→{d['classes'][target]}\n",
                "Official TRAIN internal split only; TEST not read.\n",
                f"- Validation case {vi}; baseline **{d['classes'][pred]}**; "
                f"target **{d['classes'][target]}**\n",
                f"- Working donors: {donors['working']}\n",
                f"- Masks tested: {stats['n_masks']}; "
                f"donor0 flips: {stats['donor0_flip_count']}, "
                f"donor1 flips: {stats['donor1_flip_count']}, "
                f"both: {stats['both_flip_count']}.\n",
                f"- Best target probability on donor0/donor1: "
                f"{stats['best_target_probability_donor0']:.3f}/"
                f"{stats['best_target_probability_donor1']:.3f}.\n",
                "- **Refusal:** no admissible 1-3-bin mask flips both working "
                "donors; no explanation is fabricated for this pair.\n",
                "![Card overview](card_overview.png)\n",
            ]
            (card_dir / "card.md").write_text("".join(md))
            summary["categories"][category] = card
            continue
        card = _card_details(
            out_dir=card_dir, d=d, tr=tr, va=va, model=model, vi=vi,
            x=x, pred=info["pred"], target=info["target"],
            probs_base=val_probs[vi], donors=info["donors"],
            mask=info["mask"], components=components,
            val_metrics=val_metrics, search_scan=scan,
            dataset_key=dataset, protocol=protocol,
            dataset_note=dataset_note, channels=channels,
        )
        summary["categories"][category] = card

    (out / "pack_summary.json").write_text(json.dumps(
        _json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")

    # Root README for the expert pack.
    n_channels = int(d["windows"].shape[2])
    length = int(d["windows"].shape[1])
    lines = [
        f"# Audit pack: executable counterfactual cards ({dataset} prototype)\n\n",
        f"Official TRAIN internal split only; **official TEST not read**. "
        f"Expert-facing pack on {dataset} ({n_channels} channels, length "
        f"{length}, {len(d['classes'])} classes; ExtraTrees on 12 window "
        f"features; validation balanced accuracy "
        f"{val_metrics['balanced_accuracy']:.3f}, accuracy "
        f"{val_metrics['accuracy']:.3f}).\n\n",
        "## What the expert receives\n\n",
        "Three executable cards produced by the same deterministic scan:\n\n",
    ]
    for cat, label in (
        ("full_verified", "Full transport PASS (working + held-out donors)"),
        ("transport_failed", "Transport FAIL (working only)"),
        ("refusal", "Genuine refusal (no admissible mask)"),
    ):
        if cat in found:
            card_path = cards_root / cat / "card.json"
            lines.append(
                f"- **{label}** — [`{cat}/card.md`](cards/{cat}/card.md) · "
                f"[`{cat}/card.json`](cards/{cat}/card.json)\n"
            )
    lines.extend([
        "\n## Expert decisions this pack supports\n\n",
        "1. **Is the model sensitivity plausible for the class transition?** "
        "Inspect intervals, channels and donor fragments in the figure; "
        "reject if it looks like an artifact.\n",
        "2. **Would you trust this mask as a stable explanation?** Use the "
        "held-out transport, specificity controls (wrong-class donor, "
        "random same-size masks), minimality, seam, noise and delay checks; "
        "a card failing any core control is an audit warning, not a class rule.\n",
        "3. **Should the model be accepted, retrained or constrained?** "
        "Refusal cards identify requested transitions that are not locally "
        "explainable under the intervention budget; transport-verified cards "
        "with non-specific controls show generic sensitivity that is not "
        "evidence of class-specific reasoning.\n",
        "\n## Replay (PASS/FAIL)\n\n",
        "```bash\n",
        "python scripts/replay_counterfactual_card.py "
        f"{out}/cards/full_verified/card.json "
        "--aeon-cache /tmp/opencode/aeon_cache\n",
        "```\n",
    ])
    (out / "README.md").write_text("".join(lines))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/counterfactual_card_pack_2026_12_18"),
    )
    p.add_argument("--aeon-cache", type=Path,
                   default=Path("/tmp/opencode/aeon_cache"))
    p.add_argument("--max-pairs", type=int, default=300)
    p.add_argument("--dataset", choices=sorted(DATASET_SPECS),
                   default="cricket")
    args = p.parse_args()
    summary = run(
        args.out, cache=args.aeon_cache, max_pairs=args.max_pairs,
        dataset=args.dataset,
    )
    print(json.dumps({
        "status": summary["status"],
        "n_pairs_scanned": summary["n_pairs_scanned"],
        "categories": {
            k: {
                "status": v["status"],
                "prediction": v.get("prediction", {}).get("baseline_label"),
                "target": v.get("prediction", {}).get("target_label"),
                "mask": v.get("recipe", {}).get("mask_bins"),
            }
            for k, v in summary["categories"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
