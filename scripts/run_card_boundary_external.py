#!/usr/bin/env python3
"""External TRAIN-only validation of boundary refinement on UCR OSULeaf."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from aeon.datasets import load_classification
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from scripts import build_counterfactual_card as base
from scripts import run_card_audit_ablation as ab
from scripts import run_counterfactual_card_audit as audit
from scripts.run_card_boundary_refinement import (
    _audit_local_pair,
    _mask_intervals_from_bins,
    _summarize_selection,
)
from scripts.run_model_ablation_electric import _donor_candidates_for_model

PROTOCOL = "artifacts/card_boundary_external_protocol_2026-12-19.md"
DATASET = "osuleaf"
AEON_NAME = "OSULeaf"
SEEDS = (20261229, 20261230, 20261231, 20261232, 20261233)
CASES_PER_SPLIT = 12
TIME_BINS = 10
TAPER = 2


def _json_safe(v: Any) -> Any:
    return base._json_safe(v)


def _load_aeon_train(aeon_name: str, cache: Path) -> dict[str, Any]:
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
    return {
        "windows": windows, "y": y, "classes": classes,
        "raw_shape": list(x_raw.shape),
        "class_counts": {
            classes[i]: int(np.sum(y == i))
            for i in range(len(classes))
        },
    }


def _endpoint_spec(ep: str) -> tuple[str, str]:
    if ep == "bin":
        return "strong_except_delay", "strong_with_delay"
    if ep == "interval":
        return (
            "strong_except_delay_interval",
            "strong_with_delay_interval",
        )
    if ep == "robust":
        return (
            "strong_except_delay_robust",
            "strong_with_delay_robust",
        )
    raise ValueError(ep)


def _candidate_spec(c: dict[str, Any], ep: str) -> bool:
    if ep == "bin":
        return bool(c["specificity_pass"])
    if ep == "interval":
        return bool(c["specificity_interval_pass"])
    if ep == "robust":
        return bool(
            c["specificity_pass"] and c["specificity_interval_pass"]
        )
    raise ValueError(ep)


def _outcome_ep(c: dict[str, Any], ep: str) -> str:
    if not c["transport_pass"]:
        return "transport_failed"
    if not _candidate_spec(c, ep):
        return "non_specific"
    if not c["minimal"]:
        return "not_minimal"
    if not c["seam_pass"]:
        return "seam_inadmissible"
    if not c["noise_stable"]:
        return "noise_unstable"
    se_field, _ = _endpoint_spec(ep)
    if c[se_field]:
        return "strong_except_delay"
    return "other"


def _rank_key(c: dict[str, Any], mode: str) -> tuple:
    if mode == "bin":
        spec = int(c["specificity_ranking_pass"])
    elif mode == "interval":
        spec = int(c["specificity_ranking_interval_pass"])
    elif mode == "robust":
        spec = int(
            c["specificity_ranking_pass"]
            and c["specificity_ranking_interval_pass"]
        )
    else:
        raise ValueError(mode)
    return (
        spec,
        int(c["seam_working_pass"]),
        int(c["minimal"]),
        int(c["noise_ranking_both_flip"]),
        float(c["min_target_margin_working"]),
        -int(c["mask_size"]),
        -int(c["total_changed_samples"]),
    )


def _select_candidates(
    candidates: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    originals_ff = [
        c for c in candidates if c["is_original_first_fit"]
    ]
    originals_rk = [
        c for c in candidates if c["is_original_ranked"]
    ]
    if not originals_ff or not originals_rk:
        raise RuntimeError("original mask missing from local candidates")
    return {
        "original_first_fit": originals_ff[0],
        "original_ranked": originals_rk[0],
        "refined_first_fit": min(
            candidates,
            key=lambda c: (
                c["mask_size"],
                c["total_changed_samples"],
                tuple(tuple(iv) for iv in c["intervals"]),
            ),
        ),
        "refined_ranked_bin": max(
            candidates, key=lambda c: _rank_key(c, "bin")
        ),
        "refined_ranked_interval": max(
            candidates, key=lambda c: _rank_key(c, "interval")
        ),
        "refined_ranked_robust": max(
            candidates, key=lambda c: _rank_key(c, "robust")
        ),
    }


def _selection_summary_for_endpoint(
    records: list[dict[str, Any]],
    selected_map: dict[tuple[int, int], dict[str, dict[str, Any]]],
    selector: str,
    ep: str,
) -> dict[str, Any]:
    se_field, delay_field = _endpoint_spec(ep)
    transformed = []
    for r in records:
        key = (int(r["seed"]), int(r["validation_position"]))
        if not r.get("issued"):
            transformed.append({
                "seed": r["seed"],
                "validation_position": r["validation_position"],
                "issued": False,
                "status": "baseline_refusal",
            })
            continue
        c = selected_map[key][selector]
        sel = {
            "intervals": c["intervals"],
            "mask_size": c["mask_size"],
            "total_changed_samples": c["total_changed_samples"],
            "transport_pass": c["transport_pass"],
            "specificity_pass": _candidate_spec(c, ep),
            "minimal": c["minimal"],
            "seam_pass": c["seam_pass"],
            "noise_stable": c["noise_stable"],
            "strong_except_delay": c[se_field],
            "strong_with_delay": c[delay_field],
            "delay_pass_unchanged": c["delay_pass_unchanged"],
            "delay_pass_equivariant": c["delay_pass_equivariant"],
            "wrong_flip_classes": c["wrong_flip_classes"],
            "random_both_flip": c.get("random_both_flip"),
            "status": _outcome_ep(c, ep),
            "issued": True,
        }
        transformed.append({
            "seed": r["seed"],
            "validation_position": r["validation_position"],
            "issued": True,
            selector: sel,
        })
    return _summarize_selection(transformed, selector)


def _paired_for_endpoint(
    records: list[dict[str, Any]],
    selected_map: dict[tuple[int, int], dict[str, dict[str, Any]]],
    base_selector: str,
    var_selector: str,
    ep: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    se_field, _ = _endpoint_spec(ep)
    keys = [
        (int(r["seed"]), int(r["validation_position"]))
        for r in records
    ]
    issue = {
        (int(r["seed"]), int(r["validation_position"])): bool(r.get("issued"))
        for r in records
    }
    b = np.asarray([
        1.0 if (
            issue[k] and selected_map[k][base_selector][se_field]
        ) else 0.0
        for k in keys
    ])
    v = np.asarray([
        1.0 if (
            issue[k] and selected_map[k][var_selector][se_field]
        ) else 0.0
        for k in keys
    ])
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, len(keys), size=len(keys))
        boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
    gained = [
        [int(k[0]), int(k[1])] for k in keys
        if v[keys.index(k)] == 1 and b[keys.index(k)] == 0
    ]
    lost = [
        [int(k[0]), int(k[1])] for k in keys
        if v[keys.index(k)] == 0 and b[keys.index(k)] == 1
    ]
    return {
        "n_pairs": len(keys),
        "endpoint": ep,
        "base_selector": base_selector,
        "variant_selector": var_selector,
        "base_count": int(b.sum()),
        "variant_count": int(v.sum()),
        "gained": int(((v == 1) & (b == 0)).sum()),
        "lost": int(((v == 0) & (b == 1)).sum()),
        "gained_pairs": gained,
        "lost_pairs": lost,
        "delta_pp": float((v - b).mean() * 100.0),
        "ci95_low_pp": float(np.percentile(boot, 2.5)),
        "ci95_high_pp": float(np.percentile(boot, 97.5)),
    }


def run(
    out: Path,
    *,
    cache: Path,
    aeon_name: str = AEON_NAME,
    dataset_key: str = DATASET,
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
    d = _load_aeon_train(aeon_name, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    edges = np.linspace(
        0, windows.shape[1], TIME_BINS + 1, dtype=int
    )
    components = make_components(
        windows.shape[1:], TIME_BINS, group_mode="all_channels"
    )
    masks = base._all_masks()
    records: list[dict[str, Any]] = []
    original_reproduces = True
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
        train_candidates: dict[int, np.ndarray] = {}
        for c in range(len(classes)):
            ids = tr[y[tr] == c]
            if len(ids) == 0:
                train_candidates[c] = np.zeros(0, dtype=int)
                continue
            correct_positions = [
                p for p in np.flatnonzero(y[tr] == c)
                if int(train_pred[p]) == c
            ]
            correct_ids = tr[correct_positions]
            train_candidates[c] = (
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
            order = [
                int(c) for c in np.argsort(-probs, kind="stable")
                if int(c) != pred
            ]
            if not order:
                continue
            target = order[0]
            base_rec = ab._audit_all_candidates(
                model=model, windows=windows, y=y, tr=tr, va=va,
                components=components, masks=masks,
                train_candidates_by_class=train_candidates,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                pred=pred, target=target, probs_base=probs,
                classes=classes,
                rng=np.random.default_rng(seed + 700 + int(vpos)),
            )
            if not base_rec.get("issued"):
                records.append({
                    "seed": seed,
                    "validation_position": int(vpos),
                    "predicted": pred,
                    "target": target,
                    "issued": False,
                    "status": "baseline_refusal",
                    "n_local_masks": 0,
                    "n_candidates": 0,
                    "model_calls": int(base_rec.get("model_calls", 0)),
                })
                continue
            x = windows[int(va[vpos])]
            working = [int(v) for v in base_rec["working_donors"]]
            heldout = [int(v) for v in base_rec["heldout_donors"]]
            working_windows = [windows[i] for i in working]
            heldout_windows = [windows[i] for i in heldout]
            wrong_groups = []
            for c in range(len(classes)):
                if c in {pred, target}:
                    continue
                w, _ = audit._pick_donors(
                    x, windows, train_candidates[c]
                )
                if len(w) >= 2:
                    wrong_groups.append([windows[i] for i in w[:2]])
            orig_ff = _mask_intervals_from_bins(
                base_rec["first_fit"]["mask_bins"], edges
            )
            orig_rk = _mask_intervals_from_bins(
                base_rec["ranked"]["mask_bins"], edges
            )
            rec = _audit_local_pair(
                model=model, x=x,
                working_windows=working_windows,
                heldout_windows=heldout_windows,
                wrong_groups=wrong_groups,
                train_std=train_std, train_min=train_min,
                train_max=train_max, q99=q99,
                seed=seed, validation_position=int(vpos),
                pred=pred, target=target, classes=classes,
                orig_ff_intervals=orig_ff,
                orig_rk_intervals=orig_rk,
                edges=edges,
                include_interval_controls=True,
            )
            if not rec.get("issued"):
                rec["status"] = "local_refusal"
                records.append(rec)
                continue
            for method in ("first_fit", "ranked"):
                sel = rec[f"original_{method}"]
                ref_sel = base_rec[method]
                for field in (
                    "transport_pass", "specificity_pass", "minimal",
                    "seam_pass", "noise_stable", "strong_except_delay",
                    "strong_with_delay", "delay_pass_unchanged",
                    "delay_pass_equivariant",
                ):
                    if bool(sel[field]) != bool(ref_sel[field]):
                        original_reproduces = False
            rec["baseline_n_candidates"] = int(base_rec["n_candidates"])
            rec["baseline_all175_oracle_except_delay"] = bool(
                base_rec["oracle_except_delay"]
            )
            rec["baseline_all175_oracle_with_delay"] = bool(
                base_rec["oracle_with_delay"]
            )
            selected_map = _select_candidates(rec["candidates"])
            rec["selected_by_selector"] = {
                name: {
                    **{k: c[k] for k in (
                        "intervals", "mask_size",
                        "total_changed_samples", "transport_pass",
                        "specificity_pass", "specificity_interval_pass",
                        "strong_except_delay",
                        "strong_except_delay_interval",
                        "strong_except_delay_robust",
                        "strong_with_delay",
                        "strong_with_delay_interval",
                        "strong_with_delay_robust",
                        "minimal", "seam_pass", "noise_stable",
                        "delay_pass_unchanged",
                        "delay_pass_equivariant",
                    )},
                }
                for name, c in selected_map.items()
            }
            records.append(rec)
        print(json.dumps({
            "seed": seed,
            "elapsed": round(time.time() - t0, 1),
            "n_pairs": sum(1 for r in records if r["seed"] == seed),
            "n_issued": sum(
                1 for r in records
                if r["seed"] == seed and r.get("issued")
            ),
        }), flush=True)
    if not original_reproduces:
        raise RuntimeError(
            "original masks did not reproduce baseline bin gates"
        )
    issued_records = [r for r in records if r.get("issued")]
    selected_map_all = {
        (int(r["seed"]), int(r["validation_position"])): (
            _select_candidates(r["candidates"])
        )
        for r in issued_records
    }
    selectors = [
        "original_first_fit",
        "original_ranked",
        "refined_first_fit",
        "refined_ranked_bin",
        "refined_ranked_interval",
        "refined_ranked_robust",
    ]
    endpoints = ("bin", "interval", "robust")
    summaries: dict[str, dict[str, Any]] = {
        ep: {
            selector: _selection_summary_for_endpoint(
                records, selected_map_all, selector, ep
            )
            for selector in selectors
        }
        for ep in endpoints
    }
    oracles: dict[str, dict[str, Any]] = {}
    for ep in endpoints:
        se_field, delay_field = _endpoint_spec(ep)
        pairs = [
            [int(r["seed"]), int(r["validation_position"])]
            for r in issued_records
            if any(c[se_field] for c in r["candidates"])
        ]
        delay_pairs = [
            [int(r["seed"]), int(r["validation_position"])]
            for r in issued_records
            if any(c[delay_field] for c in r["candidates"])
        ]
        oracles[ep] = {
            "strong_except_delay_count": len(pairs),
            "strong_except_delay_rate_all": len(pairs) / len(records),
            "strong_except_delay_rate_issued": (
                len(pairs) / len(issued_records) if issued_records else None
            ),
            "strong_pairs": pairs,
            "strong_with_delay_count": len(delay_pairs),
            "strong_with_delay_pairs": delay_pairs,
        }
    pairwise: dict[str, dict[str, Any]] = {}
    for ep in endpoints:
        pairwise[ep] = {
            "refined_ranked_robust_vs_original_ranked": _paired_for_endpoint(
                records, selected_map_all,
                "original_ranked", "refined_ranked_robust", ep,
            ),
            "refined_ranked_bin_vs_original_ranked": _paired_for_endpoint(
                records, selected_map_all,
                "original_ranked", "refined_ranked_bin", ep,
            ),
            "refined_ranked_interval_vs_original_ranked": _paired_for_endpoint(
                records, selected_map_all,
                "original_ranked", "refined_ranked_interval", ep,
            ),
            "refined_first_fit_vs_original_first_fit": _paired_for_endpoint(
                records, selected_map_all,
                "original_first_fit", "refined_first_fit", ep,
            ),
        }
    all_candidates = [
        c for r in issued_records for c in r["candidates"]
    ]
    candidate_tiers = {
        "total": len(all_candidates),
        "transport_pass": sum(
            1 for c in all_candidates if c["transport_pass"]
        ),
        "specificity_bin_pass": sum(
            1 for c in all_candidates if c["specificity_pass"]
        ),
        "specificity_interval_pass": sum(
            1 for c in all_candidates
            if c["specificity_interval_pass"]
        ),
        "specificity_both_pass": sum(
            1 for c in all_candidates
            if c["specificity_pass"]
            and c["specificity_interval_pass"]
        ),
        "minimal": sum(1 for c in all_candidates if c["minimal"]),
        "seam_pass": sum(
            1 for c in all_candidates if c["seam_pass"]
        ),
        "noise_stable": sum(
            1 for c in all_candidates if c["noise_stable"]
        ),
        "strong_except_delay_bin": sum(
            1 for c in all_candidates if c["strong_except_delay"]
        ),
        "strong_except_delay_interval": sum(
            1 for c in all_candidates
            if c["strong_except_delay_interval"]
        ),
        "strong_except_delay_robust": sum(
            1 for c in all_candidates
            if c["strong_except_delay_robust"]
        ),
        "strong_with_delay_bin": sum(
            1 for c in all_candidates if c["strong_with_delay"]
        ),
        "strong_with_delay_robust": sum(
            1 for c in all_candidates
            if c["strong_with_delay_robust"]
        ),
    }
    baseline_oracle_bin = [
        r for r in issued_records
        if r.get("baseline_all175_oracle_except_delay")
    ]
    baseline_oracle_delay = [
        r for r in issued_records
        if r.get("baseline_all175_oracle_with_delay")
    ]
    report = {
        "status": "complete_exploratory_external",
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "raw_shape": d["raw_shape"],
        "class_counts": d["class_counts"],
        "seeds": list(seeds),
        "n_pairs": len(records),
        "n_issued_baseline": len(issued_records),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "original_masks_reproduce_baseline_bin_gates": (
                original_reproduces
            ),
        },
        "primary_endpoint": {
            "selector": "refined_ranked_robust",
            "baseline_selector": "original_ranked",
            "strong_definition": "strong_robust (both specificity controls)",
            "comparison": pairwise["robust"][
                "refined_ranked_robust_vs_original_ranked"
            ],
        },
        "selections_by_endpoint": summaries,
        "oracles_by_endpoint": oracles,
        "paired_by_endpoint": pairwise,
        "baseline_all175_oracles": {
            "bin_except_delay_count": len(baseline_oracle_bin),
            "bin_except_delay_rate_all": (
                len(baseline_oracle_bin) / len(records)
            ),
            "bin_except_delay_pairs": [
                [int(r["seed"]), int(r["validation_position"])]
                for r in baseline_oracle_bin
            ],
            "bin_with_delay_count": len(baseline_oracle_delay),
        },
        "candidate_tiers_local": candidate_tiers,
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
        default=Path("artifacts/card_boundary_external_osuleaf_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--dataset", type=str, default=DATASET)
    p.add_argument("--aeon-name", type=str, default=AEON_NAME)
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS),
    )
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
        "raw_shape": r["raw_shape"],
        "class_counts": r["class_counts"],
        "n_pairs": r["n_pairs"],
        "n_issued": r["n_issued_baseline"],
        "primary_endpoint": r["primary_endpoint"],
        "selections_by_endpoint": {
            ep: {
                sel: {
                    "issued": v["n_issued"],
                    "strong_ex": v["strong_except_delay_count"],
                    "strong_delay": v["strong_with_delay_count"],
                }
                for sel, v in vals.items()
            }
            for ep, vals in r["selections_by_endpoint"].items()
        },
        "oracles_by_endpoint": {
            ep: {
                "strong_ex": v["strong_except_delay_count"],
                "strong_delay": v["strong_with_delay_count"],
            }
            for ep, v in r["oracles_by_endpoint"].items()
        },
        "candidate_tiers_local": r["candidate_tiers_local"],
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
