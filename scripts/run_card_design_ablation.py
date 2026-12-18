#!/usr/bin/env python3
"""ElectricDevices mask-grid and boundary-smoothing ablation (TRAIN only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path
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

PROTOCOL = "artifacts/card_design_ablation_protocol_2026-12-18.md"
DATASET = "electric_devices"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
REFERENCE_REPORT = Path(
    "artifacts/card_audit_ablation_2026_12_18/report.json"
)

VARIANTS = (
    {"name": "baseline_b10_m3_t2", "time_bins": 10, "max_bins": 3, "taper": 2},
    {"name": "b10_m3_t4", "time_bins": 10, "max_bins": 3, "taper": 4},
    {"name": "b10_m3_t6", "time_bins": 10, "max_bins": 3, "taper": 6},
    {"name": "b12_m3_t2", "time_bins": 12, "max_bins": 3, "taper": 2},
    {"name": "b12_m4_t2", "time_bins": 12, "max_bins": 4, "taper": 2},
    {"name": "b12_m4_t4", "time_bins": 12, "max_bins": 4, "taper": 4},
)


def _masks_for(time_bins: int, max_bins: int) -> list[tuple[int, ...]]:
    masks: list[tuple[int, ...]] = []
    for k in range(1, max_bins + 1):
        masks.extend(combinations(range(time_bins), k))
    return masks


def _call_variant(
    *,
    variant: dict[str, Any],
    model,
    windows: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    train_candidates_by_class: dict[int, np.ndarray],
    train_std: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
    q99: np.ndarray,
    seed: int,
    vpos: int,
    pred: int,
    target: int,
    probs_base: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    components = make_components(
        windows.shape[1:], variant["time_bins"], group_mode="all_channels"
    )
    masks = _masks_for(variant["time_bins"], variant["max_bins"])
    old_ab_taper = ab.TAPER
    old_ab_bins = ab.TIME_BINS
    old_base_taper = base.TAPER
    ab.TAPER = int(variant["taper"])
    ab.TIME_BINS = int(variant["time_bins"])
    base.TAPER = int(variant["taper"])
    try:
        return ab._audit_all_candidates(
            model=model, windows=windows, y=y, tr=tr, va=va,
            components=components, masks=masks,
            train_candidates_by_class=train_candidates_by_class,
            train_std=train_std, train_min=train_min,
            train_max=train_max, q99=q99,
            seed=seed, validation_position=vpos,
            pred=pred, target=target, probs_base=probs_base,
            classes=classes,
            rng=np.random.default_rng(seed + 700 + vpos),
        )
    finally:
        ab.TAPER = old_ab_taper
        ab.TIME_BINS = old_ab_bins
        base.TAPER = old_base_taper


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    issued = [r for r in records if r.get("issued")]
    n_issued = len(issued)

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

    selections: dict[str, Any] = {
        "first_fit": ab._summary_for_selection(pick_records("first_fit")),
        "ranked": ab._summary_for_selection(pick_records("ranked")),
    }
    oracle_ex_pairs = [
        r for r in issued if r.get("oracle_except_delay")
    ]
    oracle_delay_pairs = [
        r for r in issued if r.get("oracle_with_delay")
    ]
    selections["oracle_except_delay"] = {
        "n_pairs": n,
        "n_issued": n_issued,
        "strong_except_delay_count": len(oracle_ex_pairs),
        "strong_except_delay_rate_all": (
            len(oracle_ex_pairs) / n if n else None
        ),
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
        c for r in issued for c in r.get("candidates", [])
    ]
    for sem in ("first_fit", "ranked"):
        selections[sem]["mean_model_calls_all"] = float(np.mean(
            [r.get("model_calls", 0) for r in records]
        ))
        selections[sem]["mean_model_calls_issued"] = (
            float(np.mean([r.get("model_calls", 0) for r in issued]))
            if issued else None
        )
    gate_oracle = {
        "any_transport": sum(
            1 for r in issued
            if any(c["transport_pass"] for c in r["candidates"])
        ),
        "any_specificity": sum(
            1 for r in issued
            if any(c["specificity_pass"] for c in r["candidates"])
        ),
        "any_minimal": sum(
            1 for r in issued
            if any(c["minimal"] for c in r["candidates"])
        ),
        "any_seam": sum(
            1 for r in issued
            if any(c["seam_pass"] for c in r["candidates"])
        ),
        "any_noise": sum(
            1 for r in issued
            if any(c["noise_stable"] for c in r["candidates"])
        ),
        "any_strong_except_delay": len(oracle_ex_pairs),
        "any_strong_with_delay": len(oracle_delay_pairs),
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
    return {
        "n_pairs": n,
        "n_issued": n_issued,
        "coverage": n_issued / n if n else None,
        "selections": selections,
        "candidate_analysis": candidate_analysis,
    }


def _paired_metrics(
    base_records: list[dict[str, Any]],
    var_records: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    base_by = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in base_records
    }
    var_by = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in var_records
    }
    keys = sorted(set(base_by) & set(var_by))
    fns = {
        "issued": lambda r: bool(r.get("issued")),
        "strong_first_fit": lambda r: (
            bool(r.get("issued"))
            and bool(r["first_fit"].get("strong_except_delay"))
        ),
        "strong_ranked": lambda r: (
            bool(r.get("issued"))
            and bool(r["ranked"].get("strong_except_delay"))
        ),
        "strong_oracle": lambda r: (
            bool(r.get("issued")) and bool(r.get("oracle_except_delay"))
        ),
        "strong_oracle_with_delay": lambda r: (
            bool(r.get("issued")) and bool(r.get("oracle_with_delay"))
        ),
    }
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {}
    for name, fn in fns.items():
        b = np.asarray([1.0 if fn(base_by[k]) else 0.0 for k in keys])
        v = np.asarray([1.0 if fn(var_by[k]) else 0.0 for k in keys])
        delta = float((v - b).mean() * 100.0)
        boot = np.empty(n_boot, dtype=float)
        for i in range(n_boot):
            idx = rng.integers(0, len(keys), size=len(keys))
            boot[i] = float((v[idx] - b[idx]).mean() * 100.0)
        result[name] = {
            "n_pairs": len(keys),
            "base_count": int(b.sum()),
            "variant_count": int(v.sum()),
            "gained": int(((v == 1) & (b == 0)).sum()),
            "lost": int(((v == 0) & (b == 1)).sum()),
            "delta_pp": delta,
            "ci95_low_pp": float(np.percentile(boot, 2.5)),
            "ci95_high_pp": float(np.percentile(boot, 97.5)),
        }
    return result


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
    reference = json.loads((ROOT / REFERENCE_REPORT).read_text())
    ref_records = reference["records"]
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    records_by: dict[str, list[dict[str, Any]]] = {
        v["name"]: [] for v in VARIANTS
    }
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
            for variant in VARIANTS:
                rec = _call_variant(
                    variant=variant, model=model, windows=windows, y=y,
                    tr=tr, va=va,
                    train_candidates_by_class=train_candidates,
                    train_std=train_std, train_min=train_min,
                    train_max=train_max, q99=q99,
                    seed=seed, vpos=int(vpos), pred=pred, target=target,
                    probs_base=probs, classes=classes,
                )
                records_by[variant["name"]].append(rec)
        print(json.dumps({
            "seed": seed,
            "elapsed": round(time.time() - t0, 1),
            "variants": {
                name: len(recs) for name, recs in records_by.items()
            },
        }, ensure_ascii=False), flush=True)

    # Baseline reproduction check against the committed ablation report.
    base_name = VARIANTS[0]["name"]
    base_records = records_by[base_name]
    ref_by = {
        (int(r["seed"]), int(r["validation_position"])): r
        for r in ref_records
    }
    base_reproduces = True
    for r in base_records:
        key = (int(r["seed"]), int(r["validation_position"]))
        ref_r = ref_by.get(key)
        if ref_r is None or bool(r.get("issued")) != bool(ref_r.get("issued")):
            base_reproduces = False
            break
        if r.get("issued"):
            for method in ("first_fit", "ranked"):
                if (
                    r[method]["mask_bins"] != ref_r[method]["mask_bins"]
                    or bool(r[method]["strong_except_delay"])
                    != bool(ref_r[method]["strong_except_delay"])
                ):
                    base_reproduces = False
                    break
            if not base_reproduces:
                break
    if not base_reproduces:
        raise RuntimeError("baseline variant does not reproduce reference")

    # Verify same pair keys across all variants.
    expected_keys = {
        (int(r["seed"]), int(r["validation_position"]))
        for r in base_records
    }
    same_pairs = all(
        {
            (int(r["seed"]), int(r["validation_position"]))
            for r in recs
        } == expected_keys
        for recs in records_by.values()
    )
    if not same_pairs:
        raise RuntimeError("pair keys differ across variants")

    variants_summary: dict[str, Any] = {}
    for variant in VARIANTS:
        name = variant["name"]
        recs = records_by[name]
        summary = _summarize(recs)
        masks = _masks_for(variant["time_bins"], variant["max_bins"])
        summary["variant"] = {
            **variant,
            "n_masks": len(masks),
            "max_mask_fraction": (
                variant["max_bins"] / variant["time_bins"]
            ),
        }
        summary["paired_vs_baseline"] = _paired_metrics(
            base_records, recs
        )
        variants_summary[name] = summary

    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
        "seeds": list(seeds),
        "cases_per_split": CASES_PER_SPLIT,
        "reference_report": str(REFERENCE_REPORT),
        "variants": list(VARIANTS),
        "variants_summary": variants_summary,
        "records": records_by,
        "wall_seconds": float(time.time() - t0),
        "checks": {
            "protocol_present": protocol_sha is not None,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "baseline_reproduces_reference": base_reproduces,
            "same_pairs_across_variants": same_pairs,
        },
    }
    (out / "report.json").write_text(json.dumps(
        ab._json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/card_design_ablation_2026_12_18"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "variants": r["variants"],
        "wall_seconds": round(r["wall_seconds"], 1),
        "checks": r["checks"],
        "summary": {
            name: {
                "issued": s["n_issued"],
                "first_fit": s["selections"]["first_fit"]["strong_except_delay_count"],
                "ranked": s["selections"]["ranked"]["strong_except_delay_count"],
                "oracle_ex": s["selections"]["oracle_except_delay"]["strong_except_delay_count"],
                "oracle_delay": s["selections"]["oracle_with_delay"]["strong_with_delay_count"],
                "candidates": s["candidate_analysis"]["total_flip_candidates"],
            }
            for name, s in r["variants_summary"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
