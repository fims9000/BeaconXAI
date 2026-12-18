#!/usr/bin/env python3
"""ElectricDevices ablation: coalesce adjacent selected bins before splicing."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.transition_card import train_adjacent_q99
from beaconxai.verified_counterfactual import splice as original_splice
from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_card_audit_ablation as ab
from scripts import run_card_design_ablation as design
from scripts import run_counterfactual_card_audit as audit

PROTOCOL = "artifacts/card_coalesce_ablation_protocol_2026-12-18.md"
DATASET = "electric_devices"
SEEDS = (20261219, 20261220, 20261221, 20261222, 20261223)
CASES_PER_SPLIT = 12
REFERENCE_REPORT = Path(
    "artifacts/card_audit_ablation_2026_12_18/report.json"
)
VARIANTS = (
    {"name": "baseline_b10_m3_t2", "coalesce": False, "taper": 2},
    {"name": "coalesced_b10_m3_t2", "coalesce": True, "taper": 2},
    {"name": "coalesced_b10_m3_t4", "coalesce": True, "taper": 4},
)


def _coalesce_splice(
    x: np.ndarray,
    donor: np.ndarray,
    components,
    selected,
    taper: int = 2,
) -> np.ndarray:
    merged: list[Any] = []
    for idx in sorted(selected):
        c = components[idx]
        if (
            merged
            and merged[-1].t1 == int(c.t0)
            and merged[-1].c0 == int(c.c0)
            and merged[-1].c1 == int(c.c1)
        ):
            merged[-1] = SimpleNamespace(
                t0=merged[-1].t0, t1=int(c.t1),
                c0=int(c.c0), c1=int(c.c1),
            )
        else:
            merged.append(SimpleNamespace(
                t0=int(c.t0), t1=int(c.t1),
                c0=int(c.c0), c1=int(c.c1),
            ))
    return original_splice(
        x, donor, merged, list(range(len(merged))), taper=taper
    )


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
    components,
    masks: list[tuple[int, ...]],
) -> dict[str, Any]:
    old_ab_splice = ab.splice
    old_base_splice = base.splice
    old_ab_taper = ab.TAPER
    old_base_taper = base.TAPER
    if variant["coalesce"]:
        ab.splice = _coalesce_splice
        base.splice = _coalesce_splice
    ab.TAPER = int(variant["taper"])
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
        ab.splice = old_ab_splice
        base.splice = old_base_splice
        ab.TAPER = old_ab_taper
        base.TAPER = old_base_taper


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
    d = pack._load_dataset(DATASET, Path(cache))
    windows, y = d["windows"], d["y"]
    classes = d["classes"]
    components = make_components(
        windows.shape[1:], 10, group_mode="all_channels"
    )
    masks = design._masks_for(10, 3)
    records_by: dict[str, list[dict[str, Any]]] = {
        v["name"]: [] for v in VARIANTS
    }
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
                    components=components, masks=masks,
                )
                records_by[variant["name"]].append(rec)
        print(json.dumps({
            "seed": seed, "elapsed": round(time.time() - t0, 1)
        }), flush=True)

    base_records = records_by[VARIANTS[0]["name"]]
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
        if r.get("issued") and (
            r["first_fit"]["mask_bins"] != ref_r["first_fit"]["mask_bins"]
            or r["ranked"]["mask_bins"] != ref_r["ranked"]["mask_bins"]
            or bool(r["first_fit"]["strong_except_delay"])
            != bool(ref_r["first_fit"]["strong_except_delay"])
        ):
            base_reproduces = False
            break
    if not base_reproduces:
        raise RuntimeError("baseline variant does not reproduce reference")

    variants_summary = {}
    for variant in VARIANTS:
        name = variant["name"]
        recs = records_by[name]
        s = design._summarize(recs)
        s["variant"] = {
            **variant,
            "time_bins": 10,
            "max_bins": 3,
            "n_masks": len(masks),
        }
        s["paired_vs_baseline"] = design._paired_metrics(
            base_records, recs
        )
        variants_summary[name] = s
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": False,
        "dataset": DATASET,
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
        default=Path("artifacts/card_coalesce_ablation_2026_12_18"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    print(json.dumps({
        "checks": r["checks"],
        "wall_seconds": round(r["wall_seconds"], 1),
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
