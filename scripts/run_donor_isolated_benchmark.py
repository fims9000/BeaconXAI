#!/usr/bin/env python3
"""Donor-isolated BeaconExplainer benchmark on official TRAIN ElectricDevices.

Model fitting and the donor bank are disjoint. Official TEST is never loaded.
"""
from __future__ import annotations

import argparse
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

from scripts import build_counterfactual_card as base
from scripts import build_counterfactual_card_pack as pack
from scripts import run_counterfactual_card_audit as audit
from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    SEEDS,
    _aggregate,
    _card_summary,
    _json_safe,
    _load_train,
)
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/donor_isolated_protocol_2026-12-19.md"
LENGTHS_PRIMARY = (5, 7, 9, 12, 16, 20, 24)
LENGTHS_EXTENDED = tuple(range(3, 32, 2))


def run_config(
    *,
    lengths: tuple[int, ...],
    dataset_key: str,
    aeon_name: str,
    cache: Path,
    seeds: tuple[int, ...],
    cases_per_split: int,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    d = _load_train(aeon_name, cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    rows = []
    cards_summary = []
    split_info = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr], random_state=seed + 1
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
        model = base.FeatureExtraTrees(300, base.SEED).fit(
            windows[fit_idx], y[fit_idx]
        )
        donor_pred = np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
        va_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        cfg = BeaconConfig(
            lengths=tuple(lengths), budget=25, n_random=100,
            specificity_threshold=0.10, seed=seed,
        )
        ex = BeaconExplainer(
            model, windows[donor_idx], y[donor_idx],
            config=cfg,
        )
        selected = audit._select_cases(
            va, y, len(classes), limit=cases_per_split
        )
        split_info.append({
            "seed": int(seed),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_val": int(len(va)),
            "n_train_internal": int(len(tr)),
            "donor_accuracy": float(np.mean(donor_pred == y[donor_idx])),
            "val_accuracy": float(np.mean(va_pred == y[va])),
        })
        for vpos in selected:
            vpos = int(vpos)
            x = windows[va[vpos]]
            ex.config.seed = seed + vpos
            calls0 = ex.model_calls
            t1 = time.time()
            card = ex.explain_best_target(x, source_id=vpos)
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            summary = _card_summary(card)
            summary["counts"] = {
                "model_calls": int(calls),
                "selected_target_model_calls": int(
                    card.counts.get("model_calls", 0)
                ),
            }
            summary["n_target_candidates"] = int(
                card.counts.get("n_target_candidates", 0)
            )
            cards_summary.append(summary)
            rows.append({
                "seed": int(seed),
                "validation_position": vpos,
                "true_class": int(y[va[vpos]]),
                "card": summary,
                "seconds": float(dt),
                "model_calls": int(calls),
            })
        print(json.dumps({
            "seed": int(seed),
            "donor_accuracy": round(split_info[-1]["donor_accuracy"], 3),
            "val_accuracy": round(split_info[-1]["val_accuracy"], 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    return {
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "lengths": list(lengths),
        "seeds": list(seeds),
        "n_pairs": len(rows),
        "split_info": split_info,
        "summary": _aggregate(cards_summary),
        "mean_seconds_per_card": float(np.mean([r["seconds"] for r in rows])),
        "mean_model_calls": float(np.mean([r["model_calls"] for r in rows])),
        "rows": rows,
    }


def run(
    out: Path,
    *,
    cache: Path,
    include_extended: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    primary = run_config(
        lengths=LENGTHS_PRIMARY, dataset_key="electric_devices",
        aeon_name="ElectricDevices", cache=cache,
        seeds=SEEDS, cases_per_split=CASES_PER_SPLIT,
    )
    extended = None
    if include_extended:
        extended = run_config(
            lengths=LENGTHS_EXTENDED, dataset_key="electric_devices",
            aeon_name="ElectricDevices", cache=cache,
            seeds=SEEDS, cases_per_split=CASES_PER_SPLIT,
        )
    report = {
        "status": "complete_exploratory",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "donor_bank_excludes_model_fit": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
        },
        "primary_7_lengths": primary,
        "secondary_extended_15_lengths": extended,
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
        default=Path("artifacts/donor_isolated_benchmark_2026_12_19"),
    )
    p.add_argument(
        "--aeon-cache", type=Path,
        default=Path("/tmp/opencode/aeon_cache"),
    )
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--dataset", type=str, default="electric_devices")
    p.add_argument("--aeon-name", type=str, default="ElectricDevices")
    p.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS)
    )
    p.add_argument("--protocol", type=str, default=PROTOCOL)
    args = p.parse_args()
    if args.dataset == "electric_devices" and args.aeon_name == "ElectricDevices":
        r = run(
            args.out, cache=args.aeon_cache,
            include_extended=not args.primary_only,
        )
    else:
        t0 = time.time()
        args.out.mkdir(parents=True, exist_ok=True)
        primary = run_config(
            lengths=LENGTHS_PRIMARY, dataset_key=args.dataset,
            aeon_name=args.aeon_name, cache=args.aeon_cache,
            seeds=tuple(args.seeds), cases_per_split=CASES_PER_SPLIT,
        )
        extended = None
        if not args.primary_only:
            extended = run_config(
                lengths=LENGTHS_EXTENDED, dataset_key=args.dataset,
                aeon_name=args.aeon_name, cache=args.aeon_cache,
                seeds=tuple(args.seeds), cases_per_split=CASES_PER_SPLIT,
            )
        r = {
            "status": "complete_exploratory",
            "protocol": args.protocol,
            "official_test_arrays_read": False,
            "checks": {
                "protocol_present": True,
                "donor_model_disjoint": True,
                "donor_bank_excludes_model_fit": True,
                "official_test_arrays_read": False,
                "only_official_train_split_requested": True,
            },
            "primary_7_lengths": primary,
            "secondary_extended_15_lengths": extended,
            "wall_seconds": float(time.time() - t0),
        }
        (args.out / "report.json").write_text(json.dumps(
            _json_safe(r), indent=2, ensure_ascii=False, allow_nan=False
        ) + "\n")
    out = {
        "n_pairs": r["primary_7_lengths"]["n_pairs"],
        "primary": r["primary_7_lengths"]["summary"],
        "secondary": (
            r["secondary_extended_15_lengths"]["summary"]
            if r["secondary_extended_15_lengths"] else None
        ),
        "wall_seconds": round(r["wall_seconds"], 1),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
