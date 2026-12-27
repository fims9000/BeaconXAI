#!/usr/bin/env python3
"""Development architecture iteration: reserve-panel donor ladder.

TRAIN/validation-only; NOT confirmatory.  Reuses the exact frozen model, splits,
val sampling, card config, fixed policy and guarded TRAIN-only loader from
artifacts/dev_bench_2026_12_26/run_dev_bench.py.  The ONLY changed mechanism is
the pooled transport donor panel: far/reserve target-donor pool positions
10..17 instead of nearest eligible positions 2..9 (see reserve_panel_wrapper.py).

No official TEST arrays are requested or read; the guarded loader rejects any
split other than "train".  No edits outside this artifact directory.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV_BENCH = HERE.parent / "dev_bench_2026_12_26"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEV_BENCH))
sys.path.insert(0, str(HERE))

from beaconxai.explainer import BeaconConfig  # noqa: E402
from run_dev_bench import (  # noqa: E402
    CARD_CONFIG_KW,
    CASE_SEED,
    FIT_FRACTION,
    SPLIT_SEED_FIT,
    SPLIT_SEED_DONOR,
    VAL_SAMPLE_SEED,
    DONOR_FRACTION,
    VAL_FRACTION,
    VAL_CAP,
    MODEL_NAME,
    MIN_DONOR_PER_CLASS,
    REF_GATE,
    SCREENED_ROWS,
    guarded_load_classification,
    load_official_train,
    stratified_split,
    sample_val,
    make_model,
    mixed_b25_lengths,
    summarize_dataset,
    aggregate_datasets,
    sha256,
    write_json,
    _json_safe,
)
from reserve_panel_wrapper import (  # noqa: E402
    GATE_VERSION,
    RESERVE_PANEL_START,
    ReservePanelDonorShortage,
    ReservePanelTransportExplainer,
)

CACHE_DEFAULT = Path("/tmp/opencode/dev_bench_cache")
DATASETS = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]


def _expect_baseline_case_match(new_cases, base_cases, name: str) -> dict:
    base_by = {int(c["case_index"]): c for c in base_cases}
    mismatches = []
    if len(new_cases) != len(base_cases):
        mismatches.append(f"n_cases {len(new_cases)}!={len(base_cases)}")
    for c in new_cases:
        ci = int(c["case_index"])
        b = base_by.get(ci)
        if b is None:
            mismatches.append(f"case {ci} missing in baseline")
            continue
        for key in ("val_index", "y", "pred", "target"):
            if int(c[key]) != int(b[key]):
                mismatches.append(f"case {ci} {key}")
        for key in ("margin_before",):
            if abs(float(c[key]) - float(b[key])) > 1e-12:
                mismatches.append(f"case {ci} {key}")
        for p, q in zip(c["probs_before"], b["probs_before"]):
            if abs(float(p) - float(q)) > 1e-12:
                mismatches.append(f"case {ci} probs_before")
                break
    return {
        "dataset": name,
        "n_cases": len(new_cases),
        "matched": not mismatches,
        "mismatches": mismatches[:10],
    }


def run_cases_reserve(
    model: Any,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    val_X: np.ndarray,
    val_meta: list[dict[str, Any]],
    lengths: tuple[int, ...],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cfg = BeaconConfig(**CARD_CONFIG_KW, lengths=lengths, seed=CASE_SEED)
    ex = ReservePanelTransportExplainer(
        model, donor_X, donor_y, donor_records=donor_records, config=cfg,
        reserve_panel_start=RESERVE_PANEL_START,
    )
    results: list[dict[str, Any]] = []
    shortage_counts = {
        "pooled_donor_shortage": 0,
        "reserve_panel_donor_shortage": 0,
    }
    t0 = time.time()
    for ci in range(len(val_meta)):
        meta = val_meta[ci]
        if int(meta["case_index"]) != ci:
            raise RuntimeError("val case_index alignment failure")
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        order = [
            int(c) for c in np.argsort(-probs, kind="stable")
            if int(c) != pred
        ]
        if not order:
            raise RuntimeError("no alternative target class")
        target = int(order[0])
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        ex.config.seed = int(CASE_SEED + ci)
        calls0 = ex.model_calls
        t_case = time.time()
        try:
            card = ex.explain(x, target=target, source_id=ci)
        except ReservePanelDonorShortage as exc:
            shortage_counts["reserve_panel_donor_shortage"] += 1
            results.append(_shortage_row(
                ci, meta, y=int(meta["y"]), pred=pred, target=target,
                probs=probs, margin=margin, reason="reserve_panel_donor_shortage",
                ex=ex, calls0=calls0, t_case=t_case, msg=str(exc),
            ))
            continue
        except RuntimeError as exc:
            msg = str(exc)
            if ("eligible held-out donors" in msg
                    or "pooled held-out donors" in msg):
                shortage_counts["pooled_donor_shortage"] += 1
                results.append(_shortage_row(
                    ci, meta, y=int(meta["y"]), pred=pred, target=target,
                    probs=probs, margin=margin, reason="pooled_donor_shortage",
                    ex=ex, calls0=calls0, t_case=t_case, msg=msg,
                ))
                continue
            raise
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv),
            {},
        )
        tp = bool(cand.get("transport_pass", False))
        if bool(gates.get("transport_pass", False)) != tp:
            raise RuntimeError(f"gate/candidate transport mismatch at case {ci}")
        if cd.get("candidates"):
            if cand.get("pooled_transport_gate_version") != GATE_VERSION:
                raise RuntimeError(f"unexpected gate version at case {ci}")
        elif bool(cd.get("issued")) or tp:
            raise RuntimeError(
                f"issued/transport without audited candidates at case {ci}"
            )
        spec = bool(gates.get("specificity_calibrated", False))
        issued = bool(cd.get("issued"))
        l3 = bool(issued and tp and spec)
        minimal = bool(gates.get("minimal", False))
        seam = bool(gates.get("seam_pass", False))
        noise = bool(gates.get("noise_stable", False))
        delay = bool(gates.get("delay_pass_unchanged", False))
        l4 = bool(l3 and minimal and seam and noise)
        l5 = bool(l4 and delay)
        donor_recs = [int(v) for v in cand.get("pooled_heldout_donor_records", [])]
        donor_idx = [int(v) for v in cand.get("pooled_heldout_donor_indices", [])]
        panel_pos = [int(v) for v in cand.get("pooled_heldout_panel_positions", [])]
        results.append({
            "case_index": ci,
            "val_index": int(meta["val_index"]),
            "y": int(meta["y"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_before": margin,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_records": donor_recs,
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
            "pooled_heldout_donor_indices": donor_idx,
            "pooled_heldout_panel_positions": panel_pos,
            "pooled_donor_shortage": False,
            "reserve_panel_shortage": False,
            "working_donor_indices": [
                int(v) for v in cd.get("working_donor_indices", [])
            ],
            "heldout_donor_indices": [
                int(v) for v in cd.get("heldout_donor_indices", [])
            ],
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "model_calls": int(cd.get("counts", {}).get(
                "model_calls", ex.model_calls - calls0)),
            "seconds": round(time.time() - t_case, 3),
        })
    return results, shortage_counts


def _shortage_row(
    ci, meta, *, y, pred, target, probs, margin, reason, ex, calls0, t_case,
    msg,
) -> dict[str, Any]:
    return {
        "case_index": ci,
        "val_index": int(meta["val_index"]),
        "y": int(y),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "margin_before": float(margin),
        "issued": False,
        "transport_pass": False,
        "specificity_calibrated": False,
        "flip_count": None,
        "flip_rate": None,
        "pooled_donor_records": [],
        "n_distinct_pooled_donor_records": 0,
        "pooled_heldout_donor_indices": [],
        "pooled_heldout_panel_positions": [],
        "pooled_donor_shortage": (reason == "pooled_donor_shortage"),
        "reserve_panel_shortage": (reason == "reserve_panel_donor_shortage"),
        "working_donor_indices": [],
        "heldout_donor_indices": [],
        "L3plus_pool": False,
        "L4plus_pool": False,
        "L5plus_pool": False,
        "level": 0,
        "failure_reason": reason,
        "shortage_message": msg,
        "gates": {},
        "intervals": [],
        "mask_length": 0,
        "model_calls": int(ex.model_calls - calls0),
        "seconds": round(time.time() - t_case, 3),
    }


def main() -> int:
    cache = Path(CACHE_DEFAULT)
    cache.mkdir(parents=True, exist_ok=True)
    base_report = json.loads(
        (DEV_BENCH / "report.json").read_text(encoding="utf-8")
    )
    base_by_name = {d["dataset"]: d for d in base_report["datasets"]}

    guard_selftest = {"test_split_rejected": False}
    try:
        guarded_load_classification("__never_loaded__", cache, split="test")
    except RuntimeError as exc:
        guard_selftest = {"test_split_rejected": True, "message": str(exc)}

    rows_by_name = {r[0]: r for r in SCREENED_ROWS}
    print(
        f"[arch_reserve] model={MODEL_NAME} datasets={len(DATASETS)} "
        f"gate={GATE_VERSION} panel=pool[10:18]",
        flush=True,
    )

    t_all = time.time()
    datasets = []
    baseline_matches = []
    for i, name in enumerate(DATASETS, 1):
        print(f"[arch_reserve] ({i}/{len(DATASETS)}) {name} ...", flush=True)
        t0 = time.time()
        try:
            d = load_official_train(name, cache)
            X, y, classes = d["X"], d["y"], d["classes"]
            T, n_classes = d["T"], len(classes)
            fit_idx, donor_idx, val_idx = stratified_split(y)
            donor_counts = np.bincount(y[donor_idx], minlength=n_classes)
            if int(donor_counts.min()) < MIN_DONOR_PER_CLASS:
                raise RuntimeError(
                    f"donor per-class support below {MIN_DONOR_PER_CLASS}: "
                    f"{donor_counts.tolist()}"
                )
            val_sample_idx = sample_val(val_idx, y)
            fit_X, fit_y = X[fit_idx], y[fit_idx]
            donor_X, donor_y = X[donor_idx], y[donor_idx]
            val_X, val_y = X[val_idx], y[val_idx]
            eval_X = X[val_sample_idx]
            eval_y = y[val_sample_idx]
            donor_records = list(range(len(donor_y)))
            t_model = time.time()
            model = make_model(MODEL_NAME, fit_X, fit_y)
            model_fit_s = time.time() - t_model
            val_pred_all = np.argmax(model.predict_proba(val_X), axis=1)
            val_acc_all = float(np.mean(val_pred_all == val_y))
            eval_pred = np.argmax(model.predict_proba(eval_X), axis=1)
            eval_acc = float(np.mean(eval_pred == eval_y))
            donor_acc = float(np.mean(
                np.argmax(model.predict_proba(donor_X), axis=1) == donor_y
            ))
            lengths = mixed_b25_lengths(T)
            val_meta = [
                {
                    "case_index": ci,
                    "val_index": int(val_sample_idx[ci]),
                    "y": int(eval_y[ci]),
                }
                for ci in range(len(val_sample_idx))
            ]
            t_cards = time.time()
            results, shortage_counts = run_cases_reserve(
                model, donor_X, donor_y, donor_records, eval_X, val_meta,
                lengths,
            )
            cards_s = time.time() - t_cards
            summary = summarize_dataset(
                results, eval_y, n_classes, val_acc_all=val_acc_all
            )
            summary["pooled_donor_shortage_cases"] = int(
                shortage_counts["pooled_donor_shortage"]
            )
            summary["reserve_panel_donor_shortage_cases"] = int(
                shortage_counts["reserve_panel_donor_shortage"]
            )
            rec = {
                "status": "ok",
                "dataset": name,
                "aeon_name": name,
                "family_type": rows_by_name[name][1],
                "T": T,
                "C": 1,
                "K": n_classes,
                "classes": classes,
                "n_train_official": d["n_train_official"],
                "class_counts_official_train": np.bincount(
                    y, minlength=n_classes
                ).tolist(),
                "split": {
                    "level": "window-level stratified (no record IDs available)",
                    "fit_fraction": FIT_FRACTION,
                    "donor_fraction": DONOR_FRACTION,
                    "val_fraction": VAL_FRACTION,
                    "fit_n": int(len(fit_idx)),
                    "donor_n": int(len(donor_idx)),
                    "val_n": int(len(val_idx)),
                    "class_counts_fit": np.bincount(
                        y[fit_idx], minlength=n_classes
                    ).tolist(),
                    "class_counts_donor": np.bincount(
                        y[donor_idx], minlength=n_classes
                    ).tolist(),
                    "class_counts_val": np.bincount(
                        y[val_idx], minlength=n_classes
                    ).tolist(),
                    "val_eval_sample_n": int(len(val_sample_idx)),
                    "val_eval_sample_cap": VAL_CAP,
                    "seeds": {
                        "fit": SPLIT_SEED_FIT,
                        "donor": SPLIT_SEED_DONOR,
                        "val_sample": VAL_SAMPLE_SEED,
                        "case_base": CASE_SEED,
                    },
                },
                "donor_records": (
                    "window-level unique donor index (no record IDs in aeon/UCR "
                    "dataset; >=2 distinct donor-record check vestigial)"
                ),
                "model": MODEL_NAME,
                "card_config": {
                    "lengths": list(lengths),
                    "gate_version": GATE_VERSION,
                    "base_gate_version": "pooled_transport_m8_k4_v2",
                    "pooled_transport_m": 8,
                    "pooled_transport_k": 4,
                    "pooled_transport_panel": "reserve pool[10:18]",
                    "pooled_transport_panel_positions": list(range(10, 18)),
                    **CARD_CONFIG_KW,
                    "target_rule": "gate-blind second-most-probable class",
                    "config_name": "mixed_b25",
                },
                "model_fit_seconds": round(model_fit_s, 3),
                "val_accuracy_full_split": val_acc_all,
                "val_accuracy_eval_sample": eval_acc,
                "donor_accuracy": donor_acc,
                "summary": summary,
                "cards_seconds": round(cards_s, 3),
                "total_seconds": round(time.time() - t0, 3),
                "cases": results,
            }
            # Same model/splits verification against baseline artifact.
            b = base_by_name[name]
            match = _expect_baseline_case_match(
                results, b["cases"], name
            )
            split_ok = all(
                int(rec["split"][k]) == int(b["split"][k])
                for k in ("fit_n", "donor_n", "val_n", "val_eval_sample_n")
            )
            acc_ok = (
                abs(float(rec["val_accuracy_full_split"])
                    - float(b["val_accuracy_full_split"])) < 1e-12
                and abs(float(rec["val_accuracy_eval_sample"])
                        - float(b["val_accuracy_eval_sample"])) < 1e-12
            )
            lengths_ok = (
                rec["card_config"]["lengths"] == b["card_config"]["lengths"]
            )
            match.update({
                "split_match": bool(split_ok),
                "model_prediction_and_accuracy_match": bool(acc_ok),
                "card_lengths_match": bool(lengths_ok),
                "baseline_model": b["model"],
            })
            baseline_matches.append(match)
            if not (match["matched"] and split_ok and acc_ok and lengths_ok):
                raise RuntimeError(
                    f"{name}: model/split verification vs baseline failed: "
                    f"{match}"
                )
            datasets.append(rec)
            print(
                f"[arch_reserve] {name}: n={summary['n_eval']} "
                f"issued={summary['issued_count']} "
                f"L3+={summary['L3plus_pool_count']} "
                f"trans={summary['transport_issued_rate']:.3f} "
                f"spec={summary['specificity_issued_rate']:.3f} "
                f"policy={summary['policy_top25']['selected_hits_L3plus']}/"
                f"{summary['policy_top25']['K']} "
                f"res_short={summary['reserve_panel_donor_shortage_cases']} "
                f"pool_short={summary['pooled_donor_shortage_cases']} "
                f"sec={rec['total_seconds']:.1f}",
                flush=True,
            )
        except Exception as exc:
            rec = {
                "status": "error",
                "dataset": name,
                "model": MODEL_NAME,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "total_seconds": round(time.time() - t0, 3),
            }
            datasets.append(rec)
            print(
                f"[arch_reserve] {name}: ERROR {type(exc).__name__}: {exc}",
                flush=True,
            )

    # Determinism check: refit + fresh explainer on PowerCons, rerun all cases.
    det_check = {"dataset": "PowerCons", "performed": False, "passed": False}
    if any(d.get("dataset") == "PowerCons" and d.get("status") == "ok"
           for d in datasets):
        t_det = time.time()
        name = "PowerCons"
        d = load_official_train(name, cache)
        X, y, classes = d["X"], d["y"], d["classes"]
        fit_idx, donor_idx, val_idx = stratified_split(y)
        val_sample_idx = sample_val(val_idx, y)
        donor_records = list(range(len(y[donor_idx])))
        model2 = make_model(MODEL_NAME, X[fit_idx], y[fit_idx])
        val_meta2 = [
            {
                "case_index": ci,
                "val_index": int(val_sample_idx[ci]),
                "y": int(y[val_sample_idx[ci]]),
            }
            for ci in range(len(val_sample_idx))
        ]
        results2, _ = run_cases_reserve(
            model2, X[donor_idx], y[donor_idx], donor_records,
            X[val_sample_idx], val_meta2, mixed_b25_lengths(int(d["T"])),
        )
        first = next(dd for dd in datasets
                     if dd.get("dataset") == name and dd.get("status") == "ok")
        keys = (
            "issued", "transport_pass", "specificity_calibrated",
            "L3plus_pool", "L4plus_pool", "L5plus_pool", "flip_count",
            "flip_rate", "failure_reason", "intervals", "pred", "target",
            "pooled_heldout_donor_indices", "working_donor_indices",
            "heldout_donor_indices", "mask_length",
        )
        diffs = []
        for a, b in zip(first["cases"], results2):
            for k in keys:
                if a.get(k) != b.get(k):
                    diffs.append(f"case {a['case_index']} {k}")
        det_check = {
            "dataset": name,
            "performed": True,
            "n_cases": len(results2),
            "keys_compared": list(keys),
            "passed": not diffs,
            "n_diffs": len(diffs),
            "diffs": diffs[:10],
            "seconds": round(time.time() - t_det, 3),
        }
    print(
        f"[arch_reserve] determinism PowerCons passed="
        f"{det_check.get('passed')} diffs={det_check.get('n_diffs')}",
        flush=True,
    )

    # Baseline subset metrics for the same 6 datasets (read-only load).
    base_ds = [base_by_name[n] for n in DATASETS]
    base_agg = aggregate_datasets(base_ds)
    agg = aggregate_datasets(datasets)

    report = {
        "status": "DEVELOPMENT_BENCH_ARCH_ONLY_NOT_CONFIRMATORY",
        "created_date": "2026-12-26",
        "purpose": (
            "architecture iteration: reserve-panel (pool[10:18]) pooled "
            "transport donor ladder on 6-dataset subset"
        ),
        "official_test_arrays_read": False,
        "official_test_requested": False,
        "loader_guard": {
            "allowed_split": "train",
            "guard_selftest": guard_selftest,
            "test_files_may_exist_in_external_aeon_cache_as_download_side_effect": True,
        },
        "model": MODEL_NAME,
        "gate_version": GATE_VERSION,
        "base_gate_version": "pooled_transport_m8_k4_v2",
        "mechanism": {
            "change": "pooled transport donor panel pool positions 10..17",
            "baseline": "nearest eligible positions 2..9 (pool[2:10])",
            "panel_positions": list(range(10, 18)),
            "m": 8,
            "k": 4,
            "disjoint_from_working_donors": True,
            "min_distinct_donor_records": 2,
            "shortage_policy": (
                "no fallback; non-issued failure_reason="
                "reserve_panel_donor_shortage when pool positions 10..17 "
                "cannot be filled"
            ),
            "other_gates_changed": False,
        },
        "dataset_names": DATASETS,
        "config": {
            "split": {
                "fit_fraction": FIT_FRACTION,
                "donor_fraction": DONOR_FRACTION,
                "val_fraction": VAL_FRACTION,
            },
            "val_cap": VAL_CAP,
            "card_config": CARD_CONFIG_KW,
            "target_rule": "gate-blind second-most-probable",
            "reference_gate_thresholds_descriptive": REF_GATE,
            "donor_records_rule": "window-level unique donor index",
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
        },
        "cache": str(cache),
        "code_hashes": {
            "run_reserve_panel_py": sha256(HERE / "run_reserve_panel.py"),
            "reserve_panel_wrapper_py": sha256(
                HERE / "reserve_panel_wrapper.py"
            ),
            "baseline_run_dev_bench_py": sha256(
                DEV_BENCH / "run_dev_bench.py"
            ),
            "baseline_pool_transport_wrapper_py": sha256(
                DEV_BENCH / "pool_transport_wrapper.py"
            ),
            "explainer_py": sha256(ROOT / "beaconxai" / "explainer.py"),
        },
        "baseline_model_split_verification": baseline_matches,
        "determinism_check": det_check,
        "runtime_seconds": round(time.time() - t_all, 2),
        "datasets": datasets,
        "aggregate": agg,
        "baseline_subset_aggregate": base_agg,
    }
    write_json(HERE / "report.json", report)
    write_summary(report, base_by_name, agg, base_agg, baseline_matches,
                  det_check)
    print(f"[arch_reserve] DONE total={report['runtime_seconds']:.1f}s",
          flush=True)
    return 0


def _pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def write_summary(report, base_by_name, agg, base_agg, matches, det_check):
    lines = [
        "# Development architecture iteration: reserve-panel donor ladder",
        "",
        "**Status:** exploratory development bench only, **NOT confirmatory**;",
        "TRAIN/validation only, no official TEST arrays requested or read.",
        "",
        "- Subset: " + ", ".join(DATASETS),
        "- Model/splits/card config: identical to `dev_bench_2026_12_26`",
        "  (verified per dataset: same n, predictions, margins, accuracy, lengths).",
        "- Only change: pooled transport gate (m=8,k=4) held-out donors taken",
        "  from reserve target-donor pool positions 10..17 (`pool[10:18]`)",
        "  instead of nearest eligible positions 2..9; still disjoint from",
        "  working donors (0..1) and >=2 distinct records (window-level record",
        "  ids make the latter check vacuous, disclosed).",
        "- Shortage rule (fixed): no fallback; cases whose target pool cannot",
        "  fill positions 10..17 are non-issued with",
        "  `reserve_panel_donor_shortage`.",
        "- Gate version: `" + GATE_VERSION + "`",
        f"- Total runtime: {report['runtime_seconds']:.1f}s",
        f"- Determinism (PowerCons full rerun): passed={det_check.get('passed')}"
        f", diffs={det_check.get('n_diffs')}",
        "",
        "## Per-dataset: reserve panel vs baseline pooled-v2",
        "",
        "| Dataset | n | issued res (base) | L3+ res (base) | transport res (base) | spec res (base) | policy top25 res (base) | res_shortage | pool_shortage | ref gate res | policy pass res |",
        "|---|---:|---|---|---|---|---|---:|---:|---|---|",
    ]
    for rec in report["datasets"]:
        if rec.get("status") != "ok":
            lines.append(f"| {rec['dataset']} | ERROR | | | | | | | | | |")
            continue
        s = rec["summary"]
        b = base_by_name[rec["dataset"]]["summary"]
        lines.append(
            f"| {rec['dataset']} | {s['n_eval']} "
            f"| {s['issued_count']} ({b['issued_count']}) "
            f"| {s['L3plus_pool_count']} ({b['L3plus_pool_count']}) "
            f"| {_pct(s['transport_issued_rate'])} ({_pct(b['transport_issued_rate'])}) "
            f"| {_pct(s['specificity_issued_rate'])} ({_pct(b['specificity_issued_rate'])}) "
            f"| {s['policy_top25']['selected_hits_L3plus']}/{s['policy_top25']['K']} "
            f"({b['policy_top25']['selected_hits_L3plus']}/{b['policy_top25']['K']}) "
            f"| {s['reserve_panel_donor_shortage_cases']} "
            f"| {s['pooled_donor_shortage_cases']} "
            f"| {'PASS' if s['gate_reference_pass_descriptive'] else 'fail'} "
            f"| {'PASS' if s['policy_top25_pass'] else 'fail'} |"
        )
    m = agg["macro_dataset_mean_median"]
    bm = base_agg["macro_dataset_mean_median"]
    mi = agg["micro_pooled_cases"]
    bmi = base_agg["micro_pooled_cases"]
    lines += [
        "",
        "## Aggregate (6-dataset subset)",
        "",
        "| Metric | Reserve macro mean/median | Base macro mean/median | Reserve micro | Base micro |",
        "|---|---|---|---|---|",
        f"| val acc | {_pct(m['accuracy_eval_sample']['mean'])} / {_pct(m['accuracy_eval_sample']['median'])} | {_pct(bm['accuracy_eval_sample']['mean'])} / {_pct(bm['accuracy_eval_sample']['median'])} | {_pct(mi['accuracy_eval_sample'])} | {_pct(bmi['accuracy_eval_sample'])} |",
        f"| issued | {_pct(m['issued_fraction']['mean'])} / {_pct(m['issued_fraction']['median'])} | {_pct(bm['issued_fraction']['mean'])} / {_pct(bm['issued_fraction']['median'])} | {mi['issued_count']}/{mi['n_cases']} ({_pct(mi['issued_fraction'])}) | {bmi['issued_count']}/{bmi['n_cases']} ({_pct(bmi['issued_fraction'])}) |",
        f"| L3+^pool | {_pct(m['L3plus_pool_rate']['mean'])} / {_pct(m['L3plus_pool_rate']['median'])} | {_pct(bm['L3plus_pool_rate']['mean'])} / {_pct(bm['L3plus_pool_rate']['median'])} | {mi['L3plus_pool_count']}/{mi['n_cases']} ({_pct(mi['L3plus_pool_rate'])}) | {bmi['L3plus_pool_count']}/{bmi['n_cases']} ({_pct(bmi['L3plus_pool_rate'])}) |",
        f"| transport (issued) | {_pct(m['transport_issued_rate']['mean'])} / {_pct(m['transport_issued_rate']['median'])} | {_pct(bm['transport_issued_rate']['mean'])} / {_pct(bm['transport_issued_rate']['median'])} | {mi['transport_issued_count']}/{mi['issued_count']} ({_pct(mi['transport_issued_rate'])}) | {bmi['transport_issued_count']}/{bmi['issued_count']} ({_pct(bmi['transport_issued_rate'])}) |",
        f"| specificity (issued) | {_pct(m['specificity_issued_rate']['mean'])} / {_pct(m['specificity_issued_rate']['median'])} | {_pct(bm['specificity_issued_rate']['mean'])} / {_pct(bm['specificity_issued_rate']['median'])} | {mi['specificity_issued_count']}/{mi['issued_count']} ({_pct(mi['specificity_issued_rate'])}) | {bmi['specificity_issued_count']}/{bmi['issued_count']} ({_pct(bmi['specificity_issued_rate'])}) |",
        f"| policy top25 prec | {_pct(m['policy_top25_precision']['mean'])} / {_pct(m['policy_top25_precision']['median'])} | {_pct(bm['policy_top25_precision']['mean'])} / {_pct(bm['policy_top25_precision']['median'])} | {mi['policy_top25_hits']}/{mi['policy_top25_K']} ({_pct(mi['policy_top25_precision_hits_over_K'])}) | {bmi['policy_top25_hits']}/{bmi['policy_top25_K']} ({_pct(bmi['policy_top25_precision_hits_over_K'])}) |",
        "",
        "## Failure reasons (reserve, per dataset)",
        "",
    ]
    for rec in report["datasets"]:
        if rec.get("status") != "ok":
            continue
        lines.append(
            f"- {rec['dataset']}: {rec['summary']['failure_reasons']}"
        )
    lines += [
        "",
        "## Model/split verification vs baseline artifact",
        "",
    ]
    for mm in matches:
        lines.append(
            f"- {mm['dataset']}: matched={mm['matched']} "
            f"split={mm['split_match']} acc={mm['model_prediction_and_accuracy_match']} "
            f"lengths={mm['card_lengths_match']}"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- Development only; 6-dataset subset; no confirmatory claim, no TEST.",
        "- Reserve panel needs >=18 target-class donors; small-donor datasets",
        "  (SyntheticControl) incur reserve-panel donor shortages by design",
        "  (no fallback).",
        "- Donor records are window-level unique ids (no record IDs in aeon/UCR",
        "  data), so the >=2-distinct-record condition is vacuous.",
        "- The mechanism changes only the verification transport gate; working",
        "  search and card interval selection are unchanged, so intervals are",
        "  identical to baseline for non-shortage cases.",
        "",
        "## Artifact files",
        "",
        "- `report.json` — per-case/per-dataset results, config, verification.",
        "- `summary.md` — this report.",
        "- `reserve_panel_wrapper.py`, `run_reserve_panel.py`, `verify_reserve.py`",
        "- `run.log` — run log.",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
