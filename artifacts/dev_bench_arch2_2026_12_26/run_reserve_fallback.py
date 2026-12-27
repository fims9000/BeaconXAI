#!/usr/bin/env python3
"""Development architecture iteration 2: reserve-panel ladder + fallback.

TRAIN/validation-only; NOT confirmatory.  Reuses the exact frozen model,
splits, val sampling, card config, fixed policy and guarded TRAIN-only loader
from artifacts/dev_bench_2026_12_26/run_dev_bench.py.  The ONLY changed
mechanism is the pooled transport donor panel:

  * Primary: far/reserve target-donor pool positions 10..17 (pool[10:18]).
  * Deterministic fallback: if the far panel yields <8 eligible donors
    (or <2 distinct donor records), use the ORIGINAL nearest-8 eligible
    target-donor rule (still raising pooled_donor_shortage if <8 eligible).
  * No adaptive m/k; no gate/specificity/card/model/split changes.

Evaluated on the full 13-dataset dev bench (TRAIN/val only).  No official
TEST arrays are requested or read; the guarded loader rejects any split
other than "train".  All outputs stay under this artifact directory.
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
ARCH1 = HERE.parent / "dev_bench_arch_2026_12_26"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEV_BENCH))
sys.path.insert(0, str(ARCH1))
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
    SELECTED,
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
from reserve_fallback_wrapper import (  # noqa: E402
    GATE_VERSION,
    RESERVE_PANEL_START,
    ReserveFallbackTransportExplainer,
)

CACHE_DEFAULT = Path("/tmp/opencode/dev_bench_cache")
DATASETS = list(SELECTED)
assert len(DATASETS) == 13, DATASETS
SUBSET6_FALLBACK = [
    "PhalangesOutlinesCorrect",
    "DistalPhalanxOutlineCorrect",
    "MiddlePhalanxOutlineCorrect",
    "FordA",
    "SyntheticControl",
    "PowerCons",
]

BASELINE_OUTCOME_KEYS = (
    "y",
    "val_index",
    "pred",
    "target",
    "issued",
    "transport_pass",
    "specificity_calibrated",
    "flip_count",
    "flip_rate",
    "failure_reason",
    "intervals",
    "mask_length",
    "level",
    "pooled_donor_records",
    "n_distinct_pooled_donor_records",
    "gates",
)

RESERVE_OUTCOME_KEYS = (
    "y",
    "val_index",
    "pred",
    "target",
    "issued",
    "transport_pass",
    "specificity_calibrated",
    "flip_count",
    "flip_rate",
    "failure_reason",
    "intervals",
    "mask_length",
    "level",
    "pooled_donor_records",
    "n_distinct_pooled_donor_records",
    "pooled_heldout_donor_indices",
    "pooled_heldout_panel_positions",
    "working_donor_indices",
    "heldout_donor_indices",
    "gates",
)


def _compare_case(
    a: dict[str, Any], b: dict[str, Any], keys: tuple[str, ...],
) -> list[str]:
    diffs = []
    for k in keys:
        av, bv = a.get(k), b.get(k)
        if isinstance(av, float) or isinstance(bv, float):
            try:
                if av is None or bv is None:
                    ok = av is bv
                else:
                    ok = abs(float(av) - float(bv)) <= 1e-12
            except (TypeError, ValueError):
                ok = av == bv
        else:
            ok = av == bv
        if not ok:
            diffs.append(f"case {a['case_index']} {k}: {av!r} != {bv!r}")
    return diffs


def _expect_baseline_case_match(
    new_cases: list[dict[str, Any]],
    base_cases: list[dict[str, Any]],
    name: str,
) -> dict[str, Any]:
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
        if abs(float(c["margin_before"]) - float(b["margin_before"])) > 1e-12:
            mismatches.append(f"case {ci} margin_before")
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


def _check_mechanism_invariants(
    name: str,
    cases: list[dict[str, Any]],
    base_cases: list[dict[str, Any]],
    reserve_cases: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    base_by = {int(c["case_index"]): c for c in base_cases}
    fallback_indices = sorted(
        int(c["case_index"]) for c in cases if c.get("reserve_panel_fallback")
    )
    fallback_baseline_diffs: list[str] = []
    for c in cases:
        if not c.get("reserve_panel_fallback"):
            continue
        b = base_by.get(int(c["case_index"]))
        if b is None:
            fallback_baseline_diffs.append(
                f"case {c['case_index']} missing baseline"
            )
        else:
            fallback_baseline_diffs += _compare_case(
                c, b, BASELINE_OUTCOME_KEYS
            )
    out: dict[str, Any] = {
        "dataset": name,
        "fallback_cases": len(fallback_indices),
        "fallback_case_indices": fallback_indices,
        "fallback_matches_baseline": not fallback_baseline_diffs,
        "fallback_baseline_diffs": fallback_baseline_diffs[:10],
        "reserve_only_comparison": None,
    }
    if reserve_cases is not None:
        res_by = {int(c["case_index"]): c for c in reserve_cases}
        res_shortage_idx = sorted(
            int(c["case_index"]) for c in reserve_cases
            if c.get("failure_reason") == "reserve_panel_donor_shortage"
        )
        non_fallback = [
            c for c in cases if not c.get("reserve_panel_fallback")
        ]
        reserve_diffs: list[str] = []
        for c in non_fallback:
            r = res_by.get(int(c["case_index"]))
            if r is None:
                reserve_diffs.append(
                    f"case {c['case_index']} missing reserve-only"
                )
                continue
            reserve_diffs += _compare_case(c, r, RESERVE_OUTCOME_KEYS)
        fallback_was_reserve_shortage = all(
            res_by[i].get("failure_reason")
            == "reserve_panel_donor_shortage"
            for i in fallback_indices
        )
        out["reserve_only_comparison"] = {
            "reserve_only_shortage_cases": len(res_shortage_idx),
            "reserve_only_shortage_indices": res_shortage_idx,
            "fallback_equals_reserve_shortage_set": (
                fallback_indices == res_shortage_idx
            ),
            "fallback_was_reserve_shortage": bool(
                fallback_was_reserve_shortage
            ),
            "non_fallback_cases_match_reserve_only": not reserve_diffs,
            "reserve_only_diffs": reserve_diffs[:10],
            "n_non_fallback_compared": len(non_fallback),
        }
    return out


def _run_cases_reserve_fallback(
    model: Any,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    val_X: np.ndarray,
    val_meta: list[dict[str, Any]],
    lengths: tuple[int, ...],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cfg = BeaconConfig(**CARD_CONFIG_KW, lengths=lengths, seed=CASE_SEED)
    ex = ReserveFallbackTransportExplainer(
        model, donor_X, donor_y, donor_records=donor_records, config=cfg,
        reserve_panel_start=RESERVE_PANEL_START,
    )
    results: list[dict[str, Any]] = []
    shortage_counts = {
        "pooled_donor_shortage": 0,
        "reserve_panel_donor_shortage": 0,
        "reserve_panel_fallback": 0,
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
        mode = str(cand.get("pooled_heldout_panel_mode", ""))
        fallback = bool(cand.get("pooled_heldout_fallback", False))
        reason_msg = cand.get("pooled_heldout_fallback_reason")
        expected_nearest = [
            int(v) for v in cand.get(
                "pooled_heldout_expected_nearest_panel_positions", []
            )
        ]
        target_pool_size = cand.get("pooled_heldout_target_pool_size")
        working_pos = [
            int(v) for v in cand.get("pooled_heldout_working_positions", [])
        ]
        if donor_idx:
            if mode not in ("reserve_10_17", "nearest_fallback"):
                raise RuntimeError(f"bad panel mode {mode!r} at case {ci}")
            if fallback != (mode == "nearest_fallback"):
                raise RuntimeError(f"fallback/mode mismatch at case {ci}")
            if fallback:
                if not reason_msg:
                    raise RuntimeError(f"fallback without reason at case {ci}")
                shortage_counts["reserve_panel_fallback"] += 1
        else:
            mode = "none"
            fallback = False
            reason_msg = None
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
            "pooled_heldout_panel_mode": mode,
            "reserve_panel_fallback": fallback,
            "reserve_panel_donor_shortage_reason": reason_msg,
            "pooled_heldout_expected_nearest_panel_positions": expected_nearest,
            "pooled_heldout_target_pool_size": target_pool_size,
            "pooled_heldout_working_positions": working_pos,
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
        "pooled_heldout_panel_mode": "pooled_shortage",
        "reserve_panel_fallback": False,
        "reserve_panel_donor_shortage_reason": None,
        "pooled_heldout_expected_nearest_panel_positions": [],
        "pooled_heldout_target_pool_size": None,
        "pooled_heldout_working_positions": [],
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


def _process_dataset(
    name: str,
    cache: Path,
    rows_by_name: dict[str, tuple],
    base_by_name: dict[str, dict[str, Any]],
    reserve_by_name: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t0 = time.time()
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
    results, shortage_counts = _run_cases_reserve_fallback(
        model, donor_X, donor_y, donor_records, eval_X, val_meta, lengths,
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
    summary["reserve_panel_fallback_cases"] = int(
        shortage_counts["reserve_panel_fallback"]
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
            "reserve_only_gate_version": (
                "pooled_transport_m8_k4_v2_reserve_panel_10_17"
            ),
            "pooled_transport_m": 8,
            "pooled_transport_k": 4,
            "pooled_transport_panel": (
                "reserve pool[10:18]; deterministic fallback to nearest "
                "eligible m=8 donors on <8 eligible or <2 records"
            ),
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
    match = _expect_baseline_case_match(results, b["cases"], name)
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
    if not (match["matched"] and split_ok and acc_ok and lengths_ok):
        raise RuntimeError(
            f"{name}: model/split verification vs baseline failed: {match}"
        )

    reserve_rec = reserve_by_name.get(name)
    inv = _check_mechanism_invariants(
        name, results, b["cases"],
        (reserve_rec["cases"] if reserve_rec is not None
         and reserve_rec.get("status") == "ok" else None),
    )
    if not inv["fallback_matches_baseline"]:
        raise RuntimeError(
            f"{name}: fallback cases differ from baseline: "
            f"{inv['fallback_baseline_diffs']}"
        )
    rc = inv.get("reserve_only_comparison")
    if rc is not None:
        if not (rc["fallback_equals_reserve_shortage_set"]
                and rc["fallback_was_reserve_shortage"]
                and rc["non_fallback_cases_match_reserve_only"]):
            raise RuntimeError(
                f"{name}: reserve-only invariant failed: {rc}"
            )
    rec["mechanism_invariants"] = inv
    return rec, match, inv


def _determinism_check(
    name: str,
    cache: Path,
    first_rec: dict[str, Any],
    rows_by_name: dict[str, tuple],
    base_by_name: dict[str, dict[str, Any]],
    reserve_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    t_det = time.time()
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
    results2, _ = _run_cases_reserve_fallback(
        model2, X[donor_idx], y[donor_idx], donor_records,
        X[val_sample_idx], val_meta2, mixed_b25_lengths(int(d["T"])),
    )
    keys = (
        "issued", "transport_pass", "specificity_calibrated",
        "L3plus_pool", "L4plus_pool", "L5plus_pool", "flip_count",
        "flip_rate", "failure_reason", "intervals", "pred", "target",
        "pooled_heldout_donor_indices", "pooled_heldout_panel_positions",
        "pooled_heldout_panel_mode", "pooled_heldout_fallback",
        "reserve_panel_fallback", "working_donor_indices",
        "heldout_donor_indices", "mask_length",
    )
    diffs = []
    for a, b in zip(first_rec["cases"], results2):
        for k in keys:
            if a.get(k) != b.get(k):
                diffs.append(f"case {a['case_index']} {k}")
    return {
        "dataset": name,
        "performed": True,
        "n_cases": len(results2),
        "keys_compared": list(keys),
        "passed": not diffs,
        "n_diffs": len(diffs),
        "diffs": diffs[:10],
        "seconds": round(time.time() - t_det, 3),
    }


def main() -> int:
    cache = Path(CACHE_DEFAULT)
    cache.mkdir(parents=True, exist_ok=True)
    base_report = json.loads(
        (DEV_BENCH / "report.json").read_text(encoding="utf-8")
    )
    base_by_name = {d["dataset"]: d for d in base_report["datasets"]}
    reserve_report = json.loads(
        (ARCH1 / "report.json").read_text(encoding="utf-8")
    )
    reserve_by_name = {
        d["dataset"]: d for d in reserve_report["datasets"]
    }

    guard_selftest = {"test_split_rejected": False}
    try:
        guarded_load_classification("__never_loaded__", cache, split="test")
    except RuntimeError as exc:
        guard_selftest = {"test_split_rejected": True, "message": str(exc)}

    rows_by_name = {r[0]: r for r in SCREENED_ROWS}
    print(
        f"[arch2] model={MODEL_NAME} datasets={len(DATASETS)} "
        f"gate={GATE_VERSION} panel=pool[10:18] fallback=nearest8",
        flush=True,
    )

    t_all = time.time()
    datasets = []
    baseline_matches = []
    for i, name in enumerate(DATASETS, 1):
        print(f"[arch2] ({i}/{len(DATASETS)}) {name} ...", flush=True)
        t0 = time.time()
        try:
            rec, match, inv = _process_dataset(
                name, cache, rows_by_name, base_by_name, reserve_by_name,
            )
            datasets.append(rec)
            baseline_matches.append(match)
            s = rec["summary"]
            print(
                f"[arch2] {name}: n={s['n_eval']} "
                f"issued={s['issued_count']} "
                f"L3+={s['L3plus_pool_count']} "
                f"trans={s['transport_issued_rate']:.3f} "
                f"spec={s['specificity_issued_rate']:.3f} "
                f"policy={s['policy_top25']['selected_hits_L3plus']}/"
                f"{s['policy_top25']['K']} "
                f"fallback={s['reserve_panel_fallback_cases']} "
                f"pool_short={s['pooled_donor_shortage_cases']} "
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
                f"[arch2] {name}: ERROR {type(exc).__name__}: {exc}",
                flush=True,
            )

    # Determinism checks: refit + fresh explainer, rerun all cases.
    # PowerCons (no fallback path) and SyntheticControl (heavy fallback path).
    det_checks = []
    for det_name in ("PowerCons", "SyntheticControl"):
        first = next(
            (dd for dd in datasets
             if dd.get("dataset") == det_name and dd.get("status") == "ok"),
            None,
        )
        if first is not None:
            dc = _determinism_check(
                det_name, cache, first, rows_by_name, base_by_name,
                reserve_by_name,
            )
        else:
            dc = {
                "dataset": det_name, "performed": False, "passed": False,
                "n_diffs": None, "diffs": [],
            }
        det_checks.append(dc)
        print(
            f"[arch2] determinism {det_name} passed={dc.get('passed')} "
            f"diffs={dc.get('n_diffs')}",
            flush=True,
        )
    det_check = next(
        (d for d in det_checks if d["dataset"] == "PowerCons"),
        det_checks[0],
    )

    ok_by_name = {
        d["dataset"]: d for d in datasets if d.get("status") == "ok"
    }
    base_ds_full = [base_by_name[n] for n in DATASETS]
    base_agg = aggregate_datasets(base_ds_full)
    agg = aggregate_datasets(datasets)
    subset6_present = all(n in ok_by_name and n in reserve_by_name
                          for n in SUBSET6_FALLBACK)
    if subset6_present:
        subset6 = {
            "datasets": SUBSET6_FALLBACK,
            "new_aggregate": aggregate_datasets(
                [ok_by_name[n] for n in SUBSET6_FALLBACK]
            ),
            "reserve_only_aggregate": aggregate_datasets(
                [reserve_by_name[n] for n in SUBSET6_FALLBACK]
            ),
            "baseline_aggregate": aggregate_datasets(
                [base_by_name[n] for n in SUBSET6_FALLBACK]
            ),
        }
    else:
        subset6 = None

    mechanism = {
        "change": (
            "pooled transport donor panel: reserve pool positions 10..17 "
            "with deterministic fallback to original nearest-8 eligible "
            "target donors"
        ),
        "baseline": "nearest eligible positions 2..9 (pool[2:10])",
        "panel_positions": list(range(10, 18)),
        "m": 8,
        "k": 4,
        "disjoint_from_working_donors": True,
        "min_distinct_donor_records": 2,
        "fallback_rule": (
            "if reserve panel (pool[10:18]) has <8 eligible donors or <2 "
            "distinct donor records, deterministically use the original "
            "nearest-8 eligible target-donor rule (select_pooled_heldout); "
            "if that still has <8 eligible donors, non-issued with "
            "failure_reason=pooled_donor_shortage"
        ),
        "adaptive_m_k": False,
        "other_gates_changed": False,
    }

    report = {
        "status": "DEVELOPMENT_BENCH_ARCH_ONLY_NOT_CONFIRMATORY",
        "created_date": "2026-12-26",
        "purpose": (
            "architecture iteration 2: reserve-panel (pool[10:18]) pooled "
            "transport donor ladder with deterministic nearest-8 fallback on "
            "the full 13-dataset dev bench (TRAIN/val only)"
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
        "reserve_only_gate_version": (
            "pooled_transport_m8_k4_v2_reserve_panel_10_17"
        ),
        "mechanism": mechanism,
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
            "run_reserve_fallback_py": sha256(
                HERE / "run_reserve_fallback.py"
            ),
            "reserve_fallback_wrapper_py": sha256(
                HERE / "reserve_fallback_wrapper.py"
            ),
            "reserve_panel_wrapper_py": sha256(
                ARCH1 / "reserve_panel_wrapper.py"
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
        "determinism_checks": det_checks,
        "runtime_seconds": round(time.time() - t_all, 2),
        "datasets": datasets,
        "aggregate": agg,
        "baseline_aggregate": base_agg,
        "subset6_comparison": subset6,
    }
    write_json(HERE / "report.json", report)
    write_summary(report, base_by_name, reserve_by_name, agg, base_agg,
                  subset6, baseline_matches, det_checks)
    print(f"[arch2] DONE total={report['runtime_seconds']:.1f}s", flush=True)
    return 0


def _pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.1f}%"


def _agg_rows(agg):
    m = agg["macro_dataset_mean_median"]
    mi = agg["micro_pooled_cases"]
    return m, mi


def write_summary(
    report, base_by_name, reserve_by_name, agg, base_agg, subset6,
    matches, det_checks,
):
    lines = [
        "# Development architecture iteration 2: reserve-panel + fallback",
        "",
        "**Status:** exploratory development bench only, **NOT confirmatory**;",
        "TRAIN/validation only, no official TEST arrays requested or read.",
        "",
        "- Datasets: full 13-dataset dev bench (`dev_bench_2026_12_26` list).",
        "- Model/splits/card config: identical to `dev_bench_2026_12_26`",
        "  (verified per dataset: same n, predictions, margins, accuracy, lengths).",
        "- Mechanism: pooled transport gate (m=8,k=4) held-out donors from",
        "  reserve target-donor pool positions 10..17 (`pool[10:18]`);",
        "  deterministic fallback to the original nearest-8 eligible rule",
        "  (`select_pooled_heldout`, effectively `pool[2:10]`) when the far",
        "  panel has <8 eligible donors or <2 distinct donor records.",
        "  No adaptive m/k; gates/specificity/card construction/model/splits",
        "  unchanged.",
        "- Gate version: `" + GATE_VERSION + "`",
        f"- Total runtime: {report['runtime_seconds']:.1f}s",
        "",
        "## Determinism",
        "",
    ]
    for dc in det_checks:
        lines.append(
            f"- {dc['dataset']}: performed={dc['performed']} "
            f"passed={dc['passed']} diffs={dc['n_diffs']} "
            f"n_cases={dc.get('n_cases')} seconds={dc.get('seconds')}"
        )
    lines += [
        "",
        "## Per-dataset: arch2 (fallback) vs baseline pooled-v2",
        "",
        "| Dataset | n | issued new (base) | L3+ new (base) | transport new (base) | spec new (base) | policy top25 new (base) | fallback | pool_short new (base) | ref gate | policy pass |",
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
            f"| {s['reserve_panel_fallback_cases']} "
            f"| {s['pooled_donor_shortage_cases']} ({b.get('pooled_donor_shortage_cases', 0)}) "
            f"| {'PASS' if s['gate_reference_pass_descriptive'] else 'fail'} "
            f"| {'PASS' if s['policy_top25_pass'] else 'fail'} |"
        )
    m, mi = _agg_rows(agg)
    bm, bmi = _agg_rows(base_agg)
    lines += [
        "",
        "## Aggregate: arch2 (13 datasets) vs baseline",
        "",
        "| Metric | Arch2 macro mean/median | Base macro mean/median | Arch2 micro | Base micro |",
        "|---|---|---|---|---|",
        f"| val acc | {_pct(m['accuracy_eval_sample']['mean'])} / {_pct(m['accuracy_eval_sample']['median'])} | {_pct(bm['accuracy_eval_sample']['mean'])} / {_pct(bm['accuracy_eval_sample']['median'])} | {_pct(mi['accuracy_eval_sample'])} | {_pct(bmi['accuracy_eval_sample'])} |",
        f"| issued | {_pct(m['issued_fraction']['mean'])} / {_pct(m['issued_fraction']['median'])} | {_pct(bm['issued_fraction']['mean'])} / {_pct(bm['issued_fraction']['median'])} | {mi['issued_count']}/{mi['n_cases']} ({_pct(mi['issued_fraction'])}) | {bmi['issued_count']}/{bmi['n_cases']} ({_pct(bmi['issued_fraction'])}) |",
        f"| L3+^pool | {_pct(m['L3plus_pool_rate']['mean'])} / {_pct(m['L3plus_pool_rate']['median'])} | {_pct(bm['L3plus_pool_rate']['mean'])} / {_pct(bm['L3plus_pool_rate']['median'])} | {mi['L3plus_pool_count']}/{mi['n_cases']} ({_pct(mi['L3plus_pool_rate'])}) | {bmi['L3plus_pool_count']}/{bmi['n_cases']} ({_pct(bmi['L3plus_pool_rate'])}) |",
        f"| transport (issued) | {_pct(m['transport_issued_rate']['mean'])} / {_pct(m['transport_issued_rate']['median'])} | {_pct(bm['transport_issued_rate']['mean'])} / {_pct(bm['transport_issued_rate']['median'])} | {mi['transport_issued_count']}/{mi['issued_count']} ({_pct(mi['transport_issued_rate'])}) | {bmi['transport_issued_count']}/{bmi['issued_count']} ({_pct(bmi['transport_issued_rate'])}) |",
        f"| specificity (issued) | {_pct(m['specificity_issued_rate']['mean'])} / {_pct(m['specificity_issued_rate']['median'])} | {_pct(bm['specificity_issued_rate']['mean'])} / {_pct(bm['specificity_issued_rate']['median'])} | {mi['specificity_issued_count']}/{mi['issued_count']} ({_pct(mi['specificity_issued_rate'])}) | {bmi['specificity_issued_count']}/{bmi['issued_count']} ({_pct(bmi['specificity_issued_rate'])}) |",
        f"| policy top25 prec | {_pct(m['policy_top25_precision']['mean'])} / {_pct(m['policy_top25_precision']['median'])} | {_pct(bm['policy_top25_precision']['mean'])} / {_pct(bm['policy_top25_precision']['median'])} | {mi['policy_top25_hits']}/{mi['policy_top25_K']} ({_pct(mi['policy_top25_precision_hits_over_K'])}) | {bmi['policy_top25_hits']}/{bmi['policy_top25_K']} ({_pct(bmi['policy_top25_precision_hits_over_K'])}) |",
        "",
        "## Aggregate: 6-dataset reserve-only subset (arch2 vs reserve-only vs baseline)",
        "",
    ]
    if subset6 is not None:
        sm, smi = _agg_rows(subset6["new_aggregate"])
        rm, rmi = _agg_rows(subset6["reserve_only_aggregate"])
        bsm, bsmi = _agg_rows(subset6["baseline_aggregate"])
        lines += [
            "| Metric | Arch2 fallback macro | Reserve-only macro | Baseline macro | Arch2 micro | Reserve-only micro | Baseline micro |",
            "|---|---|---|---|---|---|---|",
            f"| issued | {_pct(sm['issued_fraction']['mean'])} / {_pct(sm['issued_fraction']['median'])} | {_pct(rm['issued_fraction']['mean'])} / {_pct(rm['issued_fraction']['median'])} | {_pct(bsm['issued_fraction']['mean'])} / {_pct(bsm['issued_fraction']['median'])} | {smi['issued_count']}/{smi['n_cases']} ({_pct(smi['issued_fraction'])}) | {rmi['issued_count']}/{rmi['n_cases']} ({_pct(rmi['issued_fraction'])}) | {bsmi['issued_count']}/{bsmi['n_cases']} ({_pct(bsmi['issued_fraction'])}) |",
            f"| L3+^pool | {_pct(sm['L3plus_pool_rate']['mean'])} / {_pct(sm['L3plus_pool_rate']['median'])} | {_pct(rm['L3plus_pool_rate']['mean'])} / {_pct(rm['L3plus_pool_rate']['median'])} | {_pct(bsm['L3plus_pool_rate']['mean'])} / {_pct(bsm['L3plus_pool_rate']['median'])} | {smi['L3plus_pool_count']}/{smi['n_cases']} ({_pct(smi['L3plus_pool_rate'])}) | {rmi['L3plus_pool_count']}/{rmi['n_cases']} ({_pct(rmi['L3plus_pool_rate'])}) | {bsmi['L3plus_pool_count']}/{bsmi['n_cases']} ({_pct(bsmi['L3plus_pool_rate'])}) |",
            f"| transport (issued) | {_pct(sm['transport_issued_rate']['mean'])} / {_pct(sm['transport_issued_rate']['median'])} | {_pct(rm['transport_issued_rate']['mean'])} / {_pct(rm['transport_issued_rate']['median'])} | {_pct(bsm['transport_issued_rate']['mean'])} / {_pct(bsm['transport_issued_rate']['median'])} | {_pct(smi['transport_issued_rate'])} | {_pct(rmi['transport_issued_rate'])} | {_pct(bsmi['transport_issued_rate'])} |",
            f"| specificity (issued) | {_pct(sm['specificity_issued_rate']['mean'])} / {_pct(sm['specificity_issued_rate']['median'])} | {_pct(rm['specificity_issued_rate']['mean'])} / {_pct(rm['specificity_issued_rate']['median'])} | {_pct(bsm['specificity_issued_rate']['mean'])} / {_pct(bsm['specificity_issued_rate']['median'])} | {_pct(smi['specificity_issued_rate'])} | {_pct(rmi['specificity_issued_rate'])} | {_pct(bsmi['specificity_issued_rate'])} |",
            f"| policy top25 prec | {_pct(sm['policy_top25_precision']['mean'])} / {_pct(sm['policy_top25_precision']['median'])} | {_pct(rm['policy_top25_precision']['mean'])} / {_pct(rm['policy_top25_precision']['median'])} | {_pct(bsm['policy_top25_precision']['mean'])} / {_pct(bsm['policy_top25_precision']['median'])} | {smi['policy_top25_hits']}/{smi['policy_top25_K']} ({_pct(smi['policy_top25_precision_hits_over_K'])}) | {rmi['policy_top25_hits']}/{rmi['policy_top25_K']} ({_pct(rmi['policy_top25_precision_hits_over_K'])}) | {bsmi['policy_top25_hits']}/{bsmi['policy_top25_K']} ({_pct(bsmi['policy_top25_precision_hits_over_K'])}) |",
            "",
        ]
    lines += [
        "## Fallback audit",
        "",
        "| Dataset | fallback cases | fallback == baseline outcome | reserve-only shortage set == fallback set | non-fallback == reserve-only |",
        "|---|---:|---|---|---|",
    ]
    for rec in report["datasets"]:
        if rec.get("status") != "ok":
            continue
        inv = rec["mechanism_invariants"]
        rc = inv.get("reserve_only_comparison")
        if rc is None:
            ro1 = "n/a"
            ro2 = "n/a"
        else:
            ro1 = str(rc["fallback_equals_reserve_shortage_set"]
                      and rc["fallback_was_reserve_shortage"])
            ro2 = str(rc["non_fallback_cases_match_reserve_only"])
        lines.append(
            f"| {rec['dataset']} | {inv['fallback_cases']} "
            f"| {inv['fallback_matches_baseline']} | {ro1} | {ro2} |"
        )
    lines += [
        "",
        "## Failure reasons (arch2, per dataset)",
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
        "- Development only; 13-dataset dev bench; no confirmatory claim, no TEST.",
        "- Donor records are window-level unique ids (no record IDs in aeon/UCR",
        "  data), so the >=2-distinct-record condition is vacuous; the <2-record",
        "  fallback trigger is implemented but cannot fire under this record rule.",
        "- Fallback cases reproduce the baseline nearest-8 gate by construction;",
        "  they are not reserve-panel passes and are labelled",
        "  `pooled_heldout_panel_mode=nearest_fallback`.",
        "- The mechanism changes only the verification transport gate; working",
        "  search and card interval selection are unchanged, so intervals are",
        "  identical to baseline for non-shortage cases.",
        "",
        "## Artifact files",
        "",
        "- `report.json` — per-case/per-dataset results, config, verification.",
        "- `summary.md` — this report.",
        "- `reserve_fallback_wrapper.py`, `run_reserve_fallback.py`,",
        "  `verify_reserve_fallback.py`",
        "- `run.log` — run log (runner + verifier output).",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
