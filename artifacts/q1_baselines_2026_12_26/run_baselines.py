#!/usr/bin/env python3
"""Q1 validation-only baselines vs BEACON pooled-v2 cards (NO TEST/fold10).

Scope / guards
--------------
- PTB-XL: folds 1-9 ONLY via artifacts/external_ptbxl_2026_12_26/frozen_arms.json
  and the cached folds-1-9 beat diagnostic scripts; fold 10 never read or listed.
  Validation = the same 200 fold-9 beat cases (100 NORM / 100 ABNORMAL).
- CinC 2017: fit/donor/val records ONLY via preflight_manifest.json (TEST split
  80-99 never extracted, listed by content, or read). Validation = the same
  200 val beat cases (100 N / 100 A).
- Same model (extra_trees_current12), donor bank, card config, seed, and pooled
  gate wrapper (pooled_transport_m8_k4_v2) as the frozen validation diagnostics.
- Comparisons on validation ONLY; NOT TEST confirmatory.
- Writes only into artifacts/q1_baselines_2026_12_26/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
EXT_PTBXL = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CINC = ROOT / "artifacts" / "external_cinc2017_2026_12_26"
PTBXL_CACHE = Path("/tmp/opencode/ptbxl")
CINC_CACHE = Path("/tmp/opencode/cinc2017")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXT_PTBXL))
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(CINC))

import cinc_io as cio  # noqa: E402
import ptbxl_io as pio  # noqa: E402
import run_preflight as rp  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig, _splice_intervals  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    PooledTransportExplainer,
)


def _load_old_module():
    spec = importlib.util.spec_from_file_location(
        "beat_diag_old_q1", OLD / "run_beat_diag.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


OLD_MOD = _load_old_module()
T_BEAT = int(OLD_MOD.T_BEAT)
CASE_SEED_BASE = int(OLD_MOD.CASE_SEED)
CONFIG_KW = dict(OLD_MOD.CONFIG_KW)
LENGTHS = tuple(int(v) for v in CONFIG_KW["lengths"])
TAPER = int(CONFIG_KW["taper"])

# Independent deterministic seeds for baseline candidate geometry (no search).
BASE_SEED_A = 2026122631  # random same-length donor splice
BASE_SEED_B = 2026122632  # random donor-fragment replacement + random interval
BASE_SEED_C = 2026122633  # zero-fill occlusion interval
RANDOM_TOP25_SEED = 2026122640
RANDOM_TOP25_B = 10000

METHODS = ("a_random_same_length_donor",
           "b_random_donor_fragment", "c_zero_fill_occlusion")

_STATE: dict[str, Any] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _derive_level_failure(gates: dict[str, bool]) -> tuple[int, str]:
    transport = bool(gates.get("transport_pass", False))
    spec = bool(gates.get("specificity_calibrated", False))
    minimal = bool(gates.get("minimal", False))
    seam = bool(gates.get("seam_pass", False))
    noise = bool(gates.get("noise_stable", False))
    delay = bool(gates.get("delay_pass_unchanged", False))
    level = 1
    failure = "working_only"
    if transport:
        level = 2
    else:
        failure = "transport_failed"
    if transport and spec:
        level = 3
        if not minimal:
            failure = "not_minimal"
        elif not seam:
            failure = "seam_failed"
        elif not noise:
            failure = "noise_failed"
        else:
            failure = "delay_failed"
    elif transport:
        failure = "non_specific"
    if transport and spec and minimal and seam and noise:
        level = 4
        failure = "delay_failed"
    if level == 4 and delay:
        level = 5
        failure = "full_verified"
    return int(level), failure


def _valid_lengths() -> list[int]:
    max_len = max(2, int(CONFIG_KW["max_changed_fraction"] * T_BEAT))
    out = [int(L) for L in LENGTHS if 2 <= int(L) <= max_len]
    if not out:
        raise RuntimeError("empty valid length grid")
    return out


VALID_LENGTHS = _valid_lengths()


def _draw_random_mask(rng: np.random.Generator) -> tuple[tuple[int, int], ...]:
    L = int(VALID_LENGTHS[int(rng.integers(0, len(VALID_LENGTHS)))])
    start = int(rng.integers(0, T_BEAT - L + 1))
    return ((start, start + L),)


def _gates_from_cand(cand: dict[str, Any]) -> dict[str, bool]:
    return {
        "transport_pass": bool(cand.get("transport_pass", False)),
        "specificity_calibrated": bool(
            cand.get("specificity_calibrated", False)
        ),
        "minimal": bool(cand.get("minimal", False)),
        "seam_pass": bool(cand.get("seam_pass", False)),
        "noise_stable": bool(cand.get("noise_stable", False)),
        "delay_pass_unchanged": bool(
            cand.get("delay_pass_unchanged", False)
        ),
    }


def _donor_context(ex: PooledTransportExplainer, x: np.ndarray,
                   pred: int, target: int):
    pool = ex._donor_indices(target, x)
    if len(pool) < 4:
        raise RuntimeError(f"insufficient target donors: {len(pool)}")
    work_ids = [int(v) for v in pool[:2]]
    held_ids = [int(v) for v in pool[2:4]]
    wrong_groups = ex._wrong_groups(pred, target, x)
    return pool, work_ids, held_ids, wrong_groups


def _run_case(ci: int) -> dict[str, Any]:
    st = _STATE
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    donor_records = st["donor_records"]
    x = st["val_X"][ci]
    rec = st["recs"][ci]
    if int(rec.get("case_index", ci)) != ci:
        raise RuntimeError("val case_index not aligned")
    if st["dataset"] == "ptbxl_fold9" and int(rec["strat_fold"]) != 9:
        raise pio.Fold10GuardError("non-fold-9 validation beat")
    if st["dataset"] == "cinc2017_val" and cio.arm_of(rec["record_id"]) != "val":
        raise cio.TestGuardError("non-val CinC record")
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    sorted_probs = np.sort(np.asarray(probs, dtype=float))[::-1]
    margin_before = float(
        sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0)
    )
    cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED_BASE + ci))
    ex = PooledTransportExplainer(
        model, donor_X, donor_y,
        donor_records=donor_records, config=cfg,
    )
    # ---- BEACON pooled-v2 card (same path as frozen wrapper validation) ----
    card = ex.explain(x, target=target, source_id=ci)
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
    cand = next(
        (
            c for c in (cd.get("candidates") or [])
            if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
            == sel_iv
        ),
        {},
    )
    issued = bool(cd.get("issued"))
    tp = bool(gates.get("transport_pass", False))
    spec = bool(gates.get("specificity_calibrated", False))
    minimal = bool(gates.get("minimal", False))
    seam = bool(gates.get("seam_pass", False))
    noise = bool(gates.get("noise_stable", False))
    delay = bool(gates.get("delay_pass_unchanged", False))
    l3 = bool(issued and tp and spec)
    l4 = bool(l3 and minimal and seam and noise)
    l5 = bool(l4 and delay)
    beacon = {
        "case_index": ci,
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "margin_before": margin_before,
        "issued": issued,
        "level": int(cd.get("verification_level", 0)),
        "failure_reason": str(cd.get("failure_reason")),
        "intervals": sel_iv,
        "mask_length": int(sum(b - a for a, b in sel_iv)),
        "gates": {k: bool(v) for k, v in gates.items()},
        "specificity": cd.get("specificity", {}),
        "L3plus_pool": l3,
        "L4plus_pool": l4,
        "L5plus_pool": l5,
        "transport_pass": tp,
        "specificity_calibrated": spec,
        "flip_count": cand.get("pooled_transport_flip_count"),
        "flip_rate": cand.get("pooled_transport_flip_rate"),
        "pooled_donor_records": [
            int(v) for v in cand.get("pooled_heldout_donor_records", [])
        ],
        "n_distinct_pooled_donor_records": len({
            int(v) for v in cand.get("pooled_heldout_donor_records", [])
        }),
        "n_working_candidates": cd.get("counts", {}).get(
            "n_working_candidates"
        ),
        "n_candidate_masks": cd.get("counts", {}).get("n_candidate_masks"),
        "seconds": round(time.time() - t0, 3),
    }

    # ---- baseline context (same donor bank / working+heldout split) ----
    t1 = time.time()
    pool, work_ids, held_ids, wrong_groups = _donor_context(
        ex, x, pred, target
    )
    donor0 = donor_X[work_ids[0]]
    donor1 = donor_X[work_ids[1]]
    out_baselines: dict[str, dict[str, Any]] = {}

    def _audit_one(mask: tuple[tuple[int, int], ...]) -> dict[str, Any]:
        audit = ex._audit_selected(
            x, work_ids, held_ids, wrong_groups, target, [mask]
        )
        return audit["candidates"][0]

    def _baseline_row(
        method: str,
        mask: tuple[tuple[int, int], ...],
        raw_flip: bool,
        cand_g: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gates_b = _gates_from_cand(cand_g)
        gate_level, gate_failure = _derive_level_failure(gates_b)
        b_tp = gates_b["transport_pass"]
        b_spec = gates_b["specificity_calibrated"]
        b_min = gates_b["minimal"]
        b_seam = gates_b["seam_pass"]
        b_noise = gates_b["noise_stable"]
        b_delay = gates_b["delay_pass_unchanged"]
        b_l3 = bool(raw_flip and b_tp and b_spec)
        b_l4 = bool(b_l3 and b_min and b_seam and b_noise)
        b_l5 = bool(b_l4 and b_delay)
        if raw_flip:
            level = gate_level
            failure = gate_failure
        else:
            level = 0
            failure = "no_working_interval"
        row = {
            "case_index": ci,
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "mask": [[int(mask[0][0]), int(mask[0][1])]],
            "mask_length": int(mask[0][1] - mask[0][0]),
            "raw_flip": bool(raw_flip),
            "issued": bool(raw_flip),
            "level": int(level),
            "failure_reason": failure,
            "gates": gates_b,
            "gate_level_if_ignoring_raw": int(gate_level),
            "gate_failure_if_ignoring_raw": gate_failure,
            "flip_count": cand_g.get("pooled_transport_flip_count"),
            "flip_rate": cand_g.get("pooled_transport_flip_rate"),
            "L3plus_pool": b_l3,
            "L4plus_pool": b_l4,
            "L5plus_pool": b_l5,
            "transport_pass": b_tp,
            "specificity_calibrated": b_spec,
        }
        if extra:
            row.update(extra)
        return row

    # (a) random same-length interval replacement, same working donor splice
    rng_a = np.random.default_rng(BASE_SEED_A + ci)
    mask_a = _draw_random_mask(rng_a)
    edit_a = _splice_intervals(x, donor0, mask_a, TAPER)
    pa = model.predict_proba(edit_a[None])[0]
    flip_a0 = int(np.argmax(pa)) == target
    edit_a1 = _splice_intervals(x, donor1, mask_a, TAPER)
    pa1 = model.predict_proba(edit_a1[None])[0]
    flip_a1 = int(np.argmax(pa1)) == target
    cand_a = _audit_one(mask_a)
    out_baselines[METHODS[0]] = _baseline_row(
        METHODS[0], mask_a, bool(flip_a0 and flip_a1), cand_a,
        extra={
            "working_both_donors_flip": bool(flip_a0 and flip_a1),
            "working_donor0_flip": bool(flip_a0),
            "working_donor1_flip": bool(flip_a1),
            "selected_donor_index": int(work_ids[0]),
        },
    )

    # (b) random donor-fragment replacement with random interval (same dist.)
    rng_b = np.random.default_rng(BASE_SEED_B + ci)
    mask_b = _draw_random_mask(rng_b)
    donor_choice = int(pool[int(rng_b.integers(0, len(pool)))])
    donor_b = donor_X[donor_choice]
    edit_b = _splice_intervals(x, donor_b, mask_b, TAPER)
    pb = model.predict_proba(edit_b[None])[0]
    flip_b = int(np.argmax(pb)) == target
    cand_b = _audit_one(mask_b)
    out_baselines[METHODS[1]] = _baseline_row(
        METHODS[1], mask_b, flip_b, cand_b,
        extra={
            "random_donor_index": int(donor_choice),
            "random_donor_is_working": bool(donor_choice in work_ids),
        },
    )

    # (c) occlusion / zero-fill interval replacement
    rng_c = np.random.default_rng(BASE_SEED_C + ci)
    mask_c = _draw_random_mask(rng_c)
    edit_c = np.asarray(x, dtype=float).copy()
    a_c, b_c = mask_c[0]
    edit_c[a_c:b_c, :] = 0.0
    pc = model.predict_proba(edit_c[None])[0]
    flip_c = int(np.argmax(pc)) == target
    cand_c = _audit_one(mask_c)
    out_baselines[METHODS[2]] = _baseline_row(
        METHODS[2], mask_c, flip_c, cand_c
    )

    return {
        "case_index": ci,
        "record_id": str(rec.get("record_id", rec.get("ecg_id", ci))),
        "y": int(rec["y"]),
        "beacon": beacon,
        "baselines": out_baselines,
        "seconds_baselines": round(time.time() - t1, 3),
        "seconds_total": round(time.time() - t0, 3),
    }


def _summary_beacon(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    issued = [r for r in results if r["issued"]]
    l3 = [r for r in results if r["L3plus_pool"]]
    l4 = [r for r in results if r["L4plus_pool"]]
    l5 = [r for r in results if r["L5plus_pool"]]
    transport = [r for r in issued if r["transport_pass"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    confusion = [[0, 0], [0, 0]]
    for r in results:
        confusion[int(r["y"])][int(r["pred"])] += 1
    lengths = [int(r["mask_length"]) for r in issued if r["intervals"]]
    length_counts: dict[str, int] = {}
    for L in lengths:
        length_counts[str(L)] = length_counts.get(str(L), 0) + 1
    return {
        "n_cases": n,
        "n_norm": int(sum(r["y"] == 0 for r in results)),
        "n_abnormal": int(sum(r["y"] == 1 for r in results)),
        "accuracy": _rate(
            sum(r["pred"] == r["y"] for r in results), n
        ),
        "per_class_accuracy": {
            str(c): _rate(
                sum(r["pred"] == c for r in results if r["y"] == c),
                sum(r["y"] == c for r in results),
            )
            for c in (0, 1)
        },
        "confusion_matrix_rows_true_cols_pred": confusion,
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n),
        "L3plus_pool_count": len(l3),
        "L3plus_pool_rate": _rate(len(l3), n),
        "L4plus_pool_count": len(l4),
        "L4plus_pool_rate": _rate(len(l4), n),
        "L5plus_pool_count": len(l5),
        "L5plus_pool_rate": _rate(len(l5), n),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "failure_reason_counts": _count_by(results, "failure_reason"),
        "failure_reason_counts_unissued": _count_by(
            [r for r in results if not r["issued"]], "failure_reason"
        ),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "level_counts": _count_by(
            [{"level": int(r["level"])} for r in results], "level"
        ),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r["gates"].get(g)))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable",
                      "delay_pass_unchanged")
        },
        "mask_length_counts_issued": dict(sorted(
            length_counts.items(), key=lambda kv: int(kv[0])
        )),
        "mask_length_dist_issued": {
            "n": len(lengths),
            "mean": float(np.mean(lengths)) if lengths else None,
            "median": float(np.median(lengths)) if lengths else None,
            "min": int(min(lengths)) if lengths else None,
            "max": int(max(lengths)) if lengths else None,
        },
        "L3plus_by_true_class": {
            str(c): {
                "count": int(sum(
                    r["y"] == c and r["L3plus_pool"] for r in results
                )),
                "n": int(sum(r["y"] == c for r in results)),
            }
            for c in (0, 1)
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(
                    r["pred"] == r["y"] and r["L3plus_pool"]
                    for r in results
                )),
                "n": int(sum(r["pred"] == r["y"] for r in results)),
            },
            "wrong_pred": {
                "L3plus": int(sum(
                    r["pred"] != r["y"] and r["L3plus_pool"]
                    for r in results
                )),
                "n": int(sum(r["pred"] != r["y"] for r in results)),
            },
        },
        "pooled_donor_distinct_records_issued": {
            str(k): int(sum(
                r["n_distinct_pooled_donor_records"] == k for r in issued
            ))
            for k in sorted({
                r["n_distinct_pooled_donor_records"] for r in issued
            })
        },
        "seconds_per_case": {
            "mean": float(np.mean([r["seconds"] for r in results]))
            if results else None,
            "median": float(np.median([r["seconds"] for r in results]))
            if results else None,
            "max": float(max(r["seconds"] for r in results))
            if results else None,
        },
    }


def _summary_baseline(
    results: list[dict[str, Any]], method: str
) -> dict[str, Any]:
    n = len(results)
    rows = [r["baselines"][method] for r in results]
    issued = [r for r in rows if r["issued"]]
    l3 = [r for r in rows if r["L3plus_pool"]]
    l4 = [r for r in rows if r["L4plus_pool"]]
    l5 = [r for r in rows if r["L5plus_pool"]]
    transport = [r for r in issued if r["transport_pass"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    mask_gate_l3 = [
        r for r in rows if r["transport_pass"] and r["specificity_calibrated"]
    ]
    lengths = [int(r["mask_length"]) for r in rows]
    length_counts: dict[str, int] = {}
    for L in lengths:
        length_counts[str(L)] = length_counts.get(str(L), 0) + 1
    gate_fail_ignoring_raw = _count_by(
        [{"f": r["gate_failure_if_ignoring_raw"]} for r in rows], "f"
    )
    out: dict[str, Any] = {
        "method": method,
        "n_cases": n,
        "proposed_count": n,
        "proposed_fraction": 1.0,
        "raw_flip_count": len(issued),
        "raw_flip_rate": _rate(len(issued), n),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n),
        "L3plus_pool_count": len(l3),
        "L3plus_pool_rate": _rate(len(l3), n),
        "L4plus_pool_count": len(l4),
        "L4plus_pool_rate": _rate(len(l4), n),
        "L5plus_pool_count": len(l5),
        "L5plus_pool_rate": _rate(len(l5), n),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "mask_gate_L3plus_all_count": len(mask_gate_l3),
        "mask_gate_L3plus_all_rate": _rate(len(mask_gate_l3), n),
        "gate_pass_counts_all": {
            g: int(sum(1 for r in rows if r["gates"].get(g)))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable",
                      "delay_pass_unchanged")
        },
        "failure_reason_counts": _count_by(rows, "failure_reason"),
        "failure_reason_counts_gate_ignoring_raw": gate_fail_ignoring_raw,
        "level_counts": _count_by(
            [{"level": int(r["level"])} for r in rows], "level"
        ),
        "mask_length_counts": dict(sorted(
            length_counts.items(), key=lambda kv: int(kv[0])
        )),
        "mask_length_dist": {
            "mean": float(np.mean(lengths)) if lengths else None,
            "median": float(np.median(lengths)) if lengths else None,
            "min": int(min(lengths)) if lengths else None,
            "max": int(max(lengths)) if lengths else None,
        },
        "L3plus_by_true_class": {
            str(c): {
                "count": int(sum(
                    r["y"] == c and r["L3plus_pool"] for r in rows
                )),
                "n": int(sum(r["y"] == c for r in rows)),
            }
            for c in (0, 1)
        },
        "random_top25_expected_precision": _rate(len(l3), n),
    }
    if method == METHODS[0]:
        out["working_both_donors_flip_count"] = int(sum(
            1 for r in rows if r.get("working_both_donors_flip")
        ))
        out["working_both_donors_flip_rate"] = _rate(
            out["working_both_donors_flip_count"], n
        )
        out["working_donor0_flip_count"] = int(sum(
            1 for r in rows if r.get("working_donor0_flip")
        ))
        out["working_donor0_flip_rate"] = _rate(
            out["working_donor0_flip_count"], n
        )
        out["working_donor1_flip_count"] = int(sum(
            1 for r in rows if r.get("working_donor1_flip")
        ))
        out["working_donor1_flip_rate"] = _rate(
            out["working_donor1_flip_count"], n
        )
    if method == METHODS[1]:
        out["random_donor_is_working_count"] = int(sum(
            1 for r in rows if r.get("random_donor_is_working")
        ))
    return out


def _random_top25_analysis(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n))
    outcomes = np.asarray([bool(r["L3plus_pool"]) for r in results], dtype=bool)
    M = int(outcomes.sum())
    rng = np.random.default_rng(RANDOM_TOP25_SEED)
    hits = np.empty(RANDOM_TOP25_B, dtype=int)
    for b in range(RANDOM_TOP25_B):
        sel = rng.choice(n, size=K, replace=False)
        hits[b] = int(outcomes[sel].sum())
    prec = hits / float(K)
    n_issued = int(sum(r["issued"] for r in results))
    issued_draws_mean = K * n_issued / n
    # Fixed margin policy: issued margin top1-top2 descending, unissued -inf.
    def score_key(i: int):
        r = results[i]
        s = float(r["margin_before"]) if r["issued"] else -np.inf
        return (-s, int(r["case_index"]))
    order = sorted(range(n), key=score_key)
    Q = order[:K]
    selected = [results[i] for i in Q]
    policy_hits = int(sum(r["L3plus_pool"] for r in selected))
    policy_issued = int(sum(r["issued"] for r in selected))
    # Exact hypergeometric reference for uniform random K-subset.
    hg_mean = K * M / n
    hg_var = (
        K * (M / n) * (1 - M / n) * (n - K) / (n - 1)
        if n > 1 else 0.0
    )
    threshold_hits = int(math.ceil(0.80 * K))
    p_ge = float(hypergeom.sf(threshold_hits - 1, n, M, K)) if M > 0 else 0.0
    return {
        "n": n,
        "K": K,
        "K_fraction": 0.25,
        "total_L3plus_pool": M,
        "overall_L3plus_pool_rate": _rate(M, n),
        "random_sampling": {
            "B": RANDOM_TOP25_B,
            "seed": RANDOM_TOP25_SEED,
            "mean_hits": float(np.mean(hits)),
            "mean_precision": float(np.mean(prec)),
            "std_precision": float(np.std(prec)),
            "q025_precision": float(np.quantile(prec, 0.025)),
            "q975_precision": float(np.quantile(prec, 0.975)),
            "min_precision": float(np.min(prec)),
            "max_precision": float(np.max(prec)),
            "mean_selected_issued": float(issued_draws_mean),
            "prob_precision_ge_0.80": float(np.mean(prec >= 0.80 - 1e-12)),
            "hypergeom_mean_hits": float(hg_mean),
            "hypergeom_std_hits": float(math.sqrt(hg_var)),
            "hypergeom_prob_hits_ge_ceil80pct": p_ge,
        },
        "fixed_margin_policy": {
            "selected_case_indices": [
                int(results[i]["case_index"]) for i in Q
            ],
            "selected_issued": policy_issued,
            "selected_hits_L3plus_pool": policy_hits,
            "precision_hits_over_K": float(policy_hits / K),
            "coverage_issued_over_n": float(policy_issued / n),
            "all_K_issued": bool(policy_issued == K),
            "criterion2_descriptive_pass_ge0.80": bool(
                policy_issued == K and policy_hits / K >= 0.80
            ),
        },
    }


def _render_summary(report: dict[str, Any]) -> str:
    lines = [
        "# Q1 validation baselines vs BEACON pooled-v2 cards",
        "",
        "**Status:** VALIDATION-ONLY baselines (PTB-XL fold 9 beat, CinC 2017 "
        "val beats); **NOT TEST confirmatory**. Fold 10 and CinC TEST split "
        "80-99 were never read/listed/extracted.",
        "",
        f"- Gate: `{GATE_VERSION}` (m=8, k=4, >=2 donor records); "
        "same model `extra_trees_current12`, donor bank, config, seeds.",
        f"- Baselines use random interval length uniform over grid "
        f"{VALID_LENGTHS} and uniform valid start; no model search.",
        "- (a) splice same working donor (`pool[:2][0]`), same `taper=2`; "
        "issued = both working donors flip to target (same working-donor "
        "check as BEACON search); single query-donor flip reported separately.",
        "- (b) same random interval distribution, donor uniformly sampled "
        "from the target-class donor pool; issued = edit flips query.",
        "- (c) same random interval distribution, interval set to zeros; "
        "issued = zero-filled edit flips query.",
        "- Gate audit for every proposed interval mask uses the same "
        "`PooledTransportExplainer._audit_selected` working/held-out donors, "
        "pooled m=8/k=4 transport, specificity, seam/noise/delay gates.",
        "- Random top-25% = K=ceil(0.25*200)=50 cases uniformly drawn from "
        "the 200 BEACON cases, precision on L3+^pool; compared to fixed "
        "margin policy (issued margin descending, unissued -inf).",
        "",
    ]
    for ds_name, ds in report["datasets"].items():
        b = ds["beacon"]
        lines += [
            f"## {ds_name}",
            "",
            f"- val accuracy: {b['accuracy']:.4f}; n={b['n_cases']} "
            f"(NORM/N {b['n_norm']}, ABNORMAL/A {b['n_abnormal']})",
            f"- **BEACON pooled-v2**: issued {b['issued_count']}/"
            f"{b['n_cases']} ({b['issued_fraction']:.4f}), "
            f"L3+^pool {b['L3plus_pool_count']}/{b['n_cases']} "
            f"({b['L3plus_pool_rate']:.4f}), "
            f"transport/issued {b['transport_among_issued_count']}/"
            f"{b['issued_count']} ({b['transport_among_issued_rate']:.4f}), "
            f"specificity/issued {b['specificity_among_issued_count']}/"
            f"{b['issued_count']} ({b['specificity_among_issued_rate']:.4f})",
            f"  - failure reasons: {b['failure_reason_counts']}",
            "",
        ]
        for method in METHODS:
            m = ds["baselines"][method]
            lines += [
                f"- **{method}**: issued {m['issued_count']}/{m['n_cases']} "
                f"({m['issued_fraction']:.4f}), "
                f"L3+^pool {m['L3plus_pool_count']}/{m['n_cases']} "
                f"({m['L3plus_pool_rate']:.4f}), "
                f"transport/issued {m['transport_among_issued_count']}/"
                f"{m['issued_count']} "
                f"({m['transport_among_issued_rate']}), "
                f"specificity/issued {m['specificity_among_issued_count']}/"
                f"{m['issued_count']} "
                f"({m['specificity_among_issued_rate']}), "
                f"mask-gate L3+ all {m['mask_gate_L3plus_all_count']}/"
                f"{m['n_cases']} ({m['mask_gate_L3plus_all_rate']:.4f})",
                f"  - raw_flip={m['raw_flip_count']}/{m['n_cases']} "
                f"({m['raw_flip_rate']:.4f}); "
                f"gate pass all={m['gate_pass_counts_all']}; "
                f"failure reasons={m['failure_reason_counts']}",
            ]
            if method == METHODS[0]:
                lines.append(
                    f"  - working donor0/1/both flip: "
                    f"{m['working_donor0_flip_count']}/"
                    f"{m['working_donor1_flip_count']}/"
                    f"{m['working_both_donors_flip_count']}"
                )
        rt = ds["random_top25"]
        rm = rt["random_sampling"]
        fp = rt["fixed_margin_policy"]
        lines += [
            "",
            "- **Random top-25% selective precision** (BEACON L3+^pool, "
            f"K={rt['K']}): random mean={rm['mean_precision']:.4f} "
            f"(95% draw interval [{rm['q025_precision']:.4f}, "
            f"{rm['q975_precision']:.4f}], std={rm['std_precision']:.4f}), "
            f"P(precision>=0.80)={rm['prob_precision_ge_0.80']:.4f}; "
            f"fixed-margin policy={fp['selected_hits_L3plus_pool']}/{rt['K']} "
            f"({fp['precision_hits_over_K']:.4f}), "
            f"all_K_issued={fp['all_K_issued']}",
            "",
        ]
    lines += [
        "## Verdict (validation only)",
        "",
    ]
    for ds_name, ds in report["datasets"].items():
        v = ds["verdict"]
        lines.append(f"- **{ds_name}**: {v}")
    lines += [
        "",
        "These are validation baselines for Q1; they are NOT confirmatory "
        "TEST results. No TEST/fold10 artifact was read or written.",
        "",
    ]
    return "\n".join(lines)


def _build_dataset(
    dataset: str,
    recs: list[dict[str, Any]],
    val_X: np.ndarray,
    val_y: np.ndarray,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    model: Any,
    config_kw: dict[str, Any],
    workers: int,
    max_cases: int,
    out_dir: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    n_cases = len(recs) if max_cases <= 0 else min(int(max_cases), len(recs))
    _STATE.clear()
    _STATE.update({
        "dataset": dataset,
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "donor_records": donor_records,
        "val_X": val_X,
        "recs": recs,
        "config_kw": config_kw,
    })
    results_by_index: dict[int, dict[str, Any]] = {}
    t0 = time.time()
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(
        max_workers=max(1, int(workers)), mp_context=ctx
    ) as pool:
        futs = {pool.submit(_run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs):
            res = fut.result()
            results_by_index[int(res["case_index"])] = res
            done += 1
            if done % 10 == 0 or done == n_cases:
                print(f"[{dataset}] cases {done}/{n_cases} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)
    wall = round(time.time() - t0, 2)
    results = [results_by_index[i] for i in range(n_cases)]
    beacon = _summary_beacon([r["beacon"] for r in results])
    baselines = {
        method: _summary_baseline(results, method) for method in METHODS
    }
    rt25 = _random_top25_analysis([r["beacon"] for r in results])
    verdict_bits = []
    for method in METHODS:
        m = baselines[method]
        delta = (
            m["L3plus_pool_rate"] - beacon["L3plus_pool_rate"]
            if m["L3plus_pool_rate"] is not None
            and beacon["L3plus_pool_rate"] is not None else None
        )
        verdict_bits.append(
            f"{method} L3+^pool {m['L3plus_pool_count']}/{n_cases}="
            f"{m['L3plus_pool_rate']:.3f} vs BEACON "
            f"{beacon['L3plus_pool_count']}/{n_cases}="
            f"{beacon['L3plus_pool_rate']:.3f} (delta {delta:+.3f} pp)"
        )
    verdict = (
        f"BEACON pooled-v2 L3+^pool={beacon['L3plus_pool_rate']:.3f} "
        f"(issued {beacon['issued_fraction']:.3f}, transport/issued "
        f"{beacon['transport_among_issued_rate']:.3f}, specificity/issued "
        f"{beacon['specificity_among_issued_rate']:.3f}); "
        + "; ".join(verdict_bits)
        + f"; random top-25% precision={rt25['random_sampling']['mean_precision']:.3f} "
        f"vs fixed-margin policy={rt25['fixed_margin_policy']['precision_hits_over_K']:.3f}."
    )
    out = {
        "dataset": dataset,
        "meta": meta,
        "n_cases_run": n_cases,
        "wall_seconds": wall,
        "beacon": beacon,
        "baselines": baselines,
        "random_top25": rt25,
        "verdict": verdict,
    }
    if max_cases <= 0:
        with gzip.open(
            out_dir / f"cases_{dataset}.json.gz", "wt", encoding="utf-8"
        ) as fh:
            json.dump(_json_safe(results), fh)
    return out


def _load_ptbxl(workers: int, cache: Path, max_cases: int):
    t0 = time.time()
    frozen_arms = json.loads((EXT_PTBXL / "frozen_arms.json").read_text())
    manifest = json.loads(
        (EXT_PTBXL / "download_manifest.json").read_text()
    )
    manifest_by_key = {
        (r["arm"], int(r["ecg_id"])): r for r in manifest["records"]
    }
    allowed_ids = {
        int(r["ecg_id"]) for arm in ("fit", "donor", "val")
        for r in frozen_arms["arms"][arm]
    }
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
    for r in frozen_arms["arms"]["val"]:
        if int(manifest_by_key[
            ("val", int(r["ecg_id"]))
        ]["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")
    sampled = {}
    extraction = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = OLD_MOD.build_beat_pool(
            arm, frozen_arms["arms"][arm], cache,
            manifest_by_key, allowed_ids, verify_hashes=True,
        )
        meta_s, X = OLD_MOD.sample_beats(
            meta, wins, OLD_MOD.CAPS[arm], OLD_MOD.SEEDS[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        for m in meta_s:
            if int(m["strat_fold"]) != 9 and arm == "val":
                raise pio.Fold10GuardError("non-fold-9 validation beat")
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        extraction[arm] = stats
    pa = {
        arm: {int(m["patient_id"]) for m in sampled[arm]["meta"]}
        for arm in ("fit", "donor", "val")
    }
    overlap = {
        "fit_donor": len(pa["fit"] & pa["donor"]),
        "fit_val": len(pa["fit"] & pa["val"]),
        "donor_val": len(pa["donor"] & pa["val"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"patient overlap {overlap}")
    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    donor_records = [int(m["ecg_id"]) for m in sampled["donor"]["meta"]]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]
    t_model = time.time()
    model = make_model("extra_trees_current12", fit_X, fit_y)
    model_s = time.time() - t_model
    val_acc = float(np.mean(np.argmax(model.predict_proba(val_X), axis=1)
                            == val_y))
    meta = {
        "dataset": "PTB-XL fold-9 beat validation (folds 1-9 ONLY)",
        "n_fit": int(len(fit_y)), "n_donor": int(len(donor_y)),
        "n_val": int(len(val_y)),
        "donor_records_distinct": int(len(set(donor_records))),
        "val_distinct_patients": int(len({
            int(m["patient_id"]) for m in val_recs
        })),
        "val_distinct_records": int(len({int(m["ecg_id"]) for m in val_recs})),
        "val_accuracy": val_acc,
        "patient_overlap": overlap,
        "frozen_arms_sha256": _sha256(EXT_PTBXL / "frozen_arms.json"),
        "download_manifest_sha256": _sha256(
            EXT_PTBXL / "download_manifest.json"
        ),
        "protocol_script_sha256": _sha256(OLD / "run_beat_diag.py"),
        "beat_extraction": extraction,
        "seconds_data_model": round(time.time() - t0, 2),
        "model_fit_seconds": round(model_s, 2),
    }
    return (sampled["val"]["meta"], val_X, val_y, donor_X, donor_y,
            donor_records, model, OLD_MOD.CONFIG_KW, meta)


def _load_cinc(workers: int, cache: Path, max_cases: int):
    t0 = time.time()
    cp = cio.cache_paths(cache)
    manifest_path = CINC / "preflight_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Reconstruct fit/donor/val metadata ONLY from preflight manifest.
    by_rec: dict[str, dict[str, Any]] = {}
    for f in manifest["files"]:
        rec = f["record_id"]
        arm = f["arm"]
        if cio.record_hash(rec) >= 80:
            raise cio.TestGuardError(f"TEST record in preflight manifest: {rec}")
        if cio.arm_of(rec) != arm:
            raise RuntimeError(f"manifest arm mismatch for {rec}")
        item = by_rec.setdefault(
            rec, {"record_id": rec, "y": int(f["y"]), "arm": arm}
        )
        if item["y"] != int(f["y"]) or item["arm"] != arm:
            raise RuntimeError(f"inconsistent manifest rows for {rec}")
    arms: dict[str, list[dict[str, Any]]] = {
        "fit": [], "donor": [], "val": []
    }
    for rec in sorted(by_rec):
        item = by_rec[rec]
        arms[item["arm"]].append(
            {"record_id": rec, "y": int(item["y"])}
        )
    for arm, exp in manifest["arms"].items():
        got_n = len(arms[arm])
        got0 = sum(1 for r in arms[arm] if r["y"] == 0)
        got1 = sum(1 for r in arms[arm] if r["y"] == 1)
        if (got_n, got0, got1) != (
            exp["records"], exp["N"], exp["A"]
        ):
            raise RuntimeError(
                f"manifest arm counts mismatch {arm}: "
                f"{(got_n, got0, got1)} vs {exp}"
            )
    allowed_by_arm = {
        arm: {r["record_id"] for r in arms[arm]}
        for arm in ("fit", "donor", "val")
    }
    for a in ("fit", "donor", "val"):
        for b in ("fit", "donor", "val"):
            if a < b and allowed_by_arm[a] & allowed_by_arm[b]:
                raise RuntimeError(f"record overlap {a}/{b}")
    sampled = {}
    extraction = {}
    for arm in ("fit", "donor", "val"):
        meta, wins, stats = rp.build_arm_pool(
            arm, arms[arm], cp["records"], allowed_by_arm[arm]
        )
        meta_s, X = rp.sample_beats(
            meta, wins, rp.CAPS[arm], rp.SEED_BASE[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        for m in meta_s:
            if cio.arm_of(m["record_id"]) != arm:
                raise cio.TestGuardError("sampled record outside arm")
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        extraction[arm] = stats
    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    donor_records = [int(m["record_int"]) for m in sampled["donor"]["meta"]]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]
    t_model = time.time()
    model = make_model("extra_trees_current12", fit_X, fit_y)
    model_s = time.time() - t_model
    val_acc = float(np.mean(np.argmax(model.predict_proba(val_X), axis=1)
                            == val_y))
    meta = {
        "dataset": "PhysioNet/CinC Challenge 2017 val beats "
                   "(fit/donor/val ONLY; TEST split 80-99 untouched)",
        "n_fit": int(len(fit_y)), "n_donor": int(len(donor_y)),
        "n_val": int(len(val_y)),
        "donor_records_distinct": int(len(set(donor_records))),
        "val_distinct_records": int(
            len({m["record_id"] for m in val_recs})
        ),
        "val_accuracy": val_acc,
        "preflight_manifest_sha256": _sha256(manifest_path),
        "protocol_script_sha256": _sha256(CINC / "run_preflight.py"),
        "beat_extraction": extraction,
        "seconds_data_model": round(time.time() - t0, 2),
        "model_fit_seconds": round(model_s, 2),
    }
    return (val_recs, val_X, val_y, donor_X, donor_y, donor_records,
            model, rp.CONFIG_KW, meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=0)
    ap.add_argument("--ptbxl-cache", default=str(PTBXL_CACHE))
    ap.add_argument("--cinc-cache", default=str(CINC_CACHE))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    datasets = {}
    print("[load] PTB-XL fold-9 beats (folds 1-9 only)", flush=True)
    (recs, val_X, val_y, donor_X, donor_y, donor_records, model,
     config_kw, meta) = _load_ptbxl(
        args.workers, Path(args.ptbxl_cache), args.max_cases
    )
    print(f"[load] PTB-XL val_acc={meta['val_accuracy']} "
          f"data_model={meta['seconds_data_model']}s", flush=True)
    datasets["ptbxl_fold9_beat"] = _build_dataset(
        "ptbxl_fold9_beat", recs, val_X, val_y, donor_X, donor_y,
        donor_records, model, config_kw, args.workers, args.max_cases,
        out_dir, meta,
    )
    print(f"[done] ptbxl_fold9_beat wall="
          f"{datasets['ptbxl_fold9_beat']['wall_seconds']}s", flush=True)

    print("[load] CinC 2017 val beats (fit/donor/val only)", flush=True)
    (recs_c, val_X_c, val_y_c, donor_X_c, donor_y_c, donor_records_c,
     model_c, config_kw_c, meta_c) = _load_cinc(
        args.workers, Path(args.cinc_cache), args.max_cases
    )
    print(f"[load] CinC val_acc={meta_c['val_accuracy']} "
          f"data_model={meta_c['seconds_data_model']}s", flush=True)
    datasets["cinc2017_val"] = _build_dataset(
        "cinc2017_val", recs_c, val_X_c, val_y_c, donor_X_c, donor_y_c,
        donor_records_c, model_c, config_kw_c, args.workers, args.max_cases,
        out_dir, meta_c,
    )
    print(f"[done] cinc2017_val wall="
          f"{datasets['cinc2017_val']['wall_seconds']}s", flush=True)

    report = {
        "status": (
            "VALIDATION-ONLY baselines for Q1; NOT TEST confirmatory; "
            "fold 10 and CinC TEST split 80-99 never read/listed/extracted"
        ),
        "generated_at_unix": time.time(),
        "gate_version": GATE_VERSION,
        "gate_m": 8,
        "gate_k": 4,
        "total_wall_seconds": round(time.time() - t_start, 2),
        "definitions": {
            "beacon_pooled_v2": (
                "PooledTransportExplainer m=8 k=4 (>=2 donor records), "
                "standard config, target=1-pred; L3+^pool = issued AND "
                "pooled_transport_pass AND specificity_calibrated"
            ),
            "a_random_same_length_donor": (
                "one random interval per case: length uniform over BEAT "
                "length grid (<= max_changed_fraction*T), start uniform over "
                "valid positions; splice same working donor pool[:2][0] with "
                "taper=2; no model search; issued = both working donors "
                "(pool[:2]) flip query model to target (BEACON working "
                "criterion); single donor0 flip reported separately; gates "
                "evaluated on interval mask with shared donor bank and "
                "wrapped gates"
            ),
            "b_random_donor_fragment": (
                "same random interval length/start distribution (independent "
                "per-case RNG); donor window uniformly sampled from the "
                "target-class donor pool for the case; splice donor[interval] "
                "with taper=2; no model search; issued = edit flips query "
                "model; gates evaluated on interval mask"
            ),
            "c_zero_fill_occlusion": (
                "same random interval length/start distribution; interval "
                "samples set to zeros; no donor splice; no model search; "
                "issued = zero-filled edit flips query model; shared gates "
                "evaluated on interval mask (donor-splice gate semantics)"
            ),
            "d_random_top25": (
                "uniform random K=ceil(0.25*n)=50 subset of the 200 BEACON "
                "cases; precision = selected L3+^pool / K; hypergeometric "
                "exact reference plus B=10000 simulation; compared to fixed "
                "margin policy (issued margin descending, unissued -inf)"
            ),
            "issued_fraction_baselines": (
                "baselines issue a candidate interval for all 200 cases "
                "(proposed_fraction=1.0); issued/raw_flip counts cases where "
                "the proposed edit flips the query model to target"
            ),
            "seeds": {
                "case_card_seed_base": CASE_SEED_BASE,
                "a": BASE_SEED_A, "b": BASE_SEED_B, "c": BASE_SEED_C,
                "random_top25": RANDOM_TOP25_SEED,
            },
            "config": CONFIG_KW,
            "valid_length_grid": VALID_LENGTHS,
        },
        "code_versions": {
            "run_baselines.py_sha256": _sha256(Path(__file__)),
            "explainer.py_sha256": _sha256(
                ROOT / "beaconxai" / "explainer.py"
            ),
            "pool_transport_wrapper.py_sha256": _sha256(
                CINC / "pool_transport_wrapper.py"
            ),
            "ptbxl_models.py_sha256": _sha256(
                EXT_PTBXL / "ptbxl_models.py"
            ),
            "run_preflight.py_sha256": _sha256(CINC / "run_preflight.py"),
            "ptbxl_beat_diag_runner_sha256": _sha256(
                OLD / "run_beat_diag.py"
            ),
        },
        "datasets": datasets,
    }
    (out_dir / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        _render_summary(report), encoding="utf-8"
    )
    print(f"[artifacts] out={out_dir} total={report['total_wall_seconds']}s",
          flush=True)


if __name__ == "__main__":
    main()
