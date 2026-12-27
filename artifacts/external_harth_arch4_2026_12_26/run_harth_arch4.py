#!/usr/bin/env python3
"""HARTH TRAIN/val preflight for arch4 working-panel voting (+ fallback).

Scope: fit/donor/val subjects ONLY.  Reuses the exact HARTH preflight pools,
model, donor bank and val cases from `artifacts/external_harth_2026_12_26/`
(read-only).  Applies `arch4_wrapper.Arch4Explainer` (working panel 6 nearest
target donors >=3/6, disjoint pooled held-out m=8/k=4, deterministic fallback
to baseline when eligible pool <14 or <2 distinct donor records).

No TEST subjects, no windows.npz, no new data download, no edits outside this
artifact directory, no commit.  Writes only inside this directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARTH_PREFLIGHT = HERE.parent / "external_harth_2026_12_26"
sys.path.insert(0, "/tmp/opencode/harth_pydeps")
sys.path.insert(0, str(HARTH_PREFLIGHT))
sys.path.insert(0, str(ROOT))

import harth_io as hio  # noqa: E402
import harth_windows as hwin  # noqa: E402
import run_preflight as rp  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402

sys.path.insert(0, str(HERE))
from arch4_wrapper import Arch4Explainer  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    select_pooled_heldout,
)
from ptbxl_models import make_model  # noqa: E402

PANEL = 6
VOTE = 3
TRANSPORT_M = 8
TRANSPORT_K = 4
SUPPORT_NEEDED = PANEL + TRANSPORT_M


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


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deep_equal(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(_deep_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(_deep_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) <= tol
    return a == b


class Logger:
    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[harth_arch4] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def make_case_cfg(ci: int) -> BeaconConfig:
    return BeaconConfig(
        **rp.CONFIG_KW, seed=int(rp.CASE_SEED + ci)
    )


def _shortage_row(
    ci: int,
    rec: dict[str, Any],
    *,
    pred: int,
    target: int,
    probs: np.ndarray,
    margin: float,
    pool_info: dict[str, Any],
    msg: str,
    model_calls: int,
    seconds: float,
) -> dict[str, Any]:
    return {
        "case_index": ci,
        "subject_id": rec["subject_id"],
        "recording": rec["recording"],
        "window_start": int(rec["window_start"]),
        "window_start_time_s": float(rec["window_start_time_s"]),
        "activity": rec["activity"],
        "pre_z_std": float(rec["pre_z_std"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "margin_before": margin,
        "issued": False,
        "transport_pass": False,
        "specificity_calibrated": False,
        "flip_count": None,
        "flip_rate": None,
        "pooled_donor_codes": [],
        "n_distinct_pooled_donor_subjects": 0,
        "pooled_heldout_donor_indices": [],
        "pooled_donor_shortage": True,
        "shortage_message": msg,
        "working_donor_indices": [],
        "heldout_donor_indices": [],
        "n_working_donors": 0,
        "L3plus_pool": False,
        "L4plus_pool": False,
        "L5plus_pool": False,
        "level": 0,
        "failure_reason": "pooled_donor_shortage",
        "gates": {},
        "intervals": [],
        "mask_length": 0,
        "n_candidate_masks": None,
        "n_working_candidates": None,
        "n_audited_candidates": None,
        "model_calls": int(model_calls),
        "seconds": round(seconds, 3),
        **pool_info,
    }


def run_one_case(
    model,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_codes: list[int],
    val_X: np.ndarray,
    rec: dict[str, Any],
    ci: int,
) -> dict[str, Any]:
    if int(rec["case_index"]) != ci:
        raise RuntimeError("val case_index alignment failure")
    x = val_X[ci]
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    ps = np.sort(np.asarray(probs, dtype=float))[::-1]
    margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
    cfg = make_case_cfg(ci)
    ex = Arch4Explainer(
        model, donor_X, donor_y, donor_records=donor_codes, config=cfg,
        transport_m=TRANSPORT_M, transport_k=TRANSPORT_K,
        working_panel_size=PANEL, working_vote_threshold=VOTE,
        fallback_enabled=True,
    )
    pool_ids = [int(v) for v in ex._donor_indices(target, x)]
    n_pool = len(pool_ids)
    n_distinct_pool = len({int(donor_codes[i]) for i in pool_ids})
    insufficient = bool(
        n_pool < SUPPORT_NEEDED or n_distinct_pool < 2
    )
    expected_fallback = insufficient
    pool_info = {
        "fallback_used": expected_fallback,
        "insufficient_donor_support": bool(insufficient),
        "pool_eligible_donors": int(n_pool),
        "pool_distinct_donor_records": int(n_distinct_pool),
        "support_needed_donors": int(SUPPORT_NEEDED),
    }
    calls0 = ex.model_calls
    t0 = time.time()
    try:
        card = ex.explain(x, target=target, source_id=ci)
    except RuntimeError as exc:
        elapsed = time.time() - t0
        msg = str(exc)
        if ("eligible held-out donors" in msg
                or "pooled held-out donors" in msg):
            if not expected_fallback:
                raise RuntimeError(
                    f"shortage with sufficient support at case {ci}: {msg}"
                )
            return _shortage_row(
                ci, rec, pred=pred, target=target, probs=probs,
                margin=margin, pool_info=pool_info, msg=msg,
                model_calls=ex.model_calls - calls0, seconds=elapsed,
            )
        raise
    elapsed = time.time() - t0
    cd = card.to_dict()
    if int(cd.get("target_class")) != target:
        raise RuntimeError(f"target mismatch at case {ci}")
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
    tp = bool(cand.get("transport_pass", False))
    if bool(gates.get("transport_pass", False)) != tp:
        raise RuntimeError(f"gate/candidate transport mismatch at case {ci}")
    if cd.get("candidates"):
        if cand.get("pooled_transport_gate_version") != GATE_VERSION:
            raise RuntimeError(f"unexpected gate version at case {ci}")
    elif bool(cd.get("issued")) or tp:
        raise RuntimeError(
            f"issued/transport without audited candidates at case {ci}")
    spec = bool(gates.get("specificity_calibrated", False))
    issued = bool(cd.get("issued"))
    l3 = bool(issued and tp and spec)
    minimal = bool(gates.get("minimal", False))
    seam = bool(gates.get("seam_pass", False))
    noise = bool(gates.get("noise_stable", False))
    delay = bool(gates.get("delay_pass_unchanged", False))
    l4 = bool(l3 and minimal and seam and noise)
    l5 = bool(l4 and delay)
    work_idx = [int(v) for v in cd.get("working_donor_indices", [])]
    held_idx = [int(v) for v in cd.get("heldout_donor_indices", [])]
    donor_codes_sel = [
        int(v) for v in cand.get("pooled_heldout_donor_records", [])
    ]
    donor_idx = [
        int(v) for v in cand.get("pooled_heldout_donor_indices", [])
    ]
    counts = cd.get("counts", {})
    if bool(counts.get("fallback_to_baseline")) != expected_fallback:
        raise RuntimeError(f"fallback flag mismatch at case {ci}")
    if int(counts.get("pool_eligible_donors", -1)) != n_pool:
        raise RuntimeError(f"pool size mismatch at case {ci}")
    if int(counts.get("pool_distinct_donor_records", -1)) != n_distinct_pool:
        raise RuntimeError(f"pool records mismatch at case {ci}")
    if bool(counts.get("insufficient_donor_support")) != insufficient:
        raise RuntimeError(f"insufficient flag mismatch at case {ci}")
    if issued:
        wpn = 2 if expected_fallback else PANEL
        if work_idx != pool_ids[:wpn]:
            raise RuntimeError(
                f"working panel mismatch at case {ci}: "
                f"{work_idx} != {pool_ids[:wpn]}")
        if held_idx != pool_ids[wpn:wpn + 2]:
            raise RuntimeError(f"held-out panel mismatch at case {ci}")
        if expected_fallback:
            if (int(counts.get("working_panel_size", -1)) != 2
                    or int(counts.get("working_vote_threshold", -1)) != 2):
                raise RuntimeError(f"fallback panel counts wrong at {ci}")
        else:
            if (int(counts.get("working_panel_size", -1)) != PANEL
                    or int(counts.get("working_vote_threshold", -1)) != VOTE):
                raise RuntimeError(f"voting panel counts wrong at {ci}")
        exp_pooled = select_pooled_heldout(
            pool_ids, work_idx, donor_codes, m=TRANSPORT_M)
        if donor_idx != exp_pooled:
            raise RuntimeError(
                f"pooled donor mismatch at case {ci}: "
                f"{donor_idx} != {exp_pooled}")
        if not set(donor_idx).isdisjoint(set(work_idx)):
            raise RuntimeError(
                f"pooled heldout overlaps working at case {ci}")
        if len({int(donor_codes[i]) for i in donor_idx}) < 2:
            raise RuntimeError(
                f"pooled heldout single donor record at case {ci}")
        if donor_idx != pool_ids[wpn:wpn + TRANSPORT_M] and not (
            donor_idx[:TRANSPORT_M - 1] == pool_ids[wpn:wpn + TRANSPORT_M - 1]
            and donor_idx[-1] in pool_ids[wpn + TRANSPORT_M - 1:]
        ):
            raise RuntimeError(
                f"pooled donor panel not first eligible at case {ci}")
    return {
        "case_index": ci,
        "subject_id": rec["subject_id"],
        "recording": rec["recording"],
        "window_start": int(rec["window_start"]),
        "window_start_time_s": float(rec["window_start_time_s"]),
        "activity": rec["activity"],
        "pre_z_std": float(rec["pre_z_std"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
        "margin_before": margin,
        "issued": issued,
        "transport_pass": tp,
        "specificity_calibrated": spec,
        "flip_count": cand.get("pooled_transport_flip_count"),
        "flip_rate": cand.get("pooled_transport_flip_rate"),
        "pooled_donor_codes": donor_codes_sel,
        "n_distinct_pooled_donor_subjects": len(set(donor_codes_sel)),
        "pooled_heldout_donor_indices": donor_idx,
        "pooled_donor_shortage": False,
        "working_donor_indices": work_idx,
        "heldout_donor_indices": held_idx,
        "n_working_donors": len(work_idx),
        "L3plus_pool": l3,
        "L4plus_pool": l4,
        "L5plus_pool": l5,
        "level": int(cd.get("verification_level", 0)),
        "failure_reason": str(cd.get("failure_reason")),
        "gates": gates,
        "intervals": sel_iv,
        "mask_length": int(sum(b - a for a, b in sel_iv)),
        "n_candidate_masks": counts.get("n_candidate_masks"),
        "n_working_candidates": counts.get("n_working_candidates"),
        "n_audited_candidates": counts.get("n_audited_candidates"),
        "model_calls": int(counts.get(
            "model_calls", ex.model_calls - calls0)),
        "seconds": round(elapsed, 3),
        **pool_info,
    }


def verify_alignment(
    donor_X, donor_y, donor_codes, donor_meta, val_X, val_meta, model,
    baseline_dir: Path, log: Logger,
) -> dict[str, Any]:
    base_results = json.loads(
        (baseline_dir / "preflight_results.json").read_text("utf-8"))
    base_report = json.loads(
        (baseline_dir / "report.json").read_text("utf-8"))
    if len(base_results) != len(val_X):
        raise RuntimeError("val case count differs from baseline")
    max_diff = 0.0
    val_proba = model.predict_proba(val_X)
    for ci, (r, rec) in enumerate(zip(base_results, val_meta)):
        if int(r["case_index"]) != ci:
            raise RuntimeError(f"baseline case_index mismatch {ci}")
        for k in ("subject_id", "recording", "activity"):
            if str(r[k]) != str(rec[k]):
                raise RuntimeError(f"val meta {k} mismatch at {ci}")
        for k in ("window_start", "y"):
            if int(r[k]) != int(rec[k]):
                raise RuntimeError(f"val meta {k} mismatch at {ci}")
        if abs(float(r["window_start_time_s"])
               - float(rec["window_start_time_s"])) > 1e-12:
            raise RuntimeError(f"val meta time mismatch at {ci}")
        if np.isfinite(r["pre_z_std"]) and abs(
                float(r["pre_z_std"]) - float(rec["pre_z_std"])) > 1e-12:
            raise RuntimeError(f"val meta pre_z_std mismatch at {ci}")
        probs = val_proba[ci]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        if pred != int(r["pred"]) or target != int(r["target"]):
            raise RuntimeError(f"model pred/target differs at case {ci}")
        d = max(
            abs(float(a) - float(b))
            for a, b in zip(probs, r["probs_before"])
        )
        max_diff = max(max_diff, d)
        if d > 1e-12:
            raise RuntimeError(f"probs_before differs at case {ci}: {d}")
        if abs(margin - float(r["margin_before"])) > 1e-12:
            raise RuntimeError(f"margin_before differs at case {ci}")
    val_pred = np.argmax(val_proba, axis=1)
    val_y = np.asarray([int(m["y"]) for m in val_meta], dtype=int)
    val_acc = float(np.mean(val_pred == val_y))
    if abs(val_acc - float(base_report["val_metrics"]["accuracy"])) > 1e-12:
        raise RuntimeError("val accuracy differs from baseline")
    npz = np.load(baseline_dir / "frozen_artifacts" / "donor_windows_harth.npz")
    checks = {
        "donor_X_equal": bool(np.array_equal(donor_X, npz["X"])),
        "donor_y_equal": bool(np.array_equal(donor_y, npz["y"])),
        "donor_codes_equal": bool(np.array_equal(
            np.asarray(donor_codes), npz["donor_codes"])),
        "donor_subject_id_equal": bool(
            [str(m["subject_id"]) for m in donor_meta]
            == [str(v) for v in npz["subject_id"]]),
        "donor_recording_equal": bool(
            [str(m["recording"]) for m in donor_meta]
            == [str(v) for v in npz["recording"]]),
        "donor_window_start_equal": bool(np.array_equal(
            np.asarray([int(m["window_start"]) for m in donor_meta],
                       dtype=int),
            np.asarray(npz["window_start"], dtype=int))),
    }
    for k, ok in checks.items():
        if not ok:
            raise RuntimeError(f"baseline donor alignment failed: {k}")
    with open(baseline_dir / "frozen_artifacts"
              / "model_extra_trees_current12_harth.pkl", "rb") as fh:
        base_model = pickle.load(fh)
    max_model_diff = 0.0
    for name, arr in (("val_X", val_X), ("donor_X", donor_X)):
        p_new = model.predict_proba(arr)
        p_old = base_model.predict_proba(arr)
        dd = float(np.max(np.abs(p_new - p_old)))
        max_model_diff = max(max_model_diff, dd)
        if dd > 1e-12:
            raise RuntimeError(
                f"refit model differs from baseline pkl on {name}: {dd}")
    log(
        "alignment OK: model probs vs baseline pkl max_diff="
        f"{max_model_diff:.2e}; val probs vs baseline results "
        f"max_diff={max_diff:.2e}; val_acc={val_acc:.4f}; donor bank exact"
    )
    return {
        "baseline_dir": str(baseline_dir),
        "val_cases": len(val_X),
        "val_acc": val_acc,
        "max_abs_model_prob_diff_vs_baseline_pkl": max_model_diff,
        "max_abs_val_prob_diff_vs_baseline_results": max_diff,
        "donor_npz_alignment": checks,
        "donor_npz_sha256": _sha(
            baseline_dir / "frozen_artifacts" / "donor_windows_harth.npz"),
        "model_pkl_sha256": _sha(
            baseline_dir / "frozen_artifacts"
            / "model_extra_trees_current12_harth.pkl"),
        "baseline_report_sha256": _sha(baseline_dir / "report.json"),
        "baseline_results_sha256": _sha(
            baseline_dir / "preflight_results.json"),
    }


def compute_gate_conditions(vm: dict[str, Any]) -> dict[str, Any]:
    conds = {
        "G1_val_acc_ge_0.75": {
            "value": round(vm["accuracy"], 6),
            "threshold": rp.GATE["G1_acc"],
            "pass": bool(vm["accuracy"] >= rp.GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": round(vm["L3plus_rate"], 6),
            "count": vm["L3plus_count"],
            "threshold": rp.GATE["G2_L3plus"],
            "threshold_0.30_descriptive_pass": bool(
                vm["L3plus_rate"] >= 0.30),
            "pass": bool(vm["L3plus_rate"] >= rp.GATE["G2_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": round(vm["transport_among_issued_rate"], 6),
            "count": vm["transport_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": rp.GATE["G3_transport_issued"],
            "pass": bool(vm["transport_among_issued_rate"]
                         >= rp.GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": round(vm["specificity_among_issued_rate"], 6),
            "count": vm["specificity_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": rp.GATE["G4_specificity_issued"],
            "pass": bool(vm["specificity_among_issued_rate"]
                         >= rp.GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "value": vm["issued_count"],
            "fraction": round(vm["issued_fraction"], 6),
            "min_count": rp.GATE["G5_issued_count"],
            "min_fraction": rp.GATE["G5_issued_fraction"],
            "pass": bool(
                vm["issued_count"] >= rp.GATE["G5_issued_count"]
                and vm["issued_fraction"] >= rp.GATE["G5_issued_fraction"]),
        },
    }
    return conds


def verify_fallback_and_determinism(
    results, base_results, model, donor_X, donor_y, donor_codes,
    val_X, val_meta, log: Logger,
) -> dict[str, Any]:
    bad_fb = []
    bad_nofb = []
    for r in results:
        fb = bool(r["fallback_used"])
        insuff = (int(r["pool_eligible_donors"]) < SUPPORT_NEEDED
                  or int(r["pool_distinct_donor_records"]) < 2)
        if fb and not insuff:
            bad_fb.append(int(r["case_index"]))
        if (not fb) and insuff:
            bad_nofb.append(int(r["case_index"]))
    fb_cases = [r for r in results if r["fallback_used"]]
    base_by = {int(b["case_index"]): b for b in base_results}
    mismatches = []
    keys = (
        "issued", "transport_pass", "specificity_calibrated",
        "flip_count", "flip_rate", "pooled_donor_codes", "L3plus_pool",
        "L4plus_pool", "L5plus_pool", "level", "failure_reason",
        "gates", "intervals", "mask_length",
    )
    for r in fb_cases:
        b = base_by[int(r["case_index"])]
        for k in keys:
            if not _deep_equal(r[k], b[k]):
                mismatches.append(
                    f"case {r['case_index']} {k}: {r[k]!r} != {b[k]!r}")
    if bad_fb or bad_nofb or mismatches:
        raise RuntimeError(
            f"fallback verification failed: bad_fb={bad_fb[:5]} "
            f"bad_nofb={bad_nofb[:5]} mism={mismatches[:5]}")
    pads = [int(r["pool_eligible_donors"]) for r in results]
    pad_recs = [int(r["pool_distinct_donor_records"]) for r in results]
    # Determinism: first issued, first unissued, first fallback (if any).
    picks = []
    for pred in (
        lambda r: r["issued"],
        lambda r: not r["issued"] and not r["fallback_used"],
        lambda r: r["fallback_used"],
    ):
        for r in results:
            if pred(r) and int(r["case_index"]) not in picks:
                picks.append(int(r["case_index"]))
                break
    picks = picks[:3]
    by_ci = {int(r["case_index"]): r for r in results}
    det_diffs = {}
    for ci in picks:
        rerun = run_one_case(
            model, donor_X, donor_y, donor_codes, val_X, val_meta[ci], ci)
        stored = by_ci[ci]
        diffs = []
        for k in sorted(set(stored) | set(rerun)):
            if k == "seconds":
                continue
            if k not in stored or k not in rerun:
                diffs.append(k)
            elif not _deep_equal(stored[k], rerun[k]):
                diffs.append(k)
        det_diffs[str(ci)] = diffs
    det_ok = all(not v for v in det_diffs.values())
    if not det_ok:
        raise RuntimeError(f"determinism failed: {det_diffs}")
    log(
        "fallback OK: n_fallback="
        f"{len(fb_cases)} fallback_on_sufficient=0 "
        "no_fallback_on_insufficient=0; pool size range "
        f"[{min(pads)},{max(pads)}] distinct records [{min(pad_recs)},"
        f"{max(pad_recs)}]; determinism picks={picks} passed={det_ok}"
    )
    return {
        "n_fallback": len(fb_cases),
        "fallback_case_indices": [int(r["case_index"]) for r in fb_cases],
        "fallback_issued_cases": int(sum(
            1 for r in fb_cases if r["issued"])),
        "fallback_shortage_cases": int(sum(
            1 for r in fb_cases if r["pooled_donor_shortage"])),
        "fallback_on_sufficient": bad_fb,
        "no_fallback_on_insufficient": bad_nofb,
        "fallback_vs_baseline_exact_matches": len(fb_cases)
        if not mismatches else 0,
        "fallback_vs_baseline_mismatches": mismatches[:10],
        "pool_eligible_donors_min": min(pads),
        "pool_eligible_donors_max": max(pads),
        "pool_distinct_donor_records_min": min(pad_recs),
        "pool_distinct_donor_records_max": max(pad_recs),
        "hybrid_shortage_cases": int(sum(
            1 for r in results if r["pooled_donor_shortage"])),
        "determinism": {
            "performed": True,
            "case_indices": picks,
            "diffs": det_diffs,
            "passed": det_ok,
        },
    }


def baseline_comparison(
    vm: dict[str, Any], policy: dict[str, Any],
    base_report: dict[str, Any],
) -> dict[str, Any]:
    bvm = base_report["val_metrics"]
    bpol = base_report["fixed_policy_descriptive_val"]
    rows = {
        "accuracy": (vm["accuracy"], bvm["accuracy"]),
        "issued_count": (vm["issued_count"], bvm["issued_count"]),
        "issued_fraction": (vm["issued_fraction"], bvm["issued_fraction"]),
        "L3plus_count": (vm["L3plus_count"], bvm["L3plus_count"]),
        "L3plus_rate": (vm["L3plus_rate"], bvm["L3plus_rate"]),
        "L4plus_count": (vm["L4plus_count"], bvm["L4plus_count"]),
        "L5plus_count": (vm["L5plus_count"], bvm["L5plus_count"]),
        "transport_among_issued_count": (
            vm["transport_among_issued_count"],
            bvm["transport_among_issued_count"]),
        "transport_among_issued_rate": (
            vm["transport_among_issued_rate"],
            bvm["transport_among_issued_rate"]),
        "specificity_among_issued_count": (
            vm["specificity_among_issued_count"],
            bvm["specificity_among_issued_count"]),
        "specificity_among_issued_rate": (
            vm["specificity_among_issued_rate"],
            bvm["specificity_among_issued_rate"]),
        "policy_K": (policy["K"], bpol["K"]),
        "policy_selected_issued": (
            policy["selected_issued"], bpol["selected_issued"]),
        "policy_selected_hits_L3plus": (
            policy["selected_hits_L3plus"],
            bpol["selected_hits_L3plus"]),
        "policy_precision_hits_over_K": (
            policy["precision_hits_over_K"],
            bpol["precision_hits_over_K"]),
        "policy_coverage_issued_over_n": (
            policy["coverage_issued_over_n"],
            bpol["coverage_issued_over_n"]),
        "policy_all_K_issued": (
            policy["all_K_issued"], bpol["all_K_issued"]),
    }
    out = {}
    for k, (new, base) in rows.items():
        if isinstance(new, bool) or isinstance(base, bool):
            out[k] = {"arch4": bool(new), "baseline": bool(base),
                      "changed": bool(new) != bool(base)}
        else:
            out[k] = {
                "arch4": new,
                "baseline": base,
                "delta": float(new) - float(base),
            }
    out["failure_reason_counts"] = {
        "arch4": vm["failure_reason_counts"],
        "baseline": bvm["failure_reason_counts"],
    }
    return out


def render_summary(report: dict[str, Any]) -> str:
    g = report["gate_conditions"]
    vm = report["val_metrics"]
    pol = report["fixed_policy_descriptive_val"]
    cmp = report["baseline_comparison"]
    fb = report["fallback_verification"]
    lines = [
        "# HARTH TRAIN/val preflight: arch4 working-panel voting (+ fallback)",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fit/donor/val only; TEST subjects S012,S024,S025,S026 and "
        "windows.npz never opened/read).",
        "",
        "Exploratory TRAIN/val only; NOT confirmatory; no freeze; no commit.",
        "",
        "## Architecture",
        "",
        "- Working panel: 6 nearest target-class donors `pool[:6]`,",
        "  working-success iff >= 3/6 flips; other gates use 6 working donors;",
        "  seam/delay held-out `pool[6:8]`; pooled transport m=8,k=4 on",
        "  `pool[6:14]` disjoint from working panel.",
        "- Deterministic fallback to baseline (2 working 2/2, held-out",
        "  `pool[2:4]`, pooled `pool[2:10]`) iff eligible target donor pool",
        "  < 14 or distinct donor records < 2; per-card; no tuning.",
        "",
        "## Same HARTH base verified against preflight",
        "",
        f"- model `{report['model']}`; gate `{report['gate_version']}`;",
        f"- val cases n={report['alignment']['val_cases']}; "
        f"val_acc={report['alignment']['val_acc']:.4f};",
        f"- max |refit model pkl prob diff| = "
        f"{report['alignment']['max_abs_model_prob_diff_vs_baseline_pkl']:.2e};",
        f"- max |val prob diff vs baseline results| = "
        f"{report['alignment']['max_abs_val_prob_diff_vs_baseline_results']:.2e};",
        "- donor bank npz exact match; TEST accessed: 0; "
        "windows.npz accessed: False.",
        "",
        "## Val metrics: arch4 vs baseline",
        "",
        "| metric | arch4 | baseline | delta |",
        "|---|---:|---:|---:|",
    ]
    def row(label, key, fmt="{:.4f}"):
        d = cmp[key]
        if "delta" in d:
            lines.append(
                f"| {label} | {fmt.format(d['arch4'])} | "
                f"{fmt.format(d['baseline'])} | "
                f"{fmt.format(d['delta'])} |")
        else:
            lines.append(
                f"| {label} | {d['arch4']} | {d['baseline']} | "
                f"{'changed' if d['changed'] else 'same'} |")
    row("val accuracy", "accuracy")
    row("issued count / n", "issued_count", "{:.0f}")
    row("issued fraction", "issued_fraction")
    row("L3+^pool count", "L3plus_count", "{:.0f}")
    row("L3+^pool rate", "L3plus_rate")
    row("L4+^pool count", "L4plus_count", "{:.0f}")
    row("L5+^pool count", "L5plus_count", "{:.0f}")
    row("transport among issued", "transport_among_issued_count", "{:.0f}")
    row("transport rate (issued)", "transport_among_issued_rate")
    row("specificity among issued", "specificity_among_issued_count", "{:.0f}")
    row("specificity rate (issued)", "specificity_among_issued_rate")
    row("policy top25 selected issued", "policy_selected_issued", "{:.0f}")
    row("policy top25 hits", "policy_selected_hits_L3plus", "{:.0f}")
    row("policy top25 precision", "policy_precision_hits_over_K")
    row("policy top25 coverage", "policy_coverage_issued_over_n")
    row("policy all_K_issued", "policy_all_K_issued")
    lines += [
        "",
        f"- arch4 transport: {vm['transport_among_issued_count']}/"
        f"{vm['issued_count']}; specificity: "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']}; "
        f"L3+: {vm['L3plus_count']}/{vm['n_cases']}; issued: "
        f"{vm['issued_count']}/{vm['n_cases']}.",
        f"- arch4 failure reasons: {vm['failure_reason_counts']}",
        f"- baseline failure reasons: "
        f"{cmp['failure_reason_counts']['baseline']}",
        f"- arch4 mask lengths issued: {vm['mask_length_counts']}",
        f"- arch4 per-class: {vm['by_true_class']}",
        f"- arch4 pred==true strat: {vm['stratified_pred_eq_true']}",
        f"- arch4 per-subject: {vm['per_subject']}",
        f"- arch4 pooled donor distinct subjects: "
        f"{vm['pooled_donor_subjects_distinct_counts']}; "
        f"min={vm['min_pooled_donor_subjects_issued']}",
        f"- arch4 L3+ top-1-subject share: "
        f"{vm['L3plus_hits_top_subject_share']}",
        "",
        "## Fixed gate-blind margin policy top25 (descriptive)",
        "",
        f"- K={pol['K']}; selected issued={pol['selected_issued']}; "
        f"hits={pol['selected_hits_L3plus']}; "
        f"precision={pol['precision_hits_over_K']:.4f}; "
        f"coverage={pol['coverage_issued_over_n']:.4f}; "
        f"all_K_issued={pol['all_K_issued']}; "
        f"criterion2>=0.80={pol['criterion2_descriptive_pass_ge0.80']}",
        f"- random top25 control: {report['random_policy_control']}",
        "",
        "## No-burn gate (pre-registered; no tuning)",
        "",
        "| condition | value | threshold | pass |",
        "|---|---|---|---|",
    ]
    for k, v in g.items():
        thr = v.get("threshold", v.get("min_count", ""))
        if "fraction" in v:
            val = f"{v['value']} ({v['fraction']})"
            thr = f">={v['min_count']} and >={v['min_fraction']}"
        else:
            val = v["value"]
        lines.append(f"| {k} | {val} | {thr} | {v['pass']} |")
    lines += [
        "",
        "## Fallback and determinism verification",
        "",
        f"- fallback cases: {fb['n_fallback']}; issued among fallback: "
        f"{fb['fallback_issued_cases']}; shortage: "
        f"{fb['fallback_shortage_cases']}; hybrid shortage total: "
        f"{fb['hybrid_shortage_cases']}",
        f"- pool eligible donors range: "
        f"[{fb['pool_eligible_donors_min']},{fb['pool_eligible_donors_max']}]; "
        f"distinct records range: "
        f"[{fb['pool_distinct_donor_records_min']},"
        f"{fb['pool_distinct_donor_records_max']}]",
        f"- fallback predicate violations: on_sufficient="
        f"{fb['fallback_on_sufficient']} "
        f"no_fallback_on_insufficient={fb['no_fallback_on_insufficient']}",
        f"- fallback vs baseline exact matches: "
        f"{fb['fallback_vs_baseline_exact_matches']}/"
        f"{fb['n_fallback']}; mismatches: "
        f"{fb['fallback_vs_baseline_mismatches']}",
        f"- determinism: {fb['determinism']}",
        "",
        "## Caveats / disclosure",
        "",
    ]
    for c in report["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(hio.CACHE_DEFAULT))
    ap.add_argument(
        "--baseline-dir", default=str(HARTH_PREFLIGHT))
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    cache = Path(args.cache)
    baseline_dir = Path(args.baseline_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "run.log")
    t_start = time.time()
    timings: dict[str, float] = {}
    log(
        f"arch4=A_FB panel={PANEL} vote={VOTE} m={TRANSPORT_M} "
        f"k={TRANSPORT_K} fallback_enabled=True model={rp.MODEL_NAME}"
    )

    # 1. Verify split/cache/manifest and allowed-only window pools.
    t0 = time.time()
    split_path = rp.PROTOCOL_DIR / "subject_split_manifest.json"
    hio.verify_split_manifest(split_path)
    src_man = rp.verify_cache_and_manifest(baseline_dir, cache)
    src_meta = rp.verify_source_metadata()
    if set(hio.TEST_SUBJECTS) & set(rp.ALLOWED_SUBJECTS):
        raise hio.TestGuardError("TEST subject in allowed list")
    timings["verify_source_s"] = round(time.time() - t0, 2)
    log(
        "split + 18 cached allowed files + metadata verified; "
        "TEST accessed: 0"
    )

    # 2. Rebuild the exact same fit/donor/val pools as preflight.
    t0 = time.time()
    pools: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        raw = hwin.build_arm_pool(arm, str(cache), rp.ALLOWED_SUBJECTS)
        for sid, st in raw["stats"]["per_subject"].items():
            exp_rows = src_meta["allowed_subject_rows"][sid]
            if int(st["rows"]) != int(exp_rows):
                raise RuntimeError(
                    f"row count mismatch for {sid}: {st['rows']} != "
                    f"{exp_rows}")
        sampled = hwin.sample_arm(raw, rp.CAPS[arm], rp.SEED_BASE[arm])
        avail_c = raw["stats"]["windows_available_by_class"]
        samp_c = sampled["sampled_by_class"]
        subj_c = sampled["subjects_sampled_by_class"]
        if arm == "donor":
            if (avail_c["0"] < 10 or avail_c["1"] < 10
                    or samp_c["0"] < 10 or samp_c["1"] < 10):
                raise RuntimeError(f"donor availability failed: {avail_c}")
            if len(subj_c["0"]) < 2 or len(subj_c["1"]) < 2:
                raise RuntimeError(
                    f"donor class subject spans <2: {subj_c}")
        if arm == "val" and sampled["n_sampled"] < 40:
            raise RuntimeError(f"val n={sampled['n_sampled']} < 40")
        pools[arm] = sampled
        log(
            f"pool arm={arm} avail={avail_c} sampled={samp_c} "
            f"subjects={sampled['subjects_sampled']}"
        )
    sampled_sets = {
        arm: {m["subject_id"] for m in pools[arm]["meta"]}
        for arm in ("fit", "donor", "val")
    }
    for arm, ids in sampled_sets.items():
        if not ids <= set(hio.ARMS[arm]):
            raise RuntimeError(f"sampled subject outside arm {arm}")
        if ids & hio.TEST_SUBJECTS:
            raise hio.TestGuardError(f"TEST subject sampled in {arm}")
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if sampled_sets[a] & sampled_sets[b]:
            raise RuntimeError(f"sampled subject overlap {a}/{b}")
    timings["pools_s"] = round(time.time() - t0, 2)

    fit_X, fit_y = pools["fit"]["X"], pools["fit"]["y"]
    donor_X, donor_y = pools["donor"]["X"], pools["donor"]["y"]
    val_X, val_y = pools["val"]["X"], pools["val"]["y"]
    val_meta = pools["val"]["meta"]
    donor_codes = [int(m["subject_id"][1:]) for m in pools["donor"]["meta"]]
    if len(donor_X) != 400 or len(val_X) != 200 or len(fit_X) != 1600:
        raise RuntimeError(
            f"pool sizes differ from preflight: {len(fit_X)}/"
            f"{len(donor_X)}/{len(val_X)}")

    # 3. Refit model and verify alignment with baseline artifacts.
    t0 = time.time()
    model = make_model(rp.MODEL_NAME, fit_X, fit_y)
    timings["model_fit_s"] = round(time.time() - t0, 2)
    if list(np.asarray(model.classes_).tolist()) != [0, 1]:
        raise RuntimeError("model classes_ != [0,1]")
    alignment = verify_alignment(
        donor_X, donor_y, donor_codes, pools["donor"]["meta"],
        val_X, val_meta, model, baseline_dir, log,
    )

    # 4. Run arch4 on the same 200 val cases.
    t0 = time.time()
    results: list[dict[str, Any]] = []
    for ci in range(len(val_meta)):
        results.append(run_one_case(
            model, donor_X, donor_y, donor_codes, val_X,
            val_meta[ci], ci,
        ))
        if (ci + 1) % 10 == 0 or ci == 0:
            log(
                f"val card {ci + 1}/{len(val_meta)} "
                f"({time.time() - t0:.1f}s)"
            )
    timings["val_cards_s"] = round(time.time() - t0, 2)

    # 5. Summaries, comparisons, verification, gate.
    vm = rp.summarize_val(results, val_y)
    policy = rp.evaluate_fixed_policy(results)
    rand_ctrl = rp.random_policy_control(results)
    boot = rp.cluster_bootstrap_descriptive(results)
    t0 = time.time()
    rng_perm = np.random.default_rng(rp.LABEL_PERM_SEED)
    fit_y_perm = rng_perm.permutation(fit_y)
    model_perm = make_model(rp.MODEL_NAME, fit_X, fit_y_perm)
    perm_val_acc = float(np.mean(
        np.argmax(model_perm.predict_proba(val_X), axis=1) == val_y))
    timings["label_permutation_s"] = round(time.time() - t0, 2)

    base_results = json.loads(
        (baseline_dir / "preflight_results.json").read_text("utf-8"))
    base_report = json.loads(
        (baseline_dir / "report.json").read_text("utf-8"))
    fb_ver = verify_fallback_and_determinism(
        results, base_results, model, donor_X, donor_y, donor_codes,
        val_X, val_meta, log,
    )
    gate_conditions = compute_gate_conditions(vm)
    gate_pass = all(v["pass"] for v in gate_conditions.values())
    status_outcome = (
        "TRAIN_PREFLIGHT_PASSED_TEST_LOCK_ELIGIBLE" if gate_pass
        else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    )
    readme = (
        "Gate PASS: architecture meets the pre-registered no-burn gate on "
        "HARTH val; ready for a NEW frozen HARTH protocol/TEST review. "
        "This artifact does NOT freeze the protocol and does NOT open/read "
        "TEST; human authorization still required."
        if gate_pass else
        "Gate FAIL: architecture does NOT meet the no-burn gate on HARTH "
        "val; do not burn TEST; keep as negative/exploratory result."
    )
    comparison = baseline_comparison(vm, policy, base_report)
    caveats = [
        "Exploratory TRAIN/val only, NOT confirmatory; no TEST read/open; "
        "TEST subjects S012,S024,S025,S026 and windows.npz never accessed; "
        "no burn-log row; no freeze; no commit.",
        "Same caveats as baseline preflight: val has only 2 subject "
        "clusters (S017,S022), case-level criteria ignore clustering and "
        "are anti-conservative; subject-clustered bootstrap is coarse "
        "(inherited helper reports duplicated upper quantile; descriptive "
        "only).",
        "Windows are non-overlapping 100-row blocks from continuous rows; "
        "not a reproduction of mirror windows.npz / 1 s HAR paper numbers.",
        "Source is third-party HF mirror conversion at pinned commit; "
        "SHA-256 verified against HF x-linked-etag and schema/rows checked "
        "for the 18 allowed files only.",
        "Fallback threshold and panel/vote/m/k are fixed from dev arch4 "
        "protocol; no HARTH tuning; fixed margin policy is descriptive "
        "(top25, no top-up, not tuned on val).",
        "Protocol remains DRAFT; independent Reviewer/Hookkeeper sign-off "
        "not recorded; TEST one-shot burn requires lock + human "
        "authorization after gate PASS.",
    ]
    files_hashed = {
        "protocol.md": _sha(HERE / "protocol.md"),
        "run_harth_arch4.py": _sha(HERE / "run_harth_arch4.py"),
        "arch4_wrapper.py": _sha(HERE / "arch4_wrapper.py"),
        "explainer.py": _sha(ROOT / "beaconxai" / "explainer.py"),
        "pool_transport_wrapper.py": _sha(
            baseline_dir / "pool_transport_wrapper.py"),
        "harth_io.py": _sha(baseline_dir / "harth_io.py"),
        "harth_windows.py": _sha(baseline_dir / "harth_windows.py"),
        "ptbxl_models.py": _sha(baseline_dir / "ptbxl_models.py"),
        "run_preflight.py": _sha(baseline_dir / "run_preflight.py"),
    }
    timings["total_s"] = round(time.time() - t_start, 2)
    report: dict[str, Any] = {
        "dataset": "HARTH (UCI 779)",
        "model": rp.MODEL_NAME,
        "gate_version": GATE_VERSION,
        "architecture": {
            "name": "arch4_A_FB",
            "working_panel_size": PANEL,
            "working_vote_threshold": VOTE,
            "pooled_transport_m": TRANSPORT_M,
            "pooled_transport_k": TRANSPORT_K,
            "support_needed_donors": SUPPORT_NEEDED,
            "fallback_enabled": True,
            "fallback_rule": (
                "baseline (2 working 2/2, heldout pool[2:4], pooled "
                "pool[2:10]) iff eligible pool <14 or <2 distinct donor "
                "records"
            ),
            "source_wrapper": str(
                ROOT / "artifacts" / "dev_bench_arch4_2026_12_26"
                / "arch4_wrapper.py"),
        },
        "status_outcome": status_outcome,
        "gate_pass": bool(gate_pass),
        "status": "TRAIN_ONLY_PREFLIGHT_NOT_FROZEN_ARCH4",
        "readiness_note": readme,
        "protocol": str(HERE / "protocol.md"),
        "file_sha256": files_hashed,
        "config": {
            "T": hio.T,
            "C": len(hio.CHANNELS),
            "channels": hio.CHANNELS,
            "activity_map": hio.SELECTED_ACTIVITY_TO_Y,
            "caps_per_class": rp.CAPS,
            "seed_base": rp.SEED_BASE,
            "case_seed": rp.CASE_SEED,
            "random_policy_seed": rp.RANDOM_POLICY_SEED,
            "bootstrap_seed": rp.BOOTSTRAP_SEED,
            "label_permutation_seed": rp.LABEL_PERM_SEED,
            "beacon_config_kwargs": rp.CONFIG_KW,
            "gate_thresholds": rp.GATE,
            "fixed_policy": {
                "score": "margin_top1_top2_before if issued else -inf",
                "K": "ceil(0.25*n)",
                "top_up": False,
                "fitted_parameters": False,
            },
        },
        "source": {
            "repo": hio.REPO,
            "commit": hio.COMMIT,
            "allowed_subjects": rp.ALLOWED_SUBJECTS,
            "n_files": len(src_man["files"]),
            "total_bytes": int(src_man["total_bytes"]),
            "split_manifest_sha256": _sha(split_path),
            "metadata_checks": src_meta,
            "test_subjects_accessed": [],
            "windows_npz_accessed": False,
        },
        "pools": {
            arm: {
                "n_sampled": pools[arm]["n_sampled"],
                "sampled_by_class": pools[arm]["sampled_by_class"],
                "windows_available_by_class": pools[arm]["stats"][
                    "windows_available_by_class"],
                "subjects_sampled": pools[arm]["subjects_sampled"],
                "subjects_sampled_by_class": pools[arm][
                    "subjects_sampled_by_class"],
            }
            for arm in ("fit", "donor", "val")
        },
        "alignment": alignment,
        "val_metrics": vm,
        "gate_conditions": gate_conditions,
        "fixed_policy_descriptive_val": policy,
        "random_policy_control": rand_ctrl,
        "label_permutation_control": {
            "seed": rp.LABEL_PERM_SEED,
            "val_accuracy": perm_val_acc,
            "note": "descriptive control; never used for decisions",
        },
        "val_cluster_bootstrap_descriptive": boot,
        "baseline_comparison": comparison,
        "fallback_verification": fb_ver,
        "timings": timings,
        "caveats": caveats,
    }
    _write_json(out_dir / "arch4_results.json", results)
    _write_json(out_dir / "report.json", report)
    (out_dir / "summary.md").write_text(
        render_summary(report), encoding="utf-8")
    log(
        f"val_acc={vm['accuracy']:.4f} issued={vm['issued_count']}/"
        f"{vm['n_cases']} L3+={vm['L3plus_count']}/"
        f"{vm['n_cases']} ({vm['L3plus_rate']:.4f}) "
        f"transport={vm['transport_among_issued_count']}/"
        f"{vm['issued_count']} spec={vm['specificity_among_issued_count']}/"
        f"{vm['issued_count']} policy={policy['selected_hits_L3plus']}/"
        f"{policy['K']} gate={'PASS' if gate_pass else 'FAIL'}"
    )
    log(
        f"DONE total={timings['total_s']}s out=report.json "
        f"status={status_outcome}"
    )
    log.close()


if __name__ == "__main__":
    main()
