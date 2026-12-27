#!/usr/bin/env python3
"""CirCor / PhysioNet Challenge 2022 TRAIN-only preflight, arch4 voting.

Reads ONLY fit/donor/val WAV/HEA/TXT from the guarded cache
`/tmp/opencode/pcg2022` (never TEST patients, never .tsv).  Uses the frozen
patient-disjoint split manifest `artifacts/external_pcg2022_protocol_2026_12_27/
SPLIT_MANIFEST.json`, the preprocessing in `pcg_io.py` (4000->200 Hz polyphase,
T=200 non-overlap, per-window z-score), `extra_trees_current12`, and the
artifact-local `arch4_wrapper.Arch4Explainer` (working panel 6 >=3/6,
disjoint pooled held-out m=8/k=4, deterministic baseline fallback).

Writes ONLY inside this artifact directory.  No TEST, no aeon, no commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_DIR = ROOT / "artifacts" / "external_pcg2022_protocol_2026_12_27"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pcg_io as pio  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402

sys.path.insert(0, str(HERE))
from arch4_wrapper import Arch4Explainer  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    M_DONORS,
    K_THRESHOLD,
    PooledTransportExplainer,
    select_pooled_heldout,
)

warnings.filterwarnings("ignore")

# ---- frozen protocol constants (PROTOCOL_DRAFT.md) ----
CAPS = {"fit": 800, "donor": 200, "val": 100}
SEED_BASE = {"fit": 2026122901, "donor": 2026122902, "val": 2026122903}
CASE_SEED = 2026122906
RANDOM_POLICY_SEED = 2026122907
BOOTSTRAP_SEED = 2026122910
LABEL_PERM_SEED = 2026122911
MODEL_SEED = 20261219
MODEL_NAME = "extra_trees_current12"
LENGTHS = (5, 7, 9, 12, 16, 20, 24)
CONFIG_KW = dict(
    lengths=LENGTHS,
    budget=25,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=0.35,
    max_intervals=1,
    beam_width=15,
    min_mask_fraction=0.0,
    selector="ranked_cal",
    candidate_selection="length_balanced",
)
PANEL = 6
VOTE = 3
TRANSPORT_M = 8
TRANSPORT_K = 4
SUPPORT_NEEDED = PANEL + TRANSPORT_M
GATE = {
    "G1_acc": 0.75,
    "G2_L3plus": 0.35,
    "G3_transport_issued": 0.50,
    "G4_specificity_issued": 0.85,
    "G5_issued_count": 20,
    "G5_issued_fraction": 0.50,
}
DEFAULT_CACHE = Path("/tmp/opencode/pcg2022")


class FeatureExtraTrees:
    """Exact copy of ptbxl_models.FeatureExtraTrees (max_features=sqrt)."""

    def __init__(self, n_estimators: int = 300, seed: int = MODEL_SEED,
                 n_jobs: int = -1):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=n_jobs,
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
        line = f"[pcg_arch4] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def verify_cache_and_manifest(cache: Path, out_dir: Path,
                              manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify all cached allowed files against preflight_manifest SHA-256."""
    man_path = out_dir / "preflight_manifest.json"
    entries = json.loads(man_path.read_text(encoding="utf-8"))
    test_ids = pio.test_ids_of(manifest)
    allowed_ids = pio.allowed_ids_of(manifest, ("fit", "donor", "val"))
    total_bytes = 0
    for e in entries:
        pid = str(e["patient_id"])
        if pid in test_ids:
            raise pio.TestGuardError(f"TEST patient in manifest: {pid}")
        if pid not in allowed_ids:
            raise pio.TestGuardError(f"patient outside allowed arms: {pid}")
        if e["arm"] not in ("fit", "donor", "val"):
            raise RuntimeError(f"unexpected arm in manifest: {e['arm']}")
        if e["kind"] not in ("wav", "hea", "txt"):
            raise pio.TestGuardError(f"unexpected kind in manifest: {e}")
        rel = str(e["rel"])
        if rel.endswith(".tsv"):
            raise pio.TestGuardError("tsv in manifest")
        pio.guard_relpath(rel, test_ids, allowed_ids)
        fp = cache / "training_data" / e["cache_name"]
        if not fp.exists():
            raise FileNotFoundError(f"missing cached file {fp}")
        if pio.sha256_file(fp) != e["sha256"]:
            raise RuntimeError(f"cache SHA mismatch {fp}")
        total_bytes += int(e["bytes"])
    if len(entries) != 6540:
        raise RuntimeError(f"manifest entries {len(entries)} != 6540")
    return {
        "n_files": len(entries),
        "total_bytes": total_bytes,
        "test_files_in_manifest": 0,
        "manifest_sha256": _sha(man_path),
    }


def make_case_cfg(ci: int) -> BeaconConfig:
    return BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))


def _shortage_row(
    ci: int, rec: dict[str, Any], *, pred: int, target: int,
    probs: np.ndarray, margin: float, pool_info: dict[str, Any],
    msg: str, model_calls: int, seconds: float,
) -> dict[str, Any]:
    return {
        "case_index": ci,
        "patient_id": rec["patient_id"],
        "recording_stem": rec["recording_stem"],
        "location": rec["location"],
        "window_start": int(rec["window_start"]),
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
    model, donor_X, donor_y, donor_codes, val_X, rec, ci,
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
    insufficient = bool(n_pool < SUPPORT_NEEDED or n_distinct_pool < 2)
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
                    f"shortage with sufficient support at case {ci}: {msg}")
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
        "patient_id": rec["patient_id"],
        "recording_stem": rec["recording_stem"],
        "location": rec["location"],
        "window_start": int(rec["window_start"]),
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


def run_cases(model, donor_X, donor_y, donor_codes, val_X, val_meta, log):
    results = []
    t0 = time.time()
    for ci in range(len(val_meta)):
        results.append(run_one_case(
            model, donor_X, donor_y, donor_codes, val_X,
            val_meta[ci], ci))
        if (ci + 1) % 10 == 0 or ci == 0 or ci + 1 == len(val_meta):
            log(f"val card {ci + 1}/{len(val_meta)} "
                f"({time.time() - t0:.1f}s)")
    return results


def summarize_val(results, val_y):
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    acc = float(np.mean(preds == val_y)) if n else 0.0
    issued = [r for r in results if r["issued"]]
    n_issued = len(issued)
    n_transport = sum(1 for r in issued if r["transport_pass"])
    n_spec = sum(1 for r in issued if r["specificity_calibrated"])
    n_l3 = sum(1 for r in results if r["L3plus_pool"])
    n_l4 = sum(1 for r in results if r["L4plus_pool"])
    n_l5 = sum(1 for r in results if r["L5plus_pool"])
    reasons: dict[str, int] = {}
    for r in results:
        k = r["failure_reason"]
        reasons[k] = reasons.get(k, 0) + 1
    lengths: dict[str, int] = {}
    for r in issued:
        k = str(r["mask_length"])
        lengths[k] = lengths.get(k, 0) + 1
    by_class = {}
    for c in (0, 1):
        sub = [r for r in results if r["y"] == c]
        by_class[str(c)] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
            "accuracy": float(np.mean(
                [r["pred"] == r["y"] for r in sub])) if sub else None,
        }
    per_patient: dict[str, dict[str, int]] = {}
    for r in results:
        d = per_patient.setdefault(
            r["patient_id"],
            {"n": 0, "issued": 0, "L3plus": 0, "transport": 0,
             "specificity": 0, "pred_eq_true": 0},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
        d["pred_eq_true"] += int(r["pred"] == r["y"])
    per_location: dict[str, dict[str, int]] = {}
    for r in results:
        d = per_location.setdefault(
            r["location"], {"n": 0, "issued": 0, "L3plus": 0})
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
    acc_by_class = {
        str(c): (float(np.mean([r["pred"] == r["y"]
                                for r in results if r["y"] == c]))
                 if any(r["y"] == c for r in results) else None)
        for c in (0, 1)
    }
    strat = {}
    for eq, label in ((True, "pred_eq_true"), (False, "pred_ne_true")):
        sub = [r for r in results if (r["pred"] == r["y"]) == eq]
        strat[label] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
        }
    l3_by_patient = {k: v["L3plus"] for k, v in per_patient.items()}
    top_share = max(l3_by_patient.values()) / n_l3 if n_l3 else None
    return {
        "n_cases": n,
        "n_class0_absent": int(np.sum(val_y == 0)),
        "n_class1_present": int(np.sum(val_y == 1)),
        "accuracy": acc,
        "accuracy_by_class": acc_by_class,
        "issued_count": n_issued,
        "issued_fraction": (n_issued / n) if n else 0.0,
        "transport_among_issued_count": n_transport,
        "transport_among_issued_rate": (
            n_transport / n_issued) if n_issued else 0.0,
        "specificity_among_issued_count": n_spec,
        "specificity_among_issued_rate": (
            n_spec / n_issued) if n_issued else 0.0,
        "L3plus_count": n_l3,
        "L3plus_rate": (n_l3 / n) if n else 0.0,
        "L4plus_count": n_l4,
        "L5plus_count": n_l5,
        "failure_reason_counts": dict(sorted(reasons.items())),
        "mask_length_counts": dict(sorted(lengths.items(),
                                          key=lambda kv: int(kv[0]))),
        "by_true_class": by_class,
        "stratified_pred_eq_true": strat,
        "per_patient": dict(sorted(per_patient.items(), key=lambda kv: int(kv[0]))),
        "per_location": dict(sorted(per_location.items())),
        "distinct_val_patients": len(per_patient),
        "L3plus_hits_top_patient_share": top_share,
        "pooled_donor_subjects_distinct_counts": {
            str(k): sum(
                1 for r in issued
                if r["n_distinct_pooled_donor_subjects"] == k)
            for k in sorted({r["n_distinct_pooled_donor_subjects"]
                             for r in issued})
        },
        "min_pooled_donor_subjects_issued": (
            min((r["n_distinct_pooled_donor_subjects"] for r in issued),
                default=None)
        ),
        "mean_seconds_per_card": (
            float(np.mean([r["seconds"] for r in results])) if n else None),
    }


def policy_scores(results):
    scores = np.asarray([
        float(r["margin_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)
    order = sorted(
        range(len(results)),
        key=lambda i: (
            -(scores[i] if np.isfinite(scores[i]) else -np.inf),
            int(results[i]["case_index"]),
        ),
    )
    return scores, order


def evaluate_fixed_policy(results):
    n = len(results)
    K = int(math.ceil(0.25 * n))
    scores, order = policy_scores(results)
    Q = order[:K]
    selected = [results[i] for i in Q]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    issued_ge_K = q_issued == K
    return {
        "n": n,
        "K": K,
        "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": bool(issued_ge_K),
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge0.80": bool(
            issued_ge_K and precision >= 0.80),
        "note": "val top-25% is descriptive only; fixed rule not tuned",
    }


def random_policy_control(results, draws: int = 200):
    n = len(results)
    K = int(math.ceil(0.25 * n))
    if n == 0 or K == 0:
        return {"n": n, "K": K, "draws": draws}
    hits_arr = np.asarray(
        [1 if r["L3plus_pool"] else 0 for r in results], dtype=int)
    issued_arr = np.asarray(
        [1 if r["issued"] else 0 for r in results], dtype=int)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    hits = np.zeros(draws, dtype=int)
    issued_sel = np.zeros(draws, dtype=int)
    for d in range(draws):
        pick = rng.choice(n, size=K, replace=False)
        hits[d] = int(hits_arr[pick].sum())
        issued_sel[d] = int(issued_arr[pick].sum())
    out = {
        "n": n, "K": K, "draws": draws, "seed": RANDOM_POLICY_SEED,
        "scope": "random subset of all cases (not restricted to issued)",
        "all": {
            "precision_mean": float((hits / K).mean()),
            "precision_p95": float(np.percentile(hits / K, 95)),
            "precision_p99": float(np.percentile(hits / K, 99)),
            "hits_mean": float(hits.mean()),
            "hits_max": int(hits.max()),
            "all_K_issued_fraction": float(np.mean(issued_sel == K)),
        },
    }
    n_issued = int(issued_arr.sum())
    if n_issued >= K:
        hit_idx = np.where(issued_arr == 1)[0]
        h2 = np.zeros(draws, dtype=int)
        for d in range(draws):
            pick = rng.choice(hit_idx, size=K, replace=False)
            h2[d] = int(hits_arr[pick].sum())
        out["issued_only"] = {
            "n_issued": n_issued,
            "precision_mean": float((h2 / K).mean()),
            "precision_p95": float(np.percentile(h2 / K, 95)),
            "hits_mean": float(h2.mean()),
        }
    return out


def cluster_bootstrap_descriptive(results, draws: int = 2000):
    by_pat: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_pat.setdefault(r["patient_id"], []).append(r)
    keys = sorted(by_pat, key=int)
    if not keys:
        return {"draws": draws, "clusters": 0}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    thetas, accs, precs, all_issued, crit2 = [], [], [], [], []
    for _ in range(draws):
        pick = rng.choice(keys, size=len(keys), replace=True)
        rows = [r for k in pick for r in by_pat[k]]
        if not rows:
            continue
        # reindex local case order for deterministic tie-break
        local = []
        for j, r in enumerate(rows):
            rr = dict(r)
            rr["case_index"] = j
            local.append(rr)
        n = len(local)
        thetas.append(float(np.mean([r["L3plus_pool"] for r in local])))
        accs.append(float(np.mean([r["pred"] == r["y"] for r in local])))
        K = int(math.ceil(0.25 * n))
        _, order = policy_scores(local)
        Q = [local[i] for i in order[:K]]
        q_iss = sum(1 for r in Q if r["issued"])
        hits = sum(1 for r in Q if r["L3plus_pool"])
        precs.append(hits / K if K else 0.0)
        all_issued.append(q_iss == K)
        crit2.append(bool(q_iss == K and K and hits / K >= 0.80))

    def ci(a):
        return [float(np.percentile(a, 2.5)),
                float(np.percentile(a, 97.5))] if a else None
    return {
        "draws": draws,
        "seed": BOOTSTRAP_SEED,
        "clusters": len(keys),
        "cluster_ids": keys,
        "L3plus_rate_ci95": ci(thetas),
        "accuracy_ci95": ci(accs),
        "fixed_policy_precision_ci95": ci(precs),
        "prob_theta_ge_0.30": float(np.mean(np.asarray(thetas) >= 0.30))
        if thetas else None,
        "prob_criterion2_descriptive": float(np.mean(crit2))
        if crit2 else None,
        "all_K_issued_fraction": float(np.mean(all_issued))
        if all_issued else None,
        "note": "patient-cluster bootstrap; descriptive only, coarse for "
                "few Present patients",
    }


def verify_fallback_and_determinism(
    results, model, donor_X, donor_y, donor_codes, val_X, val_meta, log,
):
    bad_fb, bad_nofb = [], []
    for r in results:
        fb = bool(r["fallback_used"])
        insuff = (int(r["pool_eligible_donors"]) < SUPPORT_NEEDED
                  or int(r["pool_distinct_donor_records"]) < 2)
        if fb and not insuff:
            bad_fb.append(int(r["case_index"]))
        if (not fb) and insuff:
            bad_nofb.append(int(r["case_index"]))
    fb_cases = [r for r in results if r["fallback_used"]]
    # fallback cases must reproduce the baseline PooledTransportExplainer
    mismatches = []
    keys = (
        "issued", "transport_pass", "specificity_calibrated",
        "flip_count", "flip_rate", "pooled_donor_codes", "L3plus_pool",
        "L4plus_pool", "L5plus_pool", "level", "failure_reason",
        "gates", "intervals", "mask_length",
    )
    for r in fb_cases:
        ci = int(r["case_index"])
        rec = val_meta[ci]
        x = val_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        cfg = make_case_cfg(ci)
        ex_b = PooledTransportExplainer(
            model, donor_X, donor_y, donor_records=donor_codes, config=cfg,
            transport_m=TRANSPORT_M, transport_k=TRANSPORT_K,
        )
        try:
            card_b = ex_b.explain(x, target=target, source_id=ci).to_dict()
        except RuntimeError as exc:
            msg = str(exc)
            if ("eligible held-out donors" in msg
                    or "pooled held-out donors" in msg):
                if r["failure_reason"] != "pooled_donor_shortage":
                    mismatches.append(
                        f"case {ci}: baseline raised shortage but arch4 "
                        f"failure={r['failure_reason']}")
                continue
            raise
        gates_b = card_b.get("gates") or {}
        sel_iv_b = [list(map(int, iv))
                    for iv in (card_b.get("intervals") or [])]
        cand_b = next(
            (c for c in (card_b.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv_b), {})
        tb = bool(cand_b.get("transport_pass", False))
        sb = bool(gates_b.get("specificity_calibrated", False))
        ib = bool(card_b.get("issued"))
        l3b = bool(ib and tb and sb)
        l4b = bool(l3b and gates_b.get("minimal", False)
                   and gates_b.get("seam_pass", False)
                   and gates_b.get("noise_stable", False))
        l5b = bool(l4b and gates_b.get("delay_pass_unchanged", False))
        b_row = {
            "issued": ib,
            "transport_pass": tb,
            "specificity_calibrated": sb,
            "flip_count": cand_b.get("pooled_transport_flip_count"),
            "flip_rate": cand_b.get("pooled_transport_flip_rate"),
            "pooled_donor_codes": [
                int(v) for v in cand_b.get(
                    "pooled_heldout_donor_records", [])],
            "L3plus_pool": l3b,
            "L4plus_pool": l4b,
            "L5plus_pool": l5b,
            "level": int(card_b.get("verification_level", 0)),
            "failure_reason": str(card_b.get("failure_reason")),
            "gates": gates_b,
            "intervals": sel_iv_b,
            "mask_length": int(sum(b - a for a, b in sel_iv_b)),
        }
        for k in keys:
            if not _deep_equal(r[k], b_row[k]):
                mismatches.append(
                    f"case {ci} {k}: {r[k]!r} != {b_row[k]!r}")
    if bad_fb or bad_nofb or mismatches:
        raise RuntimeError(
            f"fallback verification failed: bad_fb={bad_fb[:5]} "
            f"bad_nofb={bad_nofb[:5]} mism={mismatches[:5]}")
    pads = [int(r["pool_eligible_donors"]) for r in results]
    pad_recs = [int(r["pool_distinct_donor_records"]) for r in results]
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
        f"fallback OK: n_fallback={len(fb_cases)} "
        "fallback_on_sufficient=0 no_fallback_on_insufficient=0; "
        f"pool size range [{min(pads)},{max(pads)}] distinct records "
        f"[{min(pad_recs)},{max(pad_recs)}]; determinism picks={picks} "
        f"passed={det_ok}")
    return {
        "n_fallback": len(fb_cases),
        "fallback_case_indices": [int(r["case_index"]) for r in fb_cases],
        "fallback_issued_cases": int(sum(
            1 for r in fb_cases if r["issued"])),
        "fallback_shortage_cases": int(sum(
            1 for r in fb_cases if r["pooled_donor_shortage"])),
        "fallback_on_sufficient": bad_fb,
        "no_fallback_on_insufficient": bad_nofb,
        "fallback_vs_baseline_exact_matches": (
            len(fb_cases) if not mismatches else 0),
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


def compute_gate_conditions(vm):
    return {
        "G1_val_acc_ge_0.75": {
            "value": round(vm["accuracy"], 6),
            "threshold": GATE["G1_acc"],
            "pass": bool(vm["accuracy"] >= GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": round(vm["L3plus_rate"], 6),
            "count": vm["L3plus_count"],
            "threshold": GATE["G2_L3plus"],
            "threshold_0.30_descriptive_pass": bool(
                vm["L3plus_rate"] >= 0.30),
            "pass": bool(vm["L3plus_rate"] >= GATE["G2_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": round(vm["transport_among_issued_rate"], 6),
            "count": vm["transport_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G3_transport_issued"],
            "pass": bool(vm["transport_among_issued_rate"]
                         >= GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": round(vm["specificity_among_issued_rate"], 6),
            "count": vm["specificity_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G4_specificity_issued"],
            "pass": bool(vm["specificity_among_issued_rate"]
                         >= GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "value": vm["issued_count"],
            "fraction": round(vm["issued_fraction"], 6),
            "min_count": GATE["G5_issued_count"],
            "min_fraction": GATE["G5_issued_fraction"],
            "pass": bool(
                vm["issued_count"] >= GATE["G5_issued_count"]
                and vm["issued_fraction"] >= GATE["G5_issued_fraction"]),
        },
    }


def render_summary(report):
    g = report["gate_conditions"]
    vm = report["val_metrics"]
    pol = report["fixed_policy_descriptive_val"]
    fb = report["fallback_verification"]
    pools = report["pools"]
    lines = [
        "# PCG / CirCor 2022 TRAIN/val preflight: arch4 working-panel voting",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fit/donor/val only; TEST patients blocked, never read).",
        "",
        "Exploratory TRAIN/val only; NOT confirmatory; no freeze; no commit.",
        "",
        "## Fixed base",
        "",
        f"- Dataset: CirCor v1.0.3 / PhysioNet Challenge 2022 training, "
        f"patient-disjoint split manifest SHA-256 "
        f"`{report['source']['split_manifest_sha256']}`.",
        f"- Preprocessing: 4000->200 Hz polyphase decimation, T=200 (1.0 s) "
        "non-overlapping windows, per-window z-score, 5 locations pooled.",
        f"- Model `{report['model']}` (seed {MODEL_SEED}); gate "
        f"`{report['gate_version']}` (m=8, k=4, >=2 donor patients).",
        f"- arch4 wrapper: working panel 6 nearest target donors >=3/6; "
        "seam/delay held-out `pool[6:8]`; pooled m=8/k=4 on `pool[6:14]`; "
        "fallback to baseline (2/2, `pool[2:10]`) iff eligible pool <14 or "
        "<2 distinct donor patients.",
        f"- Caps per class fit/donor/val = {CAPS['fit']}/{CAPS['donor']}/"
        f"{CAPS['val']}; seeds {SEED_BASE['fit']}/{SEED_BASE['donor']}/"
        f"{SEED_BASE['val']}; case seed {CASE_SEED} + ci.",
        "",
        "## Pools (windows, T=200, per-window z-score)",
        "",
    ]
    for arm in ("fit", "donor", "val"):
        p = pools[arm]
        lines.append(
            f"- {arm}: sampled={p['n_sampled']} "
            f"by_class={p['sampled_by_class']} "
            f"available={p['windows_available_by_class']} "
            f"patients_sampled={p['sampled_patients_by_class']} "
            f"records_loaded={p['records_loaded']} "
            f"excluded_format={p['records_excluded_format']} "
            f"zero_windows={p['records_zero_windows']} "
            f"unknown_patients_excluded={p['unknown_patients_excluded']}")
    lines += [
        "",
        "## Val metrics",
        "",
        f"- val accuracy: {vm['accuracy']:.4f} "
        f"(by class: {vm['accuracy_by_class']})",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = "
        f"{vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = "
        f"{vm['L3plus_rate']:.4f}",
        f"- transport among issued: "
        f"{vm['transport_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['transport_among_issued_rate']:.4f}",
        f"- specificity among issued: "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['specificity_among_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} "
        "(secondary only)",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths issued: {vm['mask_length_counts']}",
        f"- pooled donor distinct patients: "
        f"{vm['pooled_donor_subjects_distinct_counts']}; "
        f"min={vm['min_pooled_donor_subjects_issued']}",
        f"- per-class: {vm['by_true_class']}",
        f"- per-location: {vm['per_location']}",
        f"- pred==true strat: {vm['stratified_pred_eq_true']}",
        f"- distinct val patients: {vm['distinct_val_patients']}; "
        f"top-1-patient share of L3+ hits: "
        f"{vm['L3plus_hits_top_patient_share']}",
        f"- mean seconds/card: {vm['mean_seconds_per_card']}",
        "",
        "## Fixed gate-blind margin policy top25 (descriptive; no tuning)",
        "",
        f"- K=ceil(0.25 n)={pol['K']}; selected issued={pol['selected_issued']}; "
        f"hits={pol['selected_hits_L3plus']}; "
        f"precision={pol['precision_hits_over_K']:.4f}; "
        f"coverage={pol['coverage_issued_over_n']:.4f}; "
        f"all_K_issued={pol['all_K_issued']}; "
        f"descriptive criterion2 pass={pol['criterion2_descriptive_pass_ge0.80']}",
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
        f"[{fb['pool_eligible_donors_min']},"
        f"{fb['pool_eligible_donors_max']}]; distinct records range: "
        f"[{fb['pool_distinct_donor_records_min']},"
        f"{fb['pool_distinct_donor_records_max']}]",
        f"- fallback predicate violations: on_sufficient="
        f"{fb['fallback_on_sufficient']} "
        f"no_fallback_on_insufficient={fb['no_fallback_on_insufficient']}",
        f"- fallback vs baseline exact matches: "
        f"{fb['fallback_vs_baseline_exact_matches']}/{fb['n_fallback']}; "
        f"mismatches: {fb['fallback_vs_baseline_mismatches']}",
        f"- determinism: {fb['determinism']}",
        "",
        "## Controls (descriptive)",
        "",
        f"- label-permutation fit control val accuracy: "
        f"{report['label_permutation_control']['val_accuracy']} "
        f"(seed {LABEL_PERM_SEED})",
        f"- patient-cluster bootstrap: "
        f"{report['val_cluster_bootstrap_descriptive']}",
        "",
        "## Caveats / disclosure",
        "",
    ]
    for c in report["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    timings: dict[str, float] = {}
    log = Logger(out_dir / "run.log")

    manifest_path = PROTOCOL_DIR / "SPLIT_MANIFEST.json"
    manifest = pio.verify_split_manifest(manifest_path)
    test_ids = pio.test_ids_of(manifest)
    allowed_ids = pio.allowed_ids_of(manifest, ("fit", "donor", "val"))
    meta_dir = cache / "metadata"
    data_dir = cache / "training_data"

    # ---- 1. verify metadata + cache manifest (no TEST access) ----
    t0 = time.time()
    t_meta = pio.verify_metadata(meta_dir)
    sums = pio.parse_sha256sums(t_meta["SHA256SUMS.txt"])
    recs = pio.parse_records(t_meta["RECORDS"], manifest, sums)
    pio.verify_records_against_manifest(recs, manifest)
    labels = pio.parse_csv_guarded(
        t_meta["training_data.csv"], manifest, ("fit", "donor", "val"))
    cache_info = verify_cache_and_manifest(cache, out_dir, manifest)
    timings["verify_source_s"] = round(time.time() - t0, 2)
    log(f"metadata + {cache_info['n_files']} cached files verified "
        f"({cache_info['total_bytes']} bytes); TEST patients blocked: "
        f"{len(test_ids)}; TEST accessed: 0")

    # ---- 2. window pools ----
    t0 = time.time()
    pools: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        meta, X, st = pio.build_arm_pool(
            arm, manifest, labels, recs, data_dir,
            test_ids=test_ids, allowed_ids=allowed_ids)
        smeta, sX, sstats = pio.sample_arm(
            arm, meta, X, CAPS[arm], SEED_BASE[arm])
        avail_c = st["windows_available_by_class"]
        samp_c = sstats["sampled_by_class"]
        for c in ("0", "1"):
            if avail_c[c] < 5 or samp_c[c] < 5:
                raise RuntimeError(
                    f"arm {arm} class {c} <5 windows "
                    f"(avail={avail_c[c]}, sampled={samp_c[c]})")
        if arm == "donor":
            if (avail_c["0"] < 10 or avail_c["1"] < 10
                    or samp_c["0"] < 10 or samp_c["1"] < 10):
                raise RuntimeError(
                    f"donor <10 windows/class: avail={avail_c} "
                    f"sampled={samp_c}")
            sp = sstats["sampled_patients_by_class"]
            if int(sp["0"]) < 2 or int(sp["1"]) < 2:
                raise RuntimeError(
                    f"donor class spans <2 patients: {sp}")
        if arm == "val" and len(smeta) < 40:
            raise RuntimeError(f"val n={len(smeta)} < 40 power floor")
        pools[arm] = {
            "meta": smeta, "X": sX,
            "y": np.asarray([int(m["y"]) for m in smeta], dtype=int),
            "stats": st, "sample_stats": sstats,
        }
        log(f"arm={arm} avail={avail_c} sampled={samp_c} "
            f"patients={sstats['sampled_patients_by_class']} "
            f"records_loaded={st['records_loaded']} "
            f"excluded_format={st['records_excluded_format']} "
            f"zero_windows={st['records_zero_windows']}")
    # guard: sampled patient sets disjoint, no TEST IDs, inside arm
    sampled_sets = {}
    for arm in ("fit", "donor", "val"):
        ids = {m["patient_id"] for m in pools[arm]["meta"]}
        arm_ids = {str(v) for v in manifest["arms"][arm]["patient_ids"]}
        if not ids <= arm_ids:
            raise RuntimeError(f"sampled patient outside arm {arm}")
        if ids & test_ids:
            raise pio.TestGuardError(f"TEST patient sampled in {arm}")
        sampled_sets[arm] = ids
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if sampled_sets[a] & sampled_sets[b]:
            raise RuntimeError(f"sampled patient overlap {a}/{b}")
    timings["pools_s"] = round(time.time() - t0, 2)

    fit_X, fit_y = pools["fit"]["X"], pools["fit"]["y"]
    donor_X, donor_y = pools["donor"]["X"], pools["donor"]["y"]
    val_X, val_y = pools["val"]["X"], pools["val"]["y"]
    val_meta = pools["val"]["meta"]
    donor_codes = [int(m["patient_int"]) for m in pools["donor"]["meta"]]

    # ---- 3. model + val cards ----
    t0 = time.time()
    model = FeatureExtraTrees(300, MODEL_SEED).fit(fit_X, fit_y)
    timings["model_fit_s"] = round(time.time() - t0, 2)
    if list(np.asarray(model.classes_).tolist()) != [0, 1]:
        raise RuntimeError("model classes_ != [0,1]")
    val_proba = model.predict_proba(val_X)
    val_pred = np.argmax(val_proba, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    log(f"model fit {timings['model_fit_s']}s; val_acc={val_acc:.4f}")

    t0 = time.time()
    results = run_cases(
        model, donor_X, donor_y, donor_codes, val_X, val_meta, log)
    timings["val_cards_s"] = round(time.time() - t0, 2)

    vm = summarize_val(results, val_y)
    policy = evaluate_fixed_policy(results)
    rand_ctrl = random_policy_control(results)
    boot = cluster_bootstrap_descriptive(results)

    # label-permutation fit control (descriptive only)
    t0 = time.time()
    rng_perm = np.random.default_rng(LABEL_PERM_SEED)
    fit_y_perm = rng_perm.permutation(fit_y)
    model_perm = FeatureExtraTrees(300, MODEL_SEED).fit(fit_X, fit_y_perm)
    perm_val_acc = float(np.mean(
        np.argmax(model_perm.predict_proba(val_X), axis=1) == val_y))
    timings["label_permutation_s"] = round(time.time() - t0, 2)
    log(f"perm_val_acc={perm_val_acc:.4f}")

    fb_ver = verify_fallback_and_determinism(
        results, model, donor_X, donor_y, donor_codes, val_X, val_meta, log)

    gate_conditions = compute_gate_conditions(vm)
    gate_pass = bool(all(v["pass"] for v in gate_conditions.values()))
    status_outcome = (
        "TRAIN_PREFLIGHT_PASSED_TEST_LOCK_ELIGIBLE" if gate_pass
        else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN")

    # save model + donor bank inside artifact dir (for future lock draft)
    frozen_dir = out_dir / "frozen_artifacts"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    model_pkl = frozen_dir / "model_extra_trees_current12_pcg2022.pkl"
    with open(model_pkl, "wb") as fh:
        pickle.dump(model, fh)
    donor_npz = frozen_dir / "donor_windows_pcg2022.npz"
    np.savez(
        donor_npz, X=donor_X, y=donor_y,
        donor_codes=np.asarray(donor_codes, dtype=int),
        patient_id=np.asarray([m["patient_id"] for m in pools["donor"]["meta"]]),
        recording_stem=np.asarray(
            [m["recording_stem"] for m in pools["donor"]["meta"]]),
        location=np.asarray([m["location"] for m in pools["donor"]["meta"]]),
        window_start=np.asarray(
            [m["window_start"] for m in pools["donor"]["meta"]], dtype=int),
    )
    _write_json(out_dir / "arch4_results.json", results)

    files_hashed = {
        "pcg_io.py": _sha(HERE / "pcg_io.py"),
        "run_pcg_arch4.py": _sha(HERE / "run_pcg_arch4.py"),
        "arch4_wrapper.py": _sha(HERE / "arch4_wrapper.py"),
        "pool_transport_wrapper.py": _sha(HERE / "pool_transport_wrapper.py"),
        "explainer.py": _sha(ROOT / "beaconxai" / "explainer.py"),
        "concept_adapters.py": _sha(
            ROOT / "beaconxai" / "concept_adapters.py"),
        "split_manifest": _sha(manifest_path),
    }
    caveats = [
        "Exploratory TRAIN/val only, NOT confirmatory; TEST patients are "
        "blocked and were never read/opened; no burn-log row; no freeze; "
        "no commit.",
        "Val arm has 94 patients (90 non-Unknown: 70 Absent, 20 Present); "
        "case-level exact binomial ignores patient clustering and is "
        "anti-conservative; patient-cluster bootstrap is descriptive and "
        "coarse for the ~20 Present patients.",
        "Patient-level label inherited by all recordings/windows: Present "
        "patients may be recorded at non-murmur locations, adding label "
        "noise; no location filtering (label-derived) applied.",
        "4000->200 Hz decimation + per-window z-score discards >100 Hz and "
        "loudness; windows are phase-unaligned, T=200 (1.0 s), "
        "non-overlapping; not comparable to paper PCG benchmarks.",
        "Fixed margin policy top25 is descriptive on val (no tuning, no "
        "top-up); arch4 panel/vote/m/k/fallback are frozen from dev bench, "
        "no PCG threshold tuning.",
        "Protocol remains DRAFT; independent Reviewer/Hookkeeper sign-off "
        "not recorded; TEST one-shot burn requires lock + human "
        "authorization after gate PASS.",
    ]
    timings["total_s"] = round(time.time() - t_start, 2)
    report: dict[str, Any] = {
        "dataset": "CirCor v1.0.3 / PhysioNet Challenge 2022 training "
                   "(fit/donor/val only)",
        "model": MODEL_NAME,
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
                "patients"),
        },
        "status_outcome": status_outcome,
        "gate_pass": gate_pass,
        "status": "TRAIN_ONLY_PREFLIGHT_NOT_FROZEN_ARCH4",
        "protocol_draft": str(PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
        "protocol_draft_sha256": _sha(PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
        "file_sha256": files_hashed,
        "config": {
            "T": pio.T,
            "fs_target_hz": pio.FS_TARGET,
            "decim": pio.DECIM,
            "caps_per_class": CAPS,
            "patient_cap": 8,
            "seed_base": SEED_BASE,
            "case_seed": CASE_SEED,
            "random_policy_seed": RANDOM_POLICY_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "label_permutation_seed": LABEL_PERM_SEED,
            "model_seed": MODEL_SEED,
            "beacon_config_kwargs": CONFIG_KW,
            "gate_thresholds": GATE,
            "fixed_policy": {
                "score": "margin_top1_top2_before if issued else -inf",
                "K": "ceil(0.25*n)",
                "top_up": False,
                "fitted_parameters": False,
            },
        },
        "source": {
            "dataset_doi": pio.DATASET_DOI,
            "challenge_doi": pio.CHALLENGE_DOI,
            "cache": str(cache),
            "n_files": cache_info["n_files"],
            "total_bytes": cache_info["total_bytes"],
            "manifest_sha256": cache_info["manifest_sha256"],
            "split_manifest_sha256": _sha(manifest_path),
            "test_patients_blocked": len(test_ids),
            "test_patients_accessed": [],
            "test_files_accessed": 0,
        },
        "pools": {
            arm: {
                "n_sampled": len(pools[arm]["meta"]),
                "sampled_by_class": pools[arm]["sample_stats"][
                    "sampled_by_class"],
                "windows_available_by_class": pools[arm]["stats"][
                    "windows_available_by_class"],
                "sampled_patients_by_class": pools[arm]["sample_stats"][
                    "sampled_patients_by_class"],
                "records_loaded": pools[arm]["stats"]["records_loaded"],
                "records_excluded_format": pools[arm]["stats"][
                    "records_excluded_format"],
                "records_hea_mismatch": pools[arm]["stats"][
                    "records_hea_mismatch"],
                "records_zero_windows": pools[arm]["stats"][
                    "records_zero_windows"],
                "unknown_patients_excluded": pools[arm]["stats"][
                    "unknown_patients_excluded"],
                "unknown_records_excluded": pools[arm]["stats"][
                    "unknown_records_excluded"],
                "windows_flat": pools[arm]["stats"]["windows_flat"],
                "windows_nonfinite": pools[arm]["stats"]["windows_nonfinite"],
                "patients_label_checked": pools[arm]["stats"][
                    "patients_label_checked"],
            }
            for arm in ("fit", "donor", "val")
        },
        "val_metrics": vm,
        "gate_conditions": gate_conditions,
        "fixed_policy_descriptive_val": policy,
        "random_policy_control": rand_ctrl,
        "label_permutation_control": {
            "seed": LABEL_PERM_SEED,
            "val_accuracy": perm_val_acc,
            "note": "descriptive control; never used for decisions",
        },
        "val_cluster_bootstrap_descriptive": boot,
        "fallback_verification": fb_ver,
        "timings": timings,
        "caveats": caveats,
    }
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
        f"{policy['K']} gate={'PASS' if gate_pass else 'FAIL'}")
    log(f"DONE total={timings['total_s']}s out=report.json "
        f"status={status_outcome}")
    log.close()


if __name__ == "__main__":
    main()
