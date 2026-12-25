#!/usr/bin/env python3
"""TRAIN-only preflight for PhysioNet tremordb protocol DRAFT.

Scope: fit/donor/val subjects ONLY (77 records). HARD RULE: TEST subjects
{g2, g13, s15} records are never requested, opened, parsed, or listed from
disk; any attempted TEST load raises. No aeon, no edits to
beaconxai/explainer.py, no commit. Writes only into
artifacts/external_tremordb_2026_12_26/.

Frozen protocol constants come from PROTOCOL_DRAFT.md sections 2-4:
- decoder: ASCII text, one decimal float per line (deterministic, verified
  against SAMPLES in file_description.txt for every fit/donor/val record),
- per-record z-score (ddof=0), non-overlapping T=200 windows at 100 Hz,
- labels: DBS ON (ren, ref) y=0 vs DBS OFF (ron, rof, r15of..r60of) y=1,
- model extra_trees_current12 on time_series_window_features(..., n_fft_bands=4),
- PooledTransportExplainer m=8 k=4 (>=2 donor records), scaled lengths,
- fixed gate-blind margin policy (unissued = -inf, K=ceil(0.25 n)),
- no-burn val gate G1-G5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from download_train import (  # noqa: E402
    ARMS,
    DONOR,
    FIT,
    REC_RE,
    TEST,
    TRAIN_OK,
    VAL,
    dir_for_record,
    parse_file_description,
    parse_sha256sums,
    sha256_bytes,
    verify_split,
)
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig, _splice_intervals  # noqa: E402
from pool_transport_wrapper import GATE_VERSION, PooledTransportExplainer  # noqa: E402

warnings.filterwarnings("ignore")

DATA = HERE / "data"

# ---- frozen protocol constants ----
T_WIN = 200
FS = 100
MODEL_SEED = 20261219
N_EST = 300
CAPS = {"fit": 400, "donor": 40, "val": 50}
SEED_BASE = {
    "fit": 2026122901,
    "donor": 2026122902,
    "val": 2026122903,
    "TEST": 2026122904,
}
CASE_SEED = 2026122906
RANDOM_POLICY_SEED = 2026122907
BOOTSTRAP_SEED = 2026122910
PERMUTATION_SEED = 2026122911
SPLIT_SALT = "2026122602:tremordb:"

LENGTHS = (10, 13, 15, 18, 23, 30, 33, 40, 45, 50, 60)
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
GATE = {
    "G1_acc": 0.75,
    "G2_L3plus": 0.35,
    "G2_boundary": 0.30,
    "G3_transport_issued": 0.50,
    "G4_specificity_issued": 0.85,
    "G5_issued_count": 20,
    "G5_issued_fraction": 0.50,
    "criterion2_min_precision": 0.80,
    "criterion2_min_coverage": 0.25,
}
METADATA_EXPECTED_SHA = {
    "README": "f76ceed068ec336c05587d7de9392539a6fb7355090b84f00357be0f4850c7d1",
    "RECORDS": "d436acce4548b2b11fb7d3f8e99aa80a229692f700cd485f26b1bc1662a576f1",
    "file_description.txt": "8620ae05fc5744a97e0c44e37720987965d410eb451cf5970769bbd4caeab382",
    "subject_description.txt": "dd5ab86af8b0fee508a537545f47cace0b94e98a254c23d99b2ca78834fdbb0c",
    "SHA256SUMS.txt": "058de08820dc9a6ae5b9238e1a241dde6ace40cd73945bd8cdce7850b46fbd26",
}


class FeatureExtraTrees:
    """Local exact copy of scripts/build_counterfactual_card.py FeatureExtraTrees
    (sklearn uses the documented model; the original module imports aeon at top
    level and is therefore not imported here)."""

    def __init__(self, n_estimators: int = N_EST, seed: int = MODEL_SEED):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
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


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- decoder ----

def decode_record(fname: str, meta: dict) -> np.ndarray:
    """Deterministic decoder: ASCII text, one decimal float per line.

    Guard: refuses TEST subject records. Verifies line count equals the
    documented SAMPLES count and all values are finite.
    """
    m = REC_RE.match(fname)
    if not m:
        raise ValueError(f"bad record name {fname}")
    sub = m.group(1)
    if sub in TEST:
        raise PermissionError(f"TEST subject record refused pre-lock: {fname}")
    if sub not in TRAIN_OK:
        raise PermissionError(f"non-train subject record refused: {fname}")
    raw = (DATA / fname).read_bytes()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(f"non-ASCII record {fname}") from exc
    lines = text.splitlines()
    vals: list[float] = []
    for ln in lines:
        toks = ln.split()
        if len(toks) != 1:
            raise ValueError(
                f"decoder ambiguity {fname}: line has {len(toks)} tokens"
            )
        v = float(toks[0])
        if not math.isfinite(v):
            raise ValueError(f"non-finite value in {fname}")
        vals.append(v)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) != int(meta["samples"]):
        raise ValueError(
            f"sample count mismatch {fname}: decoded {len(arr)} "
            f"vs documented {meta['samples']}"
        )
    if int(meta["rate"]) != FS:
        raise ValueError(f"rate mismatch {fname}: {meta['rate']} != {FS}")
    return arr


def zscore_record(x: np.ndarray) -> tuple[np.ndarray | None, float]:
    mu = float(np.mean(x))
    sd = float(np.std(x))  # population std, ddof=0
    if not np.isfinite(sd) or sd < 1e-8:
        return None, sd
    return (x - mu) / max(sd, 1e-8), sd


def label_for_condition(cond: str) -> int:
    if cond in ("ren", "ref"):
        return 0  # DBS ON
    if cond in ("ron", "rof", "r15of", "r30of", "r45of", "r60of"):
        return 1  # DBS OFF
    raise ValueError(f"unknown condition {cond}")


def build_arm_windows(
    arm: str, arm_records: list[str], desc: dict, record_ids: dict[str, int]
) -> tuple[list[dict], dict]:
    """Load arm records (guard enforced), z-score per record, non-overlapping
    T=200 windows. Returns sorted window meta and decoder stats."""
    windows: list[dict] = []
    stats = {
        "records": len(arm_records),
        "flatline_excluded": [],
        "total_decoded_samples": 0,
        "std_min": None,
        "std_max": None,
        "windows_by_class": {"0": 0, "1": 0},
        "windows_by_record": {},
        "windows_by_condition": {},
    }
    stds = []
    for fname in sorted(arm_records):
        sub = REC_RE.match(fname).group(1)
        if sub in TEST:
            raise PermissionError(f"TEST record in arm build: {fname}")
        cond = REC_RE.match(fname).group(2)
        y = label_for_condition(cond)
        meta = desc[fname]
        x = decode_record(fname, meta)
        stats["total_decoded_samples"] += int(len(x))
        z, sd = zscore_record(x)
        stds.append(sd)
        if z is None:
            stats["flatline_excluded"].append(fname)
            continue
        nw = len(z) // T_WIN
        stats["windows_by_record"][fname] = int(nw)
        stats["windows_by_condition"][cond] = (
            stats["windows_by_condition"].get(cond, 0) + int(nw)
        )
        for k in range(nw):
            start = k * T_WIN
            windows.append({
                "arm": arm,
                "subject_id": sub,
                "record_file": fname,
                "record_int": int(record_ids[fname]),
                "condition": cond,
                "y": int(y),
                "window_start": int(start),
                "window": z[start:start + T_WIN].astype(np.float64),
            })
            stats["windows_by_class"][str(y)] += 1
    if stds:
        stats["std_min"] = float(min(stds))
        stats["std_max"] = float(max(stds))
    windows.sort(key=lambda r: (r["record_file"], r["window_start"]))
    return windows, stats


def sample_arm(
    arm: str,
    windows: list[dict],
    cap: int,
    seed_base: int,
) -> tuple[list[dict], np.ndarray, dict]:
    """Sample up to cap per class with seed_base+class; sort combined by
    (record_file, window_start); assign case_index."""
    sampled: list[dict] = []
    info: dict[str, Any] = {
        "available_by_class": {},
        "sampled_by_class": {},
        "available_total": len(windows),
        "sampled_total": 0,
        "records_available": len({w["record_file"] for w in windows}),
        "records_sampled": 0,
        "subjects_available": sorted({w["subject_id"] for w in windows}),
        "subjects_sampled": [],
    }
    for c in (0, 1):
        pool = [w for w in windows if w["y"] == c]
        pool.sort(key=lambda r: (r["record_file"], r["window_start"]))
        info["available_by_class"][str(c)] = len(pool)
        if len(pool) < 5:
            raise RuntimeError(
                f"arm {arm} class {c} has {len(pool)} available windows (<5)"
            )
        k = min(cap, len(pool))
        rng = np.random.default_rng(int(seed_base) + c)
        idx = (rng.choice(len(pool), size=k, replace=False)
               if k < len(pool) else np.arange(len(pool)))
        chosen = [pool[int(i)] for i in idx]
        info["sampled_by_class"][str(c)] = len(chosen)
        sampled.extend(chosen)
    sampled.sort(key=lambda r: (r["record_file"], r["window_start"]))
    for ci, row in enumerate(sampled):
        row["case_index"] = ci
    info["sampled_total"] = len(sampled)
    info["records_sampled"] = len({w["record_file"] for w in sampled})
    info["subjects_sampled"] = sorted({w["subject_id"] for w in sampled})
    if any(v < 5 for v in info["sampled_by_class"].values()):
        raise RuntimeError(f"arm {arm} sampled class <5")
    X = np.stack([w["window"] for w in sampled])[:, :, None]
    return sampled, X, info


# ---- fixed gate-blind policy ----

def policy_scores(results: list[dict[str, Any]]) -> np.ndarray:
    """Issued margin; unissued = -inf (never -1.0)."""
    return np.asarray([
        float(r["margin_top1_top2_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n))
    scores = policy_scores(results)
    order = sorted(
        range(n),
        key=lambda i: (
            -(scores[i] if np.isfinite(scores[i]) else -np.inf),
            int(results[i]["case_index"]),
        ),
    )
    selected = [results[i] for i in order[:K]]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = (q_issued / n) if n else 0.0
    precision = (hits / K) if K else 0.0
    all_k_issued = bool(q_issued == K)
    passes = bool(all_k_issued and precision >= GATE["criterion2_min_precision"])
    return {
        "n": n,
        "K": K,
        "k_fraction": 0.25,
        "k_rule": "K = ceil(0.25 * n)",
        "score_issued": "margin_top1_top2_before = p_(1)-p_(2) (binary |2p_1-1|)",
        "score_unissued": "-inf",
        "rank": "score descending, ties case_index ascending",
        "selected_issued": int(q_issued),
        "selected_unissued": int(K - q_issued),
        "selected_hits_L3plus": int(hits),
        "precision_hits_over_K": float(precision),
        "coverage_issued_over_n": float(coverage),
        "all_K_issued": all_k_issued,
        "criterion2_descriptive_pass_ge0.80": passes,
        "selected_case_indices": [int(r["case_index"]) for r in selected],
        "note": "Descriptive on val only; policy is fixed and cannot be tuned.",
    }


def random_policy_control(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n))
    flags = np.asarray([1 if r["L3plus_pool"] else 0 for r in results], int)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    hits = np.empty(10000, dtype=int)
    for i in range(10000):
        idx = rng.choice(n, size=K, replace=False)
        hits[i] = int(flags[idx].sum())
    prec = hits / K if K else hits.astype(float)
    return {
        "n": n,
        "K": K,
        "B": 10000,
        "seed": RANDOM_POLICY_SEED,
        "hits_over_K": {
            "mean": float(prec.mean()),
            "std": float(prec.std()),
            "q025": float(np.quantile(prec, 0.025)),
            "q50": float(np.quantile(prec, 0.50)),
            "q975": float(np.quantile(prec, 0.975)),
            "max": float(prec.max()),
        },
        "hits_counts": {
            "mean": float(hits.mean()),
            "max": int(hits.max()),
        },
    }


# ---- cards ----

def run_cases(
    model: FeatureExtraTrees,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    eval_X: np.ndarray,
    meta: list[dict[str, Any]],
    *,
    max_cases: int | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    t_all = time.time()
    n_run = len(meta) if max_cases is None else min(int(max_cases), len(meta))
    for ci in range(n_run):
        rec = meta[ci]
        if int(rec["case_index"]) != ci:
            raise RuntimeError("case_index alignment failure")
        t0 = time.time()
        x = eval_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin_top1_top2_before = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
        ex = PooledTransportExplainer(
            model, donor_X, donor_y, donor_records=donor_records, config=cfg
        )
        card = ex.explain(x, target=target, source_id=ci)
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
            raise RuntimeError(
                f"gate/candidate transport mismatch at case {ci}"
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
        donor_recs = [int(v) for v in cand.get(
            "pooled_heldout_donor_records", [])]
        # Descriptive old 2/2 held-out transport on the same issued card
        old_2of2 = None
        if issued and sel_iv:
            held_ids = [int(v) for v in cd.get("heldout_donor_indices", [])]
            if len(held_ids) >= 2:
                edits = [
                    _splice_intervals(
                        x, donor_X[d], tuple((int(a), int(b)) for a, b in sel_iv),
                        cfg.taper,
                    )
                    for d in held_ids
                ]
                ep = np.argmax(model.predict_proba(np.stack(edits)), axis=1)
                old_2of2 = bool(np.all(ep == target))
        results.append({
            "case_index": ci,
            "subject_id": rec["subject_id"],
            "record_file": rec["record_file"],
            "record_int": int(rec["record_int"]),
            "condition": rec["condition"],
            "y": int(rec["y"]),
            "window_start": int(rec["window_start"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_top1_top2_before": margin_top1_top2_before,
            "target_margin_before_cardsign": cd.get("target_margin_before"),
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_record_ids": donor_recs,
            "pooled_donor_indices": [
                int(v) for v in cand.get("pooled_heldout_donor_indices", [])
            ],
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
            "donor_indices": {
                "working": [int(v) for v in cd.get("working_donor_indices", [])],
                "heldout_base": [
                    int(v) for v in cd.get("heldout_donor_indices", [])
                ],
                "pooled": [
                    int(v) for v in cand.get("pooled_heldout_donor_indices", [])
                ],
            },
            "intervals": sel_iv,
            "mask_length": int(sum(b - a for a, b in sel_iv)),
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "old_2of2_transport_pass": old_2of2,
            "old_L3plus_2of2": bool(issued and old_2of2 and spec)
            if old_2of2 is not None else False,
            "random_flip_rate": (cd.get("specificity") or {}).get(
                "random_flip_rate_interval"
            ),
            "level": int(cd.get("verification_level", 0)),
            "failure_reason": str(cd.get("failure_reason")),
            "gates": gates,
            "seconds": round(time.time() - t0, 3),
        })
    return results


def summarize(
    results: list[dict[str, Any]],
    desc: dict,
    eval_y: np.ndarray,
    eval_meta: list[dict],
) -> dict[str, Any]:
    n = len(results)
    preds = np.asarray([r["pred"] for r in results], dtype=int)
    ys = np.asarray([r["y"] for r in results], dtype=int)
    acc = float(np.mean(preds == ys)) if n else 0.0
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
    per_record: dict[str, dict[str, Any]] = {}
    for r in results:
        d = per_record.setdefault(
            r["record_file"],
            {"n": 0, "y": r["y"], "subject_id": r["subject_id"],
             "condition": r["condition"], "issued": 0, "L3plus": 0,
             "transport": 0, "specificity": 0},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(bool(r["transport_pass"]))
        d["specificity"] += int(bool(r["specificity_calibrated"]))
    per_subject: dict[str, dict[str, Any]] = {}
    for r in results:
        d = per_subject.setdefault(
            r["subject_id"],
            {"n": 0, "issued": 0, "L3plus": 0, "accuracy_correct": 0,
             "records": set()},
        )
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["accuracy_correct"] += int(r["pred"] == r["y"])
        d["records"].add(r["record_file"])
    per_subject = {
        k: {**v, "records": sorted(v["records"]),
            "accuracy": (v["accuracy_correct"] / v["n"]) if v["n"] else None}
        for k, v in sorted(per_subject.items())
    }
    # Per acquisition range / condition / laser diagnostics (descriptive only)
    def group_diag(key_fn) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in results:
            key = str(key_fn(r))
            d = out.setdefault(
                key, {"n": 0, "issued": 0, "L3plus": 0, "correct": 0,
                      "transport": 0, "specificity": 0},
            )
            d["n"] += 1
            d["issued"] += int(r["issued"])
            d["L3plus"] += int(r["L3plus_pool"])
            d["correct"] += int(r["pred"] == r["y"])
            d["transport"] += int(bool(r["transport_pass"]))
            d["specificity"] += int(bool(r["specificity_calibrated"]))
        for d in out.values():
            d["accuracy"] = d["correct"] / d["n"] if d["n"] else None
        return dict(sorted(out.items()))

    per_range = group_diag(lambda r: desc[r["record_file"]]["range"])
    per_condition = group_diag(lambda r: r["condition"])
    per_laser = group_diag(lambda r: desc[r["record_file"]]["laser"])
    per_velocity = group_diag(lambda r: desc[r["record_file"]]["velocity"])
    stratified = {}
    for eq, label in ((True, "pred_eq_true"), (False, "pred_ne_true")):
        sub = [r for r in results if (r["pred"] == r["y"]) == eq]
        stratified[label] = {
            "n": len(sub),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "issued": sum(1 for r in sub if r["issued"]),
        }
    rf = [r["random_flip_rate"] for r in issued
          if r["random_flip_rate"] is not None]
    old_tp = [r for r in issued if r["old_2of2_transport_pass"]]
    old_l3 = sum(1 for r in results if r["old_L3plus_2of2"])
    return {
        "n_cases": n,
        "n_ON_y0": int(np.sum(ys == 0)),
        "n_OFF_y1": int(np.sum(ys == 1)),
        "accuracy": acc,
        "accuracy_by_class": {
            str(c): (float(np.mean([r["pred"] == r["y"]
                                    for r in results if r["y"] == c]))
                     if any(r["y"] == c for r in results) else None)
            for c in (0, 1)
        },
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
        "stratified_pred_eq_true": stratified,
        "per_record": dict(sorted(per_record.items())),
        "per_subject": per_subject,
        "distinct_val_records": len(per_record),
        "distinct_val_subjects": len({r["subject_id"] for r in results}),
        "pooled_donor_records_distinct_counts": {
            str(k): sum(
                1 for r in issued
                if r["n_distinct_pooled_donor_records"] == k)
            for k in sorted({r["n_distinct_pooled_donor_records"]
                             for r in issued})
        },
        "min_pooled_donor_records_issued": (
            min((r["n_distinct_pooled_donor_records"] for r in issued),
                default=None)
        ),
        "per_range_diagnostics": per_range,
        "per_condition_diagnostics": per_condition,
        "per_laser_diagnostics": per_laser,
        "per_velocity_diagnostics": per_velocity,
        "random_interval_flip_rate_issued": {
            "n": len(rf),
            "mean": float(np.mean(rf)) if rf else None,
            "max": float(np.max(rf)) if rf else None,
            "fraction_le_0.10": (
                float(np.mean([v <= 0.10 for v in rf])) if rf else None
            ),
        },
        "old_2of2_transport_among_issued_count": len(old_tp),
        "old_2of2_transport_among_issued_rate": (
            len(old_tp) / n_issued) if n_issued else 0.0,
        "old_L3plus_2of2_count": int(old_l3),
        "old_L3plus_2of2_rate": (old_l3 / n) if n else 0.0,
        "mean_seconds_per_card": (
            float(np.mean([r["seconds"] for r in results])) if n else None),
        "total_card_seconds": float(sum(r["seconds"] for r in results)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=None,
                    help="debug only: score first N val cases")
    args = ap.parse_args()
    t_start = time.time()
    out: dict[str, Any] = {}

    # 1. Metadata + split verification
    meta_files = {}
    for fname, want in METADATA_EXPECTED_SHA.items():
        p = HERE / fname
        if not p.exists():
            raise RuntimeError(f"missing metadata {fname}")
        got = _sha_file(p)
        if got != want:
            raise RuntimeError(f"metadata SHA mismatch {fname}: {got}")
        meta_files[fname] = {"sha256": got, "bytes": p.stat().st_size}
    records = (HERE / "RECORDS").read_text().split()
    desc = parse_file_description((HERE / "file_description.txt").read_text())
    sums = parse_sha256sums((HERE / "SHA256SUMS.txt").read_text())
    if len(records) != 101 or len(desc) != 101:
        raise RuntimeError(f"record/description count {len(records)}/{len(desc)}")
    if set(records) != set(desc):
        raise RuntimeError("RECORDS vs file_description mismatch")
    split = verify_split(records)
    expected_split = {
        "fit_subject_sha": "594d9117b7a6acb0659bb5c4b4ace81094d3e7351470c5c9c874576a8a43629b",
        "donor_subject_sha": "fbc7ce5269055741cb9d08479236b7452cf70a9e94fc45d5ba4a5293b7621ad0",
        "val_subject_sha": "585db6454bf54be8aa8d173aa16f14cd7d812131685fa31822dbe8bee2afda8c",
        "TEST_subject_sha": "9577299e4a14e70d2e2a12ad8f97afcd7e41c14ef45a9c1af1cab2da2813ea62",
        "fit_record_sha": "4c04e1e07233eb1d4474053e24bb548aa8b70194a800d8ea16f7430872ca817d",
        "donor_record_sha": "37c7d38e16803dfacb55a5bbaccb6fb3f565c6449baa1498d737327478155a0e",
        "val_record_sha": "d4e19acca1397f819a0cde8e349e11103906697db50c0a68216ebf948abb3f0f",
        "TEST_record_sha": "59f83b9e3b206c7f077ea53f1662f67d950d9570bfad2ace1dd8fa46a31e8606",
    }
    for k, v in expected_split.items():
        if split[k] != v:
            raise RuntimeError(f"split hash mismatch {k}: {split[k]} != {v}")
    for i, a in enumerate(("fit", "donor", "val", "TEST")):
        for b in ("fit", "donor", "val", "TEST")[i + 1:]:
            assert set(split[a + "_subjects"]).isdisjoint(split[b + "_subjects"])
            assert set(split[a]).isdisjoint(split[b])

    # Verify no TEST file exists locally and local records are exactly 77
    local_files = sorted(p.name for p in DATA.iterdir() if p.is_file())
    for f in local_files:
        sub = REC_RE.match(f).group(1)
        if sub in TEST:
            raise RuntimeError(f"TEST record present pre-lock: {f}")
        if sub not in TRAIN_OK:
            raise RuntimeError(f"unexpected record {f}")
    expected_local = sorted(
        split["fit"] + split["donor"] + split["val"]
    )
    if local_files != expected_local:
        raise RuntimeError("local data dir does not equal fit/donor/val set")
    for f in local_files:
        rel = f"{dir_for_record(f)}/{f}"
        got = _sha_file(DATA / f)
        if sums.get(rel) != got:
            raise RuntimeError(f"downloaded SHA mismatch {f}")

    # record_int map: sorted lexicographic 101 RECORDS names, 1-based
    record_ids = {name: i + 1 for i, name in enumerate(sorted(records))}
    out["record_id_map"] = record_ids
    out["metadata"] = meta_files
    out["source"] = {
        "base": "https://physionet.org/files/tremordb/1.0.0/",
        "version": "1.0.0",
        "doi": "10.13026/C2D097",
        "license": "ODC-BY 1.0",
        "records_total": 101,
        "records_local_train_arms": len(local_files),
        "TEST_records_requested_or_read": 0,
        "TEST_subjects_guarded": sorted(TEST),
        "split_hashes": {k: split[k] for k in expected_split},
        "split_salt": SPLIT_SALT,
    }

    # 2. Decode + window + sample each arm
    arm_windows = {}
    arm_stats = {}
    for arm in ("fit", "donor", "val"):
        w, st = build_arm_windows(arm, split[arm], desc, record_ids)
        arm_windows[arm] = w
        arm_stats[arm] = st
    out["decoder"] = {
        "format": "ASCII text, one decimal float per line; no header; "
                  "whitespace/newline terminated",
        "verification": "decoded length == SAMPLES in file_description.txt "
                        "for all 77 fit/donor/val records; all finite; RATE=100",
        "documented_basis": "README and file_description.txt describe 100 Hz "
                            "samples counts; observed files are plain ASCII "
                            "numeric columns; condition .hea files are not "
                            "WFDB headers and were not used as such",
        "all_fit_donor_val_records_decode_exact": True,
        "arm_window_stats": arm_stats,
    }
    # Verify observed available window counts match protocol F4 exactly
    expected_avail = {
        "fit": {"0": 389, "1": 1180},
        "donor": {"0": 125, "1": 305},
        "val": {"0": 129, "1": 416},
    }
    for arm in ("fit", "donor", "val"):
        got = arm_stats[arm]["windows_by_class"]
        if got != expected_avail[arm]:
            raise RuntimeError(
                f"window availability differs from protocol F4 {arm}: {got}"
            )

    arm_sampled = {}
    arm_X = {}
    arm_info = {}
    for arm in ("fit", "donor", "val"):
        s, X, info = sample_arm(
            arm, arm_windows[arm], CAPS[arm], SEED_BASE[arm]
        )
        arm_sampled[arm] = s
        arm_X[arm] = X
        arm_info[arm] = info
    out["arm_sampling"] = arm_info
    out["caps"] = CAPS
    out["seeds"] = {
        "sampling_seed_base": SEED_BASE,
        "per_case_card_seed": CASE_SEED,
        "random_policy": RANDOM_POLICY_SEED,
        "subject_cluster_bootstrap": BOOTSTRAP_SEED,
        "label_permutation": PERMUTATION_SEED,
        "model_seed": MODEL_SEED,
    }

    # Assertions: expected fit 789, donor 80, val 100; subject disjoint
    assert arm_info["fit"]["sampled_by_class"] == {"0": 389, "1": 400}
    assert arm_info["donor"]["sampled_by_class"] == {"0": 40, "1": 40}
    assert arm_info["val"]["sampled_by_class"] == {"0": 50, "1": 50}
    for i, a in enumerate(("fit", "donor", "val")):
        for b in ("fit", "donor", "val")[i + 1:]:
            assert set(arm_info[a]["subjects_sampled"]).isdisjoint(
                arm_info[b]["subjects_sampled"])
            assert {w["record_file"] for w in arm_sampled[a]}.isdisjoint(
                {w["record_file"] for w in arm_sampled[b]})

    # 3. Fit model on fit arm
    t0 = time.time()
    fit_y = np.asarray([w["y"] for w in arm_sampled["fit"]], dtype=int)
    model = FeatureExtraTrees(N_EST, MODEL_SEED).fit(arm_X["fit"], fit_y)
    if not np.array_equal(model.classes_, np.array([0, 1])):
        raise RuntimeError(f"classes_ != [0,1]: {model.classes_}")
    fit_s = time.time() - t0
    out["model"] = {
        "name": "extra_trees_current12",
        "class": "ExtraTreesClassifier(n_estimators=300, "
                 "max_features='sqrt', min_samples_leaf=1, "
                 "random_state=20261219, n_jobs=-1)",
        "features": "beaconxai.concept_adapters.time_series_window_features"
                    "(x, n_fft_bands=4) -> 12 features",
        "classes_": [int(v) for v in model.classes_],
        "n_fit_windows": int(len(fit_y)),
        "fit_accuracy": float(np.mean(model.predict(arm_X["fit"]) == fit_y)),
        "fit_seconds": round(fit_s, 3),
    }

    # 4. Donor bank
    donor_y = np.asarray([w["y"] for w in arm_sampled["donor"]], dtype=int)
    donor_records = [int(w["record_int"]) for w in arm_sampled["donor"]]
    donor_rec = byc = {}
    for c in (0, 1):
        recs = sorted({w["record_file"] for w in arm_sampled["donor"]
                       if w["y"] == c})
        byc[str(c)] = {
            "n_windows": int(np.sum(donor_y == c)),
            "n_distinct_records": len(recs),
            "records": recs,
            "subjects": sorted({w["subject_id"] for w in arm_sampled["donor"]
                                if w["y"] == c}),
        }
    if any(byc[str(c)]["n_windows"] < 10 or
           byc[str(c)]["n_distinct_records"] < 2 for c in (0, 1)):
        raise RuntimeError(f"donor bank insufficient: {byc}")
    dn_pred = model.predict(arm_X["donor"])
    donor_acc = float(np.mean(dn_pred == donor_y))
    donor_acc_by_class = {
        str(c): float(np.mean(dn_pred[donor_y == c] == donor_y[donor_y == c]))
        for c in (0, 1)
    }
    out["donor_bank"] = {
        "n_windows": int(len(donor_y)),
        "by_class": byc,
        "accuracy": donor_acc,
        "accuracy_by_class": donor_acc_by_class,
        "donor_records_int": donor_records,
    }
    # Save frozen model / donor artifacts (artifact-local)
    with open(HERE / "model_extra_trees_current12_tremordb.pkl", "wb") as fh:
        pickle.dump({
            "model": model,
            "feature_fn": "time_series_window_features(n_fft_bands=4)",
            "classes_": model.classes_,
            "seed": MODEL_SEED,
            "T": T_WIN,
        }, fh)
    np.savez(
        HERE / "donor_windows_tremordb.npz",
        X=arm_X["donor"], y=donor_y,
        record_int=np.asarray(donor_records, dtype=int),
        subject=np.asarray([w["subject_id"] for w in arm_sampled["donor"]]),
        record_file=np.asarray([w["record_file"] for w in arm_sampled["donor"]]),
        window_start=np.asarray(
            [w["window_start"] for w in arm_sampled["donor"]], dtype=int),
    )

    # 5. Val cards
    val_meta = arm_sampled["val"]
    val_X = arm_X["val"]
    val_y = np.asarray([w["y"] for w in val_meta], dtype=int)
    t_cards = time.time()
    results = run_cases(
        model, arm_X["donor"], donor_y, donor_records, val_X, val_meta,
        max_cases=args.smoke,
    )
    cards_s = time.time() - t_cards
    use_results = results if args.smoke is None else results[:]
    val_summary = summarize(
        use_results, desc, val_y[:len(use_results)], val_meta[:len(use_results)]
    )
    policy = evaluate_fixed_policy(use_results)
    rand_policy = random_policy_control(use_results)

    # 6. Label-permutation fit control
    t0 = time.time()
    rng_perm = np.random.default_rng(PERMUTATION_SEED)
    fit_y_perm = rng_perm.permutation(fit_y)
    model_perm = FeatureExtraTrees(N_EST, MODEL_SEED).fit(
        arm_X["fit"], fit_y_perm
    )
    val_pred_perm = model_perm.predict(val_X)
    val_acc_perm = float(np.mean(val_pred_perm == val_y))
    perm_s = time.time() - t0
    controls = {
        "chance_accuracy": 0.50,
        "label_permutation_fit_control": {
            "seed": PERMUTATION_SEED,
            "fit_accuracy_permuted": float(
                np.mean(model_perm.predict(arm_X["fit"]) == fit_y_perm)
            ),
            "val_accuracy": val_acc_perm,
            "leakage_suspected_gt_0.75": bool(val_acc_perm > 0.75),
            "seconds": round(perm_s, 3),
        },
        "donor_bank_accuracy": {
            "overall": donor_acc,
            "by_class": donor_acc_by_class,
        },
        "random_policy_top25": rand_policy,
        "old_2of2_heldout_baseline": {
            "transport_among_issued_rate":
                val_summary["old_2of2_transport_among_issued_rate"],
            "L3plus_2of2_rate": val_summary["old_L3plus_2of2_rate"],
        },
        "random_interval_specificity_issued":
            val_summary["random_interval_flip_rate_issued"],
    }

    # 7. No-burn gate G1-G5
    vm = val_summary
    gate_conditions = {
        "G1_val_acc_ge_0.75": {
            "value": vm["accuracy"],
            "threshold": GATE["G1_acc"],
            "pass": bool(vm["accuracy"] >= GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": vm["L3plus_rate"],
            "count": vm["L3plus_count"],
            "denom": vm["n_cases"],
            "threshold": GATE["G2_L3plus"],
            "boundary_0.30": vm["L3plus_rate"],
            "boundary_0.30_pass_descriptive_only":
                bool(vm["L3plus_rate"] >= GATE["G2_boundary"]),
            "pass": bool(vm["L3plus_rate"] >= GATE["G2_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": vm["transport_among_issued_rate"],
            "count": vm["transport_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G3_transport_issued"],
            "pass": bool(vm["transport_among_issued_rate"]
                         >= GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": vm["specificity_among_issued_rate"],
            "count": vm["specificity_among_issued_count"],
            "denom": vm["issued_count"],
            "threshold": GATE["G4_specificity_issued"],
            "pass": bool(vm["specificity_among_issued_rate"]
                         >= GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "value": vm["issued_count"],
            "fraction": vm["issued_fraction"],
            "min_count": GATE["G5_issued_count"],
            "min_fraction": GATE["G5_issued_fraction"],
            "pass": bool(
                vm["issued_count"] >= GATE["G5_issued_count"]
                and vm["issued_fraction"] >= GATE["G5_issued_fraction"]
            ),
        },
    }
    gate_pass = all(c["pass"] for c in gate_conditions.values())
    status_outcome = (
        "TRAIN_PREFLIGHT_GATE_PASS_READY_FOR_HUMAN_LOCK"
        if gate_pass else "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    )
    elapsed = time.time() - t_start
    timings = {
        "model_fit_s": round(fit_s, 3),
        "val_cards_s": round(cards_s, 3),
        "permutation_control_s": round(perm_s, 3),
        "total_s": round(elapsed, 3),
    }

    report = {
        "status": "TRAIN_ONLY_PREFLIGHT_DRAFT_NOT_LOCKED",
        "outcome": status_outcome,
        "smoke": args.smoke,
        "gate_version": GATE_VERSION,
        "gate_m_k": {"m": 8, "k": 4, "min_donor_records": 2},
        "gate_conditions": gate_conditions,
        "gate_pass": bool(gate_pass),
        "gate_thresholds": GATE,
        "val_summary": vm,
        "fixed_policy_val_descriptive": policy,
        "controls": controls,
        "arm_sampling": arm_info,
        "arm_window_stats": arm_stats,
        "decoder": out["decoder"],
        "model": out["model"],
        "donor_bank": out["donor_bank"],
        "record_id_map": record_ids,
        "source": out["source"],
        "metadata": meta_files,
        "timings": timings,
        "config": {
            "T": T_WIN, "fs": FS, "lengths": list(LENGTHS),
            "beacon_config": {k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in CONFIG_KW.items()},
            "caps": CAPS,
            "seeds": out["seeds"],
            "normalization": "per-record z-score (ddof=0), no per-window "
                             "z-score; tail <200 samples dropped",
            "labels": {"DBS_ON_y0": ["ren", "ref"],
                       "DBS_OFF_y1": ["ron", "rof", "r15of", "r30of",
                                      "r45of", "r60of"]},
            "policy": "issued margin_top1_top2_before desc; unissued -inf; "
                      "K=ceil(0.25 n); no top-up; no fitted parameters",
        },
    }
    _write_json(HERE / ("smoke_report.json" if args.smoke else "report.json"),
                report)
    _write_json(
        HERE / ("smoke_results.json" if args.smoke else "preflight_results.json"),
        [{
            **r,
            "arm": "val",
        } for r in use_results],
    )
    policy_doc = {
        "artifact": "policy_tremordb_val.json",
        "status": "FROZEN_candidate_fixed_rule_no_fitted_parameters",
        "dataset": "PhysioNet tremordb 1.0.0",
        "created_utc": "2026-12-25",
        "policy": {
            "type": "fixed_margin_top1_top2_before_desc_among_issued",
            "score_issued": "margin_top1_top2_before = p_(1) - p_(2) "
                            "(binary |2p_1 - 1|)",
            "score_unissued": "-inf",
            "rank": "score descending, ties case_index ascending",
            "k_fraction": 0.25,
            "k_rule": "K = ceil(0.25 * n)",
            "top_up": False,
            "fitted_parameters": False,
            "coefficients": None,
            "criterion2_min_precision": 0.80,
            "criterion2_min_coverage": 0.25,
            "note": "Fixed before TEST; never map unissued to -1.0; val "
                    "top-25% descriptive only, not used to tune.",
        },
        "val_descriptive": {
            "n": vm["n_cases"],
            "issued": vm["issued_count"],
            "L3plus_pool": vm["L3plus_count"],
            "L3plus_pool_rate": vm["L3plus_rate"],
            "transport_among_issued": vm["transport_among_issued_count"],
            "transport_among_issued_rate":
                vm["transport_among_issued_rate"],
            "specificity_among_issued": vm["specificity_among_issued_count"],
            "specificity_among_issued_rate":
                vm["specificity_among_issued_rate"],
            "val_accuracy_descriptive_only": vm["accuracy"],
            "K": policy["K"],
            "selected_issued": policy["selected_issued"],
            "selected_hits_L3plus": policy["selected_hits_L3plus"],
            "precision_hits_over_K": policy["precision_hits_over_K"],
            "coverage_issued_over_n": policy["coverage_issued_over_n"],
            "all_K_issued": policy["all_K_issued"],
            "criterion2_descriptive_pass_ge0.80":
                policy["criterion2_descriptive_pass_ge0.80"],
        },
    }
    _write_json(HERE / ("smoke_policy_val.json" if args.smoke else "policy_val.json"),
                policy_doc)

    # Lock manifest draft (hashes of frozen artifacts & metadata; no TEST data)
    def sha_if(path: Path):
        return _sha_file(path) if path.exists() else None

    lock_manifest = {
        "status": "DRAFT_PREFLIGHT_ONLY_NOT_LOCKED_NO_TEST_OPENED",
        "protocol": "tremordb_pool_m8k4_v2_T200_perrecord_zscore",
        "protocol_draft_path":
            "artifacts/external_tremordb_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "protocol_draft_sha256": sha_if(
            ROOT / "artifacts" / "external_tremordb_protocol_2026_12_26"
            / "PROTOCOL_DRAFT.md"),
        "preflight_runner_path":
            "artifacts/external_tremordb_2026_12_26/run_preflight.py",
        "preflight_runner_sha256": sha_if(HERE / "run_preflight.py"),
        "downloader_sha256": sha_if(HERE / "download_train.py"),
        "wrapper_sha256": sha_if(HERE / "pool_transport_wrapper.py"),
        "explainer_sha256": sha_if(ROOT / "beaconxai" / "explainer.py"),
        "concept_adapters_sha256":
            sha_if(ROOT / "beaconxai" / "concept_adapters.py"),
        "metadata_sha256": {k: v["sha256"] for k, v in meta_files.items()},
        "report_sha256": sha_if(HERE / "report.json"),
        "preflight_results_sha256": sha_if(HERE / "preflight_results.json"),
        "policy_sha256": sha_if(HERE / "policy_val.json"),
        "model_pkl_sha256": sha_if(
            HERE / "model_extra_trees_current12_tremordb.pkl"),
        "donor_npz_sha256": sha_if(HERE / "donor_windows_tremordb.npz"),
        "model": "extra_trees_current12",
        "gate_version": GATE_VERSION,
        "gate_m_k": {"m": 8, "k": 4, "min_donor_records": 2},
        "gate_thresholds": {
            "G1_val_acc": GATE["G1_acc"],
            "G2_val_L3plus": GATE["G2_L3plus"],
            "G2_boundary_descriptive": GATE["G2_boundary"],
            "G3_transport_issued": GATE["G3_transport_issued"],
            "G4_specificity_issued": GATE["G4_specificity_issued"],
            "G5_issued_count": GATE["G5_issued_count"],
            "G5_issued_fraction": GATE["G5_issued_fraction"],
            "criterion1_min_rate": 0.30,
            "criterion1_p0": 0.20,
            "criterion1_alpha": 0.05,
            "criterion2_min_precision": 0.80,
            "criterion2_min_coverage": 0.25,
            "criterion2_k_fraction": 0.25,
            "test_cap_per_class": 60,
            "test_seed_base": 2026122904,
            "bootstrap_seed": 2026122910,
            "bootstrap_B": 10000,
            "min_windows_per_class": 5,
        },
        "split": {
            "salt": SPLIT_SALT,
            "arms": {
                "fit": split["fit_subjects"],
                "donor": split["donor_subjects"],
                "val": split["val_subjects"],
                "TEST": split["TEST_subjects"],
            },
            "hashes": {k: split[k] for k in expected_split},
        },
        "record_id_map_sorted_1_based": record_ids,
        "public_sha256sums_sha256": meta_files["SHA256SUMS.txt"]["sha256"],
        "train_records_downloaded": 77,
        "test_records_downloaded_or_read": 0,
        "test_record_hashes_public_only": {
            f: sums[
                f"{REC_RE.match(f).group(2)}"
                f"{'h' if int(REC_RE.match(f).group(1)[1:]) <= 8 else 'l'}"
                f"/{f}"
            ]
            for f in split["TEST"]
        },
        "gate_pass": bool(gate_pass),
        "pending_before_lock": [
            "human approval of PROTOCOL_DRAFT.md items 1-7",
            "Data Steward config_locked.json + SHA lock",
            "independent Reviewer leakage/guard check",
            "Hookkeeper guard-test sign-off",
            "git commit of frozen artifacts (not done in preflight)",
            "burn-log row only after gate PASS and lock",
        ],
        "no_test_claim": "TEST subjects g2,g13,s15 never downloaded, "
                         "decoded, or scored; only public names/hashes used.",
    }
    _write_json(HERE / ("smoke_lock_manifest.json" if args.smoke
                        else "LOCK_MANIFEST.json"), lock_manifest)

    if args.smoke is None:
        md = _render_markdown(report, lock_manifest)
        (HERE / "TRAIN_PREFLIGHT_REPORT.md").write_text(md, encoding="utf-8")

    print(json.dumps({
        "outcome": status_outcome,
        "gate_pass": gate_pass,
        "n_cases": vm["n_cases"],
        "val_acc": vm["accuracy"],
        "L3plus_rate": vm["L3plus_rate"],
        "issued": [vm["issued_count"], vm["n_cases"]],
        "transport_issued": vm["transport_among_issued_rate"],
        "specificity_issued": vm["specificity_among_issued_rate"],
        "policy": {
            "K": policy["K"],
            "selected_issued": policy["selected_issued"],
            "hits": policy["selected_hits_L3plus"],
            "precision": policy["precision_hits_over_K"],
            "coverage": policy["coverage_issued_over_n"],
        },
        "timings": timings,
    }, indent=2))
    return 0


def _render_markdown(report: dict, lock: dict) -> str:
    vm = report["val_summary"]
    gm = report["gate_conditions"]
    pol = report["fixed_policy_val_descriptive"]
    ctrl = report["controls"]
    lines = [
        "# tremordb TRAIN-only preflight report",
        "",
        f"**Outcome:** `{report['outcome']}`  ",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fit/donor/val subjects only; TEST subjects g2,g13,s15 never "
        "downloaded or read).",
        "",
        f"- Model: `{report['model']['name']}` "
        f"({report['model']['n_fit_windows']} fit windows, "
        f"classes {report['model']['classes_']})",
        f"- Gate: `{report['gate_version']}` (m=8, k=4, >=2 donor records)",
        "- Source: PhysioNet tremordb 1.0.0, "
        "https://physionet.org/files/tremordb/1.0.0/; metadata SHA-256 "
        "verified against protocol F3; 77 fit/donor/val records downloaded "
        "via per-record URLs, every SHA-256 against public SHA256SUMS.txt "
        "and every decoded sample count against file_description.txt.",
        "- TEST records downloaded/read: **0** (hard guard rejects TEST "
        "subjects {g2, g13, s15}).",
        "",
        "## Decoder / format",
        "",
        f"- {report['decoder']['format']}.",
        f"- Verification: {report['decoder']['verification']}.",
        "- Condition `.hea` files are not WFDB headers and were not used; "
        "decoder established from fit/donor/val inspection only.",
        "- Normalization: per-record z-score `(x-mean)/max(std_pop,1e-8)`; "
        "no per-window z-score; non-overlapping T=200 windows at 100 Hz; "
        "tail <200 samples dropped.",
        "",
        "## Split and pools",
        "",
    ]
    for arm in ("fit", "donor", "val"):
        info = report["arm_sampling"][arm]
        st = report["arm_window_stats"][arm]
        lines.append(
            f"- **{arm}**: subjects {info['subjects_sampled']}; records "
            f"{info['records_sampled']}; available {info['available_by_class']}"
            f"; sampled {info['sampled_by_class']} (n={info['sampled_total']});"
            f" flatline excluded={len(st['flatline_excluded'])}"
        )
    db = report["donor_bank"]
    lines += [
        f"- Donor bank distinct records by class: "
        f"ON y=0 {db['by_class']['0']['n_distinct_records']} "
        f"{db['by_class']['0']['records']}, "
        f"OFF y=1 {db['by_class']['1']['n_distinct_records']}; "
        f"donor-bank accuracy {db['accuracy']:.4f}.",
        "",
        "## Gate conditions (pre-registered; G2 default 0.35)",
        "",
        "| condition | value | threshold | pass |",
        "|---|---|---|---|",
        f"| G1_val_acc_ge_0.75 | {gm['G1_val_acc_ge_0.75']['value']:.4f} | "
        f"{gm['G1_val_acc_ge_0.75']['threshold']} | "
        f"{gm['G1_val_acc_ge_0.75']['pass']} |",
        f"| G2_val_L3plus_ge_0.35 | {gm['G2_val_L3plus_ge_0.35']['value']:.4f}"
        f" ({gm['G2_val_L3plus_ge_0.35']['count']}/"
        f"{gm['G2_val_L3plus_ge_0.35']['denom']}) | "
        f"{gm['G2_val_L3plus_ge_0.35']['threshold']} | "
        f"{gm['G2_val_L3plus_ge_0.35']['pass']} |",
        f"| G3_transport_issued_ge_0.50 | "
        f"{gm['G3_transport_issued_ge_0.50']['value']:.4f} | "
        f"{gm['G3_transport_issued_ge_0.50']['threshold']} | "
        f"{gm['G3_transport_issued_ge_0.50']['pass']} |",
        f"| G4_specificity_issued_ge_0.85 | "
        f"{gm['G4_specificity_issued_ge_0.85']['value']:.4f} | "
        f"{gm['G4_specificity_issued_ge_0.85']['threshold']} | "
        f"{gm['G4_specificity_issued_ge_0.85']['pass']} |",
        f"| G5_issued_count_and_fraction | "
        f"{gm['G5_issued_count_and_fraction']['value']} "
        f"({gm['G5_issued_count_and_fraction']['fraction']:.4f}) | "
        f">=20 and >=0.50 | {gm['G5_issued_count_and_fraction']['pass']} |",
        "",
        f"- G2 boundary 0.30 descriptive: "
        f"{gm['G2_val_L3plus_ge_0.35']['boundary_0.30_pass_descriptive_only']} "
        "(not gating).",
        "",
        "## Val metrics (T=200, scaled config)",
        "",
        f"- val accuracy: {vm['accuracy']:.4f} "
        f"(by class {vm['accuracy_by_class']})",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = "
        f"{vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = "
        f"{vm['L3plus_rate']:.4f}",
        f"- transport among issued: {vm['transport_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['transport_among_issued_rate']:.4f}",
        f"- specificity among issued: "
        f"{vm['specificity_among_issued_count']}/{vm['issued_count']} = "
        f"{vm['specificity_among_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} "
        "(secondary only)",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths issued: {vm['mask_length_counts']}",
        f"- pooled donor distinct records per issued card: "
        f"{vm['pooled_donor_records_distinct_counts']} "
        f"(min={vm['min_pooled_donor_records_issued']})",
        f"- per-class: {vm['by_true_class']}",
        f"- per-subject: {vm['per_subject']}",
        f"- per-record: {vm['per_record']}",
        f"- per-condition: {vm['per_condition_diagnostics']}",
        f"- per-range diagnostics: {vm['per_range_diagnostics']}",
        f"- per-laser: {vm['per_laser_diagnostics']}",
        f"- old 2/2 held-out transport among issued: "
        f"{vm['old_2of2_transport_among_issued_rate']:.4f}; "
        f"old L3+ (2/2) rate: {vm['old_L3plus_2of2_rate']:.4f}",
        "",
        "## Fixed gate-blind policy (descriptive on val; no tuning)",
        "",
        f"- rule: `{pol['score_issued']}` if issued else `-inf`; rank desc, "
        "ties case_index asc",
        f"- K=ceil(0.25 n)={pol['K']}; selected issued={pol['selected_issued']};"
        f" unissued selected={pol['selected_unissued']}; "
        f"hits={pol['selected_hits_L3plus']}; "
        f"precision={pol['precision_hits_over_K']:.4f}; "
        f"coverage={pol['coverage_issued_over_n']:.4f}; "
        f"all_K_issued={pol['all_K_issued']}",
        f"- descriptive criterion2 (all K issued and precision>=0.80): "
        f"{pol['criterion2_descriptive_pass_ge0.80']}",
        "",
        "## Controls",
        "",
        f"- chance accuracy 0.50; val accuracy {vm['accuracy']:.4f}",
        f"- label-permutation fit control: val accuracy "
        f"{ctrl['label_permutation_fit_control']['val_accuracy']:.4f} "
        f"(leakage_suspected_gt_0.75="
        f"{ctrl['label_permutation_fit_control']['leakage_suspected_gt_0.75']})",
        f"- donor-bank accuracy: {ctrl['donor_bank_accuracy']}",
        f"- random-policy top-25% control: {ctrl['random_policy_top25']}"
        f"",
        f"- random interval specificity (issued): "
        f"{ctrl['random_interval_specificity_issued']}",
        "",
        "## Timings (seconds)",
        "",
        f"- {report['timings']}",
        "",
        "## Blockers / not done / disclosure",
        "",
        "- Protocol remains DRAFT; no human approval / FROZEN lock yet.",
        "- No TEST record body was downloaded, parsed, or scored; TEST split "
        "{g2,g13,s15} remains unread and unburned.",
        "- No git commit; no edits outside "
        "artifacts/external_tremordb_2026_12_26/.",
        "- `.let`/`.rit` files decode cleanly as ASCII one-float-per-line; "
        "sample counts match file_description.txt for all 77 TRAIN records. "
        "Values are quantized (range-dependent resolution); per-record "
        "z-scoring removes gain, not quantisation/noise-floor differences.",
        "- Per-record z-scoring discards absolute amplitude (dominant "
        "documented DBS effect), as pre-registered; acquisition range/laser "
        "settings are condition-confounded, so a PASS would be condition-state "
        "evidence only.",
        "- Independent Reviewer and Hookkeeper sign-off, config lock, burn "
        "manifest/row, and one-shot TEST runner are not yet done.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
