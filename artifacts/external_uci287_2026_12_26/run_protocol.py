"""UCI 287 T=80 config A frozen-candidate protocol runner.

Modes:
  train-preflight : TRAIN/val only; rebuilds T=80 arms (fit {1,2,4,8,10,12},
                    donor {3,5,6,9}, val {7,13}), verifies the val-selected
                    config A metrics, fits the gate-blind selective policy on
                    val only, and writes the cache/evidence needed for the lock
                    + one-shot TEST.  TEST subjects {11,14,15} are never opened.
  check-guards    : static guards only (protocol/lock/burn/explainer/burn-log/
                    git-clean); never opens TEST, never appends burn log.
  test            : one-shot TEST mode.  Requires protocol FROZEN, lock manifest
                    SHAs matching, BURN_MANIFEST authorized, burn log lacking
                    `| UCI 287 |`, explainer locked/unchanged, git clean.  Only
                    then appends the burn row once, loads TEST subjects
                    {11,14,15} once, caps per protocol, scores cards, writes
                    test_report.json.  Must NOT be executed until lock/commit.

No aeon.  No edits outside this artifact directory by these modes (except the
authorized burn-log append inside test mode, which is not executed here).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import uci287_io as uio  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402
from uci287_models import make_model  # noqa: E402

warnings.filterwarnings("ignore")

ZIP_PATH_DEFAULT = "/tmp/opencode/uci287/uci287.zip"
CACHE_DIR_DEFAULT = "/tmp/opencode/uci287/t80_protocol"
ZIP_SHA256 = "0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed"
ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00287/"
    "Activity%20Recognition%20from%20Single%20Chest-Mounted%20Accelerometer.zip"
)

T_LEN = 80
C = 3
LENGTHS = (4, 5, 6, 7, 9, 12, 13, 16, 20, 24, 30, 40, 52)
MAX_CHANGED_FRACTION = 0.65
CONFIG_KW = dict(
    lengths=LENGTHS,
    budget=40,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=MAX_CHANGED_FRACTION,
    max_intervals=1,
    beam_width=15,
    selector="ranked_cal",
    candidate_selection="length_balanced",
    min_mask_fraction=0.0,
)
CAPS = {"fit": 800, "donor": 300, "val": 100, "test": 100}  # per class
CAP_SEED_BASE = {
    "fit": 2026122701,
    "donor": 2026122702,
    "val": 2026122703,
    "test": 2026122704,
}
CASE_SEED = 2026122706
RANDOM_CONTROL_SEED = 2026122707
BOOTSTRAP_SEED = 2026122710
PERMUTATION_SEED = 2026122705

FIT_SUBJECTS = {"12", "4", "1", "10", "8", "2"}
DONOR_SUBJECTS = {"3", "9", "6", "5"}
VAL_SUBJECTS = {"7", "13"}
TEST_SUBJECTS = {"11", "14", "15"}
EXPECTED_ARMS = {
    "fit": FIT_SUBJECTS, "donor": DONOR_SUBJECTS,
    "val": VAL_SUBJECTS, "TEST": TEST_SUBJECTS,
}
PRIMARY_MODEL = "extra_trees_current12"
MODEL_SEED = 20261219

# Frozen expected val metrics for config A (used as a consistency assertion in
# train-preflight; values from artifacts/uci287_t80_tweaks_2026_12_26).
EXPECTED_VAL = {
    "val_accuracy": 0.795,
    "issued_count": 148,
    "L3plus_count": 64,
    "transport_among_issued_count": 78,
    "specificity_among_issued_count": 129,
    "L4plus_count": 35,
    "L5plus_count": 5,
}

POLICY_FEATURES = [
    "p_target_before",
    "margin_top1_top2_before",
    "log1p_n_working_candidates",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
FALLBACK_FEATURES = POLICY_FEATURES[:3]
FALLBACK_SIGNS = (1, 1, 1)

BURN_ROW = (
    "| UCI 287 | 2026-12-25 | One-shot external TEST opened under frozen "
    "protocol + authorized BURN_MANIFEST (run in progress; do not reuse for "
    "tuning) | protocol.md | test_report.json | **BURNED** — TEST opened |"
)
BURN_TOKEN = "| UCI 287 |"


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


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ---------------------------------------------------------------------------
# T-parameterized guarded windowing (identical to prior T=80 diagnostics)
# ---------------------------------------------------------------------------
def _window_subject_csv_t(data: bytes, stem: str, t_len: int) -> dict[str, Any]:
    arr = np.loadtxt(io.BytesIO(data), delimiter=",", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"subject {stem}: expected 5 columns, got {arr.shape}")
    n_rows = int(arr.shape[0])
    seq = arr[:, 0]
    xyz = arr[:, 1:4]
    labels_raw = arr[:, 4]
    finite_rows = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(labels_raw)
        & np.isfinite(seq)
    )
    e1_nonfinite = int((~finite_rows).sum())
    labels_int = np.rint(labels_raw).astype(np.int64)
    code = np.where(finite_rows, labels_int, -2)
    change = np.empty(len(code), dtype=bool)
    if len(code):
        change[0] = True
        change[1:] = code[1:] != code[:-1]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], len(code)]
    else:
        starts = np.array([], dtype=int)
        ends = np.array([], dtype=int)

    windows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    label_sample_counts: dict[str, int] = {}
    exclusions = {
        "E1_nonfinite_rows": e1_nonfinite,
        "E1_label_not_in_3_4_rows": 0,
        "E2_labels_1_2_5_6_7_rows": 0,
        "E1_runs_shorter_than_T": 0,
        "E1_degenerate_windows": 0,
        "remainder_samples_dropped": 0,
    }
    n_runs_valid_label = 0
    window_index = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        lab = int(code[s])
        run_len = int(e - s)
        if lab == -2:
            continue
        label_sample_counts[str(lab)] = (
            label_sample_counts.get(str(lab), 0) + run_len
        )
        if lab in uio.LABEL_MAP:
            n_runs_valid_label += 1
            n_win = run_len // t_len
            exclusions["remainder_samples_dropped"] += run_len - n_win * t_len
            if run_len < t_len:
                exclusions["E1_runs_shorter_than_T"] += 1
                continue
            for k in range(n_win):
                a = s + k * t_len
                b = a + t_len
                xw = np.asarray(xyz[a:b], dtype=np.float64)
                if xw.shape != (t_len, 3):
                    raise ValueError(
                        f"expected window {(t_len, 3)}, got {xw.shape}"
                    )
                if not np.isfinite(xw).all():
                    exclusions["E1_degenerate_windows"] += 1
                    continue
                mu = xw.mean(axis=0)
                sd = xw.std(axis=0)  # population std (ddof=0)
                if bool(np.all(sd <= 1e-12)):
                    exclusions["E1_degenerate_windows"] += 1
                    continue
                z = (xw - mu) / np.maximum(sd, 1e-8)
                y = int(uio.LABEL_MAP[lab])
                windows.append(z)
                records.append({
                    "subject": str(stem),
                    "window_index": int(window_index),
                    "run_start_row": int(s),
                    "window_in_run": int(k),
                    "y": y,
                    "label_raw": int(lab),
                })
                window_index += 1
        elif lab in uio.E2_LABELS:
            exclusions["E2_labels_1_2_5_6_7_rows"] += run_len
        else:
            exclusions["E1_label_not_in_3_4_rows"] += run_len

    X = (
        np.asarray(windows, dtype=np.float64)
        if windows
        else np.zeros((0, t_len, 3), dtype=np.float64)
    )
    y = np.asarray([r["y"] for r in records], dtype=int)
    return {
        "subject": str(stem),
        "n_rows": n_rows,
        "label_sample_counts": dict(sorted(label_sample_counts.items())),
        "n_runs_valid_label": int(n_runs_valid_label),
        "X": X,
        "y": y,
        "records": records,
        "exclusions": exclusions,
    }


def _record_positions(res: dict[str, Any]) -> dict[tuple[str, int], int]:
    stem = str(res["subject"])
    return {
        (stem, int(r["window_index"])): i
        for i, r in enumerate(res["records"])
    }


def _assemble_arm(subject_results: dict[str, dict[str, Any]],
                  pos_maps: dict[str, dict[tuple[str, int], int]],
                  arm_records: list[dict[str, Any]],
                  t_len: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for r in arm_records:
        stem = str(r["subject"])
        row = pos_maps[stem][(stem, int(r["window_index"]))]
        xs.append(subject_results[stem]["X"][row])
        ys.append(int(r["y"]))
        if int(r["y"]) != int(subject_results[stem]["y"][row]):
            raise RuntimeError("label mismatch when assembling arm")
    X = (np.asarray(xs, dtype=np.float64) if xs
         else np.zeros((0, t_len, 3), dtype=np.float64))
    return X, np.asarray(ys, dtype=int)


def _load_split(zip_path: Path) -> dict[str, Any]:
    listing = uio.list_zip_stems(zip_path)
    if listing["zip_sha256"] != ZIP_SHA256:
        raise RuntimeError(
            f"zip SHA mismatch: {listing['zip_sha256']} != {ZIP_SHA256}"
        )
    split = uio.deterministic_subject_split(listing["stems"])
    arms = {k: set(map(str, v)) for k, v in split["arms"].items()}
    if any(arms[k] != EXPECTED_ARMS[k] for k in EXPECTED_ARMS):
        raise RuntimeError(f"unexpected split arms: {arms}")
    allowed = arms["fit"] | arms["donor"] | arms["val"]
    if allowed & arms["TEST"]:
        raise RuntimeError("split overlap between TRAIN and TEST")
    return {"listing": listing, "split": split, "arms": arms,
            "allowed": allowed, "test_stems": arms["TEST"]}


# ---------------------------------------------------------------------------
# Worker for cards + policy features
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(payload_path: str, config_dict: dict[str, Any]) -> None:
    with open(payload_path, "rb") as fh:
        state = pickle.load(fh)
    model = state["model"]
    if hasattr(model, "clf") and hasattr(model.clf, "n_jobs"):
        model.clf.n_jobs = 1
    cfg = BeaconConfig(**config_dict)
    cfg.validate()
    ex = BeaconExplainer(
        model, state["donor_X"], state["donor_y"], config=cfg
    )
    _WORKER_STATE.update({
        "model": model,
        "donor_X": state["donor_X"],
        "donor_y": state["donor_y"],
        "X": state["X"],
        "y": state["y"],
        "recs": state["recs"],
        "ex": ex,
        "config_dict": config_dict,
    })


def _extract_policy_features(cd: dict, ex: BeaconExplainer, x: np.ndarray,
                             donor_X: np.ndarray, donor_y: np.ndarray
                             ) -> dict[str, float | None]:
    if not cd["issued"]:
        return {k: None for k in POLICY_FEATURES}
    probs = np.asarray(cd["probabilities_before"], dtype=float)
    p_sorted = np.sort(probs)[::-1]
    target = int(cd["target_class"])
    t_len = int(ex.T)
    intervals = cd["intervals"]
    total = int(sum(int(b) - int(a) for a, b in intervals))
    counts = cd.get("counts") or {}
    n_work = counts.get("n_working_candidates")
    features: dict[str, float | None] = {
        "p_target_before": float(cd["target_probability_before"]),
        "margin_top1_top2_before": float(
            p_sorted[0] - (p_sorted[1] if len(p_sorted) > 1 else 0.0)
        ),
        "log1p_n_working_candidates": (
            float(np.log1p(n_work)) if n_work is not None else None
        ),
        "interval_len_frac": float(total / t_len),
    }
    bank_dist = np.mean((donor_X - x[None]) ** 2, axis=(1, 2))
    dist_bank_mean = float(bank_dist.mean())
    target_mask = donor_y == target
    n_target = int(target_mask.sum())
    correct_mask = target_mask & (ex.train_pred == target)
    n_correct = int(correct_mask.sum())
    work_ids = [int(v) for v in cd.get("working_donor_indices", [])]
    dwm = float(bank_dist[work_ids].mean()) if work_ids else None
    features["dist_work_ratio_bank"] = (
        float(dwm / dist_bank_mean) if dwm is not None and dist_bank_mean else None
    )
    features["donor_p_target_work_mean"] = (
        float(ex.train_prob[work_ids, target].mean()) if work_ids else None
    )
    features["target_pool_frac_correct"] = (
        float(n_correct / n_target) if n_target > 0 else None
    )
    return {k: features.get(k) for k in POLICY_FEATURES}


def _run_case(case_index: int) -> dict[str, Any]:
    st = _WORKER_STATE
    ex: BeaconExplainer = st["ex"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    x = st["X"][case_index]
    rec = st["recs"][case_index]
    ci = int(rec["case_index"])
    if ci != case_index:
        raise RuntimeError("case_index not aligned with sorted list")
    t0 = time.time()
    cfg = BeaconConfig(**st["config_dict"], seed=int(CASE_SEED + ci))
    cfg.validate()
    ex.config = cfg
    probs = ex._probs(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    card = ex.explain(x, target=target, source_id=ci)
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    l3 = bool(
        cd["issued"] and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    spec = cd.get("specificity") or {}
    counts = cd.get("counts") or {}
    features = _extract_policy_features(cd, ex, x, donor_X, donor_y)
    return {
        "case_index": ci,
        "subject": str(rec["subject"]),
        "window_index": int(rec["window_index"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "issued": bool(cd["issued"]),
        "L3plus": l3,
        "L4plus": bool(cd["strong_except_delay"]),
        "L5plus": bool(cd["strong_with_delay"]),
        "level": int(cd["verification_level"]),
        "transport_pass": bool(gates.get("transport_pass", False)),
        "specificity_calibrated": bool(
            gates.get("specificity_calibrated", False)
        ),
        "minimal": bool(gates.get("minimal", False)),
        "seam_pass": bool(gates.get("seam_pass", False)),
        "noise_stable": bool(gates.get("noise_stable", False)),
        "delay_pass_unchanged": bool(
            gates.get("delay_pass_unchanged", False)
        ),
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "specificity_random_flip_rate_interval": float(
            spec.get("random_flip_rate_interval", 0.0)
        ),
        "counts": counts,
        "features": features,
        "seconds": round(time.time() - t0, 3),
    }


def _run_cards(model: Any, donor_X: np.ndarray, donor_y: np.ndarray,
               X: np.ndarray, y: np.ndarray, recs: list[dict[str, Any]],
               config_dict: dict[str, Any], workers: int,
               cache_dir: Path) -> list[dict[str, Any]]:
    if len(recs) == 0:
        return []
    payload_path = cache_dir / f"worker_payload_{os.getpid()}.pkl"
    with open(payload_path, "wb") as fh:
        pickle.dump({
            "model": model,
            "donor_X": donor_X,
            "donor_y": donor_y,
            "X": X,
            "y": y,
            "recs": recs,
        }, fh, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        t0 = time.time()
        out_by_ci: dict[int, dict[str, Any]] = {}
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(workers)),
            initializer=_init_worker,
            initargs=(str(payload_path), config_dict),
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(len(recs))}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                out_by_ci[int(res["case_index"])] = res
                done += 1
                if done % 25 == 0 or done == len(recs):
                    print(
                        f"[cards] {done}/{len(recs)} "
                        f"elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
        return [out_by_ci[i] for i in sorted(out_by_ci)]
    finally:
        try:
            payload_path.unlink()
        except FileNotFoundError:
            pass


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
def _fit_policy(rows: list[dict]) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    finite_rows = []
    for r in rows:
        feats = r["features"]
        if feats is None:
            continue
        vals = [feats.get(k) for k in POLICY_FEATURES]
        if any(v is None or not math.isfinite(float(v)) for v in vals):
            continue
        finite_rows.append(r)
    n = len(finite_rows)
    y = np.asarray([1 if r["L3plus"] else 0 for r in finite_rows], dtype=int)
    n_pos = int(y.sum())
    n_neg = int(n - n_pos)
    if n >= 40 and n_pos >= 10 and n_neg >= 10:
        X = np.asarray(
            [[float(r["features"][k]) for k in POLICY_FEATURES]
             for r in finite_rows], dtype=float
        )
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(
            C=0.03, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=0,
        ).fit(scaler.transform(X), y)
        pred = clf.predict(scaler.transform(X))
        return {
            "kind": "logistic_regression",
            "status": "fit",
            "features": POLICY_FEATURES,
            "n_rows": n,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_.ravel().tolist(),
            "intercept": float(clf.intercept_[0]),
            "classes": clf.classes_.tolist(),
            "C": 0.03,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "random_state": 0,
            "in_sample_accuracy": float(np.mean(pred == y)),
            "rule": "score = logistic(coef @ ((x - mean)/scale) + intercept)",
        }
    refs = {}
    for k in FALLBACK_FEATURES:
        vals = [
            float(r["features"][k]) for r in finite_rows
            if r.get("features") and r["features"].get(k) is not None
            and math.isfinite(float(r["features"][k]))
        ]
        refs[k] = sorted(vals)
    return {
        "kind": "rank_average_fallback",
        "status": "fallback",
        "features": FALLBACK_FEATURES,
        "signs": list(FALLBACK_SIGNS),
        "references": refs,
        "n_rows": n,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "reason": "fewer than 40 finite rows or fewer than 10 per class",
        "signs_note": "protocol specifies fallback features but not signs; (1,1,1) mirrors prior protocol",
    }


def policy_score(policy: dict, feats: dict | None) -> float:
    if feats is None:
        return -1.0
    if policy["kind"] == "logistic_regression":
        xs = []
        for k in policy["features"]:
            v = feats.get(k)
            if v is None or not math.isfinite(float(v)):
                return -1.0
            xs.append(float(v))
        mean = np.asarray(policy["scaler_mean"], dtype=float)
        scale = np.asarray(policy["scaler_scale"], dtype=float)
        coef = np.asarray(policy["coef"], dtype=float)
        z = (np.asarray(xs) - mean) / scale
        logit = float(coef @ z + policy["intercept"])
        return float(1.0 / (1.0 + math.exp(-logit)))
    vals = []
    for k, sign in zip(policy["features"], policy["signs"]):
        v = feats.get(k)
        if v is None or not math.isfinite(float(v)):
            return -1.0
        ref = np.asarray(policy["references"][k], dtype=float)
        if len(ref) == 0:
            return -1.0
        rank = float(np.searchsorted(ref, float(v), side="right") / len(ref))
        vals.append(sign * rank)
    return float(np.mean(vals))


def _policy_eval(rows: list[dict], policy: dict, seed: int = RANDOM_CONTROL_SEED
                 ) -> dict[str, Any]:
    scored = []
    for r in rows:
        s = policy_score(policy, r["features"] if r["issued"] else None)
        scored.append((float(s), r))
    scored.sort(key=lambda t: (-t[0], int(t[1]["case_index"])))
    n = len(rows)
    k = int(math.ceil(0.25 * n)) if n else 0
    top = [r for _, r in scored[:k]]
    top_l3 = int(sum(1 for r in top if r["L3plus"]))
    top_issued = int(sum(1 for r in top if r["issued"]))
    issued = [r for r in rows if r["issued"]]
    issued_scored = [(s, r) for s, r in scored if r["issued"]]
    k_i = min(k, len(issued_scored))
    top_i = [r for _, r in issued_scored[:k_i]]
    top_i_l3 = int(sum(1 for r in top_i if r["L3plus"]))
    rng = np.random.default_rng(seed)
    r_idx = rng.choice(n, size=k, replace=False) if n and k else np.array([])
    random_l3 = int(sum(1 for j in r_idx if rows[int(j)]["L3plus"]))
    return {
        "top25_ceil_k": k,
        "coverage": float(k / n) if n else None,
        "top25_L3plus_count": top_l3,
        "top25_precision": float(top_l3 / k) if k else None,
        "top25_issued_count": top_issued,
        "top25_selects_at_least_k_issued": bool(
            len(issued) >= k and top_issued == k
        ),
        "top25_wilson95": list(_wilson_ci(top_l3, k)),
        "among_issued_top_k": k_i,
        "among_issued_top_L3plus_count": top_i_l3,
        "among_issued_top_precision": float(top_i_l3 / k_i) if k_i else None,
        "issued_count": len(issued),
        "random_top25_control_seed": seed,
        "random_top25_L3plus_count": random_l3,
        "random_top25_precision": float(random_l3 / k) if k else None,
    }


def _cluster_bootstrap_l3(rows: list[dict], seed: int,
                          n_boot: int = 10000) -> dict[str, Any]:
    by_subj: dict[str, list[int]] = {}
    for r in rows:
        by_subj.setdefault(str(r["subject"]), []).append(1 if r["L3plus"] else 0)
    subjects = sorted(by_subj)
    if not subjects:
        return {"seed": seed, "n_boot": n_boot, "n_subjects": 0,
                "point": None, "ci95": [None, None], "subject_l3": {}}
    rng = np.random.default_rng(seed)
    rates = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, len(subjects), size=len(subjects))
        total = 0
        n = 0
        for j in pick:
            vals = by_subj[subjects[int(j)]]
            total += int(sum(vals))
            n += len(vals)
        rates[b] = total / n if n else np.nan
    point = (sum(sum(v) for v in by_subj.values())
             / max(1, sum(len(v) for v in by_subj.values())))
    return {
        "seed": seed,
        "n_boot": n_boot,
        "unit": "subject cluster",
        "n_subjects": len(subjects),
        "point": float(point),
        "ci95": [float(np.nanpercentile(rates, 2.5)),
                 float(np.nanpercentile(rates, 97.5))],
        "subject_l3": {
            s: {"n": len(by_subj[s]), "L3plus": int(sum(by_subj[s]))}
            for s in subjects
        },
    }


def _aggregate(rows: list[dict[str, Any]], y: np.ndarray,
               t_len: int) -> dict[str, Any]:
    n = len(rows)
    issued = [r for r in rows if r["issued"]]
    l3 = [r for r in rows if r["L3plus"]]
    l4 = [r for r in rows if r["L4plus"]]
    l5 = [r for r in rows if r["L5plus"]]
    transport = [r for r in issued if r["transport_pass"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    ml: dict[str, int] = {}
    for r in issued:
        for (a, b) in r["intervals"]:
            k = str(int(b) - int(a))
            ml[k] = ml.get(k, 0) + 1
    subject_breakdown = {}
    for s in sorted({str(r["subject"]) for r in rows}):
        rs = [r for r in rows if str(r["subject"]) == s]
        subject_breakdown[s] = {
            "n": len(rs),
            "issued": int(sum(1 for r in rs if r["issued"])),
            "L3plus": int(sum(1 for r in rs if r["L3plus"])),
            "transport_pass_issued": int(sum(
                1 for r in rs if r["issued"] and r["transport_pass"]
            )),
            "specificity_calibrated_issued": int(sum(
                1 for r in rs
                if r["issued"] and r["specificity_calibrated"]
            )),
        }
    return {
        "n_cases": n,
        "n_class0_standing": int(np.sum(y == 0)),
        "n_class1_walking": int(np.sum(y == 1)),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n),
        "L3plus_wilson95": list(_wilson_ci(len(l3), n)),
        "L4plus_count": len(l4),
        "L4plus_rate": _rate(len(l4), n),
        "L5plus_count": len(l5),
        "L5plus_rate": _rate(len(l5), n),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "failure_reason_counts": _count_by(rows, "failure_reason"),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r.get(g)))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable", "delay_pass_unchanged")
        },
        "mask_length_counts_all_issued_intervals": dict(sorted(
            ml.items(), key=lambda kv: int(kv[0])
        )),
        "specificity_random_flip_rate_mean_issued": (
            float(np.mean([
                r["specificity_random_flip_rate_interval"] for r in issued
            ])) if issued else None
        ),
        "subject_breakdown": subject_breakdown,
        "L3plus_by_true_class": {
            "0_standing": {
                "count": int(sum(1 for r in rows if r["y"] == 0 and r["L3plus"])),
                "n": int(sum(1 for r in rows if r["y"] == 0)),
            },
            "1_walking": {
                "count": int(sum(1 for r in rows if r["y"] == 1 and r["L3plus"])),
                "n": int(sum(1 for r in rows if r["y"] == 1)),
            },
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(1 for r in rows if r["pred"] == r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in rows if r["pred"] == r["y"])),
            },
            "wrong_pred": {
                "L3plus": int(sum(1 for r in rows if r["pred"] != r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in rows if r["pred"] != r["y"])),
            },
        },
    }


# ---------------------------------------------------------------------------
# TRAIN preflight (TRAIN/val only)
# ---------------------------------------------------------------------------
def train_preflight(args: argparse.Namespace) -> None:
    zip_path = Path(args.zip)
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.time()
    split_info = _load_split(zip_path)
    listing = split_info["listing"]
    split = split_info["split"]
    allowed = split_info["allowed"]
    test_stems = split_info["test_stems"]

    t0 = time.time()
    subject_results: dict[str, dict[str, Any]] = {}
    csv_sha: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for stem in sorted(allowed, key=uio.subject_sort_key):
            member = listing["subject_members"][stem]["member"]
            raw = uio.read_member_guarded(
                zf, member, stem, allowed, test_stems=test_stems
            )
            csv_sha[stem] = uio.sha256_bytes(raw)
            subject_results[stem] = _window_subject_csv_t(raw, stem, T_LEN)
    if set(subject_results) != allowed:
        raise RuntimeError("loaded subjects differ from allowed TRAIN split")
    if set(subject_results) & test_stems:
        raise RuntimeError("TEST subject was loaded in TRAIN preflight")
    load_seconds = round(time.time() - t0, 2)
    pos_maps = {
        s: _record_positions(res) for s, res in subject_results.items()
    }

    arm_roles = {"fit": FIT_SUBJECTS, "donor": DONOR_SUBJECTS,
                 "val": VAL_SUBJECTS}
    prepared: dict[str, dict[str, Any]] = {}
    arm_stats: dict[str, Any] = {}
    for role in ("fit", "donor", "val"):
        pool = []
        for stem in sorted(arm_roles[role], key=uio.subject_sort_key):
            for r in subject_results[stem]["records"]:
                rr = dict(r)
                rr["arm"] = role
                pool.append(rr)
        chosen = uio.sample_cap(pool, CAPS[role], CAP_SEED_BASE[role])
        for ci, r in enumerate(chosen):
            r["case_index"] = ci
        X, y = _assemble_arm(subject_results, pos_maps, chosen, T_LEN)
        prepared[role] = {"X": X, "y": y, "records": chosen}
        arm_stats[role] = {
            "n_records": int(len(chosen)),
            "n_class0_standing": int(np.sum(y == 0)),
            "n_class1_walking": int(np.sum(y == 1)),
            "pool_windows_class0": int(sum(1 for r in pool if int(r["y"]) == 0)),
            "pool_windows_class1": int(sum(1 for r in pool if int(r["y"]) == 1)),
            "cap_per_class": int(CAPS[role]),
            "cap_seed_base": int(CAP_SEED_BASE[role]),
            "subjects": sorted({str(r["subject"]) for r in chosen},
                               key=uio.subject_sort_key),
            "pool_windows": int(len(pool)),
        }
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]

    if not (np.isfinite(fit_X).all() and np.isfinite(donor_X).all()
            and np.isfinite(val_X).all()):
        raise RuntimeError("non-finite windows in T=80 arms")
    if any(int(r["case_index"]) != i for i, r in enumerate(val_recs)):
        raise RuntimeError("val case_index not aligned")

    t0 = time.time()
    model = make_model(PRIMARY_MODEL, fit_X, fit_y)
    fit_seconds = round(time.time() - t0, 2)
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    per_class = {
        str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)
    }
    donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    model_path = cache / "model_extra_trees_current12_t80.pkl"
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    model_sha = uio.sha256_file(model_path)

    rows = _run_cards(
        model, donor_X, donor_y, val_X, val_y, val_recs,
        CONFIG_KW, int(args.workers), cache,
    )
    metrics = _aggregate(rows, val_y, T_LEN)
    consistency = {
        "expected_val_accuracy": EXPECTED_VAL["val_accuracy"],
        "actual_val_accuracy": val_acc,
        "expected_issued_count": EXPECTED_VAL["issued_count"],
        "actual_issued_count": metrics["issued_count"],
        "expected_L3plus_count": EXPECTED_VAL["L3plus_count"],
        "actual_L3plus_count": metrics["L3plus_count"],
        "expected_transport_issued": EXPECTED_VAL["transport_among_issued_count"],
        "actual_transport_issued": metrics["transport_among_issued_count"],
        "expected_spec_issued": EXPECTED_VAL["specificity_among_issued_count"],
        "actual_spec_issued": metrics["specificity_among_issued_count"],
        "expected_L4plus": EXPECTED_VAL["L4plus_count"],
        "actual_L4plus": metrics["L4plus_count"],
        "expected_L5plus": EXPECTED_VAL["L5plus_count"],
        "actual_L5plus": metrics["L5plus_count"],
    }
    checks = [
        abs(val_acc - EXPECTED_VAL["val_accuracy"]) < 1e-9,
        metrics["issued_count"] == EXPECTED_VAL["issued_count"],
        metrics["L3plus_count"] == EXPECTED_VAL["L3plus_count"],
        metrics["transport_among_issued_count"] == EXPECTED_VAL["transport_among_issued_count"],
        metrics["specificity_among_issued_count"] == EXPECTED_VAL["specificity_among_issued_count"],
        metrics["L4plus_count"] == EXPECTED_VAL["L4plus_count"],
        metrics["L5plus_count"] == EXPECTED_VAL["L5plus_count"],
    ]
    consistency["all_match_prior_t80_config_A"] = bool(all(checks))
    if not consistency["all_match_prior_t80_config_A"]:
        raise RuntimeError(
            f"T=80 config A consistency check failed: {consistency}"
        )

    policy = _fit_policy(rows)
    policy_eval = _policy_eval(rows, policy)
    policy.update({
        "fitted_on": "TRAIN val only (subjects 7,13; T=80 config A; 200 val cards)",
        "label": "L3plus",
        "refused_score": -1.0,
        "top_fraction": 0.25,
        "val_in_sample_policy_eval": policy_eval,
        "val_in_sample_note": (
            "policy fitted and scored on the same val cards; descriptive only, "
            "optimistic/overfit caveat"
        ),
        "created_from": "artifacts/external_uci287_2026_12_26/run_protocol.py train-preflight",
    })
    policy_path = out_dir / "policy_t80_val.json"
    policy_path.write_text(json.dumps(_json_safe(policy), indent=2),
                           encoding="utf-8")
    policy_sha = uio.sha256_file(policy_path)

    # cache arrays (fit/donor/val T=80 windows) + val summary
    arrays_path = cache / "t80_arrays.npz"
    np.savez(
        arrays_path,
        fit_X=fit_X, fit_y=fit_y,
        donor_X=donor_X, donor_y=donor_y,
        val_X=val_X, val_y=val_y,
    )
    arrays_sha = uio.sha256_file(arrays_path)

    val_cases_path = out_dir / "val_cases_t80.json"
    val_cases_path.write_text(json.dumps(_json_safe({
        "config": {
            "T": T_LEN, "lengths": list(LENGTHS),
            "max_changed_fraction": MAX_CHANGED_FRACTION,
            "budget": CONFIG_KW["budget"],
            "selector": CONFIG_KW["selector"],
            "candidate_selection": CONFIG_KW["candidate_selection"],
        },
        "model": {
            "name": PRIMARY_MODEL, "n_estimators": 300,
            "seed": MODEL_SEED, "val_accuracy": val_acc,
            "donor_bank_accuracy": donor_acc,
            "model_artifact": str(model_path), "model_sha256": model_sha,
        },
        "cases": rows,
    }), indent=2), encoding="utf-8")

    data_manifest = {
        "dataset": "UCI 287 Activity Recognition from Single Chest-Mounted Accelerometer",
        "doi": "10.24432/C56P5J",
        "source_url_used": ZIP_URL,
        "zip_path": str(zip_path),
        "zip_sha256": listing["zip_sha256"],
        "zip_bytes": int(zip_path.stat().st_size),
        "T": T_LEN, "C": C, "channels": ["x", "y", "z"],
        "label_map": {"3": "Standing (class 0)", "4": "Walking (class 1)"},
        "split": {
            k: sorted(map(str, v), key=uio.subject_sort_key)
            for k, v in split["arms"].items()
        },
        "split_ranked": split["ranked"],
        "test_subjects_never_read": sorted(test_stems, key=uio.subject_sort_key),
        "loaded_subjects": sorted(subject_results, key=uio.subject_sort_key),
        "csv_sha256": csv_sha,
        "subject_window_exclusions": {
            s: subject_results[s]["exclusions"] for s in sorted(subject_results)
        },
        "arm_stats": arm_stats,
        "model": {
            "name": PRIMARY_MODEL, "n_estimators": 300,
            "seed": MODEL_SEED, "val_accuracy": val_acc,
            "donor_bank_accuracy": donor_acc,
            "per_class_val_accuracy": per_class,
            "model_artifact": str(model_path),
            "model_sha256": model_sha,
            "model_bytes": int(model_path.stat().st_size),
        },
        "cache": {
            "arrays_path": str(arrays_path),
            "arrays_sha256": arrays_sha,
            "arrays_bytes": int(arrays_path.stat().st_size),
        },
    }
    data_manifest_path = out_dir / "t80_data_manifest.json"
    data_manifest_path.write_text(
        json.dumps(_json_safe(data_manifest), indent=2), encoding="utf-8")

    report = {
        "status": "T=80 config A TRAIN/val preflight; TEST subjects never read",
        "generated_at_unix": time.time(),
        "config": {
            "T": T_LEN, "lengths": list(LENGTHS),
            "max_changed_fraction": MAX_CHANGED_FRACTION,
            "effective_max_len": int(MAX_CHANGED_FRACTION * T_LEN),
            **{k: v for k, v in CONFIG_KW.items()
               if k not in ("lengths", "max_changed_fraction")},
            "target": "1-pred",
            "model": PRIMARY_MODEL,
        },
        "val_accuracy": val_acc,
        "val_per_class_accuracy": per_class,
        "donor_bank_accuracy": donor_acc,
        "fit_seconds": fit_seconds,
        "load_seconds": load_seconds,
        "consistency_with_prior_t80_config_A": consistency,
        "val_metrics": _json_safe(metrics),
        "val_subject_cluster_bootstrap_L3plus": _json_safe(
            _cluster_bootstrap_l3(rows, BOOTSTRAP_SEED)
        ),
        "policy_artifact": {
            "path": str(policy_path), "sha256": policy_sha,
            "kind": policy.get("kind"), "status": policy.get("status"),
            "n_rows": policy.get("n_rows"),
            "n_positive": policy.get("n_positive"),
            "n_negative": policy.get("n_negative"),
            "val_in_sample_policy_eval": policy_eval,
        },
        "data": {
            "zip_sha256": listing["zip_sha256"],
            "split": data_manifest["split"],
            "split_ranked": data_manifest["split_ranked"],
            "test_subjects_never_read": data_manifest["test_subjects_never_read"],
            "loaded_subjects": data_manifest["loaded_subjects"],
            "arm_stats": arm_stats,
        },
        "cache": data_manifest["cache"],
        "total_seconds": round(time.time() - t_total, 2),
    }
    report_path = out_dir / "train_preflight_t80.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2),
                           encoding="utf-8")
    print(json.dumps(_json_safe({
        "mode": "train-preflight",
        "val_accuracy": val_acc,
        "issued": f"{metrics['issued_count']}/{metrics['n_cases']}",
        "L3plus": f"{metrics['L3plus_count']}/{metrics['n_cases']}",
        "transport_issued": f"{metrics['transport_among_issued_count']}/{metrics['issued_count']}",
        "spec_issued": f"{metrics['specificity_among_issued_count']}/{metrics['issued_count']}",
        "policy_kind": policy.get("kind"),
        "policy_rows": policy.get("n_rows"),
        "policy_val_top25_precision": policy_eval.get("top25_precision"),
        "policy_sha256": policy_sha,
        "model_sha256": model_sha,
        "arrays_sha256": arrays_sha,
        "test_subjects_read": [],
        "total_seconds": report["total_seconds"],
    }), indent=2))


# ---------------------------------------------------------------------------
# Guards + one-shot TEST mode
# ---------------------------------------------------------------------------
class ProtocolGuardError(RuntimeError):
    pass


def _git_output(args: list[str]) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["git"] + args, cwd=str(ROOT), capture_output=True, text=True,
            timeout=30,
        )
        return p.returncode, (p.stdout or "").strip()
    except Exception as exc:  # pragma: no cover - environment failure
        return 1, f"git error: {exc}"


def _sha_from_git_show(spec: str) -> str | None:
    try:
        p = subprocess.run(
            ["git", "show", spec], cwd=str(ROOT), capture_output=True,
            timeout=30,
        )
        if p.returncode != 0:
            return None
        return hashlib.sha256(p.stdout).hexdigest()
    except Exception:
        return None


def verify_test_guards(protocol_path: Path, lock_path: Path,
                       burn_manifest_path: Path, burn_log_path: Path
                       ) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    errors: list[str] = []

    def set_check(name: str, ok: bool, detail: Any = None) -> None:
        checks[name] = bool(ok)
        if detail is not None:
            details[name] = detail
        if not ok:
            errors.append(name)

    protocol_sha = None
    if protocol_path.exists():
        ptext = protocol_path.read_text(encoding="utf-8")
        protocol_sha = uio.sha256_file(protocol_path)
        set_check("protocol_exists", True)
        set_check(
            "protocol_frozen_marker",
            "FROZEN" in ptext.upper(),
            "requires 'FROZEN' marker in protocol.md",
        )
        details["protocol_sha256"] = protocol_sha
    else:
        set_check("protocol_exists", False)
        set_check("protocol_frozen_marker", False)

    lock = None
    if lock_path.exists():
        try:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            set_check("lock_manifest_parses", True)
        except Exception as exc:
            set_check("lock_manifest_parses", False, str(exc))
    else:
        set_check("lock_manifest_parses", False, "missing file")

    burn = None
    if burn_manifest_path.exists():
        try:
            burn = json.loads(burn_manifest_path.read_text(encoding="utf-8"))
            set_check("burn_manifest_parses", True)
        except Exception as exc:
            set_check("burn_manifest_parses", False, str(exc))
    else:
        set_check("burn_manifest_parses", False, "missing file")
        burn = None

    lock_hashes = (lock or {}).get("hashes", {})
    if lock is not None and isinstance(lock_hashes, dict) and lock_hashes:
        mismatches = []
        for key, entry in lock_hashes.items():
            p = Path(entry.get("path", ""))
            expected = entry.get("sha256")
            if not p.exists():
                mismatches.append({"key": key, "path": str(p), "error": "missing"})
                continue
            actual = uio.sha256_file(p)
            if actual != expected:
                mismatches.append({
                    "key": key, "path": str(p), "expected": expected,
                    "actual": actual,
                })
        set_check("lock_manifest_shas_match", not mismatches,
                  {"n_files": len(lock_hashes), "mismatches": mismatches})
        proto_lock_sha = (lock_hashes.get("protocol_md") or {}).get("sha256")
        set_check("protocol_sha_matches_lock",
                  bool(protocol_sha is not None and proto_lock_sha == protocol_sha),
                  {"lock_protocol_sha": proto_lock_sha,
                   "actual_protocol_sha": protocol_sha})
    else:
        set_check("lock_manifest_shas_match", False, "empty lock hashes")
        set_check("protocol_sha_matches_lock", False)

    if burn is not None and protocol_sha is not None:
        set_check("burn_manifest_authorized", burn.get("authorized") is True,
                  {"authorized": burn.get("authorized")})
        set_check("burn_protocol_sha_matches",
                  burn.get("protocol_sha") == protocol_sha,
                  {"burn_protocol_sha": burn.get("protocol_sha"),
                   "actual_protocol_sha": protocol_sha})
        set_check("burn_burn_row_present",
                  isinstance(burn.get("burn_row"), str)
                  and BURN_TOKEN in str(burn.get("burn_row", "")))
    else:
        set_check("burn_manifest_authorized", False)
        set_check("burn_protocol_sha_matches", False)
        set_check("burn_burn_row_present", False)

    # Explainer unchanged + locked (lock hash and git HEAD byte identity).
    explainer_path = ROOT / "beaconxai" / "explainer.py"
    current_expl_sha = uio.sha256_file(explainer_path) if explainer_path.exists() else None
    lock_expl_sha = (lock_hashes.get("explainer_py") or {}).get("sha256")
    git_head_expl_sha = _sha_from_git_show("HEAD:beaconxai/explainer.py")
    rc_diff, out_diff = _git_output(
        ["diff", "--quiet", "HEAD", "--", "beaconxai/explainer.py"]
    )
    set_check(
        "explainer_unchanged_locked",
        bool(
            current_expl_sha is not None
            and current_expl_sha == lock_expl_sha
            and (git_head_expl_sha is None or current_expl_sha == git_head_expl_sha)
            and rc_diff == 0
        ),
        {
            "current_sha256": current_expl_sha,
            "lock_sha256": lock_expl_sha,
            "git_head_sha256": git_head_expl_sha,
            "git_diff_returncode": rc_diff,
        },
    )

    # Burn log must exist and lack the UCI 287 row.
    if burn_log_path.exists():
        burn_text = burn_log_path.read_text(encoding="utf-8")
        set_check("burn_log_exists", True)
        set_check("burn_log_lacks_uci287_row", BURN_TOKEN not in burn_text,
                  {"path": str(burn_log_path),
                   "token": BURN_TOKEN,
                   "matches": burn_text.count(BURN_TOKEN)})
    else:
        set_check("burn_log_exists", False)
        set_check("burn_log_lacks_uci287_row", False, {"path": str(burn_log_path)})

    # Git tree clean (full, including untracked; required before TEST).
    rc_status, porcelain = _git_output(["status", "--porcelain"])
    clean = bool(rc_status == 0 and porcelain == "")
    set_check("git_clean", clean, {
        "returncode": rc_status,
        "porcelain_lines": porcelain.splitlines() if porcelain else [],
    })

    if lock is not None:
        set_check(
            "lock_test_subjects_expected",
            set(map(str, lock.get("test_subjects", []))) == TEST_SUBJECTS
            and set(map(str, lock.get("loaded_subjects", []))) ==
            (FIT_SUBJECTS | DONOR_SUBJECTS | VAL_SUBJECTS),
        )
    else:
        set_check("lock_test_subjects_expected", False)

    all_ok = all(checks.values()) and not errors
    return {
        "all_ok": bool(all_ok),
        "checks": checks,
        "errors": sorted(set(errors)),
        "details": details,
        "protocol_sha256": protocol_sha,
    }


def _append_burn_row(burn_log_path: Path, row: str) -> None:
    text = burn_log_path.read_text(encoding="utf-8")
    if BURN_TOKEN in text:
        raise ProtocolGuardError("burn log already contains UCI 287 row")
    prefix = "" if (not text or text.endswith("\n")) else "\n"
    with open(burn_log_path, "a", encoding="utf-8") as fh:
        fh.write(prefix + row + "\n")


def _load_test_subjects_once(zip_path: Path, expected_stems: set[str]
                             ) -> dict[str, Any]:
    """Open zip once and read exactly the expected TEST subject CSVs once."""
    if set(expected_stems) != TEST_SUBJECTS:
        raise ProtocolGuardError(f"unexpected TEST stems {expected_stems}")
    seen: set[str] = set()
    subject_results: dict[str, dict[str, Any]] = {}
    csv_sha: dict[str, str] = {}
    member_sizes: dict[str, int] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = {
            info.filename for info in zf.infolist()
            if not info.filename.startswith("__MACOSX/")
            and not info.filename.endswith("/")
        }
        for stem in sorted(expected_stems, key=uio.subject_sort_key):
            if stem in seen:
                raise ProtocolGuardError(f"TEST subject {stem} requested twice")
            member = f"{uio.ZIP_BASE_DIR}/{stem}.csv"
            if member not in names:
                raise ProtocolGuardError(f"missing TEST member {member}")
            raw = zf.read(member)
            seen.add(stem)
            csv_sha[stem] = uio.sha256_bytes(raw)
            member_sizes[stem] = len(raw)
            subject_results[stem] = _window_subject_csv_t(raw, stem, T_LEN)
    if seen != expected_stems:
        raise ProtocolGuardError(f"TEST read set {seen} != {expected_stems}")
    return {
        "subject_results": subject_results,
        "csv_sha256": csv_sha,
        "member_bytes": member_sizes,
        "subjects_read": sorted(seen, key=uio.subject_sort_key),
    }


def check_guards(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    protocol_path = Path(args.protocol) if args.protocol else out_dir / "protocol.md"
    lock_path = Path(args.lock_manifest) if args.lock_manifest else out_dir / "LOCK_MANIFEST.json"
    burn_manifest_path = Path(args.burn_manifest) if args.burn_manifest else out_dir / "BURN_MANIFEST.json"
    burn_log_path = Path(args.burn_log) if args.burn_log else ROOT / "artifacts" / "burned_tests.md"
    ev = verify_test_guards(protocol_path, lock_path, burn_manifest_path, burn_log_path)
    print(json.dumps(_json_safe(ev), indent=2))
    if not ev["all_ok"]:
        raise SystemExit(2)


def run_test(args: argparse.Namespace) -> None:
    zip_path = Path(args.zip)
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    protocol_path = Path(args.protocol) if args.protocol else out_dir / "protocol.md"
    lock_path = Path(args.lock_manifest) if args.lock_manifest else out_dir / "LOCK_MANIFEST.json"
    burn_manifest_path = Path(args.burn_manifest) if args.burn_manifest else out_dir / "BURN_MANIFEST.json"
    burn_log_path = Path(args.burn_log) if args.burn_log else ROOT / "artifacts" / "burned_tests.md"

    ev = verify_test_guards(protocol_path, lock_path, burn_manifest_path, burn_log_path)
    print(json.dumps(_json_safe({"test_guards": ev}), indent=2), flush=True)
    if not ev["all_ok"]:
        raise ProtocolGuardError(
            "TEST guards failed; burn log untouched, no TEST subject read: "
            + ", ".join(ev["errors"])
        )

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    burn = json.loads(burn_manifest_path.read_text(encoding="utf-8"))
    protocol_sha = ev["protocol_sha256"]
    lock_sha = uio.sha256_file(lock_path)

    # Authorized burn: append exact row once, then load TEST once.
    _append_burn_row(burn_log_path, BURN_ROW)
    burned_at = time.time()
    report_path = out_dir / "test_report.json"
    test_report: dict[str, Any] = {
        "mode": "test",
        "official_test_arrays_read": False,
        "official_test_burned": True,
        "decision": "ABORT",
        "protocol_sha256": protocol_sha,
        "lock_manifest_sha256": lock_sha,
        "burn_manifest_sha256": uio.sha256_file(burn_manifest_path),
        "burn_row": BURN_ROW,
        "burned_at_unix": burned_at,
        "test_subjects": sorted(TEST_SUBJECTS, key=uio.subject_sort_key),
        "test_subjects_read": [],
    }

    try:
        t0 = time.time()
        loaded = _load_test_subjects_once(zip_path, TEST_SUBJECTS)
        test_subjects_read = loaded["subjects_read"]
        test_report["test_subjects_read"] = test_subjects_read
        test_report["official_test_arrays_read"] = True
        test_report["test_csv_sha256"] = loaded["csv_sha256"]
        test_report["test_member_bytes"] = loaded["member_bytes"]
        sr = loaded["subject_results"]
        test_report["test_exclusions"] = {
            s: sr[s]["exclusions"] for s in sorted(sr)
        }
        pool: list[dict[str, Any]] = []
        for stem in sorted(TEST_SUBJECTS, key=uio.subject_sort_key):
            for r in sr[stem]["records"]:
                rr = dict(r)
                rr["arm"] = "test"
                pool.append(rr)
        n_avail0 = int(sum(1 for r in pool if int(r["y"]) == 0))
        n_avail1 = int(sum(1 for r in pool if int(r["y"]) == 1))
        test_report["n_available_class0_standing"] = n_avail0
        test_report["n_available_class1_walking"] = n_avail1
        test_report["test_cap_per_class"] = int(CAPS["test"])
        test_report["test_cap_seed_base"] = int(CAP_SEED_BASE["test"])
        if n_avail0 < 5 or n_avail1 < 5:
            test_report["abort_reason"] = (
                f"fewer than 5 available TEST windows/class "
                f"(class0={n_avail0}, class1={n_avail1})"
            )
            report_path.write_text(json.dumps(_json_safe(test_report), indent=2),
                                   encoding="utf-8")
            raise ProtocolGuardError(test_report["abort_reason"])
        chosen = uio.sample_cap(pool, CAPS["test"], CAP_SEED_BASE["test"])
        for ci, r in enumerate(chosen):
            r["case_index"] = ci
        pos_maps = {s: _record_positions(res) for s, res in sr.items()}
        test_X, test_y = _assemble_arm(sr, pos_maps, chosen, T_LEN)
        if any(int(r["case_index"]) != i for i, r in enumerate(chosen)):
            raise RuntimeError("TEST case_index misaligned")
        n_sel0 = int(np.sum(test_y == 0))
        n_sel1 = int(np.sum(test_y == 1))
        test_report["n_selected_class0_standing"] = n_sel0
        test_report["n_selected_class1_walking"] = n_sel1
        test_report["n_test"] = int(len(chosen))
        if n_sel0 < 5 or n_sel1 < 5:
            test_report["abort_reason"] = (
                f"fewer than 5 sampled TEST windows/class "
                f"(class0={n_sel0}, class1={n_sel1})"
            )
            report_path.write_text(json.dumps(_json_safe(test_report), indent=2),
                                   encoding="utf-8")
            raise ProtocolGuardError(test_report["abort_reason"])

        # Load locked cache (SHAs already verified by guards).
        arrays_path = cache / "t80_arrays.npz"
        model_path = cache / "model_extra_trees_current12_t80.pkl"
        policy_path = out_dir / "policy_t80_val.json"
        with np.load(arrays_path) as arrs:
            donor_X = np.asarray(arrs["donor_X"], dtype=np.float64)
            donor_y = np.asarray(arrs["donor_y"], dtype=int)
        with open(model_path, "rb") as fh:
            model = pickle.load(fh)
        policy = json.loads(policy_path.read_text(encoding="utf-8"))

        rows = _run_cards(
            model, donor_X, donor_y, test_X, test_y, chosen,
            CONFIG_KW, int(args.workers), cache,
        )
        metrics = _aggregate(rows, test_y, T_LEN)
        test_report["metrics"] = _json_safe(metrics)
        test_report["config"] = {
            "T": T_LEN, "lengths": list(LENGTHS),
            "max_changed_fraction": MAX_CHANGED_FRACTION,
            "budget": CONFIG_KW["budget"],
            "selector": CONFIG_KW["selector"],
            "candidate_selection": CONFIG_KW["candidate_selection"],
            "target": "1-pred",
        }
        test_report["subject_cluster_bootstrap_L3plus"] = _json_safe(
            _cluster_bootstrap_l3(rows, BOOTSTRAP_SEED)
        )

        from scipy.stats import binomtest
        n = len(rows)
        k_l3 = metrics["L3plus_count"]
        rate = metrics["L3plus_rate"]
        pval = float(binomtest(k_l3, n, 0.20, alternative="greater").pvalue) if n else 1.0
        crit1 = bool(rate is not None and rate >= 0.30 and pval < 0.05)
        peval = _policy_eval(rows, policy)
        crit2 = bool(
            peval["top25_selects_at_least_k_issued"]
            and peval["top25_precision"] is not None
            and peval["top25_precision"] >= 0.80
        )
        test_report["policy_val_artifact_sha256"] = uio.sha256_file(policy_path)
        test_report["policy_eval"] = _json_safe(peval)
        test_report["criteria"] = {
            "criterion1_L3plus": {
                "count": k_l3, "n": n, "rate": rate,
                "rate_ge_0.30": bool(rate is not None and rate >= 0.30),
                "p_one_sided_vs_p0_0.20": pval,
                "p_lt_0.05": bool(pval < 0.05),
                "pass": crit1,
            },
            "criterion2_selective_top25_gate_blind": {
                "k": peval["top25_ceil_k"],
                "precision": peval["top25_precision"],
                "coverage": peval["coverage"],
                "selects_at_least_k_issued": peval["top25_selects_at_least_k_issued"],
                "precision_ge_0.80": bool(
                    peval["top25_precision"] is not None
                    and peval["top25_precision"] >= 0.80
                ),
                "pass": crit2,
            },
        }
        if crit1 and crit2:
            decision = "PASS"
        elif crit1:
            decision = "PARTIAL"
        else:
            decision = "FAIL"
        test_report["decision"] = decision
        test_report["official_test_arrays_read"] = True
        test_report["official_test_burned"] = True
        test_report["elapsed_seconds"] = round(time.time() - t0, 2)
        report_path.write_text(json.dumps(_json_safe(test_report), indent=2),
                               encoding="utf-8")
        print(json.dumps(_json_safe({
            "decision": decision,
            "n_test": n,
            "L3plus": f"{k_l3}/{n}",
            "p_one_sided": pval,
            "criterion1_pass": crit1,
            "policy_top25_precision": peval["top25_precision"],
            "criterion2_pass": crit2,
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "test_report": str(report_path),
        }), indent=2))
    except Exception as exc:
        if not test_report.get("official_test_arrays_read"):
            test_report["official_test_arrays_read"] = bool(
                test_report.get("test_subjects_read")
            )
        test_report["official_test_burned"] = True
        test_report["decision"] = "ABORT"
        test_report.setdefault("abort_reason", str(exc))
        report_path.write_text(json.dumps(_json_safe(test_report), indent=2),
                               encoding="utf-8")
        raise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--zip", default=ZIP_PATH_DEFAULT)
        p.add_argument("--cache", default=CACHE_DIR_DEFAULT)
        p.add_argument("--out-dir", default=str(HERE))
        p.add_argument("--workers", type=int, default=8)

    p_train = sub.add_parser("train-preflight")
    add_common(p_train)

    p_ck = sub.add_parser("check-guards")
    add_common(p_ck)
    p_ck.add_argument("--protocol", default="")
    p_ck.add_argument("--lock-manifest", default="")
    p_ck.add_argument("--burn-manifest", default="")
    p_ck.add_argument("--burn-log", default="")

    p_test = sub.add_parser("test")
    add_common(p_test)
    p_test.add_argument("--protocol", default="")
    p_test.add_argument("--lock-manifest", default="")
    p_test.add_argument("--burn-manifest", default="")
    p_test.add_argument("--burn-log", default="")

    args = ap.parse_args()
    if args.mode == "train-preflight":
        train_preflight(args)
    elif args.mode == "check-guards":
        check_guards(args)
    elif args.mode == "test":
        run_test(args)
    else:  # pragma: no cover
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
