"""TRAIN/val-only window-length diagnostic for UCI 287.

Rebuilds non-overlapping same-label windows at T=80 / T=160 (optionally
T=208) from the same 12 TRAIN/donor/val subject CSVs (fit {1,2,4,8,10,12},
donor {3,5,6,9}, val {7,13}; TEST {11,14,15} never opened/read), samples the
same per-class caps/seeds as the frozen preflight, fits ET current12
(FeatureExtraTrees, 300 trees, seed 20261219), runs BEACON with the T=104
config C (lengths scaled to the new T, max_changed_fraction=0.50, budget=40,
ranked_cal/length_balanced, per-case seed CASE_SEED+case_index) on the 200
val windows (or n chosen by caps when pools are short), and writes metrics.

Writes only inside artifacts/uci287_window_diag_2026_12_26/.
No aeon. No edits to frozen artifacts/.research/explainer.py. No commit.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import math
import pickle
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_uci287_2026_12_26"
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import uci287_io as uio  # noqa: E402
from uci287_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

warnings.filterwarnings("ignore")

ZIP_PATH = Path("/tmp/opencode/uci287/uci287.zip")
ZIP_SHA_EXPECTED = "0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed"
CASE_SEED = 2026122706
VAL_SUBJECTS = {"7", "13"}
TEST_SUBJECTS = {"11", "14", "15"}
CAPS = {"fit": 800, "donor": 300, "val": 100}  # per class -> 1600/600/200
CAP_SEED_BASE = uio.CAP_SEED_BASE
PRIMARY_MODEL = "extra_trees_current12"
T_REF = 104
LEN_C_REF = (5, 7, 9, 12, 16, 20, 24, 30, 36, 44, 52)

# Config C shared knobs (only lengths / T-dependent effective max length differ)
FROZEN_KW = dict(
    budget=40,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=0.50,
    max_intervals=1,
    beam_width=15,
    selector="ranked_cal",
    candidate_selection="length_balanced",
    min_mask_fraction=0.0,
)

VARIANTS: dict[str, dict[str, Any]] = {
    "T80": dict(
        t_len=80,
        lengths=(4, 5, 6, 7, 9, 12, 13, 16, 20, 24, 30, 40),
        label="A: T=80 (1.54s@52Hz), C-like lengths<=40, frac 0.50, budget 40",
    ),
    "T160": dict(
        t_len=160,
        lengths=(5, 7, 9, 12, 16, 20, 24, 30, 40, 52, 64, 80),
        label="B: T=160 (3.08s@52Hz), C-like lengths<=80, frac 0.50, budget 40",
    ),
    "T208": dict(
        t_len=208,
        lengths=(10, 14, 18, 24, 32, 40, 48, 60, 72, 88, 104),
        label="optional: T=208 (4.00s@52Hz), scaled C lengths<=104, frac 0.50, budget 40",
    ),
}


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


def _window_subject_csv_t(data: bytes, stem: str, *, t_len: int) -> dict[str, Any]:
    """Exact copy of uci287_io.window_subject_csv parameterized by t_len.

    The frozen module hard-codes the (104, 3) shape check, so the same logic is
    re-stated here for other T without editing the frozen file.
    """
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


def _assemble_arm(
    subject_results: dict[str, dict[str, Any]],
    pos_maps: dict[str, dict[tuple[str, int], int]],
    arm_records: list[dict[str, Any]],
    t_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for r in arm_records:
        stem = str(r["subject"])
        res = subject_results[stem]
        row = pos_maps[stem][(stem, int(r["window_index"]))]
        xs.append(res["X"][row])
        ys.append(int(r["y"]))
        if int(r["y"]) != int(res["y"][row]):
            raise RuntimeError("label mismatch when assembling arm")
    X = (
        np.asarray(xs, dtype=np.float64)
        if xs
        else np.zeros((0, t_len, 3), dtype=np.float64)
    )
    y = np.asarray(ys, dtype=int)
    return X, y


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _rate(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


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
        "val_X": state["val_X"],
        "val_y": state["val_y"],
        "recs": state["recs"],
        "ex": ex,
        "config_dict": config_dict,
    })


def _run_case(case_index: int) -> dict[str, Any]:
    st = _WORKER_STATE
    ex: BeaconExplainer = st["ex"]
    x = st["val_X"][case_index]
    rec = st["recs"][case_index]
    ci = int(rec["case_index"])
    if ci != case_index:
        raise RuntimeError("val case_index not aligned with sorted list")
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
        cd["issued"]
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    spec = cd.get("specificity") or {}
    counts = cd.get("counts") or {}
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
        "seconds": round(time.time() - t0, 3),
    }


def _aggregate(
    rows: list[dict[str, Any]],
    val_y: np.ndarray,
    cfg: dict[str, Any],
    t_len: int,
    elapsed: float,
    workers: int,
) -> dict[str, Any]:
    n_cases = len(rows)
    issued = [r for r in rows if r["issued"]]
    l3 = [r for r in rows if r["L3plus"]]
    l4 = [r for r in rows if r["L4plus"]]
    l5 = [r for r in rows if r["L5plus"]]
    transport = [r for r in issued if r["transport_pass"]]
    spec = [r for r in issued if r["specificity_calibrated"]]
    ml_all: dict[str, int] = {}
    for r in issued:
        for (a, b) in r["intervals"]:
            k = str(int(b) - int(a))
            ml_all[k] = ml_all.get(k, 0) + 1
    metrics = {
        "n_cases": n_cases,
        "n_class0_standing": int(np.sum(val_y == 0)),
        "n_class1_walking": int(np.sum(val_y == 1)),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n_cases),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n_cases),
        "L4plus_count": len(l4),
        "L4plus_rate": _rate(len(l4), n_cases),
        "L5plus_count": len(l5),
        "L5plus_rate": _rate(len(l5), n_cases),
        "transport_among_issued_count": len(transport),
        "transport_among_issued_rate": _rate(len(transport), len(issued)),
        "specificity_among_issued_count": len(spec),
        "specificity_among_issued_rate": _rate(len(spec), len(issued)),
        "failure_reason_counts": _count_by(rows, "failure_reason"),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r[g]))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable",
                      "delay_pass_unchanged")
        },
        "mask_length_counts_all_issued_intervals": dict(sorted(
            ml_all.items(), key=lambda kv: int(kv[0])
        )),
        "specificity_random_flip_rate_mean_issued": (
            float(np.mean([
                r["specificity_random_flip_rate_interval"] for r in issued
            ])) if issued else None
        ),
        "mean_case_seconds": round(
            float(np.mean([r["seconds"] for r in rows])), 4
        ) if rows else None,
        "subject_breakdown": {},
    }
    for s in sorted({r["subject"] for r in rows}):
        rs = [r for r in rows if r["subject"] == s]
        metrics["subject_breakdown"][s] = {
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
    tr = metrics["transport_among_issued_rate"]
    sp = metrics["specificity_among_issued_rate"]
    issued_f = metrics["issued_fraction"]
    l3_r = metrics["L3plus_rate"]
    gate = {
        "issued_ge_0.50": bool(issued_f is not None and issued_f >= 0.50),
        "L3plus_ge_0.35": bool(l3_r is not None and l3_r >= 0.35),
        "transport_ge_0.50": bool(tr is not None and tr >= 0.50),
        "transport_le_0.65": bool(tr is not None and tr <= 0.65),
        "specificity_ge_0.85": bool(sp is not None and sp >= 0.85),
    }
    gate["all_pass"] = bool(
        gate["issued_ge_0.50"] and gate["L3plus_ge_0.35"]
        and gate["transport_ge_0.50"]
        and gate["specificity_ge_0.85"]
    )
    return {
        "config": _json_safe(cfg),
        "t_len": int(t_len),
        "effective_max_len": int(max(2, int(
            float(cfg["max_changed_fraction"]) * int(t_len)
        ))),
        "elapsed_seconds": round(elapsed, 3),
        "workers": int(workers),
        "metrics": _json_safe(metrics),
        "stage_gate": gate,
        "cases": _json_safe(rows),
    }


def _prepare_subjects(
    zip_path: Path, t_len: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    listing = uio.list_zip_stems(zip_path)
    if listing["zip_sha256"] != ZIP_SHA_EXPECTED:
        raise RuntimeError(
            f"zip SHA mismatch: {listing['zip_sha256']} != {ZIP_SHA_EXPECTED}"
        )
    stems = listing["stems"]
    split = uio.deterministic_subject_split(stems)
    arms_sets = {k: set(map(str, v)) for k, v in split["arms"].items()}
    allowed = set().union(arms_sets["fit"], arms_sets["donor"], arms_sets["val"])
    test_stems = set(arms_sets["TEST"])
    if allowed & test_stems:
        raise RuntimeError("split overlap between TRAIN arms and TEST")
    if set(stems) != (allowed | test_stems):
        raise RuntimeError("split does not partition actual stems")
    if test_stems != TEST_SUBJECTS:
        raise RuntimeError(f"unexpected TEST stems: {test_stems}")
    if arms_sets["val"] != VAL_SUBJECTS:
        raise RuntimeError(f"unexpected val stems: {arms_sets['val']}")

    subject_results: dict[str, dict[str, Any]] = {}
    loaded_sha: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for stem in sorted(allowed, key=uio.subject_sort_key):
            member = listing["subject_members"][stem]["member"]
            raw = uio.read_member_guarded(
                zf, member, stem, allowed, test_stems=test_stems
            )
            loaded_sha[stem] = uio.sha256_bytes(raw)
            subject_results[stem] = _window_subject_csv_t(
                raw, stem, t_len=t_len
            )
    if set(subject_results) != allowed:
        raise RuntimeError("loaded subjects differ from allowed split")
    if set(subject_results) & test_stems:
        raise RuntimeError("TEST subject was loaded")
    info = {
        "split": {
            k: sorted(map(str, v), key=uio.subject_sort_key)
            for k, v in split["arms"].items()
        },
        "loaded_subjects": sorted(subject_results, key=uio.subject_sort_key),
        "test_subjects_read": [],
        "csv_sha256": loaded_sha,
        "zip_sha256": listing["zip_sha256"],
    }
    return subject_results, info


def run_variant(
    name: str,
    spec: dict[str, Any],
    subject_results: dict[str, dict[str, Any]],
    out_dir: Path,
    workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t_len = int(spec["t_len"])
    lengths = tuple(int(v) for v in spec["lengths"])
    cfg = dict(FROZEN_KW, lengths=lengths)
    max_len = max(2, int(float(cfg["max_changed_fraction"]) * t_len))
    if max(lengths) > max_len:
        raise ValueError(
            f"{name}: lengths max {max(lengths)} > effective max_len {max_len}"
        )
    cfg_obj = BeaconConfig(**cfg)
    cfg_obj.validate()

    pos_maps = {s: _record_positions(res) for s, res in subject_results.items()}
    arms = {
        "fit": {"12", "4", "1", "10", "8", "2"},
        "donor": {"3", "9", "6", "5"},
        "val": {"7", "13"},
    }
    prepared: dict[str, dict[str, Any]] = {}
    arm_stats: dict[str, Any] = {}
    for role in ("fit", "donor", "val"):
        pool: list[dict[str, Any]] = []
        for stem in sorted(arms[role], key=uio.subject_sort_key):
            for r in subject_results[stem]["records"]:
                rr = dict(r)
                rr["arm"] = role
                pool.append(rr)
        chosen = uio.sample_cap(pool, CAPS[role], CAP_SEED_BASE[role])
        for ci, r in enumerate(chosen):
            r["case_index"] = ci
        X, y = _assemble_arm(
            subject_results, pos_maps, chosen, t_len
        )
        prepared[role] = {"X": X, "y": y, "records": chosen}
        arm_stats[role] = {
            "n_records": int(len(chosen)),
            "n_class0_standing": int(np.sum(y == 0)),
            "n_class1_walking": int(np.sum(y == 1)),
            "pool_windows_class0": int(
                sum(1 for r in pool if int(r["y"]) == 0)
            ),
            "pool_windows_class1": int(
                sum(1 for r in pool if int(r["y"]) == 1)
            ),
            "cap_per_class": int(CAPS[role]),
            "cap_seed_base": int(CAP_SEED_BASE[role]),
            "subjects": sorted(
                {str(r["subject"]) for r in chosen}, key=uio.subject_sort_key
            ),
            "pool_windows": int(len(pool)),
        }
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]

    if fit_X.ndim != 3 or fit_X.shape[1] != t_len or fit_X.shape[2] != 3:
        raise RuntimeError(f"unexpected fit shape {fit_X.shape}")
    if val_X.shape[1] != t_len or donor_X.shape[1] != t_len:
        raise RuntimeError("arm shapes disagree with t_len")
    if not (np.isfinite(fit_X).all() and np.isfinite(donor_X).all()
            and np.isfinite(val_X).all()):
        raise RuntimeError("non-finite window values")
    if any(int(r["case_index"]) != i for i, r in enumerate(val_recs)):
        raise RuntimeError("val case_index not aligned")

    t_m0 = time.time()
    model = make_model(PRIMARY_MODEL, fit_X, fit_y)
    fit_seconds = time.time() - t_m0
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    per_class = {
        str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)
    }
    donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    train_meta = {
        "model": PRIMARY_MODEL,
        "n_estimators": 300,
        "model_seed": 20261219,
        "feature_fn": "time_series_window_features(n_fft_bands=4)",
        "fit_seconds": round(fit_seconds, 3),
        "val_accuracy": val_acc,
        "val_per_class_accuracy": per_class,
        "donor_bank_accuracy": donor_acc,
        "fit_shape": list(fit_X.shape),
        "donor_shape": list(donor_X.shape),
        "val_shape": list(val_X.shape),
        "arm_stats": arm_stats,
    }
    print(
        f"[{name}] T={t_len} fit={fit_X.shape} val={val_X.shape} "
        f"val_acc={val_acc:.4f} donor_acc={donor_acc:.4f} "
        f"fit_s={fit_seconds:.1f}",
        flush=True,
    )

    payload_path = out_dir / f"payload_{name}.pkl"
    with open(payload_path, "wb") as fh:
        pickle.dump({
            "model": model,
            "donor_X": donor_X,
            "donor_y": donor_y,
            "val_X": val_X,
            "val_y": val_y,
            "recs": val_recs,
        }, fh, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        t0 = time.time()
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(workers)),
            initializer=_init_worker,
            initargs=(str(payload_path), cfg),
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(len(val_recs))}
            rows_by_i: dict[int, dict[str, Any]] = {}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                rows_by_i[int(res["case_index"])] = res
                done += 1
                if done % 50 == 0 or done == len(val_recs):
                    print(
                        f"[{name}] {done}/{len(val_recs)} "
                        f"elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
        rows = [rows_by_i[i] for i in range(len(val_recs))]
        elapsed = time.time() - t0
    finally:
        try:
            payload_path.unlink()
        except FileNotFoundError:
            pass

    agg = _aggregate(rows, val_y, cfg, t_len, elapsed, workers)
    agg["label"] = str(spec["label"])
    agg["train"] = _json_safe(train_meta)
    agg["data_sha256"] = {
        s: subject_results[s].get("sha256", None)
        for s in ()
    }

    m = agg["metrics"]
    print(
        f"[{name}] elapsed={elapsed:.2f}s "
        f"issued={m['issued_count']}/{m['n_cases']} "
        f"L3+={m['L3plus_count']} L4+={m['L4plus_count']} "
        f"L5+={m['L5plus_count']} "
        f"transport={m['transport_among_issued_count']}/"
        f"{m['issued_count']} spec={m['specificity_among_issued_count']}/"
        f"{m['issued_count']} gate={agg['stage_gate']['all_pass']}",
        flush=True,
    )
    return agg, train_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ZIP_PATH))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variants", default="T80,T160",
                    help="comma-separated variants from VARIANTS")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [s.strip() for s in args.variants.split(",") if s.strip()]
    for n in names:
        if n not in VARIANTS:
            raise ValueError(f"unknown variant {n}")

    t_all = time.time()
    results: dict[str, Any] = {
        "meta": {
            "scope": "TRAIN/val-only window-length diagnostic; TEST unread",
            "zip_path": str(args.zip),
            "case_seed": CASE_SEED,
            "target_rule": "1 - pred",
            "caps_per_class": CAPS,
            "cap_seed_base": CAP_SEED_BASE,
            "test_subjects": sorted(TEST_SUBJECTS, key=uio.subject_sort_key),
            "test_subjects_read": [],
            "model_artifact_expected_sha_note": (
                "new ET current12 models are refit per T; frozen T=104 model "
                "not modified/overwritten"
            ),
            "reference_T104_C": {
                "dir": "artifacts/uci287_config_diag_2026_12_26/results.json",
                "T": 104,
                "lengths": list(LEN_C_REF),
                "max_changed_fraction": 0.50,
                "budget": 40,
                "issued": "126/200 (0.63)",
                "L3plus_rate": 0.245,
                "transport_among_issued": 0.500,
                "specificity_among_issued": 0.881,
            },
            "variant_specs": _json_safe({
                n: VARIANTS[n] for n in names
            }),
        },
        "variants": {},
    }

    # Load + window each T separately (guard repeated per T; TEST never read).
    for name in names:
        spec = VARIANTS[name]
        t_len = int(spec["t_len"])
        t0 = time.time()
        subject_results, subj_info = _prepare_subjects(Path(args.zip), t_len)
        load_seconds = time.time() - t0
        print(
            f"[{name}] loaded/windowed T={t_len} in {load_seconds:.2f}s",
            flush=True,
        )
        agg, _ = run_variant(
            name, spec, subject_results, out_dir, args.workers
        )
        agg["data"] = _json_safe(subj_info)
        agg["load_window_seconds"] = round(load_seconds, 3)
        results["variants"][name] = agg
        (out_dir / "results.json").write_text(
            json.dumps(_json_safe(results), indent=2), encoding="utf-8"
        )

    results["total_elapsed_seconds"] = round(time.time() - t_all, 3)
    (out_dir / "results.json").write_text(
        json.dumps(_json_safe(results), indent=2), encoding="utf-8"
    )
    print(
        f"[done] total={time.time() - t_all:.2f}s -> "
        f"{out_dir / 'results.json'}"
    )


if __name__ == "__main__":
    main()
