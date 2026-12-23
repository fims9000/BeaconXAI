#!/usr/bin/env python3
"""MIT-BIH external protocol runner (TRAIN-only preflight + guarded TEST).

Modes:
  train-preflight : DS1-only; fit logreg_flat, assert donor isolation, run the
                    frozen card pipeline on a small val sample, report status.
  test            : after protocol freeze + SHA lock + burn manifest; opens
                    DS2 once.  Hard-aborts before any DS2 access if guards fail.

Protocol: artifacts/external_mitbih_protocol_2026_12_25/protocol.md (frozen, Amendment 1)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    AAMI_MAP,
    ARTIFACT_DIR,
    BOOTSTRAP_SEED,
    CACHE_DIR,
    CASE_SEED,
    CLASS_NAMES,
    DONOR_SPLIT_SEED,
    DS1_RECORDS,
    DS2_RECORDS,
    HALF_WINDOW,
    LEAD,
    LEAD_SELECTION,
    LENGTHS,
    MODEL_NAME,
    POLICY_MIN_NEG,
    POLICY_MIN_POS,
    POLICY_MIN_ROWS,
    POLICY_SAMPLE_SEED,
    POLICY_TRAIN_CAP_PER_CLASS,
    PROTOCOL_PATH,
    RANDOM_TOP25_SEED,
    SAMPLING_RATE,
    T,
    TEST_CAP_PER_CLASS,
    TEST_RECORDS_ALLOWED_AFTER_FREEZE,
    TEST_SAMPLE_SEED_BASE,
    TRAIN_SPLIT_SEED,
    DS2AccessError,
    assert_no_ds2_files,
    sha256_file,
    split_config_hash,
)
from extract_ds1 import (  # noqa: E402
    extract_beats_from_arrays,
    load_record_beats,
    make_splits,
    sample_capped_class,
    zscore_window,
)
from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

LOCK_MANIFEST = ARTIFACT_DIR / "LOCK_MANIFEST.json"
BURN_MANIFEST = ARTIFACT_DIR / "BURN_MANIFEST.json"
BURN_LOG = ROOT / "artifacts" / "burned_tests.md"
DS2_CACHE_DIR = Path("/tmp/opencode/mitdb_ds2")
POLICY_ARTIFACT = ARTIFACT_DIR / "policy_artifact.json"
POLICY_ARTIFACT_SHA = ARTIFACT_DIR / "policy_artifact.sha256"
POLICY_FIT_RESULT = ARTIFACT_DIR / "policy_fit_result.json"
PREFLIGHT_RESULT = ARTIFACT_DIR / "train_preflight_result.json"

POLICY_FEATURES: tuple[str, ...] = (
    "p_target_before",
    "margin_top1_top2_before",
    "dist_work_ratio_target_pool",
    "donor_p_target_work_mean",
)
FALLBACK_FEATURES: tuple[str, ...] = (
    "p_target_before",
    "dist_work_ratio_target_pool",
    "donor_p_target_work_mean",
)


def _sha(path: str | Path) -> str:
    return sha256_file(Path(path))


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (
        z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    )
    return {
        "low": float(max(0.0, center - half)),
        "high": float(min(1.0, center + half)),
    }


def make_config(seed: int = CASE_SEED) -> BeaconConfig:
    cfg = BeaconConfig(
        lengths=LENGTHS,
        budget=25,
        n_random=100,
        specificity_threshold=0.10,
        seed=int(seed),
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=5,
        delay_fraction=0.10,
        selector="first_fit",
        max_changed_fraction=0.35,
        max_intervals=1,
        beam_width=15,
        candidate_selection="gate_blind_length",
    )
    cfg.validate()
    return cfg


def make_model(windows: np.ndarray, y: np.ndarray):
    model = SklearnWindowAdapter(
        LogisticRegression(C=1.0, max_iter=500, random_state=0),
        scale=True,
    ).fit(windows, y)
    if sorted(int(v) for v in np.asarray(model.classes_).tolist()) != [0, 1, 2, 3]:
        raise RuntimeError(f"model classes must be exactly {{0,1,2,3}}: {model.classes_}")
    return model


def load_ds1_bundle():
    ds_path = ARTIFACT_DIR / "ds1_dataset.npz"
    split_path = ARTIFACT_DIR / "ds1_split.json"
    meta_path = ARTIFACT_DIR / "ds1_dataset_meta.json"
    if not ds_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(
            "DS1 dataset cache/split missing; run extract_ds1.py first"
        )
    arrays = np.load(ds_path)
    ds = {
        "windows": np.asarray(arrays["windows"], dtype=np.float64),
        "y": np.asarray(arrays["y"], dtype=np.int64),
        "record_ids": np.asarray(arrays["record_ids"], dtype=np.int64),
        "peak_samples": np.asarray(arrays["peak_samples"], dtype=np.int64),
    }
    split = json.loads(split_path.read_text())
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if ds["windows"].ndim != 3 or ds["windows"].shape[1:] != (T, 1):
        raise ValueError(f"unexpected DS1 window shape {ds['windows'].shape}")
    if not np.isfinite(ds["windows"]).all():
        raise ValueError("DS1 windows contain non-finite values")
    if set(int(v) for v in np.unique(ds["y"])) != {0, 1, 2, 3}:
        raise ValueError("DS1 classes not exactly {0,1,2,3}")
    if split.get("split_config_hash") != split_config_hash():
        raise ValueError("DS1 split config hash mismatch")
    fit = set(split["fit_idx"])
    donor = set(split["donor_idx"])
    va = set(split["va"])
    if fit & donor or fit & va or donor & va:
        raise AssertionError("fit/donor/val overlap")
    if len(fit | donor | va) != len(ds["y"]):
        raise AssertionError("split does not partition DS1 dataset")
    return ds, split, meta


def gate_blind_target(probs: np.ndarray) -> tuple[int, int]:
    """Pre-edit target rule: pred=argmax; target=2nd-most-probable."""
    p = np.asarray(probs, dtype=float)
    pred = int(np.argmax(p))
    mask = np.ones(len(p), dtype=bool)
    mask[pred] = False
    if not mask.any():
        raise ValueError("no alternative target class")
    masked = np.where(mask, p, -np.inf)
    target = int(np.argmax(masked))  # ties -> smallest class index
    return pred, target


def pre_edit_features(card, ex: BeaconExplainer, x: np.ndarray) -> dict[str, Any]:
    """The four §5 pre-edit, gate-free features."""
    pb = np.asarray(card.probabilities_before, dtype=float)
    order = np.argsort(-pb, kind="stable")
    target = int(card.target_class)
    f1 = float(pb[target]) if 0 <= target < len(pb) else None
    if len(order) > 1:
        f2 = float(pb[order[0]] - pb[order[1]])
    else:
        f2 = None
    bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
    target_ids = np.flatnonzero(ex.y_idx == target)
    target_mean = float(bank_dist[target_ids].mean()) if len(target_ids) else None
    work_ids = [int(v) for v in (card.working_donor_indices or [])]
    if work_ids:
        work_mean = float(bank_dist[work_ids].mean())
        f3 = float(work_mean / target_mean) if target_mean else None
        f4 = float(np.asarray(ex.train_prob[work_ids, target], dtype=float).mean())
    else:
        f3 = None
        f4 = None
    return {
        "p_target_before": f1,
        "margin_top1_top2_before": f2,
        "dist_work_ratio_target_pool": f3,
        "donor_p_target_work_mean": f4,
    }


def card_summary(card) -> dict[str, Any]:
    gates = dict(card.gates or {})
    l3 = bool(
        card.issued
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    return {
        "predicted_class": int(card.predicted_class),
        "target_class": int(card.target_class),
        "issued": bool(card.issued),
        "intervals": card.intervals,
        "verification_level": int(card.verification_level),
        "L3plus": l3,
        "L4plus": bool(card.strong_except_delay),
        "L5plus": bool(card.strong_with_delay),
        "strong_except_delay": bool(card.strong_except_delay),
        "strong_with_delay": bool(card.strong_with_delay),
        "working_confidence": card.working_confidence,
        "failure_reason": str(card.failure_reason),
        "gates": gates,
        "specificity": dict(card.specificity or {}),
        "audit": dict(card.audit or {}),
        "counts": dict(card.counts or {}),
        "probabilities_before": list(card.probabilities_before),
        "target_probability_before": card.target_probability_before,
        "working_donor_indices": list(card.working_donor_indices or []),
        "heldout_donor_indices": list(card.heldout_donor_indices or []),
    }


def _run_one_case(
    ex: BeaconExplainer,
    x: np.ndarray,
    *,
    case_index: int,
    source_id: int,
    true_class: int | None,
    record_id: int | None,
) -> dict[str, Any]:
    t0 = time.time()
    ex.config.seed = int(CASE_SEED + case_index)
    probs = ex._probs(x[None])[0]
    pred, target = gate_blind_target(probs)
    card = ex.explain(x, target=target, source_id=int(source_id))
    summary = card_summary(card)
    feats = pre_edit_features(card, ex, x)
    rec: dict[str, Any] = {
        "case_index": int(case_index),
        "source_id": int(source_id),
        "true_class": None if true_class is None else int(true_class),
        "record_id": None if record_id is None else int(record_id),
        "predicted_class": int(pred),
        "target_class": int(target),
        "seconds": float(time.time() - t0),
        "features": feats,
        "card": summary,
    }
    return rec


def _verify_model_classes(ex: BeaconExplainer) -> None:
    classes = sorted(int(v) for v in np.asarray(ex.classes).tolist())
    if classes != [0, 1, 2, 3]:
        raise RuntimeError(f"explainer classes must be {{0,1,2,3}}: {classes}")


def train_preflight(
    sample_n: int = 8,
    *,
    fit_policy: bool = False,
    sample_stratified: bool = False,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    ds, split, meta = load_ds1_bundle()
    windows, y = ds["windows"], ds["y"]
    channel_ok = bool(
        meta.get("protocol_mlii_by_name_preflight_passed", False)
    )
    violations = []
    for r in meta.get("per_record", []):
        names = list(r.get("header_sig_names") or [])
        if (not r.get("has_mlii_by_name", False)) or (LEAD not in names):
            violations.append({
                "record": int(r["record"]),
                "header_sig_names": names,
                "channel_used": r.get("channel_used"),
            })
        elif int(r.get("channel_used", -1)) != int(names.index(LEAD)):
            violations.append({
                "record": int(r["record"]),
                "header_sig_names": names,
                "channel_used": r.get("channel_used"),
                "reason": "channel_used does not match header MLII index",
            })
    if not channel_ok or violations:
        return {
            "status": "protocol_preflight_aborted_mlii_missing",
            "protocol_mlii_by_name_preflight_passed": False,
            "mlii_violations": violations,
            "message": (
                "protocol §2 (Amendment 1) preflight check FAILED: every DS1 "
                "record must contain MLII by header channel name"
            ),
            "official_test_arrays_read": False,
            "protocol_path": str(PROTOCOL_PATH),
            "protocol_sha256": _sha(PROTOCOL_PATH),
            "runner_sha256": _sha(Path(__file__)),
            "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
            "started_utc": started,
        }
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    va = np.asarray(split["va"], dtype=int)
    assert not (set(fit_idx.tolist()) & set(donor_idx.tolist()))
    assert not (set(fit_idx.tolist()) & set(va.tolist()))
    assert not (set(donor_idx.tolist()) & set(va.tolist()))
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_model_classes(ex)
    # Donor isolation audit: donor bank equals donor_idx and no val/fit leak.
    if ex.X_train.shape[0] != len(donor_idx):
        raise AssertionError("donor bank size mismatch")
    if np.any(np.isin(donor_idx, fit_idx)) or np.any(np.isin(donor_idx, va)):
        raise AssertionError("donor bank overlaps fit/val")

    def _acc(ids):
        p = np.argmax(model.predict_proba(windows[ids]), axis=1)
        return float(np.mean(p == y[ids])) if len(ids) else None

    val_accuracy = _acc(va)
    donor_accuracy = _acc(donor_idx)
    fit_accuracy = _acc(fit_idx)

    if sample_stratified:
        per = max(1, int(sample_n) // 4)
        picked: list[int] = []
        for c in range(4):
            ids_c = [int(i) for i in va.tolist() if int(y[int(i)]) == c]
            picked.extend(ids_c[:per])
        for idx in va.tolist():
            if len(picked) >= int(sample_n):
                break
            if int(idx) not in picked:
                picked.append(int(idx))
        sample_ids = np.asarray(picked[: int(sample_n)], dtype=int)
    else:
        sample_ids = va[: int(sample_n)]
    rows = []
    for ci, idx in enumerate(sample_ids.tolist()):
        rows.append(_run_one_case(
            ex, windows[idx], case_index=ci, source_id=ci,
            true_class=int(y[idx]), record_id=int(ds["record_ids"][idx]),
        ))

    cards = [r["card"] for r in rows]
    issued = sum(1 for c in cards if c["issued"])
    l3 = sum(1 for c in cards if c["L3plus"])
    l4 = sum(1 for c in cards if c["L4plus"])
    l5 = sum(1 for c in cards if c["L5plus"])
    failure_counts = Counter(c["failure_reason"] for c in cards)
    gate_counts = Counter(
        str(c["gates"]) if c["gates"] else "no_gates" for c in cards
    )
    policy_meta = None
    if fit_policy:
        policy_meta = fit_policy_on_train_va(
            windows, y, split, ds["record_ids"], out_path=POLICY_ARTIFACT
        )
    result = {
        "status": "preflight_completed",
        "diagnostic_only": False,
        "protocol_mlii_by_name_preflight_passed": bool(channel_ok),
        "lead_selection": LEAD_SELECTION,
        "mlii_channel_map": [
            {
                "record": int(r["record"]),
                "header_sig_names": r.get("header_sig_names"),
                "channel_used": int(r.get("channel_used")),
            }
            for r in meta.get("per_record", [])
        ],
        "official_test_arrays_read": False,
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": _sha(PROTOCOL_PATH),
        "runner_sha256": _sha(Path(__file__)),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "wfdb_version": meta.get("wfdb_version"),
        "dataset_npz_sha256": _sha(ARTIFACT_DIR / "ds1_dataset.npz"),
        "split_json_sha256": _sha(ARTIFACT_DIR / "ds1_split.json"),
        "split_config_hash": split_config_hash(),
        "split_counts": split["counts"],
        "split_class_counts": split["class_counts"],
        "selected_by_class": meta.get("selected_by_class"),
        "eligible_by_class": meta.get("eligible_by_class"),
        "model_name": MODEL_NAME,
        "model_classes": [int(v) for v in model.classes_.tolist()],
        "fit_windows_only": len(fit_idx),
        "donor_windows_only": len(donor_idx),
        "val_windows_only": len(va),
        "donor_isolation_asserted": True,
        "fit_accuracy": fit_accuracy,
        "donor_accuracy": donor_accuracy,
        "val_accuracy": val_accuracy,
        "sample_n": len(rows),
        "sample_va_indices": [int(v) for v in sample_ids],
        "sample_true_classes": [int(y[idx]) for idx in sample_ids.tolist()],
        "issued": issued,
        "issued_rate": issued / len(rows) if rows else None,
        "L3plus": l3,
        "L3plus_rate": l3 / len(rows) if rows else None,
        "L4plus": l4,
        "L5plus": l5,
        "failure_reason_counts": dict(sorted(failure_counts.items())),
        "cards": rows,
        "policy_fit_run": bool(fit_policy),
        "policy_fit_meta": policy_meta,
        "case_seed_base": CASE_SEED,
        "seconds": float(time.time() - t0),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


# ---------------------------------------------------------------------------
# TRAIN-fitted gate-blind selective policy (§5)
# ---------------------------------------------------------------------------
def _select_policy_va_cases(va: np.ndarray, y: np.ndarray) -> list[int]:
    rng = np.random.default_rng(POLICY_SAMPLE_SEED)
    chosen: list[int] = []
    for c in range(4):
        ids = np.asarray(va, dtype=int)[y[va] == c]
        ids = np.sort(ids)
        n_sel = min(POLICY_TRAIN_CAP_PER_CLASS, len(ids))
        if n_sel == 0:
            continue
        pick = np.sort(rng.choice(len(ids), size=n_sel, replace=False))
        chosen.extend(int(ids[i]) for i in pick)
    return chosen


def _finite(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def fit_policy_on_train_va(
    windows: np.ndarray,
    y: np.ndarray,
    split: dict[str, Any],
    record_ids: np.ndarray,
    *,
    out_path: Path = POLICY_ARTIFACT,
    fit_result_path: Path = POLICY_FIT_RESULT,
) -> dict[str, Any]:
    """Run exact frozen card pipeline on TRAIN va sample and fit §5 policy."""
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    va = np.asarray(split["va"], dtype=int)
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_model_classes(ex)
    sampled = _select_policy_va_cases(va, y)
    rows = []
    for ci, idx in enumerate(sampled):
        rows.append(_run_one_case(
            ex, windows[idx], case_index=ci, source_id=ci,
            true_class=int(y[idx]), record_id=int(record_ids[idx]),
        ))
    finite_rows = []
    for r in rows:
        feats = r["features"]
        if all(_finite(feats.get(k)) is not None for k in POLICY_FEATURES):
            finite_rows.append(r)
    pos = sum(1 for r in finite_rows if r["card"]["L3plus"])
    neg = len(finite_rows) - pos
    refs = {
        k: sorted(float(r["features"][k]) for r in finite_rows)
        for k in POLICY_FEATURES
    }
    use_logistic = (
        len(finite_rows) >= POLICY_MIN_ROWS
        and pos >= POLICY_MIN_POS
        and neg >= POLICY_MIN_NEG
    )
    artifact: dict[str, Any] = {
        "status": "TRAIN_ONLY_POLICY_FIT",
        "official_test_arrays_read": False,
        "protocol_sha256": _sha(PROTOCOL_PATH),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "runner_sha256": _sha(Path(__file__)),
        "wfdb_version": __import__("wfdb").__version__,
        "features_order": list(POLICY_FEATURES),
        "feature_definitions": {
            "p_target_before": "pre-edit model probability of chosen non-top1 target",
            "margin_top1_top2_before": "pre-edit top1 minus top2 probability margin",
            "dist_work_ratio_target_pool": "mean squared distance of working donors to x divided by mean squared distance of all target-class donor-bank windows to x",
            "donor_p_target_work_mean": "mean pre-edit model probability of target on working donors",
        },
        "fallback_features": list(FALLBACK_FEATURES),
        "fallback_signs": [1, 1, 1],
        "n_sampled": len(rows),
        "n_finite_rows": len(finite_rows),
        "n_positives": pos,
        "n_negatives": neg,
        "reference_sorted_values": refs,
        "policy_va_sample_seed": POLICY_SAMPLE_SEED,
        "policy_va_cap_per_class": POLICY_TRAIN_CAP_PER_CLASS,
        "case_seed_base": CASE_SEED,
        "train_split_seed": TRAIN_SPLIT_SEED,
        "donor_split_seed": DONOR_SPLIT_SEED,
        "mode": "logistic" if use_logistic else "fallback_rankavg",
        "split_config_hash": split_config_hash(),
    }
    if use_logistic:
        X = np.asarray(
            [[float(r["features"][k]) for k in POLICY_FEATURES]
             for r in finite_rows],
            dtype=float,
        )
        yy = np.asarray([int(r["card"]["L3plus"]) for r in finite_rows], dtype=int)
        scaler = StandardScaler().fit(X)
        clf = LogisticRegression(
            C=0.03, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=0,
        ).fit(scaler.transform(X), yy)
        artifact.update({
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "classes": [int(v) for v in clf.classes_.tolist()],
        })
    else:
        artifact["fallback_note"] = (
            f"fewer than {POLICY_MIN_ROWS} finite rows or <{POLICY_MIN_POS} "
            f"pos / <{POLICY_MIN_NEG} neg; fixed rank-average fallback"
        )
    artifact["artifact_sha256_note"] = (
        "sha256 computed on the file bytes by manifest builder"
    )
    elapsed = float(time.time() - t0)
    artifact["fit_seconds"] = elapsed
    artifact["started_utc"] = started
    artifact["finished_utc"] = datetime.now(timezone.utc).isoformat()
    out_path = Path(out_path)
    out_path.write_text(
        json.dumps(_json_clean(artifact), indent=2, ensure_ascii=False) + "\n"
    )
    art_sha = _sha(out_path)
    POLICY_ARTIFACT_SHA.write_text(
        f"{art_sha}  {out_path.name}\n"
    )
    summary = {
        "path": str(out_path),
        "sha256": art_sha,
        "sha_file": str(POLICY_ARTIFACT_SHA),
        "mode": artifact["mode"],
        "n_sampled": len(rows),
        "n_finite_rows": len(finite_rows),
        "n_positives": pos,
        "n_negatives": neg,
        "fit_seconds": elapsed,
        "started_utc": started,
        "finished_utc": artifact["finished_utc"],
        "coefficients": artifact.get("coef"),
        "intercept": artifact.get("intercept"),
        "scaler_mean": artifact.get("scaler_mean"),
        "scaler_scale": artifact.get("scaler_scale"),
    }
    fit_result = {
        **summary,
        "artifact": artifact,
        "rows": rows,
    }
    Path(fit_result_path).write_text(
        json.dumps(_json_clean(fit_result), indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def _rank_score(feats: dict[str, Any], *, issued: bool, refs, features, signs):
    if not issued:
        return -1.0
    vals = []
    for nm, sign in zip(features, signs):
        v = _finite(feats.get(nm))
        if v is None:
            return -1.0
        r = np.asarray(refs[nm], dtype=float)
        if len(r) == 0:
            return -1.0
        p = float(np.searchsorted(r, v, side="right") / len(r))
        vals.append(p if int(sign) > 0 else 1.0 - p)
    return float(np.mean(vals)) if vals else -1.0


def load_policy_artifact(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"policy artifact missing: {p}")
    art = json.loads(p.read_text())
    if art.get("official_test_arrays_read") is not False:
        raise RuntimeError("policy artifact not TRAIN-only")
    if tuple(art.get("features_order", [])) != POLICY_FEATURES:
        raise RuntimeError("policy feature order mismatch")
    return art


def policy_score(feats: dict[str, Any], *, issued: bool, art: dict[str, Any]) -> float:
    if not issued:
        return -1.0
    vals = [_finite(feats.get(k)) for k in POLICY_FEATURES]
    if any(v is None for v in vals):
        return -1.0
    if art.get("mode") == "logistic":
        x = np.asarray([vals], dtype=float)
        mean = np.asarray(art["scaler_mean"], dtype=float)
        scale = np.asarray(art["scaler_scale"], dtype=float)
        coef = np.asarray(art["coef"], dtype=float)
        intercept = float(art["intercept"])
        z = float(((x - mean) / np.where(scale == 0, 1.0, scale)) @ coef + intercept)
        return float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z)))))
    return _rank_score(
        feats, issued=True, refs=art["reference_sorted_values"],
        features=FALLBACK_FEATURES, signs=art["fallback_signs"],
    )


# ---------------------------------------------------------------------------
# Guarded TEST mode (§2-§7); never called in TRAIN preflight
# ---------------------------------------------------------------------------
def guard_test_record(record_id: int | str) -> int:
    rid = int(str(record_id).strip()[:3])
    if rid == 202:
        raise DS2AccessError(
            "BLOCKED record 202: pre-registered exclusion from DS2 (subject "
            "overlap with TRAIN record 201)"
        )
    if rid not in TEST_RECORDS_ALLOWED_AFTER_FREEZE:
        raise DS2AccessError(f"BLOCKED record {rid}: not in frozen TEST list")
    return rid


def _load_ds2_beats(cache_dir: Path = DS2_CACHE_DIR):
    """TEST loader; only callable after all freeze/guard checks pass."""
    import wfdb
    cache_dir = Path(cache_dir)
    files = [
        f"{rid}{sfx}"
        for rid in TEST_RECORDS_ALLOWED_AFTER_FREEZE
        for sfx in (".dat", ".hea", ".atr")
    ]
    for fn in files:
        guard_test_record(fn)
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        wfdb.dl_files("mitdb", str(cache_dir), files, keep_subdirs=False)
    eligible: dict[int, list[dict[str, Any]]] = {c: [] for c in range(4)}
    for rid in TEST_RECORDS_ALLOWED_AFTER_FREEZE:
        guard_test_record(rid)
        p = cache_dir / str(rid)
        header = wfdb.rdheader(str(p))
        sig_names = [str(v) for v in header.sig_name]
        if int(header.n_sig) < 1 or LEAD not in sig_names:
            raise RuntimeError(
                f"TEST record {rid}: no {LEAD!r} by header channel name in "
                f"{sig_names!r}; abort per amended protocol §2"
            )
        channel_used = int(sig_names.index(LEAD))
        if int(round(float(header.fs))) != SAMPLING_RATE:
            raise RuntimeError(f"TEST record {rid}: fs={header.fs} != 360")
        rec = wfdb.rdrecord(str(p), channels=[channel_used], physical=True)
        ann = wfdb.rdann(str(p), "atr")
        beats = extract_beats_from_arrays(
            signal=np.asarray(rec.p_signal, dtype=np.float64),
            peak_samples=np.asarray(ann.sample, dtype=int),
            symbols=list(ann.symbol),
            record_id=rid,
            record_guard=guard_test_record,
        )
        for b in beats:
            eligible[int(b["y"])].append(b)
    return eligible


def _select_test_cases(eligible: dict[int, list[dict[str, Any]]]):
    """Returns selected beats, per-class available/selected counts, abort reason."""
    avail = {CLASS_NAMES[c]: len(eligible[c]) for c in range(4)}
    present_avail = sum(1 for c in range(4) if len(eligible[c]) >= 5)
    if any(len(eligible[c]) < 5 for c in range(4)):
        return None, avail, {}, (
            "TEST abort rule: fewer than 5 available beats in a class"
        )
    if present_avail < 2:
        return None, avail, {}, "TEST abort rule: fewer than 2 classes present"
    selected_by_class = {}
    selected_meta = []  # (true_class, record_id)
    for c in range(4):
        chosen, _ = sample_capped_class(
            eligible[c], c, cap=TEST_CAP_PER_CLASS,
            seed_base=TEST_SAMPLE_SEED_BASE,
        )
        selected_by_class[CLASS_NAMES[c]] = len(chosen)
        selected_meta.extend((int(b["y"]), int(b["record_id"])) for b in chosen)
    if len(selected_meta) == 0:
        return None, avail, selected_by_class, "TEST abort rule: empty sample"
    if any(v < 5 for v in selected_by_class.values()):
        return None, avail, selected_by_class, (
            "TEST abort rule: fewer than 5 selected windows in a class"
        )
    if sum(1 for v in selected_by_class.values() if v > 0) < 2:
        return None, avail, selected_by_class, (
            "TEST abort rule: fewer than 2 classes selected"
        )
    return selected_meta, avail, selected_by_class, None


def _bootstrap_record_ci(
    record_ids: list[int], hits: list[int], *, seed: int = BOOTSTRAP_SEED,
    reps: int = 10000,
) -> dict[str, Any] | None:
    recs = sorted(set(int(r) for r in record_ids))
    if len(recs) < 2 or not hits:
        return None
    h = np.asarray(hits, dtype=float)
    r = np.asarray(record_ids, dtype=int)
    by_rec = {
        rec: np.flatnonzero(r == rec) for rec in recs
    }
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=float)
    for i in range(reps):
        draw = rng.choice(len(recs), size=len(recs), replace=True)
        idx = np.concatenate([by_rec[recs[j]] for j in draw])
        vals[i] = float(h[idx].mean()) if len(idx) else np.nan
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None
    return {
        "low": float(np.percentile(vals, 2.5)),
        "high": float(np.percentile(vals, 97.5)),
        "reps": int(reps),
        "seed": int(seed),
        "n_records": len(recs),
    }


def _top_k_by_score(
    scores: list[float], issued: list[bool], k: int
) -> list[int]:
    eligible_idx = [i for i, ok in enumerate(issued) if ok]
    ordered = sorted(eligible_idx, key=lambda i: (-float(scores[i]), i))
    return ordered[:k]


def _burn_append(summary_line: str) -> None:
    """Append MIT-BIH row to artifacts/burned_tests.md (TEST only)."""
    path = BURN_LOG
    existing = path.read_text() if path.is_file() else ""
    if "| MIT-BIH Arrhythmia |" in existing:
        raise RuntimeError("MIT-BIH TEST already burned")
    header = (
        "| Dataset | Date | Purpose | Protocol | Report | Status |\n"
        "|---|---|---|---|---|---|\n"
    )
    if not existing.strip():
        path.write_text(header + summary_line + "\n")
    else:
        if not existing.endswith("\n"):
            existing += "\n"
        path.write_text(existing + summary_line + "\n")


def _test_mode_guards() -> dict[str, Any]:
    """Abort before any DS2 access unless frozen/locked/burn-ready."""
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError(f"protocol missing: {PROTOCOL_PATH}")
    text = PROTOCOL_PATH.read_text()
    if "Status: **FROZEN" not in text or "DRAFT — NOT FROZEN" in text:
        raise RuntimeError(
            "TEST ABORT: protocol is not FROZEN (DRAFT status present)"
        )
    protocol_sha = _sha(PROTOCOL_PATH)
    if not LOCK_MANIFEST.is_file():
        raise RuntimeError(
            f"TEST ABORT: locked manifest missing: {LOCK_MANIFEST}"
        )
    manifest = json.loads(LOCK_MANIFEST.read_text())
    if manifest.get("protocol_path"):
        mp = Path(manifest["protocol_path"])
        if not mp.is_absolute():
            mp = ROOT / mp
        if mp.resolve() != PROTOCOL_PATH.resolve():
            raise RuntimeError(
                "TEST ABORT: lock manifest protocol_path does not match "
                f"{PROTOCOL_PATH}"
            )
    checks = {
        "protocol_sha256": protocol_sha,
        "runner_sha256": _sha(Path(__file__)),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "ds1_files_manifest_sha256": _sha(CACHE_DIR / "ds1_files_manifest.json"),
        "ds1_dataset_npz_sha256": _sha(ARTIFACT_DIR / "ds1_dataset.npz"),
        "ds1_split_json_sha256": _sha(ARTIFACT_DIR / "ds1_split.json"),
        "split_config_hash": split_config_hash(),
    }
    for key, actual in checks.items():
        if manifest.get(key) != actual:
            raise RuntimeError(
                f"TEST ABORT: lock manifest mismatch for {key}: "
                f"{manifest.get(key)!r} != {actual!r}"
            )
    if not BURN_MANIFEST.is_file():
        raise RuntimeError(
            f"TEST ABORT: burn manifest missing: {BURN_MANIFEST}"
        )
    burn = json.loads(BURN_MANIFEST.read_text())
    if burn.get("protocol_sha256") != protocol_sha:
        raise RuntimeError("TEST ABORT: burn manifest protocol SHA mismatch")
    if burn.get("test_burn_authorized") is not True:
        raise RuntimeError("TEST ABORT: burn manifest not authorized")
    if not BURN_LOG.is_file():
        raise RuntimeError("TEST ABORT: burn log artifacts/burned_tests.md missing")
    if "| MIT-BIH Arrhythmia |" in BURN_LOG.read_text():
        raise RuntimeError("TEST ABORT: MIT-BIH TEST already burned")
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if git_status:
        raise RuntimeError(
            f"TEST ABORT: working tree not clean: {git_status[:200]}"
        )
    policy_path = manifest.get("policy_artifact_path")
    if not policy_path:
        raise RuntimeError("TEST ABORT: lock manifest has no policy artifact")
    ppath = Path(policy_path)
    if not ppath.is_absolute():
        ppath = ROOT / ppath
    if not ppath.is_file():
        raise RuntimeError(f"TEST ABORT: policy artifact missing: {ppath}")
    if manifest.get("policy_artifact_sha256") != _sha(ppath):
        raise RuntimeError("TEST ABORT: policy artifact SHA mismatch")
    policy = load_policy_artifact(ppath)
    return {
        "protocol_sha256": protocol_sha,
        "lock_manifest": manifest,
        "burn_manifest": burn,
        "policy": policy,
        "policy_path": str(ppath),
    }


def run_test() -> dict[str, Any]:
    """One-shot TEST mode.  Not executed in TRAIN preflight."""
    warnings.filterwarnings("ignore")
    guards = _test_mode_guards()  # aborts before any DS2 access
    started = datetime.now(timezone.utc).isoformat()
    ds, split, meta = load_ds1_bundle()
    windows, y = ds["windows"], ds["y"]
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_model_classes(ex)
    # Burn-log append happens immediately before the single TEST open, after
    # every guard (protocol SHA, lock manifest, clean git, burn authorization,
    # burn log precondition, policy artifact SHA) has passed.
    _burn_append(
        f"| MIT-BIH Arrhythmia | 2026-12-23 | One-shot external TEST opened "
        f"under frozen protocol + authorized BURN_MANIFEST (run in progress; "
        f"do not reuse for tuning) | {PROTOCOL_PATH.name} | "
        f"test_report.json | **BURNED** — TEST opened |"
    )
    eligible = _load_ds2_beats(DS2_CACHE_DIR)  # TEST opening
    selected_meta, avail, selected_by_class, abort_reason = _select_test_cases(eligible)
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if abort_reason is not None:
        report = {
            "status": "protocol_aborted_after_opening_test",
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "cards_evaluated": 0,
            "reason": abort_reason,
            "available_by_class": avail,
            "selected_by_class": selected_by_class,
            "protocol_sha256": guards["protocol_sha256"],
            "git_head_before_test": git_head,
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (ARTIFACT_DIR / "aborted_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        return report
    selected_beats = []
    # Re-materialise selected windows in exact class/rank order.
    for c in range(4):
        chosen, _ = sample_capped_class(
            eligible[c], c, cap=TEST_CAP_PER_CLASS,
            seed_base=TEST_SAMPLE_SEED_BASE,
        )
        selected_beats.extend(chosen)
    rows = []
    for ci, beat in enumerate(selected_beats):
        x = np.asarray(beat["window"], dtype=float)[:, None]
        rows.append(_run_one_case(
            ex, x, case_index=ci, source_id=ci,
            true_class=int(beat["y"]), record_id=int(beat["record_id"]),
        ))
    n = len(rows)
    issued = [bool(r["card"]["issued"]) for r in rows]
    l3 = [bool(r["card"]["L3plus"]) for r in rows]
    l4 = [bool(r["card"]["L4plus"]) for r in rows]
    l5 = [bool(r["card"]["L5plus"]) for r in rows]
    policy = guards["policy"]
    scores = [
        policy_score(r["features"], issued=issued[i], art=policy)
        for i, r in enumerate(rows)
    ]
    k = int(math.ceil(0.25 * n))
    sel_idx = _top_k_by_score(scores, issued, k)
    sel_hits = sum(1 for i in sel_idx if l3[i])
    k_l3 = sum(1 for v in l3 if v)
    pval = float(binomtest(k_l3, n, 0.20, alternative="greater").pvalue)
    c1 = bool((k_l3 / n) >= 0.30 and pval < 0.05) if n else False
    c2 = bool(
        len(sel_idx) >= k
        and len(sel_idx) > 0
        and (sel_hits / len(sel_idx)) >= 0.80
    )
    # Comparator arms.
    fixed_scores = [
        policy_score(
            r["features"], issued=issued[i],
            art={"mode": "fallback_rankavg",
                 "reference_sorted_values": policy["reference_sorted_values"],
                 "fallback_signs": policy["fallback_signs"]},
        )
        for i, r in enumerate(rows)
    ]
    fixed_idx = _top_k_by_score(fixed_scores, issued, k)
    rng = np.random.default_rng(RANDOM_TOP25_SEED)
    issued_idx = [i for i, ok in enumerate(issued) if ok]
    perm = rng.permutation(len(issued_idx))
    random_idx = [issued_idx[int(j)] for j in perm[:k]]
    w_scores = [
        float(rows[i]["card"]["working_confidence"])
        if issued[i] and rows[i]["card"]["working_confidence"] is not None
        else -1.0
        for i in range(n)
    ]
    w_idx = _top_k_by_score(w_scores, issued, k)
    oracle_idx = sorted(
        issued_idx,
        key=lambda i: (-int(rows[i]["card"]["verification_level"]), i),
    )[:k]
    decision = (
        "PASS" if c1 and c2 else (
            "PARTIAL_CRITERION_1_ONLY" if c1 else "FAIL"
        )
    )
    report = {
        "status": "completed_test",
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "protocol_sha256": guards["protocol_sha256"],
        "git_head_before_test": git_head,
        "n": n,
        "available_by_class": avail,
        "selected_by_class": selected_by_class,
        "issued": sum(issued),
        "L3plus": sum(l3),
        "L4plus": sum(l4),
        "L5plus": sum(l5),
        "criterion_1": {
            "met": c1,
            "k": k_l3, "n": n, "rate": k_l3 / n if n else None,
            "p_value_one_sided": pval,
            "wilson_95": _wilson(k_l3, n),
        },
        "criterion_2": {
            "met": c2,
            "selected": len(sel_idx),
            "required_k": k,
            "coverage": len(sel_idx) / n if n else None,
            "hits": sel_hits,
            "precision": sel_hits / len(sel_idx) if sel_idx else None,
            "selected_case_indices": sel_idx,
            "scores": [scores[i] for i in sel_idx],
        },
        "decision": decision,
        "comparators": {
            "fixed_rankavg": {
                "selected": len(fixed_idx),
                "hits": sum(1 for i in fixed_idx if l3[i]),
                "precision": (
                    sum(1 for i in fixed_idx if l3[i]) / len(fixed_idx)
                    if fixed_idx else None
                ),
            },
            "random_top25": {
                "selected": len(random_idx),
                "hits": sum(1 for i in random_idx if l3[i]),
                "precision": (
                    sum(1 for i in random_idx if l3[i]) / len(random_idx)
                    if random_idx else None
                ),
            },
            "top25_by_W": {
                "selected": len(w_idx),
                "hits": sum(1 for i in w_idx if l3[i]),
                "precision": (
                    sum(1 for i in w_idx if l3[i]) / len(w_idx)
                    if w_idx else None
                ),
            },
            "oracle_all_issued": {
                "issued": len(issued_idx),
                "hits": sum(1 for i in issued_idx if l3[i]),
                "precision": (
                    sum(1 for i in issued_idx if l3[i]) / len(issued_idx)
                    if issued_idx else None
                ),
            },
            "oracle_top25_level": {
                "selected": len(oracle_idx),
                "hits": sum(1 for i in oracle_idx if l3[i]),
                "precision": (
                    sum(1 for i in oracle_idx if l3[i]) / len(oracle_idx)
                    if oracle_idx else None
                ),
            },
        },
        "record_clustered_bootstrap": {
            "L3plus_rate": _bootstrap_record_ci(
                [int(r["record_id"]) for r in rows], [int(v) for v in l3]
            ),
            "selected_precision": _bootstrap_record_ci(
                [int(rows[i]["record_id"]) for i in sel_idx],
                [int(l3[i]) for i in sel_idx],
            ),
        },
        "rows": rows,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = ARTIFACT_DIR / "test_report.json"
    out_path.write_text(json.dumps(_json_clean(report), indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("train-preflight", "test"), required=True)
    ap.add_argument("--sample-n", type=int, default=8)
    ap.add_argument(
        "--fit-policy", action="store_true",
        help="TRAIN preflight only: run full §5 va policy fit and write artifact",
    )
    ap.add_argument(
        "--sample-stratified", action="store_true",
        help="TRAIN preflight only: take the small sample evenly per class",
    )
    ap.add_argument(
        "--confirm-burn-mitbih-test", action="store_true",
        help="required with --mode test; acknowledges TEST burn",
    )
    args = ap.parse_args()
    if args.mode == "train-preflight":
        result = train_preflight(
            sample_n=args.sample_n,
            fit_policy=args.fit_policy,
            sample_stratified=args.sample_stratified,
        )
        result["runner_path"] = str(Path(__file__))
        result = _json_clean(result)
        PREFLIGHT_RESULT.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        summary = {
            "status": result.get("status"),
            "protocol_mlii_by_name_preflight_passed": result.get(
                "protocol_mlii_by_name_preflight_passed"
            ),
            "lead_selection": result.get("lead_selection"),
            "issued": result.get("issued"),
            "L3plus": result.get("L3plus"),
            "L4plus": result.get("L4plus"),
            "L5plus": result.get("L5plus"),
            "failure_reason_counts": result.get("failure_reason_counts"),
            "policy_fit_run": result.get("policy_fit_run"),
            "policy_fit_meta": result.get("policy_fit_meta"),
            "result_path": str(PREFLIGHT_RESULT),
        }
        print(json.dumps(summary, indent=2))
        return
    if not args.confirm_burn_mitbih_test:
        raise SystemExit(
            "--mode test requires --confirm-burn-mitbih-test"
        )
    report = run_test()
    print(json.dumps({
        "status": report.get("status"),
        "decision": report.get("decision"),
        "cards_evaluated": report.get("cards_evaluated", report.get("n")),
    }, indent=2))


if __name__ == "__main__":
    main()
