#!/usr/bin/env python3
"""Apnea-ECG external protocol runner (TRAIN-only preflight + guarded TEST).

Modes:
  train-preflight : TRAIN-only; verify 20-record parse/labels/splits, fit
                    logreg_flat on fit records, assert donor isolation, run
                    the frozen card pipeline on val, optionally fit the §5
                    gate-blind selective policy on the val sample.
  test            : after protocol freeze + SHA lock + burn authorization;
                    opens the 15 TEST records once.  Hard-aborts before any
                    TEST access if guards fail.

Protocol: artifacts/external_apnea_protocol_2026_12_25/PROTOCOL_DRAFT.md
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

from apnea_common import (  # noqa: E402
    ARTIFACT_DIR,
    BEAM_WIDTH,
    BOOTSTRAP_SEED,
    BUDGET,
    CACHE_DIR,
    CANDIDATE_SELECTION,
    CASE_SEED_BASE,
    DELAY_FRACTION,
    DONOR_RECORDS,
    DONOR_SAMPLE_SEED_BASE,
    FIT_RECORDS,
    LENGTHS,
    MAX_CHANGED_FRACTION,
    MAX_INTERVALS,
    MIN_MASK_FRACTION,
    MODEL_NAME,
    N_RANDOM,
    NOISE_REPEATS,
    NOISE_STD_FRACTION,
    POLICY_MIN_NEG,
    POLICY_MIN_POS,
    POLICY_MIN_ROWS,
    POLICY_VA_CAP_PER_CLASS,
    POLICY_VA_SAMPLE_SEED_BASE,
    PROTOCOL_PATH,
    RANDOM_TOP25_SEED,
    SELECTOR,
    SPECIFICITY_THRESHOLD,
    T,
    TAPER,
    TEST_CAP_PER_CLASS,
    TEST_RECORDS,
    TEST_SAMPLE_SEED_BASE,
    TRAIN_RECORDS,
    TRAIN_SAMPLE_SEED_BASE,
    VAL_RECORDS,
    ApneaAccessError,
    assert_no_forbidden_files,
    sha256_file,
    split_config_hash,
)
from extract_apnea import (  # noqa: E402
    decode_minute_labels,
    preprocess_minutes,
    read_apn,
    sample_capped_class,
)
from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

LOCK_MANIFEST = ARTIFACT_DIR / "LOCK_MANIFEST.json"
BURN_MANIFEST = ARTIFACT_DIR / "BURN_MANIFEST.json"
BURN_LOG = ROOT / "artifacts" / "burned_tests.md"
TEST_CACHE_DIR = Path("/tmp/opencode/apnea_test")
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


def make_config(seed: int = CASE_SEED_BASE) -> BeaconConfig:
    cfg = BeaconConfig(
        lengths=LENGTHS,
        budget=BUDGET,
        n_random=N_RANDOM,
        specificity_threshold=SPECIFICITY_THRESHOLD,
        seed=int(seed),
        taper=TAPER,
        noise_std_fraction=NOISE_STD_FRACTION,
        noise_repeats=NOISE_REPEATS,
        delay_fraction=DELAY_FRACTION,
        selector=SELECTOR,
        max_changed_fraction=MAX_CHANGED_FRACTION,
        max_intervals=MAX_INTERVALS,
        beam_width=BEAM_WIDTH,
        min_mask_fraction=MIN_MASK_FRACTION,
        candidate_selection=CANDIDATE_SELECTION,
    )
    cfg.validate()
    return cfg


def make_model(windows: np.ndarray, y: np.ndarray):
    model = SklearnWindowAdapter(
        LogisticRegression(C=1.0, max_iter=500, random_state=0),
        scale=True,
    ).fit(windows, y)
    classes = sorted(int(v) for v in np.asarray(model.classes_).tolist())
    if classes != [0, 1]:
        raise RuntimeError(f"model classes must be exactly {{0,1}}: {classes}")
    return model


def load_train_bundle():
    ds_path = ARTIFACT_DIR / "apnea_train_dataset.npz"
    split_path = ARTIFACT_DIR / "apnea_train_split.json"
    meta_path = ARTIFACT_DIR / "apnea_train_dataset_meta.json"
    if not ds_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(
            "TRAIN dataset cache/split missing; run extract_apnea.py first"
        )
    arrays = np.load(ds_path)
    ds = {
        "windows": np.asarray(arrays["windows"], dtype=np.float64),
        "y": np.asarray(arrays["y"], dtype=np.int64),
        "record_ids": np.asarray(arrays["record_ids"]),
        "minutes": np.asarray(arrays["minutes"], dtype=np.int64),
    }
    split = json.loads(split_path.read_text())
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if ds["windows"].ndim != 3 or ds["windows"].shape[1:] != (T, 1):
        raise ValueError(f"unexpected TRAIN window shape {ds['windows'].shape}")
    if not np.isfinite(ds["windows"]).all():
        raise ValueError("TRAIN windows contain non-finite values")
    if set(int(v) for v in np.unique(ds["y"])) != {0, 1}:
        raise ValueError("TRAIN classes not exactly {0,1}")
    if split.get("split_config_hash") != split_config_hash():
        raise ValueError("TRAIN split config hash mismatch")
    fit = set(split["fit_idx"])
    donor = set(split["donor_idx"])
    va = set(split["val_idx"])
    if fit & donor or fit & va or donor & va:
        raise AssertionError("fit/donor/val index overlap")
    if len(fit | donor | va) != len(ds["y"]):
        raise AssertionError("split does not partition TRAIN dataset")
    # Record-disjoint role assertions (§2.3).
    rec = ds["record_ids"].astype(str)
    if set(rec[split["fit_idx"]]) - set(FIT_RECORDS):
        raise AssertionError("fit windows include non-fit records")
    if set(rec[split["donor_idx"]]) - set(DONOR_RECORDS):
        raise AssertionError("donor windows include non-donor records")
    if set(rec[split["val_idx"]]) - set(VAL_RECORDS):
        raise AssertionError("val windows include non-val records")
    if meta:
        if meta.get("official_test_arrays_read") is not False:
            raise ValueError("TRAIN dataset metadata is not TRAIN-only")
        if list(meta.get("train_records", [])) != list(TRAIN_RECORDS):
            raise ValueError("TRAIN record list mismatch")
    return ds, split, meta


def gate_blind_target(probs: np.ndarray) -> tuple[int, int]:
    """§4.2 binary target rule: pred=argmax; target=1-pred (pre-edit only)."""
    p = np.asarray(probs, dtype=float)
    if p.ndim != 1 or len(p) != 2:
        raise ValueError("binary task requires exactly two probabilities")
    pred = int(np.argmax(p))
    target = 1 - pred
    if target == pred:  # pragma: no cover - impossible for binary
        raise ValueError("target must differ from predicted class")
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
    target_mean = (
        float(bank_dist[target_ids].mean()) if len(target_ids) else None
    )
    work_ids = [int(v) for v in (card.working_donor_indices or [])]
    if work_ids:
        work_mean = float(bank_dist[work_ids].mean())
        f3 = float(work_mean / target_mean) if target_mean else None
        f4 = float(
            np.asarray(ex.train_prob[work_ids, target], dtype=float).mean()
        )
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
    record_id: str | None,
    minute: int | None,
) -> dict[str, Any]:
    t0 = time.time()
    ex.config.seed = int(CASE_SEED_BASE + case_index)
    probs = ex._probs(x[None])[0]
    pred, target = gate_blind_target(probs)
    card = ex.explain(x, target=target, source_id=int(source_id))
    summary = card_summary(card)
    feats = pre_edit_features(card, ex, x)
    return {
        "case_index": int(case_index),
        "source_id": int(source_id),
        "true_class": None if true_class is None else int(true_class),
        "record_id": None if record_id is None else str(record_id),
        "minute": None if minute is None else int(minute),
        "predicted_class": int(pred),
        "target_class": int(target),
        "seconds": float(time.time() - t0),
        "features": feats,
        "card": summary,
    }


def _verify_explainer_binary(ex: BeaconExplainer) -> None:
    classes = sorted(int(v) for v in np.asarray(ex.classes).tolist())
    if classes != [0, 1]:
        raise RuntimeError(f"explainer classes must be {{0,1}}: {classes}")


def _preflight_conditions(
    meta: dict[str, Any], split: dict[str, Any], cache_dir: Path
) -> dict[str, Any]:
    """Verify §2.5 TRAIN preflight: files, parse, counts, arm classes."""
    violations: list[str] = []
    if not Path(cache_dir).exists():
        violations.append(f"TRAIN cache dir missing: {cache_dir}")
    else:
        try:
            assert_no_forbidden_files(cache_dir)
        except ApneaAccessError as exc:
            violations.append(str(exc))
        for rid in TRAIN_RECORDS:
            for sfx in (".hea", ".dat", ".apn"):
                if not (Path(cache_dir) / f"{rid}{sfx}").is_file():
                    violations.append(f"missing file {rid}{sfx}")
    per = {r["record_id"]: r for r in meta.get("per_record", [])}
    if set(per) != set(TRAIN_RECORDS):
        violations.append(
            f"per_record ids != TRAIN list: {sorted(set(per) ^ set(TRAIN_RECORDS))}"
        )
    for rid, r in per.items():
        if int(r.get("n_minutes", 0)) <= 0:
            violations.append(f"{rid}: zero minutes")
        if not bool(r.get("raw_finite", False)):
            violations.append(f"{rid}: non-finite raw signal")
        if int(r.get("fs", 0)) != 100:
            violations.append(f"{rid}: fs != 100")
    for arm in ("fit", "donor", "val"):
        avail = meta.get("available_by_arm", {}).get(arm, {})
        if not (int(avail.get("N", 0)) > 0 and int(avail.get("A", 0)) > 0):
            violations.append(f"arm {arm}: missing class in available minutes {avail}")
        cc = split.get("class_counts", {}).get(arm, {})
        if not (int(cc.get("N", 0)) > 0 and int(cc.get("A", 0)) > 0):
            violations.append(f"arm {arm}: missing class in samples {cc}")
    return {"passed": not violations, "violations": violations}


def train_preflight(
    sample_n: int = 8,
    *,
    fit_policy: bool = False,
    sample_stratified: bool = False,
) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    ds, split, meta = load_train_bundle()
    windows, y = ds["windows"], ds["y"]
    cond = _preflight_conditions(meta, split, CACHE_DIR)
    if not cond["passed"]:
        return {
            "status": "protocol_preflight_aborted",
            "official_test_arrays_read": False,
            "violations": cond["violations"],
            "protocol_path": str(PROTOCOL_PATH),
            "protocol_sha256": _sha(PROTOCOL_PATH),
            "runner_sha256": _sha(Path(__file__)),
            "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
            "started_utc": started,
        }
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    va_idx = np.asarray(split["val_idx"], dtype=int)
    assert not (set(fit_idx.tolist()) & set(donor_idx.tolist()))
    assert not (set(fit_idx.tolist()) & set(va_idx.tolist()))
    assert not (set(donor_idx.tolist()) & set(va_idx.tolist()))
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_explainer_binary(ex)
    # Donor isolation assertions (values, labels, sizes, no fit/val leak).
    if ex.X_train.shape[0] != len(donor_idx):
        raise AssertionError("donor bank size mismatch")
    if not np.array_equal(ex.X_train, windows[donor_idx]):
        raise AssertionError("donor bank windows mismatch donor_idx")
    if not np.array_equal(ex.y_idx, y[donor_idx]):
        raise AssertionError("donor bank labels mismatch donor_idx")
    if np.any(np.isin(donor_idx, fit_idx)) or np.any(
        np.isin(donor_idx, va_idx)
    ):
        raise AssertionError("donor bank overlaps fit/val")

    def _acc(ids):
        p = np.argmax(model.predict_proba(windows[ids]), axis=1)
        return float(np.mean(p == y[ids])) if len(ids) else None

    val_accuracy = _acc(va_idx)
    donor_accuracy = _acc(donor_idx)
    fit_accuracy = _acc(fit_idx)

    if sample_stratified:
        per = max(1, int(sample_n) // 2)
        picked: list[int] = []
        for c in (0, 1):
            ids_c = [int(i) for i in va_idx.tolist() if int(y[int(i)]) == c]
            picked.extend(ids_c[:per])
        for idx in va_idx.tolist():
            if len(picked) >= int(sample_n):
                break
            if int(idx) not in picked:
                picked.append(int(idx))
        sample_ids = np.asarray(picked[: int(sample_n)], dtype=int)
    else:
        sample_ids = va_idx[: int(sample_n)]
    rows = []
    for ci, idx in enumerate(sample_ids.tolist()):
        rows.append(_run_one_case(
            ex, windows[idx], case_index=ci, source_id=ci,
            true_class=int(y[idx]),
            record_id=str(ds["record_ids"][idx]),
            minute=int(ds["minutes"][idx]),
        ))

    cards = [r["card"] for r in rows]
    issued = sum(1 for c in cards if c["issued"])
    l3 = sum(1 for c in cards if c["L3plus"])
    l4 = sum(1 for c in cards if c["L4plus"])
    l5 = sum(1 for c in cards if c["L5plus"])
    failure_counts = Counter(c["failure_reason"] for c in cards)
    # Positive-control diagnostic: random same-length interval flip rate
    # should be near specificity_threshold=0.10 (reported, never tuned).
    rf = [
        float(c["specificity"].get("random_flip_rate_interval"))
        for c in cards
        if c["issued"] and c["specificity"].get(
            "random_flip_rate_interval"
        ) is not None
    ]
    policy_meta = None
    if fit_policy:
        policy_meta = fit_policy_on_train_va(
            windows, y, split, ds["record_ids"], ds["minutes"],
            out_path=POLICY_ARTIFACT,
        )
    result = {
        "status": "preflight_completed",
        "diagnostic_only": False,
        "official_test_arrays_read": False,
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": _sha(PROTOCOL_PATH),
        "runner_sha256": _sha(Path(__file__)),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "wfdb_version": meta.get("wfdb_version"),
        "dataset_npz_sha256": _sha(ARTIFACT_DIR / "apnea_train_dataset.npz"),
        "split_json_sha256": _sha(ARTIFACT_DIR / "apnea_train_split.json"),
        "split_config_hash": split_config_hash(),
        "preflight_conditions": cond,
        "train_records": list(TRAIN_RECORDS),
        "fit_records": list(FIT_RECORDS),
        "donor_records": list(DONOR_RECORDS),
        "val_records": list(VAL_RECORDS),
        "split_counts": split["counts"],
        "split_class_counts": split["class_counts"],
        "selected_by_arm": meta.get("selected_by_arm"),
        "available_by_arm": meta.get("available_by_arm"),
        "eligible_by_class_total": meta.get("eligible_by_class_total"),
        "file_presence_verified": True,
        "per_record_summary": [
            {
                "record_id": r["record_id"],
                "n_minutes": r["n_minutes"],
                "n_annotations": r["n_annotations"],
                "eligible_N": r["eligible_N"],
                "eligible_A": r["eligible_A"],
                "dropped": r["preprocess_stats"]["dropped"],
            }
            for r in meta.get("per_record", [])
        ],
        "model_name": MODEL_NAME,
        "model_classes": [int(v) for v in model.classes_.tolist()],
        "fit_windows_only": len(fit_idx),
        "donor_windows_only": len(donor_idx),
        "val_windows_only": len(va_idx),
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
        "positive_control_random_flip_rate_mean": (
            float(np.mean(rf)) if rf else None
        ),
        "positive_control_random_flip_rate_n": len(rf),
        "cards": rows,
        "policy_fit_run": bool(fit_policy),
        "policy_fit_meta": policy_meta,
        "case_seed_base": CASE_SEED_BASE,
        "seconds": float(time.time() - t0),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


# ---------------------------------------------------------------------------
# TRAIN-fitted gate-blind selective policy (§5)
# ---------------------------------------------------------------------------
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
    minutes: np.ndarray,
    *,
    out_path: Path = POLICY_ARTIFACT,
    fit_result_path: Path = POLICY_FIT_RESULT,
) -> dict[str, Any]:
    """Run exact frozen card pipeline on the val sample and fit §5 policy."""
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    va_idx = np.asarray(split["val_idx"], dtype=int)
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_explainer_binary(ex)
    # The val arm was sampled <=100/class with rng 2026122605+class in
    # extract_apnea.py; it is ordered class 0 then class 1 by (record, minute).
    sampled = [int(i) for i in va_idx.tolist()]
    rows = []
    for ci, idx in enumerate(sampled):
        rows.append(_run_one_case(
            ex, windows[idx], case_index=ci, source_id=ci,
            true_class=int(y[idx]),
            record_id=str(record_ids[idx]),
            minute=int(minutes[idx]),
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
        "dataset_npz_sha256": _sha(ARTIFACT_DIR / "apnea_train_dataset.npz"),
        "split_json_sha256": _sha(ARTIFACT_DIR / "apnea_train_split.json"),
        "wfdb_version": __import__("wfdb").__version__,
        "features_order": list(POLICY_FEATURES),
        "feature_definitions": {
            "p_target_before": (
                "pre-edit model probability of chosen non-top1 target"
            ),
            "margin_top1_top2_before": (
                "pre-edit top1 minus top2 probability margin"
            ),
            "dist_work_ratio_target_pool": (
                "mean squared distance of working donors to x divided by "
                "mean squared distance of all target-class donor-bank "
                "windows to x"
            ),
            "donor_p_target_work_mean": (
                "mean pre-edit model probability of target on working donors"
            ),
        },
        "fallback_features": list(FALLBACK_FEATURES),
        "fallback_signs": [1, 1, 1],
        "n_sampled": len(rows),
        "n_finite_rows": len(finite_rows),
        "n_positives": pos,
        "n_negatives": neg,
        "reference_sorted_values": refs,
        "policy_va_sample_seed_base": POLICY_VA_SAMPLE_SEED_BASE,
        "policy_va_cap_per_class": POLICY_VA_CAP_PER_CLASS,
        "case_seed_base": CASE_SEED_BASE,
        "min_mask_fraction": MIN_MASK_FRACTION,
        "selector": SELECTOR,
        "candidate_selection": CANDIDATE_SELECTION,
        "lengths": list(LENGTHS),
        "mode": "logistic" if use_logistic else "fallback_rankavg",
        "split_config_hash": split_config_hash(),
    }
    if use_logistic:
        X = np.asarray(
            [[float(r["features"][k]) for k in POLICY_FEATURES]
             for r in finite_rows],
            dtype=float,
        )
        yy = np.asarray(
            [int(r["card"]["L3plus"]) for r in finite_rows], dtype=int
        )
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


def policy_score(
    feats: dict[str, Any], *, issued: bool, art: dict[str, Any]
) -> float:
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
        z = float(
            ((x - mean) / np.where(scale == 0, 1.0, scale)) @ coef
            + intercept
        )
        return float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z)))))
    return _rank_score(
        feats, issued=True, refs=art["reference_sorted_values"],
        features=FALLBACK_FEATURES, signs=art["fallback_signs"],
    )


# ---------------------------------------------------------------------------
# Guarded TEST mode (§2-§7); never called in TRAIN preflight
# ---------------------------------------------------------------------------
def guard_test_record(record_id: str | Path) -> str:
    """Return a TEST record id or reject hidden/unknown before file access."""
    from apnea_common import HIDDEN_RECORDS, parse_record_id

    rid = parse_record_id(record_id)
    if rid in HIDDEN_RECORDS or rid.startswith("x"):
        raise ApneaAccessError(f"BLOCKED hidden record {rid!r}")
    if rid not in TEST_RECORDS:
        raise ApneaAccessError(f"BLOCKED record {rid!r}: not in TEST list")
    return rid


def _guard_test_filename(filename: str) -> str:
    rid = guard_test_record(filename)
    if not filename.endswith((".hea", ".dat", ".apn")):
        raise ValueError(f"unexpected TEST file suffix: {filename}")
    return rid


def _load_test_minutes(cache_dir: Path = TEST_CACHE_DIR):
    """TEST loader; only callable after all freeze/guard checks pass."""
    import wfdb

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [
        f"{rid}{sfx}" for rid in TEST_RECORDS
        for sfx in (".hea", ".dat", ".apn")
    ]
    for fn in files:
        _guard_test_filename(fn)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        wfdb.dl_files(
            db="apnea-ecg", dl_dir=str(cache_dir), files=files,
            keep_subdirs=False,
        )
    eligible = {0: [], 1: []}
    for rid in TEST_RECORDS:
        guard_test_record(rid)
        p = cache_dir / rid
        header = wfdb.rdheader(str(p))
        if int(round(float(header.fs))) != 100:
            raise RuntimeError(f"TEST record {rid}: fs={header.fs} != 100")
        if int(header.n_sig) < 1:
            raise RuntimeError(f"TEST record {rid}: no signal channels")
        rec = wfdb.rdrecord(str(p), channels=[0], physical=True)
        raw = np.asarray(rec.p_signal, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 1:
            raise RuntimeError(f"TEST record {rid}: bad signal shape")
        n_minutes = int(header.sig_len // 6000)
        ann_samples, ann_symbols = read_apn(p)
        labels, _ = decode_minute_labels(
            ann_samples, ann_symbols, n_minutes
        )
        minutes, _ = preprocess_minutes(raw, n_minutes, labels)
        for it in minutes:
            it["record_id"] = rid
            eligible[int(it["y"])].append(it)
    return eligible


def _select_test_cases(eligible: dict[int, list[dict[str, Any]]]):
    avail = {
        "N": len(eligible[0]), "A": len(eligible[1]),
    }
    if any(len(eligible[c]) < 5 for c in (0, 1)):
        return None, avail, {}, (
            "TEST abort rule: fewer than 5 eligible minutes in a class"
        )
    selected_by_class = {}
    selected = []
    for c in (0, 1):
        chosen = sample_capped_class(
            eligible[c], c, cap=TEST_CAP_PER_CLASS,
            seed_base=TEST_SAMPLE_SEED_BASE,
        )
        selected_by_class["N" if c == 0 else "A"] = len(chosen)
        selected.extend(chosen)
    if any(v < 5 for v in selected_by_class.values()):
        return None, avail, selected_by_class, (
            "TEST abort rule: fewer than 5 selected TEST windows in a class"
        )
    if sum(1 for v in selected_by_class.values() if v > 0) < 2:
        return None, avail, selected_by_class, (
            "TEST abort rule: fewer than 2 classes selected"
        )
    # Deterministic case order: class 0 (N) then class 1 (A), each sorted by
    # (record, minute).
    selected = sorted(
        selected,
        key=lambda it: (
            int(it["y"]), str(it["record_id"]), int(it["minute"])
        ),
    )
    return selected, avail, selected_by_class, None


def _bootstrap_record_ci(
    record_ids: list[str], hits: list[int], *, seed: int = BOOTSTRAP_SEED,
    reps: int = 10000,
) -> dict[str, Any] | None:
    recs = sorted(set(str(r) for r in record_ids))
    if len(recs) < 2 or not hits:
        return None
    h = np.asarray(hits, dtype=float)
    r = np.asarray([str(v) for v in record_ids])
    by_rec = {rec: np.flatnonzero(r == rec) for rec in recs}
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=float)
    for i in range(reps):
        draw = rng.choice(len(recs), size=len(recs), replace=True)
        idx = np.concatenate([by_rec[recs[int(j)]] for j in draw])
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


def _icc_record(record_ids: list[str], hits: list[int]) -> dict[str, Any] | None:
    """One-way random-effects ICC(1) descriptive for within-record L3+."""
    recs = sorted(set(str(r) for r in record_ids))
    if len(recs) < 2 or len(hits) < 2:
        return None
    groups = []
    r = np.asarray([str(v) for v in record_ids])
    h = np.asarray(hits, dtype=float)
    for rec in recs:
        vals = h[r == rec]
        if len(vals) > 0:
            groups.append(vals)
    if len(groups) < 2:
        return None
    n_i = np.asarray([len(g) for g in groups], dtype=float)
    means = np.asarray([g.mean() for g in groups], dtype=float)
    grand = h.mean()
    k = len(groups)
    n_total = n_i.sum()
    msb = float(np.sum(n_i * (means - grand) ** 2) / (k - 1))
    ssw = sum(float(np.sum((g - g.mean()) ** 2)) for g in groups)
    dfw = n_total - k
    if dfw <= 0:
        return None
    msw = float(ssw / dfw)
    n0 = float(
        (n_total - np.sum(n_i ** 2) / n_total) / (k - 1)
    )
    denom = msb + (n0 - 1.0) * msw
    icc = (msb - msw) / denom if denom > 0 else None
    return {
        "icc1": float(icc) if icc is not None else None,
        "ms_between": msb,
        "ms_within": msw,
        "n_records": k,
        "n_cases": int(n_total),
    }


def _top_k_by_score(
    scores: list[float], issued: list[bool], k: int
) -> list[int]:
    eligible_idx = [i for i, ok in enumerate(issued) if ok]
    ordered = sorted(eligible_idx, key=lambda i: (-float(scores[i]), i))
    return ordered[:k]


def _burn_append(summary_line: str) -> None:
    """Append Apnea-ECG row to artifacts/burned_tests.md (TEST only)."""
    path = BURN_LOG
    existing = path.read_text() if path.is_file() else ""
    if "| Apnea-ECG |" in existing:
        raise RuntimeError("Apnea-ECG TEST already burned")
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
    """Abort before any TEST access unless frozen/locked/burn-ready."""
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError(f"protocol missing: {PROTOCOL_PATH}")
    text = PROTOCOL_PATH.read_text()
    if "Status: **FROZEN" not in text or "not frozen" in text.lower():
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
                "TEST ABORT: lock manifest protocol_path mismatch"
            )
    checks = {
        "protocol_sha256": protocol_sha,
        "runner_sha256": _sha(Path(__file__)),
        "explainer_sha256": _sha(ROOT / "beaconxai" / "explainer.py"),
        "dataset_npz_sha256": _sha(
            ARTIFACT_DIR / "apnea_train_dataset.npz"
        ),
        "split_json_sha256": _sha(ARTIFACT_DIR / "apnea_train_split.json"),
        "split_config_hash": split_config_hash(),
        "train_files_manifest_sha256": _sha(
            CACHE_DIR / "apnea_train_files_manifest.json"
        ),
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
        raise RuntimeError(
            "TEST ABORT: burn log artifacts/burned_tests.md missing"
        )
    if "| Apnea-ECG |" in BURN_LOG.read_text():
        raise RuntimeError("TEST ABORT: Apnea-ECG TEST already burned")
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
    """One-shot TEST mode.  Never executed in TRAIN preflight."""
    warnings.filterwarnings("ignore")
    guards = _test_mode_guards()  # aborts before any TEST access
    started = datetime.now(timezone.utc).isoformat()
    ds, split, meta = load_train_bundle()
    windows, y = ds["windows"], ds["y"]
    fit_idx = np.asarray(split["fit_idx"], dtype=int)
    donor_idx = np.asarray(split["donor_idx"], dtype=int)
    model = make_model(windows[fit_idx], y[fit_idx])
    ex = BeaconExplainer(
        model, windows[donor_idx], y[donor_idx], config=make_config()
    )
    _verify_explainer_binary(ex)
    _burn_append(
        f"| Apnea-ECG | 2026-12-25 | One-shot external TEST opened under "
        f"frozen protocol + authorized BURN_MANIFEST (run in progress; do not "
        f"reuse for tuning) | {PROTOCOL_PATH.name} | test_report.json | "
        f"**BURNED** — TEST opened |"
    )
    eligible = _load_test_minutes(TEST_CACHE_DIR)  # TEST opening
    selected, avail, selected_by_class, abort_reason = _select_test_cases(
        eligible
    )
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if abort_reason is not None:
        report = {
            "status": "protocol_aborted_after_opening_test",
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "hidden_records_read": False,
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
    rows = []
    for ci, item in enumerate(selected):
        x = np.asarray(item["window"], dtype=float)[:, None]
        rows.append(_run_one_case(
            ex, x, case_index=ci, source_id=ci,
            true_class=int(item["y"]), record_id=str(item["record_id"]),
            minute=int(item["minute"]),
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
    # Comparator arms (§5).
    fixed_scores = [
        policy_score(
            r["features"], issued=issued[i],
            art={
                "mode": "fallback_rankavg",
                "reference_sorted_values": policy["reference_sorted_values"],
                "fallback_signs": policy["fallback_signs"],
            },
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
    level_idx = sorted(
        issued_idx,
        key=lambda i: (-int(rows[i]["card"]["verification_level"]), i),
    )[:k]
    all_issued = issued_idx
    fail_counts = Counter(
        r["card"]["failure_reason"] for r in rows
    )
    mask_lengths = [
        int(b) - int(a)
        for r in rows for a, b in (r["card"]["intervals"] or [])
    ]
    gate_pass = {
        g: int(sum(
            1 for r in rows if r["card"].get("gates", {}).get(g) is True
        ))
        for g in (
            "transport_pass", "specificity_calibrated", "minimal",
            "seam_pass", "noise_stable", "delay_pass_unchanged",
        )
    }
    decision = (
        "PASS" if c1 and c2 else (
            "PARTIAL_CRITERION_1_ONLY" if c1 else "FAIL"
        )
    )
    report = {
        "status": "completed_test",
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "hidden_records_read": False,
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
                "issued": len(all_issued),
                "hits": sum(1 for i in all_issued if l3[i]),
                "precision": (
                    sum(1 for i in all_issued if l3[i]) / len(all_issued)
                    if all_issued else None
                ),
            },
            "oracle_top25_level": {
                "selected": len(level_idx),
                "hits": sum(1 for i in level_idx if l3[i]),
                "precision": (
                    sum(1 for i in level_idx if l3[i]) / len(level_idx)
                    if level_idx else None
                ),
            },
        },
        "record_clustered_bootstrap": {
            "L3plus_rate": _bootstrap_record_ci(
                [str(r["record_id"]) for r in rows], [int(v) for v in l3]
            ),
            "selected_precision": _bootstrap_record_ci(
                [str(rows[i]["record_id"]) for i in sel_idx],
                [int(l3[i]) for i in sel_idx],
            ),
        },
        "design_effect_icc": _icc_record(
            [str(r["record_id"]) for r in rows], [int(v) for v in l3]
        ),
        "failure_reason_counts": dict(sorted(fail_counts.items())),
        "gate_pass_counts": gate_pass,
        "mask_length_distribution": {
            "min": int(min(mask_lengths)) if mask_lengths else None,
            "max": int(max(mask_lengths)) if mask_lengths else None,
            "count": len(mask_lengths),
            "n_below_150": int(sum(1 for v in mask_lengths if v < 150)),
        },
        "loocv_sensitivity_criterion2": None,
        "rows": rows,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Leave-one-record-out sensitivity of criterion 2 (descriptive).
    recs = sorted(set(str(r["record_id"]) for r in rows))
    loo = []
    for rec in recs:
        keep = [i for i in range(n) if str(rows[i]["record_id"]) != rec]
        if not keep:
            continue
        sub_issued = [issued[i] for i in keep]
        sub_scores = [scores[i] for i in keep]
        sub_l3 = [l3[i] for i in keep]
        kk = int(math.ceil(0.25 * len(keep)))
        idx = _top_k_by_score(sub_scores, sub_issued, kk)
        hits = sum(1 for j in idx if sub_l3[j])
        loo.append({
            "left_out_record": rec,
            "n": len(keep),
            "selected": len(idx),
            "hits": hits,
            "precision": hits / len(idx) if idx else None,
        })
    report["loocv_sensitivity_criterion2"] = loo
    out_path = ARTIFACT_DIR / "test_report.json"
    out_path.write_text(json.dumps(_json_clean(report), indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode", choices=("train-preflight", "test"), required=True
    )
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
        "--confirm-burn-apnea-test", action="store_true",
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
            "issued": result.get("issued"),
            "L3plus": result.get("L3plus"),
            "L4plus": result.get("L4plus"),
            "L5plus": result.get("L5plus"),
            "failure_reason_counts": result.get("failure_reason_counts"),
            "policy_fit_run": result.get("policy_fit_run"),
            "policy_fit_meta": result.get("policy_fit_meta"),
            "seconds": result.get("seconds"),
            "result_path": str(PREFLIGHT_RESULT),
        }
        print(json.dumps(summary, indent=2))
        return
    if not args.confirm_burn_apnea_test:
        raise SystemExit(
            "--mode test requires --confirm-burn-apnea-test"
        )
    report = run_test()
    print(json.dumps({
        "status": report.get("status"),
        "decision": report.get("decision"),
        "cards_evaluated": report.get("cards_evaluated", report.get("n")),
    }, indent=2))


if __name__ == "__main__":
    main()
