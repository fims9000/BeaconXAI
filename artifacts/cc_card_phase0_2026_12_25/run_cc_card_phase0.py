#!/usr/bin/env python3
"""CC-CARD Phase 0 (TRAIN-only, record-disjoint MIT-BIH DS1 N vs V).

Hard rules enforced here:
  * only MIT-BIH DS1 records cached at /tmp/opencode/mitdb_ds1 are read;
  * no DS2/TEST file or array is opened (ds2 ids are rejected by guard);
  * no aeon import, no network;
  * protocol.md SHA-256 is checked against protocol.sha256 before scoring.

Protocol: artifacts/cc_card_phase0_2026_12_25/protocol.md
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402
from proposal_explainer import ProposalBeaconExplainer  # noqa: E402

CACHE_DIR = Path("/tmp/opencode/mitdb_ds1")
FROZEN_DS1_NPZ = (
    ROOT / "artifacts" / "external_mitbih_2026_12_25" / "ds1_dataset.npz"
)
PROTOCOL_PATH = HERE / "protocol.md"
PROTOCOL_SHA_PATH = HERE / "protocol.sha256"

DS1_RECORDS = (
    101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
    201, 203, 205, 207, 208, 209, 215, 220, 223, 230,
)
DS2_RECORDS = (
    100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
    213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
)
FIT_RECORDS = (101, 109, 112, 115, 116, 122, 124, 208, 220, 223)
DONOR_RECORDS = (106, 118, 203, 207, 209)
VAL_RECORDS = (108, 114, 119, 201, 205, 215, 230)

SAMPLING_SEED_BASE = 2026122601
CASE_SEED_BASE = 2026122606
BOOTSTRAP_SEED = 2026122608
BOOTSTRAP_REPS = 10000

T = 260
HALF_WINDOW = 130
SAMPLING_RATE = 360
LEAD = "MLII"
AAMI_MAP = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
}
BINARY_CLASS = {0: 0, 2: 1}  # AAMI N -> 0, V -> 1 (S/F dropped)

CAPS = {
    "fit": {0: 60, 1: 150},
    "donor": {0: 100, 1: 100},
    "val": {0: 20, 1: 20},
}
ARM_CODE = {"fit": 1, "donor": 2, "val": 3}

LENGTHS_BASE = (5, 7, 9, 12, 13, 16, 20, 21, 24, 29, 42, 57, 78)
PROPOSAL_FRACS = (0.05, 0.10, 0.15, 0.20, 0.30)
PROPOSAL_LENGTH_GRID = tuple(
    max(3, int(round(f * T))) for f in PROPOSAL_FRACS
)  # (13, 26, 39, 52, 78)
K_PROPOSAL = 20
NMS_OVERLAP_FRAC = 0.50
D_EPS = 1e-8

PASS_TRANSPORT_PP = 0.15
PASS_L3_PP = 0.10
ACC_GATE = 0.70
COVERAGE_RETENTION_MIN = 0.50


def sha256_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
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
        return clean_json(obj.tolist())
    return obj


def guard_cache_dir(cache_dir: Path = CACHE_DIR) -> None:
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"DS1 cache missing: {cache_dir}")
    found: set[int] = set()
    for p in cache_dir.iterdir():
        m = re.match(r"^(\d{3})", p.name)
        if m is None:
            continue
        rid = int(m.group(1))
        if rid in DS2_RECORDS:
            raise PermissionError(f"BLOCKED DS2 file in cache: {p}")
        if rid not in DS1_RECORDS:
            raise PermissionError(f"BLOCKED non-DS1 record file: {p}")
        found.add(rid)
    if found != set(DS1_RECORDS):
        raise RuntimeError(
            f"DS1 cache record set mismatch: missing={set(DS1_RECORDS)-found}, "
            f"extra={found-set(DS1_RECORDS)}"
        )
    for rid in DS1_RECORDS:
        for suf in ("hea", "dat", "atr"):
            if not (cache_dir / f"{rid}.{suf}").is_file():
                raise FileNotFoundError(f"missing {rid}.{suf}")


def zscore_window(window: np.ndarray) -> np.ndarray:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != T:
        raise ValueError(f"window must be 1-D length {T}")
    if not np.isfinite(arr).all():
        raise ValueError("window contains non-finite values")
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    return (arr - mean) / max(std, 1e-8)


def load_ds1_nv_beats(cache_dir: Path = CACHE_DIR):
    """Extract all eligible N and V beats from cached DS1 with frozen preprocessing."""
    import wfdb

    guard_cache_dir(cache_dir)
    beats_by_record: dict[int, dict[int, list[dict[str, Any]]]] = {}
    per_record_meta: list[dict[str, Any]] = []
    for rid in DS1_RECORDS:
        p = cache_dir / str(rid)
        header = wfdb.rdheader(str(p))
        sig_names = [str(v) for v in header.sig_name]
        if LEAD not in sig_names:
            raise RuntimeError(f"DS1 record {rid}: MLII not in header {sig_names}")
        ch = int(sig_names.index(LEAD))
        if int(round(float(header.fs))) != SAMPLING_RATE:
            raise RuntimeError(f"DS1 record {rid}: fs={header.fs}")
        rec = wfdb.rdrecord(str(p), channels=[ch], physical=True)
        sig = np.asarray(rec.p_signal, dtype=np.float64)
        if sig.ndim != 2 or sig.shape[1] != 1:
            raise RuntimeError(f"DS1 record {rid}: signal shape {sig.shape}")
        sig1 = sig[:, 0]
        ann = wfdb.rdann(str(p), "atr")
        peaks = np.asarray(ann.sample, dtype=int)
        symbols = list(ann.symbol)
        if len(peaks) != len(symbols):
            raise RuntimeError(f"DS1 record {rid}: peaks/symbols mismatch")
        n = len(sig1)
        by_cls: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
        n_drop = {0: 0, 1: 0}
        for r, sym in zip(peaks.tolist(), symbols):
            aami = AAMI_MAP.get(str(sym))
            if aami is None or aami not in BINARY_CLASS:
                continue
            y_bin = BINARY_CLASS[aami]
            r = int(r)
            if r - HALF_WINDOW < 0 or r + HALF_WINDOW > n:
                continue
            w = sig1[r - HALF_WINDOW: r + HALF_WINDOW]
            if len(w) != T:
                continue
            by_cls[y_bin].append({
                "window": zscore_window(w),
                "y": int(y_bin),
                "orig_aami": int(aami),
                "record_id": int(rid),
                "peak_sample": r,
            })
        for c in (0, 1):
            by_cls[c].sort(key=lambda b: b["peak_sample"])
            n_drop[c] = len(by_cls[c])
        beats_by_record[rid] = by_cls
        per_record_meta.append({
            "record": int(rid),
            "header_sig_names": sig_names,
            "mlii_channel_index": ch,
            "eligible_N": len(by_cls[0]),
            "eligible_V": len(by_cls[1]),
        })
    return beats_by_record, per_record_meta


def sample_arm(
    records: tuple[int, ...],
    arm: str,
    beats_by_record: dict[int, dict[int, list[dict[str, Any]]]],
):
    rows: list[dict[str, Any]] = []
    arm_meta: dict[str, Any] = {"records": list(records), "per_record": {}}
    for rid in sorted(records):
        rec_meta = {"N_available": len(beats_by_record[rid][0]),
                    "V_available": len(beats_by_record[rid][1])}
        for cls in (0, 1):
            cands = beats_by_record[rid][cls]
            cap = int(CAPS[arm][cls])
            take = min(cap, len(cands))
            rec_meta[f"{'N' if cls == 0 else 'V'}_selected"] = int(take)
            if take == 0:
                continue
            seed = (
                SAMPLING_SEED_BASE
                + 1_000_000 * ARM_CODE[arm]
                + 100 * int(rid)
                + int(cls)
            )
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(len(cands), size=take, replace=False))
            for j in idx:
                rows.append(cands[int(j)])
        arm_meta["per_record"][str(rid)] = rec_meta
    rows.sort(key=lambda b: (b["record_id"], b["peak_sample"], b["y"]))
    if not rows:
        raise RuntimeError(f"empty arm {arm}")
    windows = np.stack([b["window"] for b in rows], axis=0)[:, :, None]
    y = np.asarray([b["y"] for b in rows], dtype=np.int64)
    record_ids = np.asarray([b["record_id"] for b in rows], dtype=np.int64)
    peak_samples = np.asarray([b["peak_sample"] for b in rows], dtype=np.int64)
    arm_meta["n"] = int(len(rows))
    arm_meta["class_counts"] = {
        "N": int(np.sum(y == 0)), "V": int(np.sum(y == 1))
    }
    arm_meta["record_counts"] = {
        str(int(r)): int(np.sum(record_ids == r))
        for r in sorted(set(record_ids.tolist()))
    }
    return {
        "windows": windows.astype(np.float64),
        "y": y,
        "record_ids": record_ids,
        "peak_samples": peak_samples,
        "rows": rows,
        "meta": arm_meta,
    }


def verify_preprocessing_against_frozen(beats_by_record) -> dict[str, Any]:
    if not FROZEN_DS1_NPZ.is_file():
        return {"checked": False, "reason": "frozen npz missing"}
    arr = np.load(FROZEN_DS1_NPZ)
    w = arr["windows"]
    y = arr["y"]
    rec = arr["record_ids"]
    peak = arr["peak_samples"]
    lookup = {}
    for rid in DS1_RECORDS:
        for cls in (0, 1):
            for b in beats_by_record[rid][cls]:
                lookup[(int(rid), int(b["peak_sample"]))] = b["window"]
    matched = 0
    max_abs_diff = 0.0
    for i in range(len(y)):
        if int(y[i]) not in (0, 2):
            continue
        key = (int(rec[i]), int(peak[i]))
        ww = lookup.get(key)
        if ww is None:
            continue
        diff = float(np.max(np.abs(ww - w[i, :, 0])))
        max_abs_diff = max(max_abs_diff, diff)
        matched += 1
    if matched < 100:
        raise RuntimeError(f"too few matched frozen windows: {matched}")
    if max_abs_diff > 1e-6:
        raise RuntimeError(
            f"preprocessing mismatch vs frozen npz: max_abs_diff={max_abs_diff}"
        )
    return {
        "checked": True,
        "n_matched_windows": int(matched),
        "max_abs_diff": float(max_abs_diff),
    }


def interval_D(X: np.ndarray, y: np.ndarray, a: int, b: int,
               eps: float = D_EPS) -> float | None:
    a, b = int(a), int(b)
    if a < 0 or b > X.shape[1] or b - a < 2:
        return None
    seg = X[:, a:b]
    stats = []
    for c in (0, 1):
        vals = seg[y == c]
        if vals.size == 0:
            return None
        mu = float(vals.mean())
        var = float(vals.var(ddof=0))
        stats.append((mu, var))
    return float(
        abs(stats[1][0] - stats[0][0])
        / math.sqrt(stats[0][1] + stats[1][1] + eps)
    )


def compute_D_grid(
    X: np.ndarray,
    y: np.ndarray,
    lengths: tuple[int, ...] = PROPOSAL_LENGTH_GRID,
    eps: float = D_EPS,
) -> list[dict[str, Any]]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    n_w, n_t = X.shape
    cs = np.concatenate(
        [np.zeros((n_w, 1)), np.cumsum(X, axis=1)], axis=1
    )
    cs2 = np.concatenate(
        [np.zeros((n_w, 1)), np.cumsum(X * X, axis=1)], axis=1
    )
    masks = [(y == c) for c in (0, 1)]
    if not all(m.any() for m in masks):
        raise RuntimeError("fit arm missing a class for D(a,L)")
    out: list[dict[str, Any]] = []
    for L in lengths:
        L = int(L)
        for a in range(0, n_t - L + 1):
            b = a + L
            isum = cs[:, b] - cs[:, a]
            isq = cs2[:, b] - cs2[:, a]
            stats = []
            for m in masks:
                denom = float(np.sum(m) * L)
                mu = float(np.sum(isum[m]) / denom)
                var = float(np.sum(isq[m]) / denom - mu * mu)
                stats.append((mu, max(var, 0.0)))
            d = abs(stats[1][0] - stats[0][0]) / math.sqrt(
                stats[0][1] + stats[1][1] + eps
            )
            out.append({"a": int(a), "b": int(b), "L": L, "D": float(d)})
    out.sort(key=lambda r: (-r["D"], r["L"], r["a"]))
    return out


def select_nms(
    candidates: list[dict[str, Any]],
    k: int = K_PROPOSAL,
    overlap_frac: float = NMS_OVERLAP_FRAC,
) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    for cand in candidates:
        a, b = int(cand["a"]), int(cand["b"])
        L = b - a
        ok = True
        for prev in accepted:
            pa, pb = int(prev["a"]), int(prev["b"])
            pL = pb - pa
            inter = max(0, min(b, pb) - max(a, pa))
            if inter > overlap_frac * min(L, pL):
                ok = False
                break
        if ok:
            accepted.append(cand)
            if len(accepted) >= int(k):
                break
    return accepted


def gate_blind_target(probs: np.ndarray) -> tuple[int, int]:
    p = np.asarray(probs, dtype=float)
    pred = int(np.argmax(p))
    mask = np.ones(len(p), dtype=bool)
    mask[pred] = False
    target = int(np.argmax(np.where(mask, p, -np.inf)))
    return pred, target


def make_config() -> BeaconConfig:
    cfg = BeaconConfig(
        lengths=LENGTHS_BASE,
        budget=25,
        n_random=100,
        specificity_threshold=0.10,
        seed=CASE_SEED_BASE,
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=5,
        delay_fraction=0.10,
        selector="first_fit",
        max_changed_fraction=0.35,
        max_intervals=1,
        beam_width=15,
        min_mask_fraction=0.0,
        candidate_selection="gate_blind_length",
    )
    cfg.validate()
    return cfg


def card_to_row(
    card,
    *,
    ci: int,
    record_id: int,
    true_class: int,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    seconds: float,
) -> dict[str, Any]:
    gates = dict(card.gates or {})
    l3 = bool(
        card.issued
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    intervals = [[int(a), int(b)] for a, b in (card.intervals or [])]
    if len(intervals) == 1:
        a, b = intervals[0]
        d_sel = interval_D(X_fit, y_fit, a, b)
        mask_len = int(b - a)
    else:
        d_sel = None
        mask_len = int(sum(b - a for a, b in intervals)) if intervals else 0
    return {
        "case_index": int(ci),
        "record_id": int(record_id),
        "true_class": int(true_class),
        "predicted_class": int(card.predicted_class),
        "target_class": int(card.target_class),
        "issued": bool(card.issued),
        "intervals": intervals,
        "mask_len": mask_len,
        "D_selected": d_sel,
        "verification_level": int(card.verification_level),
        "L3plus": l3,
        "L4plus": bool(card.strong_except_delay),
        "L5plus": bool(card.strong_with_delay),
        "failure_reason": str(card.failure_reason),
        "gates": gates,
        "working_confidence": card.working_confidence,
        "target_probability_before": card.target_probability_before,
        "target_probability_after": card.target_probability_after,
        "working_donor_indices": list(card.working_donor_indices or []),
        "heldout_donor_indices": list(card.heldout_donor_indices or []),
        "specificity": dict(card.specificity or {}),
        "audit": dict(card.audit or {}),
        "counts": dict(card.counts or {}),
        "seconds": float(seconds),
    }


def run_arm(
    model,
    donor_windows: np.ndarray,
    donor_y: np.ndarray,
    fit_windows: np.ndarray,
    fit_y: np.ndarray,
    val: dict[str, Any],
    config: BeaconConfig,
    *,
    proposal_intervals: tuple[tuple[int, int], ...] | None = None,
) -> list[dict[str, Any]]:
    if proposal_intervals is None:
        ex = BeaconExplainer(model, donor_windows, donor_y, config=config)
    else:
        ex = ProposalBeaconExplainer(
            model, donor_windows, donor_y, config=config,
            proposal_intervals=proposal_intervals,
        )
    rows: list[dict[str, Any]] = []
    n_val = len(val["y"])
    for ci in range(n_val):
        ex.config.seed = int(CASE_SEED_BASE + ci)
        x = val["windows"][ci]
        probs = ex._probs(x[None])[0]
        pred, target = gate_blind_target(probs)
        t0 = time.time()
        card = ex.explain(x, target=target, source_id=ci)
        seconds = time.time() - t0
        row = card_to_row(
            card,
            ci=ci,
            record_id=int(val["record_ids"][ci]),
            true_class=int(val["y"][ci]),
            X_fit=fit_windows[:, :, 0],
            y_fit=fit_y,
            seconds=seconds,
        )
        row["predicted_from_rule"] = int(pred)
        row["target_from_rule"] = int(target)
        rows.append(row)
    return rows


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


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    issued = [r for r in rows if r["issued"]]
    n_issued = len(issued)
    n_issued_transport = sum(
        1 for r in issued if r["gates"].get("transport_pass", False)
    )
    n_issued_spec = sum(
        1 for r in issued if r["gates"].get("specificity_calibrated", False)
    )
    n_l3 = sum(1 for r in rows if r["L3plus"])
    n_l4 = sum(1 for r in rows if r["L4plus"])
    n_l5 = sum(1 for r in rows if r["L5plus"])
    lengths = [r["mask_len"] for r in issued if r["mask_len"] > 0]
    failures = Counter(r["failure_reason"] for r in rows)
    per_record: dict[str, Any] = {}
    for rid in sorted(set(r["record_id"] for r in rows)):
        sub = [r for r in rows if r["record_id"] == rid]
        sub_iss = [r for r in sub if r["issued"]]
        sub_tr = sum(
            1 for r in sub_iss if r["gates"].get("transport_pass", False)
        )
        sub_l3 = sum(1 for r in sub if r["L3plus"])
        per_record[str(rid)] = {
            "n": len(sub),
            "issued": len(sub_iss),
            "issued_transport": int(sub_tr),
            "transport_among_issued": (
                float(sub_tr / len(sub_iss)) if sub_iss else None
            ),
            "L3plus": int(sub_l3),
            "L3plus_rate": float(sub_l3 / len(sub)),
        }
    return {
        "n": int(n),
        "issued": int(n_issued),
        "issued_rate": float(n_issued / n) if n else None,
        "issued_transport": int(n_issued_transport),
        "transport_among_issued": (
            float(n_issued_transport / n_issued) if n_issued else None
        ),
        "specificity_among_issued": (
            float(n_issued_spec / n_issued) if n_issued else None
        ),
        "L3plus": int(n_l3),
        "L3plus_rate": float(n_l3 / n) if n else None,
        "L3plus_wilson": _wilson(n_l3, n),
        "L4plus": int(n_l4),
        "L5plus": int(n_l5),
        "failure_reason_counts": dict(sorted(failures.items())),
        "mask_len_issued": {
            "min": int(min(lengths)) if lengths else None,
            "median": float(np.median(lengths)) if lengths else None,
            "max": int(max(lengths)) if lengths else None,
            "mean": float(np.mean(lengths)) if lengths else None,
        },
        "per_record": per_record,
    }


def _auroc(scores, labels):
    finite_scores = []
    finite_labels = []
    for s, l in zip(scores, labels):
        if s is None or not math.isfinite(float(s)):
            continue
        finite_scores.append(float(s))
        finite_labels.append(int(bool(l)))
    if len(set(finite_labels)) < 2:
        return None
    return float(roc_auc_score(finite_labels, finite_scores))


def compare_arms(
    base_rows: list[dict[str, Any]],
    cc_rows: list[dict[str, Any]],
    val_records: list[int],
) -> dict[str, Any]:
    recs = sorted(int(r) for r in set(val_records))
    n_rec = len(recs)
    rec_index = {r: i for i, r in enumerate(recs)}

    def rec_counts(rows):
        c = np.zeros((4, n_rec), dtype=np.int64)
        # rows: n_total, n_issued, n_l3, n_issued_transport
        for r in rows:
            i = rec_index[int(r["record_id"])]
            c[0, i] += 1
            if r["issued"]:
                c[1, i] += 1
                if r["gates"].get("transport_pass", False):
                    c[3, i] += 1
            if r["L3plus"]:
                c[2, i] += 1
        return c

    cb = rec_counts(base_rows)
    cc = rec_counts(cc_rows)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = rng.integers(0, n_rec, size=(BOOTSTRAP_REPS, n_rec))
    tb = cb[:, draw].sum(axis=2)  # [4, B]
    tc = cc[:, draw].sum(axis=2)  # [4, B]
    l3_rate_b = tb[2] / tb[0]
    l3_rate_c = tc[2] / tc[0]
    diff_l3_boot = l3_rate_c - l3_rate_b
    ci_l3 = np.percentile(diff_l3_boot, [2.5, 97.5])
    tr_rate_b = np.where(tb[1] > 0, tb[3] / np.maximum(tb[1], 1), np.nan)
    tr_rate_c = np.where(tc[1] > 0, tc[3] / np.maximum(tc[1], 1), np.nan)
    diff_tr_boot = tr_rate_c - tr_rate_b
    valid_tr = np.isfinite(diff_tr_boot)
    ci_tr = (
        np.percentile(diff_tr_boot[valid_tr], [2.5, 97.5])
        if int(valid_tr.sum()) > 0 else np.array([np.nan, np.nan])
    )
    sb_l3 = np.asarray([1 if r["L3plus"] else 0 for r in base_rows], dtype=int)
    sc_l3 = np.asarray([1 if r["L3plus"] else 0 for r in cc_rows], dtype=int)
    # McNemar exact (two-sided) on paired L3+.
    b_only = int(np.sum((sb_l3 == 0) & (sc_l3 == 1)))
    c_only = int(np.sum((sb_l3 == 1) & (sc_l3 == 0)))
    disc = b_only + c_only
    mcnemar_p = (
        float(binomtest(b_only, disc, 0.5, alternative="two-sided").pvalue)
        if disc > 0 else 1.0
    )

    sum_b = summarize_arm(base_rows)
    sum_c = summarize_arm(cc_rows)
    point_l3 = (
        (sum_c["L3plus_rate"] or 0.0) - (sum_b["L3plus_rate"] or 0.0)
    )
    point_tr = (
        None if sum_b["transport_among_issued"] is None
        or sum_c["transport_among_issued"] is None
        else float(
            sum_c["transport_among_issued"]
            - sum_b["transport_among_issued"]
        )
    )
    per_record_delta = {}
    for rid in recs:
        rb = sum_b["per_record"][str(rid)]
        rc = sum_c["per_record"][str(rid)]
        per_record_delta[str(rid)] = {
            "n": rb["n"],
            "issued_baseline": rb["issued"],
            "issued_cc": rc["issued"],
            "transport_base": rb["transport_among_issued"],
            "transport_cc": rc["transport_among_issued"],
            "L3_base": rb["L3plus_rate"],
            "L3_cc": rc["L3plus_rate"],
            "L3_delta": float(rc["L3plus_rate"] - rb["L3plus_rate"]),
        }
    return {
        "bootstrap": {
            "method": "record-clustered paired bootstrap",
            "reps": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
            "n_records": n_rec,
            "records": recs,
            "delta_L3plus": {
                "point": float(point_l3),
                "ci95_low": float(ci_l3[0]),
                "ci95_high": float(ci_l3[1]),
                "bootstrap_valid_reps": int(BOOTSTRAP_REPS),
            },
            "delta_transport_among_issued": {
                "point": point_tr,
                "ci95_low": float(ci_tr[0]) if np.isfinite(ci_tr[0]) else None,
                "ci95_high": float(ci_tr[1]) if np.isfinite(ci_tr[1]) else None,
                "bootstrap_valid_reps": int(valid_tr.sum()),
            },
        },
        "paired_mcnemar_L3plus": {
            "cc_only": int(b_only),
            "baseline_only": int(c_only),
            "discordant": int(disc),
            "p_two_sided": float(mcnemar_p),
            "note": "exact McNemar over paired val windows (ignores record clustering)",
        },
        "per_record_delta": per_record_delta,
        "secondary_D_auroc_L3plus": {
            "baseline": _auroc(
                [r.get("D_selected") for r in base_rows],
                [r["L3plus"] for r in base_rows],
            ),
            "cc_card": _auroc(
                [r.get("D_selected") for r in cc_rows],
                [r["L3plus"] for r in cc_rows],
            ),
            "note": "descriptive only; D is used in CC construction",
        },
    }


def write_summary(
    path: Path,
    report: dict[str, Any],
) -> None:
    lines = [
        "# CC-CARD Phase 0 — TRAIN-only record-disjoint MIT-BIH DS1 (N vs V)",
        "",
        f"Status: **{report.get('status')}**  |  Verdict: **{report['verdict']}**",
        "",
        "## Scope and guards",
        f"- Protocol SHA-256: `{report.get('protocol_sha256')}`",
        f"- Official TEST/DS2 arrays read: `{report.get('official_test_arrays_read')}`",
        f"- DS2 files read: `{report.get('ds2_files_read')}`",
        f"- aeon imported: `{report.get('aeon_imported')}`",
        "- Implementation: `proposal_explainer.ProposalBeaconExplainer` "
        "(standalone; `beaconxai/explainer.py` unchanged; see IMPLEMENTATION_NOTE.md)",
        f"- Preprocessing check vs frozen DS1 npz: "
        f"`{report.get('preprocessing_check')}`",
        "",
        "## Record split (disjoint)",
        f"- fit ({len(report['split']['fit_records'])}): "
        f"`{report['split']['fit_records']}`",
        f"- donor ({len(report['split']['donor_records'])}): "
        f"`{report['split']['donor_records']}`",
        f"- val ({len(report['split']['val_records'])}): "
        f"`{report['split']['val_records']}`",
        f"- overlap checks: `{report['split']['overlap_checks']}`",
        "",
        "Counts:",
        f"- fit: {report['data']['fit']['n']} windows "
        f"({report['data']['fit']['class_counts']})",
        f"- donor: {report['data']['donor']['n']} windows "
        f"({report['data']['donor']['class_counts']})",
        f"- val: {report['data']['val']['n']} windows "
        f"({report['data']['val']['class_counts']})",
        "",
        "## Model (logreg_flat, binary N=0 vs V=1)",
        f"- fit accuracy: {report['model']['fit_accuracy']:.4f}",
        f"- donor accuracy: {report['model']['donor_accuracy']:.4f}",
        f"- **val accuracy: {report['model']['val_accuracy']:.4f}** "
        f"(gate ≥ {report['config']['acc_gate']}): "
        f"`{report['model']['val_accuracy_gate_passed']}`",
        "",
    ]
    if "proposal" in report:
        lines.extend([
            "## CC-CARD proposal (D(a,L) on fit windows only)",
            f"- grid lengths: `{report['proposal']['length_grid']}`",
            f"- K requested / used: {report['proposal']['k_requested']} / "
            f"{report['proposal']['k_used']}",
            f"- NMS overlap fraction: {report['proposal']['nms_overlap_frac']}",
            f"- intervals: `{report['proposal']['intervals']}`",
            "",
        ])
    if "results" in report:
        b = report["results"]["baseline"]
        c = report["results"]["cc_card"]
        comp = report["comparison"]
        dtr = comp["bootstrap"]["delta_transport_among_issued"]
        dl3 = comp["bootstrap"]["delta_L3plus"]
        lines.extend([
            "## Results (val windows, same split/model/donor bank/gates)",
            "",
            "| arm | issued | transport among issued | L3+ rate | L4+ | L5+ |",
            "|---|---:|---:|---:|---:|---:|",
            f"| baseline | {b['issued']}/{b['n']} "
            f"({b['issued_rate']:.3f}) | "
            f"{b['issued_transport']}/{b['issued']} "
            f"({b['transport_among_issued']}) | "
            f"{b['L3plus']}/{b['n']} ({b['L3plus_rate']:.3f}) | "
            f"{b['L4plus']} | {b['L5plus']} |",
            f"| CC-CARD | {c['issued']}/{c['n']} "
            f"({c['issued_rate']:.3f}) | "
            f"{c['issued_transport']}/{c['issued']} "
            f"({c['transport_among_issued']}) | "
            f"{c['L3plus']}/{c['n']} ({c['L3plus_rate']:.3f}) | "
            f"{c['L4plus']} | {c['L5plus']} |",
            "",
            "Cluster bootstrap (records resampled, 10k reps):",
            f"- Δtransport (CC − baseline): point "
            f"`{dtr['point']}`, 95% CI "
            f"`[{dtr['ci95_low']}, {dtr['ci95_high']}]`",
            f"- ΔL3+ (CC − baseline): point `{dl3['point']}`, 95% CI "
            f"`[{dl3['ci95_low']}, {dl3['ci95_high']}]`",
            f"- Exact paired McNemar L3+: cc_only={comp['paired_mcnemar_L3plus']['cc_only']}, "
            f"baseline_only={comp['paired_mcnemar_L3plus']['baseline_only']}, "
            f"p={comp['paired_mcnemar_L3plus']['p_two_sided']}",
            f"- Secondary D AUROC for L3+: baseline="
            f"{comp['secondary_D_auroc_L3plus']['baseline']}, "
            f"cc_card={comp['secondary_D_auroc_L3plus']['cc_card']}",
            "",
            "Per-record:",
            "| record | n | L3 base | L3 CC | ΔL3 | transport base | transport CC |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rid, v in comp["per_record_delta"].items():
            lines.append(
                f"| {rid} | {v['n']} | {v['L3_base']:.3f} | "
                f"{v['L3_cc']:.3f} | {v['L3_delta']:+.3f} | "
                f"{v['transport_base']} | {v['transport_cc']} |"
            )
        lines.extend([
            "",
            "Failure reasons:",
            f"- baseline: `{b['failure_reason_counts']}`",
            f"- CC-CARD: `{c['failure_reason_counts']}`",
            "",
        ])
    lines.extend([
        "## Verdict",
        f"**{report['verdict']}** — {report.get('verdict_reason')}",
        "",
        "Phase 0 diagnostic on 7 val records; record-clustered CI with few "
        "clusters is wide and must be read as exploratory, not confirmatory.",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat()
    if not PROTOCOL_PATH.is_file() or not PROTOCOL_SHA_PATH.is_file():
        raise FileNotFoundError("protocol.md / protocol.sha256 missing")
    locked_sha = PROTOCOL_SHA_PATH.read_text().split()[0].strip()
    actual_sha = sha256_file(PROTOCOL_PATH)
    if actual_sha != locked_sha:
        raise RuntimeError(
            f"protocol SHA mismatch: locked={locked_sha} actual={actual_sha}; "
            "refusing to run"
        )
    if "aeon" in sys.modules:
        raise RuntimeError("aeon imported; forbidden")
    beats_by_record, per_record_meta = load_ds1_nv_beats()
    prep_check = verify_preprocessing_against_frozen(beats_by_record)
    fit = sample_arm(FIT_RECORDS, "fit", beats_by_record)
    donor = sample_arm(DONOR_RECORDS, "donor", beats_by_record)
    val = sample_arm(VAL_RECORDS, "val", beats_by_record)

    fit_recs = set(int(r) for r in np.unique(fit["record_ids"]))
    donor_recs = set(int(r) for r in np.unique(donor["record_ids"]))
    val_recs = set(int(r) for r in np.unique(val["record_ids"]))
    overlap_checks = {
        "fit_donor": sorted(fit_recs & donor_recs),
        "fit_val": sorted(fit_recs & val_recs),
        "donor_val": sorted(donor_recs & val_recs),
        "fit_equals_declared": sorted(fit_recs) == sorted(FIT_RECORDS),
        "donor_equals_declared": sorted(donor_recs) == sorted(DONOR_RECORDS),
        "val_equals_declared": sorted(val_recs) == sorted(VAL_RECORDS),
    }
    if (overlap_checks["fit_donor"] or overlap_checks["fit_val"]
            or overlap_checks["donor_val"]):
        raise AssertionError(f"record overlap detected: {overlap_checks}")
    if not (overlap_checks["fit_equals_declared"]
            and overlap_checks["donor_equals_declared"]
            and overlap_checks["val_equals_declared"]):
        raise AssertionError("record set mismatch vs declared split")
    if len(val_recs) < 4 or len(val["y"]) < 60:
        raise RuntimeError("val arm underpowered per pre-registered rule")

    model = SklearnWindowAdapter(
        LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True
    ).fit(fit["windows"], fit["y"])
    if [int(v) for v in model.classes_.tolist()] != [0, 1]:
        raise RuntimeError(f"unexpected classes: {model.classes_}")

    def acc_on(arm):
        p = np.argmax(model.predict_proba(arm["windows"]), axis=1)
        return float(np.mean(p == arm["y"]))

    fit_acc = acc_on(fit)
    donor_acc = acc_on(donor)
    val_acc = acc_on(val)
    val_gate_ok = bool(val_acc >= ACC_GATE)

    base_report: dict[str, Any] = {
        "status": "RUNNING",
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": actual_sha,
        "runner_sha256": sha256_file(Path(__file__)),
        "explainer_sha256": sha256_file(ROOT / "beaconxai" / "explainer.py"),
        "official_test_arrays_read": False,
        "ds2_files_read": False,
        "aeon_imported": "aeon" in sys.modules,
        "started_utc": started,
        "preprocessing_check": prep_check,
        "cache_dir": str(CACHE_DIR),
        "frozen_ds1_npz_read_only": str(FROZEN_DS1_NPZ),
        "donor_isolation_asserted": True,
        "split": {
            "fit_records": list(FIT_RECORDS),
            "donor_records": list(DONOR_RECORDS),
            "val_records": list(VAL_RECORDS),
            "overlap_checks": overlap_checks,
            "sampling_seed_formula": (
                f"{SAMPLING_SEED_BASE} + 1000000*arm_code + 100*record + class"
            ),
            "caps": CAPS,
        },
        "data": {
            "per_record_eligible": per_record_meta,
            "fit": fit["meta"],
            "donor": donor["meta"],
            "val": val["meta"],
        },
        "model": {
            "name": "logreg_flat",
            "estimator": "LogisticRegression(C=1.0,max_iter=500,random_state=0)+StandardScaler",
            "fit_n": int(len(fit["y"])),
            "donor_n": int(len(donor["y"])),
            "val_n": int(len(val["y"])),
            "fit_accuracy": float(fit_acc),
            "donor_accuracy": float(donor_acc),
            "val_accuracy": float(val_acc),
            "val_accuracy_gate": ACC_GATE,
            "val_accuracy_gate_passed": val_gate_ok,
        },
        "config": {
            "T": T,
            "base_lengths": list(LENGTHS_BASE),
            "budget": 25,
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "first_fit",
            "candidate_selection": "gate_blind_length",
            "max_changed_fraction": 0.35,
            "target_rule": "pre-edit argmax -> second-most-probable (binary: other class)",
            "acc_gate": ACC_GATE,
            "pass_transport_pp": PASS_TRANSPORT_PP,
            "pass_L3_pp": PASS_L3_PP,
            "coverage_retention_min": COVERAGE_RETENTION_MIN,
        },
    }

    if not val_gate_ok:
        base_report.update({
            "status": "ABORTED_PRECONDITION_BASELINE_VAL_ACC_BELOW_GATE",
            "verdict": "KILL",
            "verdict_reason": (
                f"baseline val accuracy {val_acc:.4f} < {ACC_GATE}; no cards scored"
            ),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": float(time.time() - t_start),
        })
        (HERE / "report.json").write_text(
            json.dumps(clean_json(base_report), indent=2, ensure_ascii=False) + "\n"
        )
        write_summary(HERE / "summary.md", base_report)
        print(json.dumps({
            "verdict": "KILL",
            "reason": base_report["verdict_reason"],
        }, indent=2))
        return

    # CC-CARD proposal: D(a,L) on fit windows only.
    candidates = compute_D_grid(fit["windows"][:, :, 0], fit["y"])
    accepted = select_nms(candidates, K_PROPOSAL, NMS_OVERLAP_FRAC)
    proposal_intervals = tuple(
        (int(c["a"]), int(c["b"])) for c in sorted(
            accepted, key=lambda r: (r["a"], r["b"])
        )
    )
    if not proposal_intervals:
        raise RuntimeError("empty CC-CARD proposal set")
    proposal_meta = {
        "distribution": (
            "D(a,L)=|mean_V(a,L)-mean_N(a,L)| / "
            "sqrt(var_N(a,L)+var_V(a,L)+1e-8) over fit windows "
            "(pooled samples/time; true fit labels; symmetric binary)"
        ),
        "fit_n": int(len(fit["y"])),
        "fit_class_counts": {"N": int(np.sum(fit["y"] == 0)),
                             "V": int(np.sum(fit["y"] == 1))},
        "length_grid": list(PROPOSAL_LENGTH_GRID),
        "relative_fractions": list(PROPOSAL_FRACS),
        "k_requested": K_PROPOSAL,
        "k_used": int(len(accepted)),
        "nms_overlap_frac": NMS_OVERLAP_FRAC,
        "intervals": [
            {"a": int(c["a"]), "b": int(c["b"]), "L": int(c["L"]),
             "D": float(c["D"])}
            for c in sorted(accepted, key=lambda r: (-r["D"], r["L"], r["a"]))
        ],
        "n_grid_candidates": int(len(candidates)),
        "top10_grid": [
            {"a": int(c["a"]), "b": int(c["b"]), "L": int(c["L"]),
             "D": float(c["D"])}
            for c in candidates[:10]
        ],
    }
    (HERE / "proposal_intervals.json").write_text(
        json.dumps(clean_json(proposal_meta), indent=2, ensure_ascii=False)
        + "\n"
    )

    cfg_base = make_config()
    cfg_cc = make_config()
    t_cards = time.time()
    base_rows = run_arm(
        model, donor["windows"], donor["y"], fit["windows"], fit["y"],
        val, cfg_base,
    )
    t_base = time.time() - t_cards
    t_cards2 = time.time()
    cc_rows = run_arm(
        model, donor["windows"], donor["y"], fit["windows"], fit["y"],
        val, cfg_cc, proposal_intervals=proposal_intervals,
    )
    t_cc = time.time() - t_cards2

    sums = {
        "baseline": summarize_arm(base_rows),
        "cc_card": summarize_arm(cc_rows),
    }
    comp = compare_arms(base_rows, cc_rows, val["record_ids"].tolist())

    delta_tr = comp["bootstrap"]["delta_transport_among_issued"]
    delta_l3 = comp["bootstrap"]["delta_L3plus"]
    tr_ok = bool(
        delta_tr["point"] is not None
        and delta_tr["point"] >= PASS_TRANSPORT_PP
        and delta_tr["ci95_low"] is not None
        and delta_tr["ci95_low"] > 0.0
    )
    l3_ok = bool(
        delta_l3["point"] >= PASS_L3_PP
        and delta_l3["ci95_low"] is not None
        and delta_l3["ci95_low"] > 0.0
    )
    issued_base = sums["baseline"]["issued_rate"]
    issued_cc = sums["cc_card"]["issued_rate"]
    coverage_ok = bool(
        issued_base is not None and issued_base > 0
        and issued_cc is not None
        and issued_cc >= COVERAGE_RETENTION_MIN * issued_base
    )
    verdict = "GO" if (val_gate_ok and coverage_ok and (tr_ok or l3_ok)) else "KILL"
    reasons = []
    if not val_gate_ok:
        reasons.append(f"baseline val acc {val_acc:.4f} < {ACC_GATE}")
    if not coverage_ok:
        reasons.append(
            f"CC issued coverage {issued_cc} < {COVERAGE_RETENTION_MIN}*base {issued_base}"
        )
    reasons.append(
        f"transport diff={delta_tr['point']} CI=({delta_tr['ci95_low']},{delta_tr['ci95_high']}) "
        f"bar={tr_ok} (>=+{PASS_TRANSPORT_PP:.2f} & CI_low>0)"
    )
    reasons.append(
        f"L3+ diff={delta_l3['point']} CI=({delta_l3['ci95_low']},{delta_l3['ci95_high']}) "
        f"bar={l3_ok} (>=+{PASS_L3_PP:.2f} & CI_low>0)"
    )

    base_report.update({
        "status": "COMPLETED",
        "verdict": verdict,
        "verdict_reason": "; ".join(reasons),
        "proposal": proposal_meta,
        "implementation": {
            "baseline_explainer": "beaconxai.explainer.BeaconExplainer",
            "cc_card_explainer": "artifacts/cc_card_phase0_2026_12_25/proposal_explainer.ProposalBeaconExplainer",
            "proposal_explainer_sha256": sha256_file(HERE / "proposal_explainer.py"),
            "note": (
                "proposal_intervals is implemented in a standalone subclass "
                "so beaconxai/explainer.py and frozen protocol manifest SHAs "
                "remain unchanged; algorithm matches protocol §5"
            ),
        },
        "configs": {
            "baseline": cfg_base.__dict__,
            "cc_card": cfg_cc.__dict__,
            "cc_card_proposal_intervals": [
                [int(a), int(b)] for a, b in proposal_intervals
            ],
        },
        "results": sums,
        "comparison": comp,
        "timing": {
            "baseline_cards_seconds": float(t_base),
            "cc_card_cards_seconds": float(t_cc),
            "total_seconds": float(time.time() - t_start),
        },
        "cards_files": {
            "baseline": str(HERE / "cards_baseline.json"),
            "cc_card": str(HERE / "cards_cc_card.json"),
        },
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": float(time.time() - t_start),
    })

    (HERE / "cards_baseline.json").write_text(
        json.dumps(clean_json(base_rows), indent=2, ensure_ascii=False) + "\n"
    )
    (HERE / "cards_cc_card.json").write_text(
        json.dumps(clean_json(cc_rows), indent=2, ensure_ascii=False) + "\n"
    )
    (HERE / "split.json").write_text(
        json.dumps(clean_json({
            "fit_records": list(FIT_RECORDS),
            "donor_records": list(DONOR_RECORDS),
            "val_records": list(VAL_RECORDS),
            "overlap_checks": overlap_checks,
            "caps": CAPS,
            "sampling_seed_formula": base_report["split"]["sampling_seed_formula"],
            "fit": fit["meta"],
            "donor": donor["meta"],
            "val": val["meta"],
        }), indent=2, ensure_ascii=False) + "\n"
    )
    (HERE / "report.json").write_text(
        json.dumps(clean_json(base_report), indent=2, ensure_ascii=False) + "\n"
    )
    write_summary(HERE / "summary.md", base_report)
    print(json.dumps(clean_json({
        "verdict": verdict,
        "val_accuracy": val_acc,
        "baseline": {
            "issued": sums["baseline"]["issued"],
            "n": sums["baseline"]["n"],
            "transport_among_issued": sums["baseline"]["transport_among_issued"],
            "L3plus": sums["baseline"]["L3plus"],
            "L3plus_rate": sums["baseline"]["L3plus_rate"],
        },
        "cc_card": {
            "issued": sums["cc_card"]["issued"],
            "n": sums["cc_card"]["n"],
            "transport_among_issued": sums["cc_card"]["transport_among_issued"],
            "L3plus": sums["cc_card"]["L3plus"],
            "L3plus_rate": sums["cc_card"]["L3plus_rate"],
        },
        "comparison": comp["bootstrap"],
        "k_used": len(accepted),
        "seconds": base_report["seconds"],
    }), indent=2))


if __name__ == "__main__":
    main()
