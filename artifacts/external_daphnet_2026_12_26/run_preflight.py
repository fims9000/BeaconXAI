#!/usr/bin/env python3
"""TRAIN-only preflight for UCI 245 Daphnet PROTOCOL DRAFT + AMENDMENT 1.

Amendment 1 (pre-freeze, after initial split ABORT): exclude S04/S10 from all
arms because both have zero freeze (code 2) samples (dataset documentation:
"Users 4 and 10 did not show any freeze"). Keep TEST {S01,S09} unchanged.
Fixed split of remaining six subjects:
  fit {S02,S03} / donor {S05,S06} / val {S07,S08}.
Preprocessing/model/pooled gate v2/fixed policy/criteria are unchanged.

HARD RULE: TEST subjects S01 and S09 (S01R01, S01R02, S09R01) are NEVER
downloaded, extracted, opened or parsed here.  Only the 12 fit/donor/val
records in artifacts/external_daphnet_2026_12_26/data/ are read.  S04/S10
files are archived in data_excluded_no_freeze/ and never loaded.  No aeon,
no commit, no edits outside this artifact directory.

Protocol: artifacts/external_daphnet_protocol_2026_12_26/PROTOCOL_DRAFT.md
+ PROTOCOL_AMENDMENT_1.md
- channel: col index 2 (0-based) ankle vertical acceleration (mg)
- per-record z-score (ddof=0), T=128, 64 Hz verified from time column
- window kept if zero code-0 samples AND >=103/128 of one code
  (code 2 -> y=1 freeze, code 1 -> y=0 non-freeze)
- split Amendment 1: fit {S02,S03}, donor {S05,S06}, val {S07,S08}; excluded
  {S04,S10} (zero freeze); TEST {S01,S09} unchanged and never opened
- model: extra_trees_current12 (300 trees, seed 20261219)
- pooled wrapper m=8 k=4 v2 (byte-identical copy)
- fixed gate-blind margin policy; no-burn val gate G1-G5.

If a protocol abort condition triggers (e.g. donor class scarcity), the
preflight reports ABORT / NO TEST and may still record clearly-labelled
DIAGNOSTIC (non-gating) val numbers for transparency.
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
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig, _splice_intervals  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    PooledTransportExplainer,
    select_pooled_heldout,
)

warnings.filterwarnings("ignore")

DATA = HERE / "data"
METADATA = HERE / "metadata"
ZIP_PATH = HERE / "uci245.zip"

# ---- frozen protocol constants ----
T_WIN = 128
FS = 64
DT_MS = 1000.0 / FS  # 15.625
CHANNEL_INDEX = 2  # 0-based ankle vertical
N_COLS = 11
MAJORITY_MIN = 103  # ceil(0.80 * 128)
GAP_MS = 50.0

AMENDMENT = "1"
EXCLUDED_SUBJECTS = ["S04", "S10"]
EXCLUDED_RECORDS = ["S04R01", "S10R01"]

FIT_SUBJECTS = ["S02", "S03"]
DONOR_SUBJECTS = ["S05", "S06"]
VAL_SUBJECTS = ["S07", "S08"]
TEST_SUBJECTS = ["S01", "S09"]

FIT_RECORDS = ["S02R01", "S02R02", "S03R01", "S03R02", "S03R03"]
DONOR_RECORDS = ["S05R01", "S05R02", "S06R01", "S06R02"]
VAL_RECORDS = ["S07R01", "S07R02", "S08R01"]
TEST_RECORDS = ["S01R01", "S01R02", "S09R01"]

EXPECTED_SPLIT_SHA = {
    "fit_subject_sha": "63290de07593bcc42af5dddbd2c80854b5ec61335034edda930c21d8e74e0502",
    "fit_record_sha": "5f4fbcdddf5c7800f091a38c1b34c56896f756314057fe7dec74456e5d48b961",
    "donor_subject_sha": "69acb12c8eb956a164d29cf7dec62b51a63d256b8b7c7311a27153e629675b21",
    "donor_record_sha": "557f046a1513d14bba755f2f1505d69752200c63b48d881e2ebdb30192b14dbb",
    "val_subject_sha": "d43ac3290c7b06961610d009ae95bba66432cb59d884da4ba54fa8ab7b797149",
    "val_record_sha": "8d1c74d3eeec6c922319aee0548e1d3aa72361d901bba415ca97226e1e40dd4c",
    "TEST_subject_sha": "8fcb7c5a69873503e0eb9c392778bfacfd8476fc44110868aca88e9461937d5f",
    "TEST_record_sha": "ba83a5ba16a8897892ee2c8e700aba3fea77c749fc9ef5f3d36274235eb6bdba",
}
SPLIT_SALT = "2026122603:daphnet:amendment1:excluded_S04_S10; sorted remaining -> fit2/donor2/val2"
EXPECTED_ZIP_SHA = "27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399"
EXPECTED_ZIP_BYTES = 21443961
EXPECTED_ZIP_NAMES = {
    "dataset_fog_release/dataset/" + r + ".txt"
    for r in (FIT_RECORDS + DONOR_RECORDS + VAL_RECORDS + TEST_RECORDS
              + EXCLUDED_RECORDS)
}
PROTOCOL_DRAFT = ROOT / "artifacts" / "external_daphnet_protocol_2026_12_26" / "PROTOCOL_DRAFT.md"
WRAPPER_SHA_EXPECTED = "adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61"

MODEL_SEED = 20261219
N_EST = 300
CAPS = {"fit": 300, "donor": 60, "val": 60, "TEST": 30}
SEED_BASE = {
    "fit": 2026122701,
    "donor": 2026122702,
    "val": 2026122703,
    "TEST": 2026122704,
}
CASE_SEED = 2026122706
RANDOM_POLICY_SEED = 2026122707
BOOTSTRAP_SEED = 2026122710
PERMUTATION_SEED = 2026122711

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


class FeatureExtraTrees:
    """Local exact copy of the frozen extra_trees_current12 model
    (avoids top-level aeon import in scripts/build_counterfactual_card.py)."""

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


# ---- io / serialization helpers ----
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


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def split_fingerprints() -> dict[str, str]:
    arms = {
        "fit": (FIT_SUBJECTS, FIT_RECORDS),
        "donor": (DONOR_SUBJECTS, DONOR_RECORDS),
        "val": (VAL_SUBJECTS, VAL_RECORDS),
        "TEST": (TEST_SUBJECTS, TEST_RECORDS),
    }
    out = {}
    for arm, (subs, recs) in arms.items():
        out[f"{arm}_subject_sha"] = _sha256_text("\n".join(sorted(subs)))
        out[f"{arm}_record_sha"] = _sha256_text("\n".join(sorted(recs)))
    return out


# ---- guarded decoding ----
def guard_record_name(rec: str) -> str:
    """Reject TEST or unknown records before touching disk."""
    if rec in TEST_RECORDS or rec[:3] in TEST_SUBJECTS:
        raise PermissionError(f"TEST record refused pre-lock: {rec}")
    allowed = set(FIT_RECORDS + DONOR_RECORDS + VAL_RECORDS)
    if rec not in allowed:
        raise PermissionError(f"non fit/donor/val record refused: {rec}")
    return rec


def arm_of_record(rec: str) -> str:
    if rec in FIT_RECORDS:
        return "fit"
    if rec in DONOR_RECORDS:
        return "donor"
    if rec in VAL_RECORDS:
        return "val"
    raise ValueError(rec)


def load_record(rec: str, data_dir: Path = DATA) -> dict[str, Any]:
    """Guarded deterministic loader for one fit/donor/val 11-column record."""
    guard_record_name(rec)
    path = data_dir / f"{rec}.txt"
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.loadtxt(path, dtype=np.float64, delimiter=None)
    if arr.ndim != 2 or arr.shape[1] != N_COLS:
        raise ValueError(
            f"layout mismatch {rec}: expected N x {N_COLS}, got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite value in {rec}")
    ann = arr[:, N_COLS - 1]
    if not np.isfinite(ann).all():
        raise ValueError(f"non-finite annotation in {rec}")
    uniq = set(np.unique(ann).astype(int).tolist())
    if not uniq.issubset({0, 1, 2}):
        raise ValueError(f"unexpected annotation values {rec}: {uniq}")
    return {
        "record": rec,
        "subject": rec[:3],
        "arm": arm_of_record(rec),
        "time": arr[:, 0],
        "channel": arr[:, CHANNEL_INDEX],
        "annotation": ann.astype(np.int64),
        "n_samples": int(arr.shape[0]),
        "annotation_counts": {
            str(k): int(v) for k, v in zip(*np.unique(ann.astype(int),
                                                       return_counts=True))
        },
        "sha256": _sha_file(path),
        "bytes": path.stat().st_size,
    }


def check_time(t_ms: np.ndarray) -> dict[str, Any]:
    """Protocol time verification: 64 Hz from time column, STOP if mismatch."""
    if len(t_ms) < 2:
        raise ValueError("too few time samples")
    dt = np.diff(np.asarray(t_ms, dtype=np.float64))
    med = float(np.median(dt))
    mean = float(np.mean(dt))
    frac_far = float(np.mean(np.abs(dt - med) > 1.0))
    uniq, cnt = np.unique(dt, return_counts=True)
    ok = bool(abs(med - DT_MS) <= 0.5 and frac_far < 0.01)
    return {
        "n_dt": int(len(dt)),
        "median_dt_ms": med,
        "mean_dt_ms": mean,
        "frac_gt_1ms_from_median": frac_far,
        "unique_dt_ms_head": [
            [float(u), int(c)] for u, c in zip(uniq[:10], cnt[:10])
        ],
        "protocol_rule": "|median(dt)-15.625|<=0.5 ms and <1% |dt-median|>1 ms",
        "pass_64hz": ok,
    }


def window_label(ann_counts: dict[int, int]) -> int | None:
    """Pre-registered majority/zero-code rule. Returns 1 freeze, 0 non, None."""
    c0 = int(ann_counts.get(0, 0))
    c1 = int(ann_counts.get(1, 0))
    c2 = int(ann_counts.get(2, 0))
    if c0 != 0:
        return None
    if c2 >= MAJORITY_MIN:
        return 1
    if c1 >= MAJORITY_MIN:
        return 0
    return None


def build_record_windows(rec_data: dict[str, Any]) -> tuple[list[dict], dict]:
    """Segment at gaps >50 ms, z-score per record, non-overlapping T=128."""
    rec = rec_data["record"]
    subject = rec_data["subject"]
    t_ms = rec_data["time"]
    u = rec_data["channel"]
    ann = rec_data["annotation"]
    dt = np.diff(t_ms)
    cuts = np.where(dt > GAP_MS)[0] + 1
    segs = np.split(np.arange(len(u)), cuts)
    mu = float(np.mean(u))
    sd = float(np.std(u))  # population ddof=0
    stats: dict[str, Any] = {
        "record": rec,
        "subject": subject,
        "arm": rec_data["arm"],
        "n_samples": int(len(u)),
        "n_segments": int(len(segs)),
        "segment_lengths": [int(len(s)) for s in segs],
        "record_mean": mu,
        "record_std_pop": sd,
        "record_excluded_flatline": False,
        "annotation_counts": rec_data["annotation_counts"],
        "n_full_windows": 0,
        "n_kept_freeze": 0,
        "n_kept_nonfreeze": 0,
        "n_discard_mixed": 0,
        "n_discard_has_code0": 0,
        "n_discard_flat_window": 0,
        "n_pure_all_code1": 0,
        "n_pure_all_code2": 0,
        "remainder_samples_dropped": int(sum(len(s) % T_WIN for s in segs)),
    }
    if sd <= 1e-12:
        stats["record_excluded_flatline"] = True
        return [], stats
    z = (u - mu) / max(sd, 1e-8)
    windows: list[dict] = []
    for seg in segs:
        L = len(seg)
        for k in range(L // T_WIN):
            start_local = k * T_WIN
            idx = seg[start_local:start_local + T_WIN]
            start_abs = int(idx[0])
            anns = ann[idx]
            c0 = int(np.sum(anns == 0))
            c1 = int(np.sum(anns == 1))
            c2 = int(np.sum(anns == 2))
            stats["n_full_windows"] += 1
            if c1 == T_WIN:
                stats["n_pure_all_code1"] += 1
            if c2 == T_WIN:
                stats["n_pure_all_code2"] += 1
            w = z[idx]
            if float(np.std(w)) <= 1e-12:
                stats["n_discard_flat_window"] += 1
                continue
            if c0 > 0:
                stats["n_discard_has_code0"] += 1
                continue
            lab = window_label({0: c0, 1: c1, 2: c2})
            if lab is None:
                stats["n_discard_mixed"] += 1
                continue
            if lab == 1:
                stats["n_kept_freeze"] += 1
            else:
                stats["n_kept_nonfreeze"] += 1
            windows.append({
                "subject_id": subject,
                "record_file": rec,
                "record_id": rec,
                "window_start": start_abs,
                "y": int(lab),
                "window": np.asarray(w, dtype=np.float64),
            })
    return windows, stats


def sample_arm(
    arm: str, windows: list[dict], cap: int, seed_base: int
) -> tuple[list[dict], np.ndarray, dict[str, Any]]:
    """Sort pool by (subject_id, record_id, window_start), sample without
    replacement per class with default_rng(seed_base+c), re-sort cases."""
    sampled: list[dict] = []
    info: dict[str, Any] = {
        "arm": arm,
        "cap_per_class": int(cap),
        "seed_base": int(seed_base),
        "available_by_class": {},
        "sampled_by_class": {},
        "available_by_class_records": {},
        "sampled_by_class_records": {},
    }
    for c in (0, 1):
        pool = [w for w in windows if int(w["y"]) == c]
        pool.sort(key=lambda r: (r["subject_id"], r["record_file"],
                                 int(r["window_start"])))
        info["available_by_class"][str(c)] = len(pool)
        info["available_by_class_records"][str(c)] = sorted(
            {w["record_file"] for w in pool}
        )
        k = min(int(cap), len(pool))
        chosen: list[dict] = []
        if k > 0:
            rng = np.random.default_rng(int(seed_base) + c)
            if k < len(pool):
                idx = rng.choice(len(pool), size=k, replace=False)
            else:
                idx = np.arange(len(pool))
            chosen = [pool[int(i)] for i in idx]
        info["sampled_by_class"][str(c)] = len(chosen)
        info["sampled_by_class_records"][str(c)] = sorted(
            {w["record_file"] for w in chosen}
        )
        sampled.extend(chosen)
    sampled.sort(key=lambda r: (r["subject_id"], r["record_file"],
                                int(r["window_start"])))
    for ci, row in enumerate(sampled):
        row["case_index"] = ci
    info["sampled_total"] = len(sampled)
    info["records_sampled"] = sorted({w["record_file"] for w in sampled})
    info["subjects_sampled"] = sorted({w["subject_id"] for w in sampled})
    if sampled:
        X = np.stack([w["window"] for w in sampled])[:, :, None]
        if X.shape[1:] != (T_WIN, 1):
            raise RuntimeError(f"bad window shape {X.shape}")
    else:
        X = np.zeros((0, T_WIN, 1), dtype=np.float64)
    return sampled, X, info


# ---- fixed gate-blind policy (unchanged) ----
def policy_scores(results: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([
        float(r["margin_top1_top2_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n)) if n else 0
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
    passes = bool(all_k_issued and
                  precision >= GATE["criterion2_min_precision"])
    return {
        "n": n,
        "K": K,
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
    K = int(math.ceil(0.25 * n)) if n else 0
    flags = np.asarray([1 if r["L3plus_pool"] else 0 for r in results], int)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    hits = np.zeros(10000, dtype=int)
    if n and K:
        for i in range(10000):
            idx = rng.choice(n, size=K, replace=False)
            hits[i] = int(flags[idx].sum())
    prec = hits / K if K else hits.astype(float)
    return {
        "n": n, "K": K, "B": 10000, "seed": RANDOM_POLICY_SEED,
        "hits_over_K": {
            "mean": float(prec.mean()),
            "std": float(prec.std()),
            "q025": float(np.quantile(prec, 0.025)),
            "q50": float(np.quantile(prec, 0.50)),
            "q975": float(np.quantile(prec, 0.975)),
            "max": float(prec.max()),
        },
        "hits_counts": {"mean": float(hits.mean()), "max": int(hits.max())},
    }


# ---- cards ----
def run_cases(
    model: FeatureExtraTrees,
    donor_X: np.ndarray,
    donor_y: np.ndarray,
    donor_records: list[int],
    eval_X: np.ndarray,
    meta: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for ci in range(len(meta)):
        rec = meta[ci]
        if int(rec["case_index"]) != ci:
            raise RuntimeError("case_index alignment failure")
        x = eval_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin_before = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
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
            raise RuntimeError(f"gate/candidate transport mismatch case {ci}")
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
        old_2of2 = None
        if issued and sel_iv:
            held_ids = [int(v) for v in cd.get("heldout_donor_indices", [])]
            if len(held_ids) >= 2:
                edits = [
                    _splice_intervals(
                        x, donor_X[d],
                        tuple((int(a), int(b)) for a, b in sel_iv),
                        cfg.taper,
                    )
                    for d in held_ids
                ]
                ep = np.argmax(model.predict_proba(np.stack(edits)), axis=1)
                old_2of2 = bool(np.all(ep == target))
        results.append({
            "case_index": ci,
            "subject_id": rec["subject_id"],
            "record_id": rec["record_id"],
            "y": int(rec["y"]),
            "window_start": int(rec["window_start"]),
            "pred": pred,
            "target": target,
            "probs_before": [float(v) for v in probs],
            "margin_top1_top2_before": margin_before,
            "issued": issued,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_donor_record_ids": donor_recs,
            "n_distinct_pooled_donor_records": len(set(donor_recs)),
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
        })
    return results


def summarize(
    results: list[dict[str, Any]],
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
        reasons[r["failure_reason"]] = reasons.get(r["failure_reason"], 0) + 1
    mask_lengths: dict[str, int] = {}
    for r in issued:
        k = str(r["mask_length"])
        mask_lengths[k] = mask_lengths.get(k, 0) + 1
    distinct_recs_issued: dict[str, int] = {}
    for r in issued:
        k = str(r["n_distinct_pooled_donor_records"])
        distinct_recs_issued[k] = distinct_recs_issued.get(k, 0) + 1
    # per class
    per_class = {}
    for c in (0, 1):
        sub = [r for r in results if r["y"] == c]
        per_class[str(c)] = {
            "n": len(sub),
            "issued": sum(1 for r in sub if r["issued"]),
            "L3plus": sum(1 for r in sub if r["L3plus_pool"]),
            "accuracy_correct": sum(1 for r in sub if r["pred"] == r["y"]),
            "accuracy": float(np.mean([r["pred"] == r["y"] for r in sub]))
            if sub else 0.0,
        }
    # per subject / record
    per_subject = {}
    for r in results:
        d = per_subject.setdefault(r["subject_id"], {
            "n": 0, "issued": 0, "L3plus": 0, "accuracy_correct": 0,
            "records": set(),
        })
        d["n"] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["accuracy_correct"] += int(r["pred"] == r["y"])
        d["records"].add(r["record_id"])
    for d in per_subject.values():
        d["records"] = sorted(d["records"])
        d["accuracy"] = (d["accuracy_correct"] / d["n"]) if d["n"] else 0.0
    per_record = {}
    for r in results:
        d = per_record.setdefault(r["record_id"], {
            "n": 0, "y_counts": {"0": 0, "1": 0}, "subject_id": r["subject_id"],
            "issued": 0, "L3plus": 0, "transport": 0, "specificity": 0,
        })
        d["n"] += 1
        d["y_counts"][str(r["y"])] += 1
        d["issued"] += int(r["issued"])
        d["L3plus"] += int(r["L3plus_pool"])
        d["transport"] += int(r["transport_pass"])
        d["specificity"] += int(r["specificity_calibrated"])
    old_l3 = sum(1 for r in results if r["old_L3plus_2of2"])
    return {
        "n_cases": n, "n_issued": int(n_issued),
        "issued_fraction": (n_issued / n) if n else 0.0,
        "accuracy": acc,
        "accuracy_correct": int(np.sum(preds == ys)) if n else 0,
        "transport_issued_count": int(n_transport),
        "transport_issued_rate": (n_transport / n_issued) if n_issued else 0.0,
        "specificity_issued_count": int(n_spec),
        "specificity_issued_rate": (n_spec / n_issued) if n_issued else 0.0,
        "L3plus_count": int(n_l3),
        "L3plus_rate": (n_l3 / n) if n else 0.0,
        "L4plus_count": int(n_l4),
        "L4plus_rate": (n_l4 / n) if n else 0.0,
        "L5plus_count": int(n_l5),
        "L5plus_rate": (n_l5 / n) if n else 0.0,
        "old_L3plus_2of2_count": int(old_l3),
        "old_L3plus_2of2_rate": (old_l3 / n) if n else 0.0,
        "failure_reasons": reasons,
        "mask_lengths_issued": mask_lengths,
        "pooled_distinct_donor_records_issued": distinct_recs_issued,
        "per_class": per_class,
        "per_subject": per_subject,
        "per_record": per_record,
        "pred_counts": {
            "0": int(np.sum(preds == 0)), "1": int(np.sum(preds == 1))
        },
    }


# ---- main ----
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=None,
                    help="debug: score first N val cases")
    args = ap.parse_args()
    t_start = time.time()
    out: dict[str, Any] = {
        "status": "TRAIN_ONLY_PREFLIGHT",
        "amendment": AMENDMENT,
        "protocol": str(PROTOCOL_DRAFT),
        "protocol_draft_sha256": _sha_file(PROTOCOL_DRAFT),
        "protocol_amendment_1": str(
            ROOT / "artifacts" / "external_daphnet_protocol_2026_12_26"
            / "PROTOCOL_AMENDMENT_1.md"),
        "protocol_amendment_1_sha256": _sha_file(
            ROOT / "artifacts" / "external_daphnet_protocol_2026_12_26"
            / "PROTOCOL_AMENDMENT_1.md")
        if (ROOT / "artifacts" / "external_daphnet_protocol_2026_12_26"
            / "PROTOCOL_AMENDMENT_1.md").exists() else None,
        "artifact_dir": str(HERE),
        "excluded_subjects_no_freeze": sorted(EXCLUDED_SUBJECTS),
        "excluded_records_no_freeze": sorted(EXCLUDED_RECORDS),
        "TEST_records_requested_opened_parsed": 0,
        "TEST_subjects_guarded": sorted(TEST_SUBJECTS),
        "TEST_records_guarded": sorted(TEST_RECORDS),
    }
    blockers: list[str] = []

    # 1. Zip + metadata/source verification (names only; TEST content never read)
    if not ZIP_PATH.exists():
        raise RuntimeError("missing uci245.zip")
    zip_sha = _sha_file(ZIP_PATH)
    zip_bytes = ZIP_PATH.stat().st_size
    if zip_sha != EXPECTED_ZIP_SHA:
        raise RuntimeError(f"zip SHA mismatch: {zip_sha}")
    if zip_bytes != EXPECTED_ZIP_BYTES:
        raise RuntimeError(f"zip bytes mismatch: {zip_bytes}")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
    zip_data_names = {n for n in names if n.endswith(".txt")}
    if zip_data_names != EXPECTED_ZIP_NAMES:
        raise RuntimeError(
            f"zip data-file set mismatch: {sorted(zip_data_names)}"
        )
    meta_files = {}
    for fn in ["README", "documentation.html", "uci_api_245.json"]:
        p = METADATA / fn
        if not p.exists():
            raise RuntimeError(f"missing metadata {fn}")
        meta_files[fn] = {"sha256": _sha_file(p), "bytes": p.stat().st_size}
    api = json.loads((METADATA / "uci_api_245.json").read_text())["data"]
    if int(api["uci_id"]) != 245 or api["dataset_doi"] != "10.24432/C56K78":
        raise RuntimeError("UCI metadata mismatch")
    if int(api["num_instances"]) != 237:
        raise RuntimeError("UCI instances mismatch")

    # data dir check: only 14 fit/donor/val files; no TEST file extracted
    local_files = sorted(p.name for p in DATA.iterdir() if p.is_file())
    for f in local_files:
        guard_record_name(f[:-4] if f.endswith(".txt") else f)
    expected_local = sorted(r + ".txt" for r in
                            (FIT_RECORDS + DONOR_RECORDS + VAL_RECORDS))
    if local_files != expected_local:
        raise RuntimeError(f"data dir mismatch: {local_files}")
    local_record_sha = {f[:-4]: _sha_file(DATA / f) for f in local_files}

    out["source"] = {
        "dataset": "UCI 245 Daphnet Freezing of Gait",
        "page": "https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
        "doi": api["dataset_doi"],
        "license": "CC BY 4.0 (verified on dataset page HTML; README requests citation)",
        "citation": "Baechlin, Plotnik, Roggen, Maidan, Hausdorff, Giladi & Troester, IEEE TITB 14(2), 2010, 436-446",
        "zip_url": "https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip",
        "zip_sha256": zip_sha,
        "zip_bytes": int(zip_bytes),
        "zip_17_file_set_verified": True,
        "records_total_public": 17,
        "records_local_train_arms": len(local_files),
        "records_local_excluded_no_freeze": sorted(EXCLUDED_RECORDS),
        "records_local_sha256": local_record_sha,
        "metadata": meta_files,
        "amendment": AMENDMENT,
        "amendment_reason": "S04/S10 excluded from all arms: zero annotation-2 (freeze) samples and documentation states users 4 and 10 did not show any freeze; TEST {S01,S09} unchanged.",
        "TEST_records_requested_opened_parsed": 0,
        "note": "Zip central directory listed names only; only 12 Amendment 1 fit/donor/val .txt loaded. S04/S10 archived in data_excluded_no_freeze/ and never loaded. No TEST member content opened.",
    }

    # 2. Split verification
    split_sha = split_fingerprints()
    for k, want in EXPECTED_SPLIT_SHA.items():
        if split_sha[k] != want:
            raise RuntimeError(f"split hash mismatch {k}: {split_sha[k]} != {want}")
    arms = {"fit": FIT_RECORDS, "donor": DONOR_RECORDS, "val": VAL_RECORDS,
            "TEST": TEST_RECORDS}
    subjects = {"fit": FIT_SUBJECTS, "donor": DONOR_SUBJECTS,
                "val": VAL_SUBJECTS, "TEST": TEST_SUBJECTS}
    for i, a in enumerate(("fit", "donor", "val", "TEST")):
        for b in ("fit", "donor", "val", "TEST")[i + 1:]:
            if not set(subjects[a]).isdisjoint(subjects[b]):
                raise RuntimeError(f"subject overlap {a}/{b}")
            if not set(arms[a]).isdisjoint(arms[b]):
                raise RuntimeError(f"record overlap {a}/{b}")
    out["split"] = {
        "salt": SPLIT_SALT,
        "amendment": AMENDMENT,
        "assignment_rule": "Exclude S04,S10 (documented zero freeze); keep TEST {S01,S09} unchanged; sort remaining six subjects {S02,S03,S05,S06,S07,S08} and assign first 2 fit, next 2 donor, last 2 val (no freeze counts used for partition).",
        "arms": {k: {"subjects": sorted(subjects[k]),
                     "records": sorted(arms[k])}
                 for k in ("fit", "donor", "val")},
        "excluded_from_all_arms": {
            "subjects": sorted(EXCLUDED_SUBJECTS),
            "records": sorted(EXCLUDED_RECORDS),
            "reason": "zero freeze (code 2) samples; dataset documentation: users 4 and 10 did not show any freeze",
        },
        "TEST_arm_not_opened": {"subjects": sorted(TEST_SUBJECTS),
                                "records": sorted(TEST_RECORDS)},
        "hashes": split_sha,
        "pairwise_disjoint": True,
    }

    # 3. Load fit/donor/val records, verify time/columns/annotations, windows
    record_stats: dict[str, Any] = {}
    arm_windows: dict[str, list[dict]] = {"fit": [], "donor": [], "val": []}
    time_ok_all = True
    for arm in ("fit", "donor", "val"):
        for rec in sorted(arms[arm]):
            rd = load_record(rec, DATA)
            tc = check_time(rd["time"])
            if not tc["pass_64hz"]:
                time_ok_all = False
                blockers.append(
                    f"TIME_CHECK_STOP {rec}: median_dt={tc['median_dt_ms']} "
                    f"frac_far={tc['frac_gt_1ms_from_median']}"
                )
            wins, st = build_record_windows(rd)
            st["time_check"] = tc
            record_stats[rec] = st
            arm_windows[arm].extend(wins)
    if not time_ok_all:
        out["status"] = "STOP_TIME_CHECK_FAILED"
        out["blockers"] = blockers
        _write_json(HERE / "report.json", out)
        print("STOP_TIME_CHECK_FAILED")
        return 2

    # 4. Arm availability + deterministic sampling
    arm_sampled: dict[str, list[dict]] = {}
    arm_X: dict[str, np.ndarray] = {}
    arm_info: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        s, X, info = sample_arm(arm, arm_windows[arm], CAPS[arm],
                                SEED_BASE[arm])
        arm_sampled[arm], arm_X[arm], arm_info[arm] = s, X, info

    # Protocol abort rules
    abort_reasons: list[str] = []
    for arm in ("fit", "donor", "val"):
        for c in (0, 1):
            av = arm_info[arm]["available_by_class"][str(c)]
            sp = arm_info[arm]["sampled_by_class"][str(c)]
            if av < 5 or sp < 5:
                abort_reasons.append(
                    f"arm {arm} class {c}: available={av}, sampled={sp} (<5)"
                )
    donor_by_class = {}
    for c in (0, 1):
        donor_by_class[str(c)] = {
            "n_windows": arm_info["donor"]["sampled_by_class"][str(c)],
            "n_available": arm_info["donor"]["available_by_class"][str(c)],
            "records": arm_info["donor"]["sampled_by_class_records"][str(c)],
            "n_distinct_records": len(
                arm_info["donor"]["sampled_by_class_records"][str(c)]
            ),
        }
        if donor_by_class[str(c)]["n_windows"] < 10:
            abort_reasons.append(
                f"donor bank class {c}: {donor_by_class[str(c)]['n_windows']} "
                "windows (<10)"
            )
        if donor_by_class[str(c)]["n_distinct_records"] < 2:
            abort_reasons.append(
                f"donor bank class {c}: {donor_by_class[str(c)]['n_distinct_records']} "
                "distinct record(s) (<2)"
            )

    # Window/annotation summary
    arm_window_stats = {}
    for arm in ("fit", "donor", "val"):
        recs = [record_stats[r] for r in sorted(arms[arm])]
        arm_window_stats[arm] = {
            "records": len(recs),
            "available_by_class": arm_info[arm]["available_by_class"],
            "total_full_windows": int(sum(r["n_full_windows"] for r in recs)),
            "kept_freeze": int(sum(r["n_kept_freeze"] for r in recs)),
            "kept_nonfreeze": int(sum(r["n_kept_nonfreeze"] for r in recs)),
            "discard_has_code0": int(sum(r["n_discard_has_code0"] for r in recs)),
            "discard_mixed": int(sum(r["n_discard_mixed"] for r in recs)),
            "discard_flat_window": int(sum(r["n_discard_flat_window"] for r in recs)),
            "record_excluded_flatline": int(sum(
                1 for r in recs if r["record_excluded_flatline"])),
            "pure_all_code1": int(sum(r["n_pure_all_code1"] for r in recs)),
            "pure_all_code2": int(sum(r["n_pure_all_code2"] for r in recs)),
            "remainder_samples_dropped": int(sum(
                r["remainder_samples_dropped"] for r in recs)),
        }

    out["decoder"] = {
        "format": "whitespace-separated 11 numeric columns; no header; time ms + 9 accel (mg) + annotation {0,1,2}",
        "column_layout_verified": {
            "0": "time (ms)",
            "1": "ankle horizontal forward",
            "2": "ankle vertical (USED, 0-based index)",
            "3": "ankle horizontal lateral",
            "4": "thigh horizontal forward",
            "5": "thigh vertical",
            "6": "thigh horizontal lateral",
            "7": "trunk horizontal forward",
            "8": "trunk vertical",
            "9": "trunk horizontal lateral",
            "10": "annotation",
        },
        "sampling_rate_verification": {
            "all_records_64hz": True,
            "rule": "|median(dt)-15.625|<=0.5 ms and <1% |dt-median|>1 ms",
            "observed": {r: record_stats[r]["time_check"]
                         for r in sorted(record_stats)},
            "note": "raw time stamps are integer ms; dt alternates 15/16 ms with mean 15.625 ms (64 Hz). Median=16 ms within 0.5 ms tolerance.",
        },
        "record_stats": record_stats,
        "arm_window_stats": arm_window_stats,
    }
    out["arm_sampling"] = arm_info
    out["donor_bank_check"] = {
        "by_class": donor_by_class,
        "protocol_requirement": ">=10 target-class windows/class and >=2 distinct donor records",
        "amendment": AMENDMENT,
        "excluded_donor_subjects_no_freeze": ["S04", "S10"],
        "documentation_fact": "documentation.html states 'Users 4 and 10 did not show any freeze.' S04/S10 excluded from all arms by Amendment 1; donor arm is now S05/S06.",
    }

    # 5. Fit model on fit arm (diagnostic if abort conditions exist)
    fit_y = np.asarray([w["y"] for w in arm_sampled["fit"]], dtype=int)
    if len(fit_y) == 0 or len(set(fit_y.tolist())) < 2:
        raise RuntimeError("fit arm lacks both classes")
    t0 = time.time()
    model = FeatureExtraTrees(N_EST, MODEL_SEED).fit(arm_X["fit"], fit_y)
    fit_s = time.time() - t0
    if not np.array_equal(model.classes_, np.array([0, 1])):
        raise RuntimeError(f"classes_ != [0,1]: {model.classes_}")
    fit_acc = float(np.mean(model.predict(arm_X["fit"]) == fit_y))
    out["model"] = {
        "name": "extra_trees_current12",
        "class": "ExtraTreesClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=1, random_state=20261219, n_jobs=-1)",
        "features": "beaconxai.concept_adapters.time_series_window_features(x, n_fft_bands=4) -> 12 features",
        "classes_": [int(v) for v in model.classes_],
        "n_fit_windows": int(len(fit_y)),
        "fit_by_class": {"0": int(np.sum(fit_y == 0)),
                         "1": int(np.sum(fit_y == 1))},
        "fit_accuracy": fit_acc,
        "fit_seconds": round(fit_s, 3),
    }

    # Save model/donor artifacts (Amendment 1)
    with open(HERE / "model_extra_trees_current12_daphnet_amendment1.pkl",
              "wb") as fh:
        pickle.dump({
            "model": model,
            "feature_fn": "time_series_window_features(n_fft_bands=4)",
            "classes_": model.classes_,
            "seed": MODEL_SEED,
            "T": T_WIN,
            "status": status if "status" in locals() else "AMENDMENT1_PREFLIGHT",
            "amendment": AMENDMENT,
        }, fh)

    # 6. Donor bank + val cards (Amendment 1 split)
    donor_y = np.asarray([w["y"] for w in arm_sampled["donor"]], dtype=int)
    donor_record_map = {name: i + 1 for i, name in
                        enumerate(sorted(DONOR_RECORDS))}
    donor_records_int = [int(donor_record_map[w["record_file"]])
                         for w in arm_sampled["donor"]]
    np.savez(
        HERE / "donor_windows_daphnet_amendment1.npz",
        X=arm_X["donor"], y=donor_y,
        record_int=np.asarray(donor_records_int, dtype=int),
        subject=np.asarray([w["subject_id"] for w in arm_sampled["donor"]]),
        record_file=np.asarray([w["record_file"] for w in arm_sampled["donor"]]),
        window_start=np.asarray(
            [w["window_start"] for w in arm_sampled["donor"]], dtype=int),
    )
    out["donor_artifact"] = {
        "record_int_map": donor_record_map,
        "n_windows": int(len(donor_y)),
        "n_by_class": {"0": int(np.sum(donor_y == 0)),
                       "1": int(np.sum(donor_y == 1))},
        "distinct_records_by_class": {
            str(c): sorted({w["record_file"] for w in arm_sampled["donor"]
                            if w["y"] == c}) for c in (0, 1)
        },
    }

    val_meta = arm_sampled["val"]
    val_X = arm_X["val"]
    val_y = np.asarray([w["y"] for w in val_meta], dtype=int)
    if args.smoke is not None:
        val_meta_use = val_meta[:args.smoke]
        val_X_use = val_X[:args.smoke]
        val_y_use = val_y[:args.smoke]
    else:
        val_meta_use, val_X_use, val_y_use = val_meta, val_X, val_y
    t_cards = time.time()
    results = run_cases(model, arm_X["donor"], donor_y, donor_records_int,
                        val_X_use, val_meta_use)
    cards_s = time.time() - t_cards
    val_summary = summarize(results, val_y_use, val_meta_use)
    policy = evaluate_fixed_policy(results)
    rand_policy = random_policy_control(results)

    # Label-permutation fit control (diagnostic)
    rng = np.random.default_rng(PERMUTATION_SEED)
    perm_y = rng.permutation(fit_y)
    perm_model = FeatureExtraTrees(N_EST, MODEL_SEED).fit(arm_X["fit"], perm_y)
    perm_val_pred = perm_model.predict(val_X_use)
    perm_val_acc = float(np.mean(perm_val_pred == val_y_use))
    out["controls"] = {
        "random_policy_top25": rand_policy,
        "label_permutation_fit_control": {
            "seed": PERMUTATION_SEED,
            "val_accuracy": perm_val_acc,
            "chance_balanced": 0.50,
        },
        "chance_accuracy_balanced": 0.50,
    }

    # 7. Gate G1-G5 (numeric diagnostic + precheck abort status)
    gm = {
        "G1_val_acc_ge_0.75": {
            "value": val_summary["accuracy"],
            "threshold": GATE["G1_acc"],
            "pass": bool(val_summary["accuracy"] >= GATE["G1_acc"]),
        },
        "G2_val_L3plus_ge_0.35": {
            "value": val_summary["L3plus_rate"],
            "count": val_summary["L3plus_count"],
            "denom": val_summary["n_cases"],
            "threshold": GATE["G2_L3plus"],
            "boundary_0.30": GATE["G2_boundary"],
            "boundary_0.30_pass_descriptive_only": bool(
                val_summary["L3plus_rate"] >= GATE["G2_boundary"]),
            "pass": bool(val_summary["L3plus_rate"] >= GATE["G2_L3plus"]),
        },
        "G3_transport_issued_ge_0.50": {
            "value": val_summary["transport_issued_rate"],
            "count": val_summary["transport_issued_count"],
            "denom": val_summary["n_issued"],
            "threshold": GATE["G3_transport_issued"],
            "pass": bool(
                val_summary["transport_issued_rate"] >= GATE["G3_transport_issued"]),
        },
        "G4_specificity_issued_ge_0.85": {
            "value": val_summary["specificity_issued_rate"],
            "count": val_summary["specificity_issued_count"],
            "denom": val_summary["n_issued"],
            "threshold": GATE["G4_specificity_issued"],
            "pass": bool(
                val_summary["specificity_issued_rate"] >= GATE["G4_specificity_issued"]),
        },
        "G5_issued_count_and_fraction": {
            "issued_count": val_summary["n_issued"],
            "issued_fraction": val_summary["issued_fraction"],
            "threshold_count": GATE["G5_issued_count"],
            "threshold_fraction": GATE["G5_issued_fraction"],
            "pass": bool(
                val_summary["n_issued"] >= GATE["G5_issued_count"]
                and val_summary["issued_fraction"] >= GATE["G5_issued_fraction"]),
        },
    }
    numeric_all_pass = all(v["pass"] for v in gm.values())
    precheck_abort = len(abort_reasons) > 0
    gate_all_pass = bool(numeric_all_pass and not precheck_abort)

    if precheck_abort:
        status = "TRAIN_PREFLIGHT_ABORT_NO_BURN"
    elif gate_all_pass:
        status = "TRAIN_PREFLIGHT_GATE_PASS_READY_FOR_HUMAN_LOCK"
    else:
        status = "TRAIN_PREFLIGHT_GATE_FAIL_NO_BURN"
    failed_gate_names = [k for k, v in gm.items() if not v["pass"]]
    gate_fail_blockers = [
        f"Numeric no-burn gate fail: {k}" for k in failed_gate_names
    ]

    out.update({
        "config": {
            "T": T_WIN, "fs": FS, "T_seconds": 2.0,
            "channel_index": CHANNEL_INDEX, "channel": "ankle vertical (mg)",
            "normalization": "per-record z-score (ddof=0); no per-window z-score",
            "window_rule": "non-overlapping aligned 128; keep iff c0=0 and (c2>=103 -> y=1 or c1>=103 -> y=0); remainder dropped",
            "labels": {"0": "code 1 experiment no-freeze (stand/walk/turn)",
                       "1": "code 2 freeze", "excluded": "code 0 + mixed"},
            "lengths": list(LENGTHS),
            "beacon_config": dict(CONFIG_KW, seed_per_case=CASE_SEED),
            "caps": CAPS,
            "seeds": {
                "sampling_seed_base": SEED_BASE,
                "per_case_card_seed": CASE_SEED,
                "random_policy": RANDOM_POLICY_SEED,
                "subject_cluster_bootstrap": BOOTSTRAP_SEED,
                "label_permutation": PERMUTATION_SEED,
                "model_seed": MODEL_SEED,
            },
            "gate_version": GATE_VERSION,
            "policy": "issued margin_top1_top2_before desc; unissued -inf; K=ceil(0.25 n); no top-up; no fitted parameters",
        },
        "model_card_seconds": round(cards_s, 3),
        "timing": {"total_s": round(time.time() - t_start, 3)},
        "amendment": AMENDMENT,
        "val_metrics": val_summary,
        "fixed_policy_val_descriptive": policy,
        "gate_conditions_numeric": gm,
        "gate_numeric_all_pass": bool(numeric_all_pass),
        "gate_all_pass": gate_all_pass,
        "precheck_abort": precheck_abort,
        "abort_reasons": abort_reasons,
        "failed_gate_conditions": failed_gate_names,
        "blockers": abort_reasons + (
            [
                "Amendment 1 excludes S04/S10 (zero freeze) from all arms; TEST {S01,S09} unchanged.",
            ] if not precheck_abort else [
                "Donor/subject scarcity abort under Amendment 1; TEST unread; no re-split.",
            ]
        ) + gate_fail_blockers,
        "TEST_blind": True,
    })
    if precheck_abort:
        out["status"] = status
        out["valid_preflight_metrics"] = False
        out["decision"] = "ABORT (Amendment 1 arm scarcity); STOP; TEST unread; no re-split"
    else:
        out["status"] = status
        out["valid_preflight_metrics"] = True
        out["decision"] = "GATE PASS -> ready for human lock" if gate_all_pass else "GATE FAIL -> STOP; TEST unread"

    # 8. Write report, policy, lock draft
    _write_json(HERE / "report.json", out)
    policy_doc = {
        "artifact": "policy_daphnet_val.json",
        "status": "VALID_PREFLIGHT_AMENDMENT1" if not precheck_abort
                  else "DIAGNOSTIC_ONLY_PREFLIGHT_ABORT",
        "amendment": AMENDMENT,
        "n": policy["n"], "K": policy["K"],
        "policy": {
            "type": "fixed_margin_top1_top2_before_desc_among_issued",
            "score_issued": "margin_top1_top2_before = p_(1)-p_(2) (binary |2p_1-1|)",
            "score_unissued": "-inf",
            "selection": "sort score desc, case_index asc; first K=ceil(0.25n); no top-up",
            "criterion2_min_precision": GATE["criterion2_min_precision"],
            "criterion2_min_coverage": GATE["criterion2_min_coverage"],
        },
        "val_descriptive": policy,
    }
    _write_json(HERE / "policy_daphnet_val.json", policy_doc)

    lock = {
        "status": (
            "DRAFT_READY_FOR_HUMAN_LOCK_PREFLIGHT_PASS_NO_TEST_OPENED"
            if gate_all_pass else
            "DRAFT_NOT_LOCKED_PREFLIGHT_ABORT_NO_TEST_OPENED"
            if precheck_abort else
            "DRAFT_NOT_LOCKED_PREFLIGHT_GATE_FAIL_NO_TEST_OPENED"
        ),
        "amendment": AMENDMENT,
        "protocol_draft_path": str(PROTOCOL_DRAFT),
        "protocol_draft_sha256": _sha_file(PROTOCOL_DRAFT),
        "protocol_amendment_1_path": out["protocol_amendment_1"],
        "protocol_amendment_1_sha256": out["protocol_amendment_1_sha256"],
        "zip_sha256": zip_sha,
        "zip_bytes": int(zip_bytes),
        "pool_transport_wrapper_sha256": _sha_file(HERE / "pool_transport_wrapper.py"),
        "wrapper_expected_sha256": WRAPPER_SHA_EXPECTED,
        "explainer_py_sha256": _sha_file(ROOT / "beaconxai" / "explainer.py"),
        "run_preflight_sha256": _sha_file(HERE / "run_preflight.py"),
        "report_sha256": _sha_file(HERE / "report.json"),
        "policy_val_sha256": _sha_file(HERE / "policy_daphnet_val.json"),
        "metadata": meta_files,
        "split_hashes": split_sha,
        "excluded_subjects_no_freeze": sorted(EXCLUDED_SUBJECTS),
        "excluded_records_no_freeze": sorted(EXCLUDED_RECORDS),
        "gate": {k: v["pass"] for k, v in gm.items()},
        "gate_all_pass": gate_all_pass,
        "abort_reasons": abort_reasons,
        "failed_gate_conditions": failed_gate_names,
        "TEST_blind": True,
        "note": (
            "Amendment 1 preflight gate PASS: candidate ready for human lock; "
            "TEST still unread and unburned."
            if gate_all_pass else
            "Amendment 1 preflight did not pass; STOP. Do not burn TEST; no lock authorized."
        ),
    }
    _write_json(HERE / "LOCK_MANIFEST_DRAFT.json", lock)

    # Markdown report
    def g(name: str) -> str:
        return "PASS" if gm[name]["pass"] else "FAIL"

    vm = val_summary
    lines = [
        "# UCI 245 Daphnet TRAIN-only preflight report — Amendment 1",
        "",
        f"**Outcome:** `{status}`",
        f"**No-burn gate:** {'PASS' if gate_all_pass else 'FAIL / ABORT'} "
        "(fit/donor/val only; TEST S01/S09 never extracted, opened, parsed).",
        "",
        f"- Amendment 1: exclude S04/S10 (documented zero freeze) from all arms; fit {{S02,S03}} / donor {{S05,S06}} / val {{S07,S08}}; TEST {{S01,S09}} unchanged.",
        f"- Protocol draft SHA-256: `{out['protocol_draft_sha256']}`",
        f"- Protocol amendment 1 SHA-256: `{out.get('protocol_amendment_1_sha256')}`",
        f"- Zip SHA-256: `{zip_sha}` ({zip_bytes} bytes; 17-file set verified)",
        f"- Source: UCI 245, DOI {api['dataset_doi']}, license CC BY 4.0; citation Baechlin et al. IEEE TITB 2010.",
        f"- TEST records opened: **0** (guard rejects S01R01, S01R02, S09R01).",
        "",
        "## Layout / format / sampling rate",
        "- 11 whitespace-separated numeric columns: time (ms), 9 accelerometer channels (mg), annotation {0,1,2}; no header.",
        "- Channel used: 0-based column 2 = ankle vertical acceleration. Per-record z-score (ddof=0), T=128.",
        "- 64 Hz verified from time column for all 12 Amendment 1 records: integer-ms stamps alternate 15/16 ms, mean 15.625 ms; median 16 ms within 0.5 ms tolerance; 0% |dt-median|>1 ms. PASS.",
        "- Labels: code 0 excluded; code 1 no-freeze -> y=0; code 2 freeze -> y=1; keep iff zero code-0 and >=103/128 of one code; mixed discarded.",
        "",
        "## Counts (available windows, sampled after caps)",
        "| arm | records | avail y=0 | avail y=1 | sampled y=0 | sampled y=1 | sampled n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("fit", "donor", "val"):
        ai = arm_info[arm]
        lines.append(
            f"| {arm} | {len(arms[arm])} | {ai['available_by_class']['0']} | "
            f"{ai['available_by_class']['1']} | {ai['sampled_by_class']['0']} | "
            f"{ai['sampled_by_class']['1']} | {ai['sampled_total']} |"
        )
    lines += [
        "",
        "Window exclusions (derived): " + ", ".join(
            f"{arm}: full={arm_window_stats[arm]['total_full_windows']}, "
            f"code0={arm_window_stats[arm]['discard_has_code0']}, "
            f"mixed={arm_window_stats[arm]['discard_mixed']}, "
            f"flat={arm_window_stats[arm]['discard_flat_window']}, "
            f"pure_y0={arm_window_stats[arm]['pure_all_code1']}, "
            f"pure_y1={arm_window_stats[arm]['pure_all_code2']}"
            for arm in ("fit", "donor", "val")
        ) + ".",
        "",
        "## Gate / blockers",
    ]
    for b in out["blockers"]:
        lines.append(f"- {b}")
    lines += [
        "",
        "Donor class availability: " + json.dumps(donor_by_class),
        "",
        "## Model",
        f"- `extra_trees_current12`: 300 trees seed 20261219; fit windows {len(fit_y)} (y=0 {int(np.sum(fit_y==0))}, y=1 {int(np.sum(fit_y==1))}); fit accuracy {fit_acc:.4f}.",
        "",
        "## Val metrics" + ("" if not precheck_abort else " (DIAGNOSTIC ONLY due to precheck abort)"),
        f"- val accuracy: {vm['accuracy']:.4f} ({vm['accuracy_correct']}/{vm['n_cases']})",
        f"- issued: {vm['n_issued']}/{vm['n_cases']} = {vm['issued_fraction']:.4f}",
        f"- L3+^pool: {vm['L3plus_count']}/{vm['n_cases']} = {vm['L3plus_rate']:.4f}",
        f"- transport among issued: {vm['transport_issued_count']}/{vm['n_issued']} = {vm['transport_issued_rate']:.4f}",
        f"- specificity among issued: {vm['specificity_issued_count']}/{vm['n_issued']} = {vm['specificity_issued_rate']:.4f}",
        f"- L4+^pool: {vm['L4plus_count']}; L5+^pool: {vm['L5plus_count']} (secondary)",
        f"- failure reasons: {vm['failure_reasons']}",
        f"- per-class: {vm['per_class']}",
        f"- per-subject: {vm['per_subject']}",
        f"- per-record: {vm['per_record']}",
        f"- pooled donor distinct records per issued card: {vm['pooled_distinct_donor_records_issued']}",
        "",
        "## Gate conditions (pre-registered; G2 default 0.35)",
        "| condition | value | threshold | pass |",
        "|---|---:|---|---|",
        f"| G1 val accuracy | {gm['G1_val_acc_ge_0.75']['value']:.4f} | >=0.75 | {g('G1_val_acc_ge_0.75')} |",
        f"| G2 val L3+^pool | {gm['G2_val_L3plus_ge_0.35']['value']:.4f} ({gm['G2_val_L3plus_ge_0.35']['count']}/{gm['G2_val_L3plus_ge_0.35']['denom']}) | >=0.35 | {g('G2_val_L3plus_ge_0.35')} |",
        f"| G3 transport among issued | {gm['G3_transport_issued_ge_0.50']['value']:.4f} ({gm['G3_transport_issued_ge_0.50']['count']}/{gm['G3_transport_issued_ge_0.50']['denom']}) | >=0.50 | {g('G3_transport_issued_ge_0.50')} |",
        f"| G4 specificity among issued | {gm['G4_specificity_issued_ge_0.85']['value']:.4f} ({gm['G4_specificity_issued_ge_0.85']['count']}/{gm['G4_specificity_issued_ge_0.85']['denom']}) | >=0.85 | {g('G4_specificity_issued_ge_0.85')} |",
        f"| G5 issued count/fraction | {gm['G5_issued_count_and_fraction']['issued_count']} / {gm['G5_issued_count_and_fraction']['issued_fraction']:.4f} | >=20 and >=0.50 | {g('G5_issued_count_and_fraction')} |",
        f"- G2 boundary 0.30 descriptive: {gm['G2_val_L3plus_ge_0.35']['boundary_0.30_pass_descriptive_only']}",
        f"- numeric_all_pass={numeric_all_pass}; precheck_abort={precheck_abort}; **gate_all_pass={gate_all_pass}**",
        "",
        "## Fixed gate-blind margin policy (val descriptive only)",
        f"- n={policy['n']}, K=ceil(0.25n)={policy['K']}, selected_issued={policy['selected_issued']}, hits={policy['selected_hits_L3plus']}, precision={policy['precision_hits_over_K']:.4f}, coverage={policy['coverage_issued_over_n']:.4f}, all_K_issued={policy['all_K_issued']}, descriptive_pass={policy['criterion2_descriptive_pass_ge0.80']}",
        f"- random top-25% control: {rand_policy['hits_over_K']}",
        f"- label-permutation fit control: val accuracy {perm_val_acc:.4f}",
        "",
        "## Artifacts",
        "- report.json, policy_daphnet_val.json, LOCK_MANIFEST_DRAFT.json, BLOCKERS.md, RUN_LOG.md, AMENDMENT_1_PREFLIGHT_REPORT.md",
        "- model_extra_trees_current12_daphnet_amendment1.pkl, donor_windows_daphnet_amendment1.npz",
        "- initial_split_ABORT_archive/ preserves the pre-amendment ABORT run.",
        "- No TEST file extracted/read. No commit. Lock only if gate_all_pass.",
    ]
    (HERE / "TRAIN_PREFLIGHT_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(status)
    print(f"acc={vm['accuracy']:.4f} L3={vm['L3plus_rate']:.4f} "
          f"issued={vm['n_issued']}/{vm['n_cases']} "
          f"transp={vm['transport_issued_rate']:.4f} "
          f"spec={vm['specificity_issued_rate']:.4f}")
    print(f"policy K={policy['K']} prec={policy['precision_hits_over_K']:.4f} "
          f"cov={policy['coverage_issued_over_n']:.4f} "
          f"gate_all_pass={gate_all_pass}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
