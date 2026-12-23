#!/usr/bin/env python3
"""GT-BEACON synthetic bench runner (PROTOCOL.md, FROZEN 23 Dec 2026).

Scope: bench-validity only. No aeon, no dataset loader, no TEST, no edits to
beaconxai/*; new files only under artifacts/gt_bench_2026_12_25/.

Mechanical evaluation of the pre-registered rules; no manual override.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import (  # noqa: E402
    BeaconConfig,
    BeaconExplainer,
    _splice_intervals,
)
from sklearn.ensemble import ExtraTreesClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import generator as gen  # noqa: E402

BASE = gen.BASE
T = gen.T
L_STAR = gen.L_STAR
BOOT_SEED = 20261225
N_BOOT = 2000
CPU_CAP_SECONDS = 1.5 * 3600.0
ERROR_RATE_CAP = 0.05

MODEL_BY_FAMILY = {
    "F1": "logreg_flat",
    "F2": "extra_trees_current12",
    "F3": "logreg_flat",
}
CODE_FILES = ("generator.py", "run_gt_bench.py", "audit_selector.py")


class FeatureExtraTrees:
    """Local semantics-identical copy of the F7 adapter (no aeon import)."""

    def __init__(self, n_estimators: int = 300, seed: int = 20261219):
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


def make_model(name: str, X: np.ndarray, y: np.ndarray) -> Any:
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "extra_trees_current12":
        return FeatureExtraTrees(300, 20261219).fit(X, y)
    raise ValueError(f"unknown model {name}")


def config_of_record(selector: str = "ranked_cal") -> BeaconConfig:
    return BeaconConfig(
        lengths=(5, 7, 9, 12, 16, 20, 24),
        budget=25,
        n_random=100,
        specificity_threshold=0.10,
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=5,
        delay_fraction=0.10,
        selector=selector,
        max_changed_fraction=0.35,
        max_intervals=1,
        beam_width=15,
        candidate_selection="length_balanced",
    )


def blind_select(candidates: list[dict[str, Any]]) -> list[list[int]]:
    """Gate-blind mask selection: argmin by (total_samples, intervals) only.

    Reads exactly two candidate fields: total_samples and intervals.
    No W, no gate, no post-edit field, no issued field.
    """
    if not candidates:
        return []
    best = min(
        candidates,
        key=lambda c: (
            int(c["total_samples"]),
            tuple(tuple(int(v) for v in iv) for iv in c["intervals"]),
        ),
    )
    return [[int(a), int(b)] for a, b in best["intervals"]]


def mask_from_intervals(intervals: list[list[int]] | list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(T, dtype=bool)
    for a, b in intervals:
        a, b = int(a), int(b)
        if 0 <= a < b <= T:
            m[a:b] = True
    return m


def istar_mask(start: int) -> np.ndarray:
    m = np.zeros(T, dtype=bool)
    s = int(start)
    m[s:s + L_STAR] = True
    return m


def iou_mask(m: np.ndarray, istar: np.ndarray) -> float:
    inter = int(np.sum(m & istar))
    union = int(np.sum(m | istar))
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def iou_intervals(intervals: list[list[int]] | list[tuple[int, int]], istar: np.ndarray) -> float:
    return iou_mask(mask_from_intervals(intervals), istar)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def check_freeze(require_audit: bool = True) -> dict[str, Any]:
    """Abort unless protocol/code/audit hashes match the frozen records."""
    proto = HERE / "PROTOCOL.md"
    proto_hash_file = HERE / "protocol_sha256.txt"
    if not proto.exists() or not proto_hash_file.exists():
        raise RuntimeError("PROTOCOL.md or protocol_sha256.txt missing")
    want = proto_hash_file.read_text().strip().split()[0]
    got = sha256_file(proto)
    if got != want:
        raise RuntimeError(f"protocol hash mismatch: {got} != {want}")
    code_file = HERE / "code_sha256.json"
    if not code_file.exists():
        raise RuntimeError("code_sha256.json missing")
    code_record = json.loads(code_file.read_text())
    code_now = {name: sha256_file(HERE / name) for name in CODE_FILES}
    if code_record.get("files") != code_now:
        raise RuntimeError(
            f"code hash mismatch: record={code_record.get('files')} now={code_now}"
        )
    out = {"protocol_sha256": got, "code_sha256": code_now}
    if require_audit:
        audit_file = HERE / "audit.json"
        if not audit_file.exists():
            raise RuntimeError("audit.json missing; audit must pass before scoring")
        audit = json.loads(audit_file.read_text())
        if not audit.get("pass"):
            raise RuntimeError("audit.json pass != true; refusing to score")
        if audit.get("code_sha256") != code_now:
            raise RuntimeError("audit.json code hashes do not match current code")
        out["audit"] = audit
    return out


def verify_data_hashes(fams: dict[int, dict[str, Any]]) -> dict[str, str]:
    rec_file = HERE / "data_sha256.json"
    if not rec_file.exists():
        raise RuntimeError("data_sha256.json missing; run generator.py first")
    want = json.loads(rec_file.read_text())
    got: dict[str, str] = {}
    for f, d in fams.items():
        got.update(gen.data_hashes(d))
    if got != want:
        mism = [k for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
        raise RuntimeError(f"data hash mismatch on {mism[:10]}")
    return got


# ---------------------------------------------------------------------------
# Validation guards I1-I3 (no cards)
# ---------------------------------------------------------------------------
def compute_val_guards(family_idx: int, model: Any, d: dict[str, Any]) -> dict[str, Any]:
    fam = gen.FAMILIES[family_idx]
    val_X, val_y = d["val_X"], d["val_y"]
    probs = np.asarray(model.predict_proba(val_X), dtype=float)
    pred = np.argmax(probs, axis=1)
    recall0 = float(np.mean(pred[val_y == 0] == 0))
    recall1 = float(np.mean(pred[val_y == 1] == 1))
    bal_acc = 0.5 * (recall0 + recall1)
    I1 = bal_acc >= 0.65

    class0_mask = d["donor_y"] == 0
    class0_donors = d["donor_X"][class0_mask]
    assert class0_donors.shape[0] == 90
    val_c1 = np.flatnonzero(val_y == 1)
    assert len(val_c1) == 60
    flips_full = 0
    flips_part = 0
    part_len = 4 if fam in ("F1", "F3") else 8
    for idx in val_c1.tolist():
        x = val_X[idx]
        s = int(d["val_start"][idx])
        dist = np.mean((class0_donors - x[None]) ** 2, axis=(1, 2))
        nearest = int(np.argmin(dist))
        donor = class0_donors[nearest]
        ed_full = _splice_intervals(x, donor, [(s, s + L_STAR)], taper=2)
        p_full = np.argmax(model.predict_proba(ed_full[None])[0])
        if int(p_full) == 0:
            flips_full += 1
        ed_part = _splice_intervals(x, donor, [(s, s + part_len)], taper=2)
        p_part = np.argmax(model.predict_proba(ed_part[None])[0])
        if int(p_part) == 0:
            flips_part += 1
    i2_rate = flips_full / 60.0
    i3_rate = flips_part / 60.0
    I2 = i2_rate >= 0.60
    I3 = i3_rate < 0.40
    return {
        "I1_balanced_val_accuracy": bal_acc,
        "I1_class0_recall": recall0,
        "I1_class1_recall": recall1,
        "I1_pass": bool(I1),
        "I2_flip_rate": i2_rate,
        "I2_n_flipped": int(flips_full),
        "I2_pass": bool(I2),
        "I3_flip_rate": i3_rate,
        "I3_n_flipped": int(flips_part),
        "I3_partial_interval_len": int(part_len),
        "I3_pass": bool(I3),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _rho(level: np.ndarray, iou: np.ndarray) -> tuple[float, bool]:
    if len(level) < 2 or np.std(level) == 0 or np.std(iou) == 0:
        return 0.0, False
    r = spearmanr(level, iou).statistic
    if not np.isfinite(r):
        return 0.0, False
    return float(r), True


def stratified_bootstrap(
    level: np.ndarray,
    iou: np.ndarray,
    rec_off: np.ndarray,
    rec_blind: np.ndarray,
    strata: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups = {int(k): np.flatnonzero(strata == k) for k in sorted(set(strata.tolist()))}
    rhos = []
    deltas = []
    n_undef = 0
    diff = rec_off.astype(float) - rec_blind.astype(float)
    for _ in range(n_boot):
        idxs = []
        for k, base in groups.items():
            draw = rng.integers(0, len(base), size=len(base))
            idxs.append(base[draw])
        idx = np.concatenate(idxs)
        r, ok = _rho(level[idx], iou[idx])
        if not ok:
            n_undef += 1
        rhos.append(r)
        deltas.append(float(np.mean(diff[idx])))
    rhos_a = np.asarray(rhos, dtype=float)
    deltas_a = np.asarray(deltas, dtype=float)
    return {
        "rho_boot_ci95": [float(np.percentile(rhos_a, 2.5)), float(np.percentile(rhos_a, 97.5))],
        "delta_boot_ci95": [float(np.percentile(deltas_a, 2.5)), float(np.percentile(deltas_a, 97.5))],
        "n_boot": int(n_boot),
        "n_rho_undefined_set0": int(n_undef),
        "boot_seed": int(seed),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    issued = np.asarray([bool(r["issued"]) for r in rows])
    level = np.asarray([int(r["verification_level"]) for r in rows])
    iou = np.asarray([float(r["IoU"]) for r in rows])
    rec = np.asarray([float(r["recovery"]) for r in rows])
    spurious = np.asarray([bool(r["spurious"]) for r in rows])
    W_vals = [r["W"] for r in rows if r["W"] is not None]
    counts = Counter(level.tolist())
    l4 = level >= 4
    l1 = level == 1
    l4_n = int(np.sum(l4))
    l1_n = int(np.sum(l1))
    rec_l4 = float(np.mean(rec[l4])) if l4_n else None
    rec_l1 = float(np.mean(rec[l1])) if l1_n else None
    return {
        "n": int(n),
        "issued_rate": float(np.mean(issued)),
        "mean_IoU": float(np.mean(iou)),
        "recovery_rate": float(np.mean(rec)),
        "mean_level": float(np.mean(level)),
        "level_counts": {f"L{k}": int(counts.get(k, 0)) for k in range(6)},
        "mean_W_issued": float(np.mean(W_vals)) if W_vals else None,
        "spurious_rate_issued": float(np.mean(spurious[issued])) if np.any(issued) else None,
        "n_L4plus": l4_n,
        "recovery_L4plus": rec_l4,
        "spurious_rate_L4plus": (1.0 - rec_l4) if rec_l4 is not None else None,
        "n_L1": l1_n,
        "recovery_L1": rec_l1,
        "L4plus_minus_L1_recovery": (rec_l4 - rec_l1)
        if (rec_l4 is not None and rec_l1 is not None) else None,
        "mean_IoU_blind": float(np.mean([float(r["blind_IoU"]) for r in rows])),
        "recovery_blind_rate": float(np.mean([float(r["blind_recovery"]) for r in rows])),
        "issued_blind_rate": float(np.mean([bool(r["blind_issued"]) for r in rows])),
        "mean_b1_baseline": float(np.mean([float(r["b1_recovery"]) for r in rows])),
        "mean_b2_baseline": float(np.mean([float(r["b2_recovery"]) for r in rows])),
        "mean_b3_oracle": float(np.mean([float(r["b3_recovery"]) for r in rows])),
    }


def disagreement_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    table = Counter()
    interval_diff = 0
    both_issued = 0
    for r in rows:
        a = int(bool(r["recovery"]))
        b = int(bool(r["blind_recovery"]))
        table[f"{a}{b}"] += 1
        if r["issued"] and r["blind_issued"]:
            both_issued += 1
            if r["intervals"] != r["blind_intervals"]:
                interval_diff += 1
    return {
        "official_recovery_blind_recovery_counts": {
            k: int(table.get(k, 0)) for k in ("00", "01", "10", "11")
        },
        "both_issued_n": int(both_issued),
        "both_issued_mask_differs_n": int(interval_diff),
    }


def evaluate_family_rules(family_stats: dict[str, Any], family_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rho = float(family_stats["rho"])
    ci_lo = float(family_stats["rho_ci95"][0])
    l4_n = int(family_stats["n_L4plus"])
    l4_rec = family_stats["recovery_L4plus"]
    rho_clause = bool(rho >= 0.30 and ci_lo > 0.0)
    l4_clause = bool(l4_n >= 20 and l4_rec is not None and l4_rec >= 0.60)
    h1_family_pass = bool(rho_clause and l4_clause)
    delta = float(family_stats["delta_true"])
    delta_lo = float(family_stats["delta_ci95"][0])
    h2_family_pass = bool(delta >= 0.10 and delta_lo > 0.0)
    return {
        "rho": rho,
        "rho_ci95_lower": ci_lo,
        "rho_clause": rho_clause,
        "n_L4plus": l4_n,
        "recovery_L4plus": l4_rec,
        "L4plus_clause": l4_clause,
        "H1_family_pass": h1_family_pass,
        "delta_true": delta,
        "delta_ci95_lower": delta_lo,
        "H2_family_pass": h2_family_pass,
    }


def compute_b1(length: int, istar: np.ndarray) -> float:
    if length <= 0:
        return 0.0
    starts = np.random.default_rng(BOOT_SEED).integers(0, T - length + 1, size=20000)
    s0 = int(np.flatnonzero(istar)[0])
    ov = np.maximum(0, np.minimum(starts + length, s0 + L_STAR) - np.maximum(starts, s0))
    union = length + L_STAR - ov
    return float(np.mean(ov / union >= 0.5))


def compute_b2(candidates: list[dict[str, Any]], f: int, k: int, slot: int, istar: np.ndarray) -> float:
    if not candidates:
        return 0.0
    rng = np.random.default_rng(BOOT_SEED + 100000 * f + 1000 * k + slot)
    idx = int(rng.integers(0, len(candidates)))
    return float(iou_intervals(candidates[idx]["intervals"], istar) >= 0.5)


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def main() -> None:
    t_wall0 = time.perf_counter()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    cpu0 = ru0.ru_utime + ru0.ru_stime
    log_path = HERE / "run.log"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)
        log_path.write_text("\n".join(log_lines) + "\n")

    log("GT-BEACON bench runner starting (scope: bench-validity only)")
    freeze = check_freeze(require_audit=True)
    log(f"freeze OK protocol_sha256={freeze['protocol_sha256']}")
    audit = freeze["audit"]
    log(f"audit pass={audit.get('pass')} items={list(audit.keys())}")

    fams, _ = gen.generate_all(write=False)
    data_hashes = verify_data_hashes(fams)
    log(f"data hashes OK ({len(data_hashes)} arrays)")

    models: dict[int, Any] = {}
    val_guards: dict[str, Any] = {}
    queries: dict[int, dict[str, Any]] = {}
    static_ok = True
    for f in range(3):
        fam = gen.FAMILIES[f]
        d = fams[f]
        t0 = time.perf_counter()
        model = make_model(MODEL_BY_FAMILY[fam], d["fit_X"], d["fit_y"])
        fit_s = time.perf_counter() - t0
        models[f] = model
        g = compute_val_guards(f, model, d)
        g["model"] = MODEL_BY_FAMILY[fam]
        g["fit_seconds"] = float(fit_s)
        q = gen.select_queries(model, d)
        queries[f] = q
        g["query_availability"] = q["availability"]
        g["min_per_stratum_ok"] = bool(q["min_per_stratum_ok"])
        g["n_query"] = int(len(q["query_X"]))
        static_pass = bool(g["I1_pass"] and g["I2_pass"] and g["I3_pass"] and g["min_per_stratum_ok"])
        g["static_guards_pass"] = static_pass
        static_ok = static_ok and static_pass
        val_guards[fam] = g
        log(
            f"{fam}: fit={fit_s:.2f}s I1 bal_acc={g['I1_balanced_val_accuracy']:.3f} "
            f"pass={g['I1_pass']} I2 flip={g['I2_flip_rate']:.3f} pass={g['I2_pass']} "
            f"I3 flip={g['I3_flip_rate']:.3f} pass={g['I3_pass']} "
            f"n_query={g['n_query']} min_ok={g['min_per_stratum_ok']}"
        )

    rows_by_family: dict[str, list[dict[str, Any]]] = {fam: [] for fam in gen.FAMILIES}
    guards_by_family: dict[str, Any] = {}
    cap_breach = False
    error_rate_breach = False
    stopped_before_scoring = not static_ok
    total_windows = 0
    total_errors = 0

    if stopped_before_scoring:
        log("STATIC VALIDATION GUARD FAILURE -> BENCH_UNUSABLE; no cards generated (STOP).")
        for fam in gen.FAMILIES:
            g = dict(val_guards[fam])
            g["b_pass"] = None
            g["bench_valid"] = False
            guards_by_family[fam] = g
    else:
        for f in range(3):
            fam = gen.FAMILIES[f]
            d = fams[f]
            q = queries[f]
            qX = q["query_X"]
            q_stratum = q["query_stratum"]
            q_slot = q["query_slot"]
            q_pool = q["query_pool_index"]
            q_starts = q["query_istar_start"]
            ex = BeaconExplainer(
                models[f],
                d["donor_X"],
                d["donor_y"],
                classes=[0, 1],
                config=config_of_record("ranked_cal"),
            )

            def _forbidden(*a: Any, **k: Any) -> None:
                raise RuntimeError("explain_best_target must never be called")

            ex.explain_best_target = _forbidden  # type: ignore[method-assign]
            fam_t0 = time.perf_counter()
            n_q = len(qX)
            for qi in range(n_q):
                total_windows += 1
                k = int(q_stratum[qi])
                slot = int(q_slot[qi])
                seed = BASE + 100000 * f + 1000 * k + slot
                s = int(q_starts[qi])
                istar = istar_mask(s)
                base_row: dict[str, Any] = {
                    "family": fam,
                    "family_idx": int(f),
                    "stratum": k,
                    "slot": slot,
                    "pool_index": int(q_pool[qi]),
                    "istar_start": s,
                    "istar": [s, s + L_STAR],
                    "seed": int(seed),
                    "target": 0,
                    "source_id": slot,
                    "b3_recovery": 1.0,
                }
                try:
                    ex.config.seed = int(seed)
                    calls0 = ex.model_calls
                    tw0 = time.perf_counter()
                    card = ex.explain(qX[qi], target=0, source_id=slot)
                    sec = time.perf_counter() - tw0
                    if card.predicted_class != 1:
                        raise RuntimeError(
                            f"query window not predicted class 1: {card.predicted_class}"
                        )
                    if card.target_class != 0 or card.selector != "ranked_cal":
                        raise RuntimeError("unexpected card target/selector")
                    intervals = [[int(a), int(b)] for a, b in card.intervals]
                    m = mask_from_intervals(intervals)
                    iou = iou_mask(m, istar)
                    rec = float(iou >= 0.5)
                    blind_intervals = blind_select(card.candidates)
                    blind_issued = bool(card.candidates)
                    blind_iou = iou_mask(mask_from_intervals(blind_intervals), istar)
                    blind_rec = float(blind_iou >= 0.5)
                    length = int(sum(int(b) - int(a) for a, b in intervals))
                    b1 = compute_b1(length, istar)
                    b2 = compute_b2(card.candidates, f, k, slot, istar)
                    row = dict(base_row)
                    row.update({
                        "issued": bool(card.issued),
                        "intervals": intervals,
                        "verification_level": int(card.verification_level),
                        "W": card.working_confidence,
                        "IoU": float(iou),
                        "recovery": rec,
                        "spurious": bool(card.issued and rec == 0.0),
                        "blind_issued": blind_issued,
                        "blind_intervals": blind_intervals,
                        "blind_IoU": float(blind_iou),
                        "blind_recovery": blind_rec,
                        "gates": card.gates,
                        "failure_reason": card.failure_reason,
                        "counts": card.counts,
                        "model_calls": int(ex.model_calls - calls0),
                        "n_candidates": int(len(card.candidates)),
                        "seconds": float(sec),
                        "error": None,
                        "b1_recovery": b1,
                        "b2_recovery": b2,
                        "predicted_class": int(card.predicted_class),
                        "card": card.to_dict(),
                    })
                    rows_by_family[fam].append(json_safe(row))
                except Exception as exc:  # noqa: BLE001
                    total_errors += 1
                    row = dict(base_row)
                    row.update({
                        "issued": False,
                        "intervals": [],
                        "verification_level": 0,
                        "W": None,
                        "IoU": 0.0,
                        "recovery": 0.0,
                        "spurious": False,
                        "blind_issued": False,
                        "blind_intervals": [],
                        "blind_IoU": 0.0,
                        "blind_recovery": 0.0,
                        "gates": {},
                        "failure_reason": f"exception:{type(exc).__name__}",
                        "counts": {},
                        "model_calls": 0,
                        "n_candidates": 0,
                        "seconds": 0.0,
                        "error": str(exc),
                        "b1_recovery": 0.0,
                        "b2_recovery": 0.0,
                        "predicted_class": 1,
                        "card": None,
                    })
                    rows_by_family[fam].append(json_safe(row))
                if (qi + 1) % 40 == 0 or qi + 1 == n_q:
                    log(f"{fam}: {qi + 1}/{n_q} cards done ({time.perf_counter() - fam_t0:.1f}s wall)")

            # Guard (b) difficulty, mechanical from official cards.
            fam_rows = rows_by_family[fam]
            b_by_stratum: dict[str, Any] = {}
            b_pass = False
            for k in range(3):
                sr = [r for r in fam_rows if int(r["stratum"]) == k]
                issued_rate = float(np.mean([bool(r["issued"]) for r in sr])) if sr else 0.0
                l1_recovery = float(np.mean([float(r["recovery"]) for r in sr])) if sr else 0.0
                cond = [float(r["recovery"]) for r in sr if r["issued"]]
                cond_rec = float(np.mean(cond)) if cond else None
                ok = bool(0.20 <= l1_recovery <= 0.70 and issued_rate >= 0.30)
                b_by_stratum[f"stratum_{k}"] = {
                    "n": len(sr),
                    "issued_rate": issued_rate,
                    "L1_recovery_all_windows": l1_recovery,
                    "recovery_conditional_on_issued": cond_rec,
                    "in_range_0.20_0.70": bool(0.20 <= l1_recovery <= 0.70),
                    "issued_rate_ge_0.30": bool(issued_rate >= 0.30),
                    "stratum_pass": ok,
                }
                b_pass = b_pass or ok
            g = dict(val_guards[fam])
            g["b_by_stratum"] = b_by_stratum
            g["b_pass"] = bool(b_pass)
            g["bench_valid"] = bool(g["static_guards_pass"] and b_pass)
            guards_by_family[fam] = g
            log(f"{fam}: guard (b) pass={b_pass} by_stratum={json.dumps(b_by_stratum)}")
            ru = resource.getrusage(resource.RUSAGE_SELF)
            cpu_now = (ru.ru_utime + ru.ru_stime) - cpu0
            log(f"{fam}: cumulative CPU={cpu_now:.1f}s cap={CPU_CAP_SECONDS:.0f}s")
            if cpu_now > CPU_CAP_SECONDS:
                cap_breach = True
                log("CPU CAP BREACH -> STOP")
                break

    ru_end = resource.getrusage(resource.RUSAGE_SELF)
    cpu_total = (ru_end.ru_utime + ru_end.ru_stime) - cpu0
    wall_total = time.perf_counter() - t_wall0
    if wall_total > 2.0 * 24 * 3600:
        cap_breach = True
    if total_windows > 0 and total_errors / total_windows > ERROR_RATE_CAP:
        error_rate_breach = True

    bench_valid = bool(
        static_ok
        and (not stopped_before_scoring)
        and (not cap_breach)
        and (not error_rate_breach)
        and all(guards_by_family[fam]["bench_valid"] for fam in gen.FAMILIES)
    )

    # Per-family statistics and rule evaluation.
    family_reports: dict[str, Any] = {}
    family_eval: dict[str, Any] = {}
    for fam in gen.FAMILIES:
        fam_rows = rows_by_family[fam]
        if not fam_rows:
            family_reports[fam] = {
                "guard": guards_by_family[fam],
                "n_rows": 0,
                "note": "no cards generated (static guard failure / STOP)",
            }
            continue
        pooled = summarize_rows(fam_rows)
        by_stratum = {
            f"stratum_{k}": summarize_rows([r for r in fam_rows if int(r["stratum"]) == k])
            for k in range(3)
        }
        level = np.asarray([int(r["verification_level"]) for r in fam_rows])
        iou = np.asarray([float(r["IoU"]) for r in fam_rows])
        rec_off = np.asarray([float(r["recovery"]) for r in fam_rows])
        rec_blind = np.asarray([float(r["blind_recovery"]) for r in fam_rows])
        strata = np.asarray([int(r["stratum"]) for r in fam_rows])
        rho, rho_defined = _rho(level, iou)
        boot = stratified_bootstrap(level, iou, rec_off, rec_blind, strata)
        delta_true = float(np.mean(rec_off - rec_blind))
        fail_counts = Counter(r["failure_reason"] for r in fam_rows)
        fam_stats = {
            "rho": rho,
            "rho_defined": bool(rho_defined),
            "rho_ci95": boot["rho_boot_ci95"],
            "delta_true": delta_true,
            "delta_ci95": boot["delta_boot_ci95"],
            "bootstrap": boot,
            "n_L4plus": pooled["n_L4plus"],
            "recovery_L4plus": pooled["recovery_L4plus"],
        }
        doc = {
            "guard": guards_by_family[fam],
            "n_rows": len(fam_rows),
            "endpoints": {"pooled": pooled, "by_stratum": by_stratum},
            "baselines": {
                "B1_geometry_matched_random": pooled["mean_b1_baseline"],
                "B2_uniform_random_candidate": pooled["mean_b2_baseline"],
                "B3_oracle_Istar": pooled["mean_b3_oracle"],
                "B4_unissued_recovery0": "by construction (non-issued rows have recovery 0)",
            },
            "statistics": fam_stats,
            "disagreement": disagreement_table(fam_rows),
            "failure_reasons": dict(sorted(fail_counts.items())),
        }
        family_reports[fam] = doc
        family_eval[fam] = evaluate_family_rules(fam_stats, fam_rows)

    # Hypothesis verdicts (mechanical, one-shot, one-directional).
    hyp: dict[str, Any] = {
        "H1": None,
        "H2": None,
        "H1_families_pass": [],
        "H2_families_pass": [],
        "evaluated": False,
        "no_hypothesis_claim_reason": None,
    }
    if bench_valid:
        n_h1 = sum(1 for v in family_eval.values() if v["H1_family_pass"])
        n_rho = sum(1 for v in family_eval.values() if v["rho_clause"])
        n_h2 = sum(1 for v in family_eval.values() if v["H2_family_pass"])
        if n_h1 >= 2:
            h1 = "PASS"
        elif n_rho < 2:
            h1 = "FAIL"
        else:
            h1 = "PARTIAL"
        h2 = "PASS" if n_h2 >= 2 else "FAIL"
        hyp.update({
            "H1": h1,
            "H2": h2,
            "H1_families_pass": [fam for fam, v in family_eval.items() if v["H1_family_pass"]],
            "H1_rho_clause_families": [fam for fam, v in family_eval.items() if v["rho_clause"]],
            "H1_L4plus_clause_families": [fam for fam, v in family_eval.items() if v["L4plus_clause"]],
            "H2_families_pass": [fam for fam, v in family_eval.items() if v["H2_family_pass"]],
            "n_H1_families_pass": int(n_h1),
            "n_H1_rho_clause": int(n_rho),
            "n_H2_families_pass": int(n_h2),
            "evaluated": True,
        })
        if h1 == "PASS" or h2 == "PASS":
            verdict = "BENCH_POSITIVE"
        else:
            verdict = "BENCH_NEGATIVE"
    else:
        verdict = "BENCH_UNUSABLE"
        hyp["no_hypothesis_claim_reason"] = (
            "bench-valid gate failed or run stopped; no hypothesis claim made"
        )

    stop_reason = None
    if cap_breach:
        stop_reason = "cap_breach"
    elif error_rate_breach:
        stop_reason = "exception_rate_gt_5pct"
    elif stopped_before_scoring:
        stop_reason = "static_validation_guard_failure"

    report = {
        "meta": {
            "protocol": "artifacts/gt_bench_2026_12_25/PROTOCOL.md",
            "scope_label": "bench-validity only",
            "frozen": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": freeze["protocol_sha256"],
            "code_sha256": freeze["code_sha256"],
            "data_sha256": data_hashes,
            "audit": audit,
            "python": sys.version,
            "platform": platform.platform(),
            "cpu_seconds": float(cpu_total),
            "wall_seconds": float(wall_total),
            "cpu_cap_seconds": float(CPU_CAP_SECONDS),
            "total_query_windows": int(total_windows),
            "total_errors": int(total_errors),
            "error_rate": (total_errors / total_windows) if total_windows else 0.0,
            "cap_breach": bool(cap_breach),
            "error_rate_breach": bool(error_rate_breach),
            "stopped_before_scoring": bool(stopped_before_scoring),
            "stop_reason": stop_reason,
            "execute_command": " ".join(sys.argv),
        },
        "bench_valid_gate": {
            "bench_valid": bool(bench_valid),
            "families": {fam: guards_by_family[fam] for fam in gen.FAMILIES},
        },
        "verdict": verdict,
        "hypotheses": hyp,
        "family_rule_evaluation": family_eval,
        "families": family_reports,
        "rows": [r for fam in gen.FAMILIES for r in rows_by_family[fam]],
    }
    (HERE / "report.json").write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2) + "\n"
    )

    # summary.md
    lines = [
        "# GT-BEACON synthetic bench — summary",
        "",
        "**Scope label (binding): bench-validity only.** No real-data claim, no "
        "CLAIMS.md change, no submission decision.",
        "",
        f"- Probe frozen: `PROTOCOL.md` SHA-256 `{freeze['protocol_sha256']}`",
        f"- Verdict: **{verdict}**",
        f"- Bench-valid gate: **{'PASS' if bench_valid else 'FAIL'}**",
        f"- H1: **{hyp['H1']}**; H2: **{hyp['H2']}**",
        f"- CPU {cpu_total:.1f}s (cap {CPU_CAP_SECONDS:.0f}s), wall {wall_total:.1f}s, "
        f"query windows {total_windows}, errors {total_errors}",
        f"- Stop reason: {stop_reason}",
        "",
        "## Bench-validity guards (per family)",
        "",
        "| Family | I1 bal acc | I2 flip | I3 flip | static | query n | (b) pass | bench-valid |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    for fam in gen.FAMILIES:
        g = guards_by_family[fam]
        bval = g.get("b_pass")
        lines.append(
            f"| {fam} | {g['I1_balanced_val_accuracy']:.3f} | {g['I2_flip_rate']:.3f} | "
            f"{g['I3_flip_rate']:.3f} | {g['static_guards_pass']} | {g['n_query']} | "
            f"{bval} | {g['bench_valid']} |"
        )
    lines += ["", "## Per-family endpoints and hypotheses", ""]
    lines += [
        "| Family | n | issued | rec | IoU | rho [95% CI] | L4+ n | rec L4+ | "
        "Delta_true [95% CI] | H1 fam | H2 fam |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|---|---|",
    ]
    for fam in gen.FAMILIES:
        ev = family_eval.get(fam)
        if not ev:
            lines.append(f"| {fam} | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        p = family_reports[fam]["endpoints"]["pooled"]
        rec_l4 = "—" if ev["recovery_L4plus"] is None else f"{ev['recovery_L4plus']:.3f}"
        lines.append(
            f"| {fam} | {p['n']} | {p['issued_rate']:.3f} | {p['recovery_rate']:.3f} | "
            f"{p['mean_IoU']:.3f} | {ev['rho']:.3f} [{ev['rho_ci95_lower']:.3f}] | "
            f"{ev['n_L4plus']} | {rec_l4} | {ev['delta_true']:.3f} "
            f"[{ev['delta_ci95_lower']:.3f}] | {ev['H1_family_pass']} | "
            f"{ev['H2_family_pass']} |"
        )
    lines += ["", "Note: per-family CIs are unadjusted 95% stratified percentile "
              "bootstrap CIs (2000 resamples, seed 20261225); no multiplicity "
              "adjustment (pre-registered >=2/3 rule).", ""]
    lines += ["## Per-stratum descriptive endpoints", ""]
    for fam in gen.FAMILIES:
        if fam not in family_reports or family_reports[fam]["n_rows"] == 0:
            continue
        lines.append(f"### {fam}")
        lines.append("")
        lines.append("| Stratum | n | issued | rec | IoU | L0 | L1 | L2 | L3 | L4 | L5 |"
                     " rec blind | B1 | B2 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k in range(3):
            s = family_reports[fam]["endpoints"]["by_stratum"][f"stratum_{k}"]
            lc = s["level_counts"]
            lines.append(
                f"| {k} | {s['n']} | {s['issued_rate']:.3f} | {s['recovery_rate']:.3f} | "
                f"{s['mean_IoU']:.3f} | {lc['L0']} | {lc['L1']} | {lc['L2']} | "
                f"{lc['L3']} | {lc['L4']} | {lc['L5']} | {s['recovery_blind_rate']:.3f} | "
                f"{s['mean_b1_baseline']:.3f} | {s['mean_b2_baseline']:.3f} |"
            )
        lines.append("")
    lines += ["## Descriptive extras", ""]
    for fam in gen.FAMILIES:
        if fam not in family_reports or family_reports[fam]["n_rows"] == 0:
            continue
        d = family_reports[fam]
        p = d["endpoints"]["pooled"]
        lines.append(
            f"- **{fam}**: spurious rate among L4+ = {p['spurious_rate_L4plus']}; "
            f"L4+-L1 recovery reduction = {p['L4plus_minus_L1_recovery']}; "
            f"blind-official disagreement = {d['disagreement']}; "
            f"failure reasons = {d['failure_reasons']}."
        )
    lines += [
        "",
        "## Interpretation (mechanical)",
        "",
        "This is a synthetic bench-validity calibration only. If the bench-valid "
        "gate failed, the hypothesis columns are not claimed. Positive or "
        "negative outcomes are scope statements about BEACON's gates on the "
        "pre-registered generator, not real-data evidence.",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    log(f"VERDICT={verdict} bench_valid={bench_valid} H1={hyp['H1']} H2={hyp['H2']} "
        f"CPU={cpu_total:.1f}s wall={wall_total:.1f}s")
    log("wrote report.json, summary.md, run.log")


if __name__ == "__main__":
    main()
