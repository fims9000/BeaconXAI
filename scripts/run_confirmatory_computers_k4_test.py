#!/usr/bin/env python3
"""Frozen one-shot confirmatory Computers TEST for multi-donor consensus k=4.

Protocol: artifacts/confirmatory_computers_k4_test_protocol_2026-12-21.md
Official Computers TEST is opened at most once, only in --mode test, after the
frozen protocol/script are committed and the working tree is clean.

Default --mode train-preflight touches official TRAIN only and checks that the
frozen implementation reproduces the archived seed-20262101 TRAIN rows and the
frozen SC6 reference arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = "artifacts/confirmatory_computers_k4_test_protocol_2026-12-21.md"
CONSENSUS_SCRIPT = (
    "artifacts/multidonor_consensus_2026_12_20/run_multidonor_consensus.py"
)
CONSENSUS_SHA_EXPECTED = (
    "e4a15c6ea9b7e9245ae1699f16bd12d9ebf69047bb9902afc372d91cd22bf318"
)
ARCHIVED_REPORT = "artifacts/multidonor_consensus_2026_12_20/report.json"
SC6_REFERENCE = (
    "artifacts/multidonor_consensus_2026_12_20/"
    "frozen_sc6_reference_computers_logreg_k4_train.json"
)
SC6_SHA_EXPECTED = (
    "344f50bd4e1487f71d1ab73ed96186e9a41a853e4dcdcf331c2bec3f8326d48d"
)
BURNED_LOG = "artifacts/burned_tests.md"
DEFAULT_OUT = "artifacts/confirmatory_computers_k4_test_2026_12_21"
AEON_NAME = "Computers"
DATASET_KEY = "computers"
MODEL_NAME = "logreg_flat"
CONFIG_NAME = "mixed_b25"
TRAIN_SPLIT_SEED = 20262101
DONOR_SPLIT_SEED = 20262102
CASE_SEED = 20262101
TEST_SAMPLE_SEED = 20261221
CAP_PER_CLASS = 30
MIN_PER_CLASS = 20
MIN_TOTAL = 48
BUDGET_CAP = 30000
LENGTHS = (5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216)
KS = (2, 4)
SC6_FEATURES = (
    "p_target_after",
    "margin_top1_top2_after",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
)
SC6_SIGNS = {
    "p_target_after": 1.0,
    "margin_top1_top2_after": 1.0,
    "interval_len_frac": -1.0,
    "dist_work_ratio_bank": 1.0,
    "donor_p_target_work_mean": 1.0,
    "target_pool_frac_correct": 1.0,
}


def _load_consensus():
    path = ROOT / CONSENSUS_SCRIPT
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != CONSENSUS_SHA_EXPECTED:
        raise RuntimeError(
            f"frozen consensus implementation SHA mismatch: {sha}"
        )
    spec = importlib.util.spec_from_file_location(
        "frozen_multidonor_consensus_for_computers_test", path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


consensus = _load_consensus()


def _sha256_path(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float] | None:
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


def _flag_l3(row: dict[str, Any]) -> int:
    return int(
        bool(
            row["issued"]
            and row["gates"].get("transport_pass", False)
            and row["gates"].get("specificity_calibrated", False)
        )
    )


def _flag_l4(row: dict[str, Any]) -> int:
    return int(bool(row.get("strong_except_delay", False)))


def _flag_l5(row: dict[str, Any]) -> int:
    return int(bool(row.get("strong_with_delay", False)))


def _load_train_data(cache: Path) -> dict[str, Any]:
    d = consensus.load_official_train(AEON_NAME, "train", cache)
    if d["windows"].shape[1:] != (720, 1):
        raise ValueError(f"unexpected TRAIN shape {d['windows'].shape}")
    if len(d["classes"]) != 2 or len(d["y"]) != 250:
        raise ValueError(
            f"unexpected TRAIN metadata: n={len(d['y'])}, classes={d['classes']}"
        )
    return d


def _splits(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=TRAIN_SPLIT_SEED
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    fit_idx, donor_idx = train_test_split(
        tr, test_size=0.30, stratify=y[tr], random_state=DONOR_SPLIT_SEED
    )
    fit_idx = np.sort(fit_idx.astype(int))
    donor_idx = np.sort(donor_idx.astype(int))
    if len(set(fit_idx) & set(donor_idx)) or len(
        set(fit_idx) & set(va)
    ) or len(set(donor_idx) & set(va)):
        raise AssertionError("TRAIN fit/donor/validation overlap")
    return tr, va, fit_idx, donor_idx


def _frozen_config(seed: int = CASE_SEED):
    from beaconxai.explainer import BeaconConfig

    cfg = BeaconConfig(
        lengths=LENGTHS,
        budget=25,
        n_random=100,
        specificity_threshold=0.10,
        seed=int(seed),
        selector="ranked_cal",
        max_intervals=1,
        beam_width=15,
        max_changed_fraction=0.35,
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=5,
        delay_fraction=0.10,
        candidate_selection="length_balanced",
    )
    cfg.validate()
    return cfg


def _fit_explainer(
    windows: np.ndarray,
    y: np.ndarray,
    fit_idx: np.ndarray,
    donor_idx: np.ndarray,
):
    from beaconxai.explainer import BeaconExplainer

    model = consensus.make_model(
        MODEL_NAME, windows[fit_idx], y[fit_idx]
    )
    counted = consensus.rcb.CountingModel(model)
    ex = BeaconExplainer(
        counted, windows[donor_idx], y[donor_idx],
        config=_frozen_config(),
    )
    if int(counted.calls) != int(ex.model_calls):
        raise AssertionError("initial counter mismatch")
    return model, counted, ex


def _load_frozen_sc6_reference() -> dict[str, Any]:
    path = ROOT / SC6_REFERENCE
    if _sha256_path(SC6_REFERENCE) != SC6_SHA_EXPECTED:
        raise RuntimeError("frozen SC6 reference SHA mismatch")
    ref = json.loads(path.read_text())
    if tuple(ref["features_order"]) != SC6_FEATURES:
        raise ValueError("frozen SC6 feature order mismatch")
    if ref["signs"] != SC6_SIGNS:
        raise ValueError("frozen SC6 signs mismatch")
    if ref["n_issued_reference_cards"] != 47:
        raise ValueError("frozen SC6 reference n mismatch")
    for name in SC6_FEATURES:
        if len(ref["reference_sorted_values"][name]) != 47:
            raise ValueError(f"frozen SC6 reference length mismatch: {name}")
    return ref


def _compare_row(new: dict[str, Any], old: dict[str, Any]) -> list[str]:
    fields = [
        "issued",
        "verification_level",
        "strong_except_delay",
        "strong_with_delay",
        "working_confidence",
        "failure_reason",
        "status",
        "model_calls",
        "intervals",
        "predicted_class",
        "target_class",
        "working_donor_indices",
        "heldout_donor_indices",
        "gates",
        "features",
        "candidate_record",
    ]
    bad = []
    for f in fields:
        if new.get(f) != old.get(f):
            bad.append(f)
    return bad


def train_preflight(cache: Path) -> dict[str, Any]:
    """Official TRAIN only: replay archived seed 20262101 and check SC6 ref."""
    d = _load_train_data(cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    tr, va, fit_idx, donor_idx = _splits(y)
    model, counted, ex = _fit_explainer(
        windows, y, fit_idx, donor_idx
    )
    selected = consensus.audit._select_cases(
        va, y, len(classes), limit=12
    )
    archived = json.loads((ROOT / ARCHIVED_REPORT).read_text())
    by = {
        (r["method"], int(r["seed"]), int(r["validation_position"])): r
        for r in archived["rows"]
        if r.get("dataset") == DATASET_KEY
        and r.get("model") == MODEL_NAME
        and r.get("config_name") == CONFIG_NAME
        and int(r["seed"]) == TRAIN_SPLIT_SEED
    }
    checked = 0
    mismatches: list[dict[str, Any]] = []
    new_rows: list[dict[str, Any]] = []
    for vpos in selected:
        vpos = int(vpos)
        for k in KS:
            row = consensus.run_k_case(
                k=int(k), ex=ex, counter=counted,
                x=windows[va[vpos]], seed=TRAIN_SPLIT_SEED,
                vpos=vpos, step_cap=BUDGET_CAP,
            )
            old = by.get((f"consensus_k{k}", TRAIN_SPLIT_SEED, vpos))
            if old is None:
                raise AssertionError(f"archived row missing: k={k} vpos={vpos}")
            bad = _compare_row(row, old)
            if bad:
                mismatches.append({
                    "k": int(k), "validation_position": vpos,
                    "fields": bad,
                })
            new_rows.append(row)
            checked += 1
            if int(counted.calls) != int(ex.model_calls):
                raise AssertionError("counter mismatch during preflight")
    if mismatches:
        raise AssertionError(f"TRAIN preflight mismatches: {mismatches[:3]}")

    ref = _load_frozen_sc6_reference()
    ref_rows = [
        r for r in archived["rows"]
        if r.get("dataset") == DATASET_KEY
        and r.get("model") == MODEL_NAME
        and r.get("config_name") == CONFIG_NAME
        and r.get("method") == "consensus_k4"
        and r.get("issued")
    ]
    if len(ref_rows) != 47:
        raise AssertionError("archived k4 issued rows != 47")
    for name in SC6_FEATURES:
        vals = sorted(float(r["features"][name]) for r in ref_rows)
        if not np.allclose(
            vals, ref["reference_sorted_values"][name],
            rtol=0.0, atol=0.0,
        ):
            raise AssertionError(f"SC6 reference mismatch: {name}")
    val_acc = float(
        np.mean(
            np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
        )
    )
    donor_acc = float(
        np.mean(
            np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
            == y[donor_idx]
        )
    )
    return {
        "status": "passed_official_TRAIN_only",
        "official_test_arrays_read": False,
        "checked_seed": TRAIN_SPLIT_SEED,
        "selected_validation_positions": [int(v) for v in selected],
        "checked_rows": int(checked),
        "mismatches": 0,
        "compared_fields": [
            "issued", "verification_level", "strong_except_delay",
            "strong_with_delay", "working_confidence", "failure_reason",
            "status", "model_calls", "intervals", "predicted_class",
            "target_class", "working_donor_indices",
            "heldout_donor_indices", "gates", "features",
            "candidate_record",
        ],
        "sc6_reference_matches_archived_train": True,
        "val_accuracy": val_acc,
        "donor_accuracy": donor_acc,
        "n_fit": int(len(fit_idx)),
        "n_donor": int(len(donor_idx)),
        "n_val": int(len(va)),
        "n_tr": int(len(tr)),
        "classes": [str(c) for c in classes],
        "train_counts": {
            str(i): int((y == i).sum()) for i in range(len(classes))
        },
        "preflight_model_calls": int(counted.calls),
    }


def _load_official_test_once(cache: Path, classes: list[str]):
    """Single intentional opening via the saved pre-guard aeon loader."""
    original_loader = consensus.rcb._orig_load_classification
    x_raw, y_raw = original_loader(
        name=AEON_NAME, split="test", extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TEST arrays")
    mapping = {label: i for i, label in enumerate(classes)}
    labels = [str(v) for v in y_raw.tolist()]
    if any(label not in mapping for label in set(labels)):
        raise ValueError("official TEST contains labels unseen in TRAIN")
    y = np.asarray([mapping[label] for label in labels], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))
    return windows, y


def _select_test_cases(y_test: np.ndarray, n_classes: int):
    chosen: list[int] = []
    counts: dict[str, int] = {}
    for c in range(n_classes):
        ids = np.flatnonzero(y_test == c)
        if len(ids) == 0:
            raise ValueError(f"class {c} has zero TEST windows; abort")
        n_c = int(min(CAP_PER_CLASS, len(ids)))
        if n_c < MIN_PER_CLASS:
            raise ValueError(
                f"class {c} has only {len(ids)} TEST windows "
                f"(<{MIN_PER_CLASS}); abort"
            )
        rng = np.random.default_rng(TEST_SAMPLE_SEED + c)
        pick = np.sort(rng.choice(ids, size=n_c, replace=False))
        chosen.extend(int(i) for i in pick)
        counts[str(c)] = int(n_c)
    if len(chosen) < MIN_TOTAL:
        raise ValueError(f"total selected {len(chosen)} < {MIN_TOTAL}; abort")
    return np.asarray(chosen, dtype=int), counts


def _frozen_sc6_scores(
    rows: list[dict[str, Any]], ref: dict[str, Any]
) -> tuple[np.ndarray, list[int]]:
    scores = np.full(len(rows), -1.0, dtype=float)
    missing: list[int] = []
    for i, row in enumerate(rows):
        if not bool(row["issued"]):
            continue
        parts: list[float] = []
        ok = True
        for name in ref["features_order"]:
            v = row["features"].get(name)
            try:
                fv = float(v)
            except (TypeError, ValueError):
                ok = False
                break
            if not math.isfinite(fv):
                ok = False
                break
            ref_arr = np.asarray(
                ref["reference_sorted_values"][name], dtype=float
            )
            rank = float(
                np.searchsorted(ref_arr, fv, side="right") / len(ref_arr)
            )
            parts.append(float(ref["signs"][name]) * rank)
        if not ok:
            missing.append(i)
            scores[i] = -1.0
        else:
            scores[i] = float(np.mean(parts))
    return scores, missing


def _selection_metrics(
    selected_mask: np.ndarray, l3: np.ndarray, l4: np.ndarray,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(rows)
    sel_n = int(selected_mask.sum())
    hits = int(l3[selected_mask].sum())
    hits4 = int(l4[selected_mask].sum())
    return {
        "selected": sel_n,
        "coverage": float(sel_n / n) if n else None,
        "L3_hits": hits,
        "L3_precision": float(hits / sel_n) if sel_n else None,
        "L3_precision_wilson95": _wilson(hits, sel_n) if sel_n else None,
        "L4_hits": hits4,
        "L4_precision": float(hits4 / sel_n) if sel_n else None,
        "L4_precision_wilson95": _wilson(hits4, sel_n) if sel_n else None,
        "selected_case_indices": [
            int(i) for i in np.flatnonzero(selected_mask)
        ],
        "selected_official_test_indices": [
            int(rows[i]["official_test_index"])
            for i in np.flatnonzero(selected_mask)
        ],
    }


def _top_k_mask(scores: np.ndarray, issued: np.ndarray, k: int) -> np.ndarray:
    sel = np.zeros(len(scores), dtype=bool)
    cand = [int(i) for i in range(len(scores)) if issued[i]]
    order = sorted(cand, key=lambda i: (-float(scores[i]), int(i)))
    for i in order[: max(0, int(k))]:
        sel[i] = True
    return sel


def _evaluate_rows(
    rows: list[dict[str, Any]], ref: dict[str, Any]
) -> dict[str, Any]:
    n = len(rows)
    issued = np.asarray([bool(r["issued"]) for r in rows], dtype=bool)
    l3 = np.asarray([_flag_l3(r) for r in rows], dtype=int)
    l4 = np.asarray([_flag_l4(r) for r in rows], dtype=int)
    l5 = np.asarray([_flag_l5(r) for r in rows], dtype=int)
    w = np.asarray([
        float(r["working_confidence"])
        if r["issued"] and r.get("working_confidence") is not None
        else -1.0
        for r in rows
    ], dtype=float)
    l3_hits = int(l3.sum())
    l4_hits = int(l4.sum())
    l5_hits = int(l5.sum())
    issued_n = int(issued.sum())
    transport_issued = int(sum(
        1 for r in rows
        if r["issued"] and r["gates"].get("transport_pass", False)
    ))
    specificity_issued = int(sum(
        1 for r in rows
        if r["issued"] and r["gates"].get("specificity_calibrated", False)
    ))
    scores, missing = _frozen_sc6_scores(rows, ref)
    for r, s in zip(rows, scores):
        r["frozen_sc6_score"] = float(s)
    k25 = int(math.ceil(0.25 * n))
    sc6_sel = _top_k_mask(scores, issued, k25)
    w_sel = _top_k_mask(w, issued, k25)
    l3_binom_020 = binomtest(
        l3_hits, n, 0.20, alternative="greater"
    )
    l3_binom_030 = binomtest(
        l3_hits, n, 0.30, alternative="greater"
    )
    l4_binom_020 = binomtest(
        l4_hits, n, 0.20, alternative="greater"
    )
    base = consensus.rcb.summarize_rows(rows)
    out: dict[str, Any] = {
        "n": n,
        "issued_count": issued_n,
        "issued_rate": float(issued_n / n),
        "raw_flip_count": int(base["raw_flip_count"]),
        "raw_flip_rate": float(base["raw_flip_rate"]),
        "L3plus_count": l3_hits,
        "L3plus_rate": float(l3_hits / n),
        "L3plus_wilson95": _wilson(l3_hits, n),
        "L3plus_binom_p_gt_020": float(l3_binom_020.pvalue),
        "L3plus_binom_p_gt_030": float(l3_binom_030.pvalue),
        "L4plus_count": l4_hits,
        "L4plus_rate": float(l4_hits / n),
        "L4plus_wilson95": _wilson(l4_hits, n),
        "L4plus_binom_p_gt_020": float(l4_binom_020.pvalue),
        "L5plus_count": l5_hits,
        "L5plus_rate": float(l5_hits / n),
        "L5plus_wilson95": _wilson(l5_hits, n),
        "level_counts": {
            str(level): int(sum(
                1 for r in rows
                if int(r["verification_level"]) == int(level)
            ))
            for level in range(6)
        },
        "mean_level": float(np.mean([
            int(r["verification_level"]) for r in rows
        ])),
        "failure_reason_counts": dict(sorted(Counter(
            str(r["failure_reason"]) for r in rows
        ).items())),
        "gate_pass_counts_all": {
            g: int(sum(
                1 for r in rows if r["gates"].get(g, False)
            ))
            for g in (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
        },
        "gate_pass_rates_issued": {
            g: (
                float(sum(
                    1 for r in rows
                    if r["issued"] and r["gates"].get(g, False)
                ) / issued_n)
                if issued_n else None
            )
            for g in (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
        },
        "transport_pass_among_issued": {
            "count": transport_issued,
            "issued": issued_n,
            "rate": float(transport_issued / issued_n) if issued_n else None,
            "wilson95": _wilson(transport_issued, issued_n),
        },
        "specificity_pass_among_issued": {
            "count": specificity_issued,
            "issued": issued_n,
            "rate": float(specificity_issued / issued_n) if issued_n else None,
        },
        "wrong_class_any_issued_rate": base.get(
            "wrong_class_any_issued_rate"
        ),
        "random_flip_rate_issued_mean": base.get(
            "random_flip_rate_issued_mean"
        ),
        "random_ranking_flip_rate_issued_mean": base.get(
            "random_ranking_flip_rate_issued_mean"
        ),
        "seam_max_ratio_q99_issued_median": base.get(
            "seam_max_ratio_q99_issued_median"
        ),
        "selective_W": {
            "thresholds": {
                str(tau): _selection_metrics(
                    issued & (w >= float(tau) - 1e-12), l3, l4, rows
                )
                for tau in (0.5, 0.75, 1.0)
            },
            "top25_pooled_L3": _selection_metrics(w_sel, l3, l4, rows),
            "top25_pooled_L4": _selection_metrics(w_sel, l4, l5, rows),
        },
        "frozen_SC6_rankavg": {
            "n_min_coverage_k": k25,
            "missing_feature_issued_count": len(missing),
            "missing_feature_row_indices": missing,
            "top25_L3": _selection_metrics(sc6_sel, l3, l4, rows),
            "top25_L4": _selection_metrics(sc6_sel, l4, l5, rows),
            "score_summary_issued": {
                "min": float(np.min(scores[issued])) if issued_n else None,
                "median": float(np.median(scores[issued])) if issued_n else None,
                "max": float(np.max(scores[issued])) if issued_n else None,
            },
        },
        "cost": {
            "mean_model_calls": float(np.mean([
                int(r["model_calls"]) for r in rows
            ])),
            "median_model_calls": float(np.median([
                int(r["model_calls"]) for r in rows
            ])),
            "max_model_calls": int(max(
                int(r["model_calls"]) for r in rows
            )),
            "mean_seconds": float(np.mean([
                float(r["seconds"]) for r in rows
            ])),
            "mean_audited_candidates": float(np.mean([
                int(r.get("notes", {}).get("n_audited_candidates", 0))
                for r in rows
            ])),
            "donor_insufficient_count": int(sum(
                1 for r in rows
                if r.get("failure_reason") == "insufficient_target_donors"
            )),
            "budget_skipped_total": int(sum(
                int(r.get("notes", {}).get("n_skipped_budget", 0))
                for r in rows
            )),
            "truncated_rows_count": int(sum(
                1 for r in rows
                if any(
                    str(k).startswith("truncated_")
                    for k in (r.get("notes") or {}).keys()
                )
            )),
            "all_within_budget": bool(all(
                bool(r["within_budget"]) for r in rows
            )),
        },
        "per_true_class": {},
        "per_predicted_class": {},
    }
    for group_key, field in (
        ("per_true_class", "true_class"),
        ("per_predicted_class", "predicted_class"),
    ):
        for cls in sorted(set(int(r[field]) for r in rows)):
            ids = [i for i, r in enumerate(rows) if int(r[field]) == cls]
            out[group_key][str(cls)] = {
                "n": len(ids),
                "issued": int(sum(bool(rows[i]["issued"]) for i in ids)),
                "L3plus": int(sum(int(l3[i]) for i in ids)),
                "L4plus": int(sum(int(l4[i]) for i in ids)),
                "L5plus": int(sum(int(l5[i]) for i in ids)),
                "refusals": int(sum(not bool(rows[i]["issued"]) for i in ids)),
            }
    return out


def _aborted_report(
    out: Path, *, protocol_sha: str, reason: str, started_utc: str,
    git_head: str | None,
) -> dict[str, Any]:
    report = {
        "status": "protocol_aborted_after_opening_test",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "cards_evaluated": 0,
        "reason": reason,
        "git_head_before_test": git_head,
        "run_started_utc": started_utc,
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "aborted_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


def run_test(out: Path, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"output directory already non-empty: {out}")
    protocol_path = ROOT / PROTOCOL
    if not protocol_path.is_file():
        raise FileNotFoundError(PROTOCOL)
    protocol_text = protocol_path.read_text()
    if "Status: **FROZEN" not in protocol_text:
        raise RuntimeError("protocol is not marked FROZEN")
    protocol_sha = _sha256_path(PROTOCOL)
    if _sha256_path(SC6_REFERENCE) != SC6_SHA_EXPECTED:
        raise RuntimeError("frozen SC6 reference SHA mismatch")
    if _sha256_path(CONSENSUS_SCRIPT) != CONSENSUS_SHA_EXPECTED:
        raise RuntimeError("frozen consensus implementation SHA mismatch")
    burned_text = (ROOT / BURNED_LOG).read_text()
    if "| Computers |" in burned_text:
        raise RuntimeError("Computers TEST already listed as burned")
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(
            f"working tree not clean before TEST opening: {status[:300]}"
        )
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    # Guard self-test and archived-row replay before opening TEST.
    guard_selftest = consensus.loader_guard_self_test(cache)
    preflight = train_preflight(cache)
    ref = _load_frozen_sc6_reference()

    d = _load_train_data(cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
    tr, va, fit_idx, donor_idx = _splits(y)

    # Single intentional opening of official Computers TEST.
    test_open_utc = datetime.now(timezone.utc).isoformat()
    try:
        X_test, y_test = _load_official_test_once(cache, classes)
        selected_idx, selected_per_class = _select_test_cases(
            y_test, len(classes)
        )
    except ValueError as exc:
        return _aborted_report(
            out, protocol_sha=protocol_sha, reason=str(exc),
            started_utc=started_utc, git_head=git_head,
        )
    subset_sha = hashlib.sha256(
        np.ascontiguousarray(X_test[selected_idx]).tobytes()
    ).hexdigest()
    X_cases, y_cases = X_test[selected_idx], y_test[selected_idx]

    t_fit = time.time()
    model, counted, ex = _fit_explainer(windows, y, fit_idx, donor_idx)
    fit_seconds = time.time() - t_fit
    val_acc = float(
        np.mean(
            np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
        )
    )
    donor_acc = float(
        np.mean(
            np.argmax(model.predict_proba(windows[donor_idx]), axis=1)
            == y[donor_idx]
        )
    )
    test_acc = float(
        np.mean(
            np.argmax(model.predict_proba(X_cases), axis=1) == y_cases
        )
    )
    print(json.dumps({
        "phase": "test_opened",
        "n_selected": int(len(selected_idx)),
        "per_class": selected_per_class,
        "test_accuracy_on_selected": round(test_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "donor_accuracy": round(donor_acc, 4),
    }), flush=True)

    all_rows: list[dict[str, Any]] = []
    for ci in range(len(X_cases)):
        x = X_cases[ci]
        for k in KS:
            row = consensus.run_k_case(
                k=int(k), ex=ex, counter=counted, x=x,
                seed=CASE_SEED, vpos=int(ci), step_cap=BUDGET_CAP,
            )
            row.update({
                "dataset": DATASET_KEY,
                "aeon_name": AEON_NAME,
                "model": MODEL_NAME,
                "config_name": CONFIG_NAME,
                "tag": "COMP-LR-mixed",
                "case_index": int(ci),
                "official_test_index": int(selected_idx[ci]),
                "true_class": int(y_cases[ci]),
                "va_index": int(selected_idx[ci]),
            })
            if int(counted.calls) != int(ex.model_calls):
                raise AssertionError("global counter mismatch after TEST row")
            if int(row["model_calls"]) > BUDGET_CAP:
                raise AssertionError("TEST row exceeded budget")
            all_rows.append(row)
        if (ci + 1) % 10 == 0:
            print(json.dumps({
                "phase": "cards",
                "cases_done": ci + 1,
                "n_cases": len(X_cases),
                "elapsed": round(time.time() - t_start, 1),
            }), flush=True)

    rows_k2 = [r for r in all_rows if r["method"] == "consensus_k2"]
    rows_k4 = [r for r in all_rows if r["method"] == "consensus_k4"]
    eval_k2 = _evaluate_rows(rows_k2, ref)
    eval_k4 = _evaluate_rows(rows_k4, ref)
    paired = consensus.paired_comparison(
        all_rows, "consensus_k2", "consensus_k4"
    )

    n = len(rows_k4)
    l3_hits = eval_k4["L3plus_count"]
    l3_rate = eval_k4["L3plus_rate"]
    trans_issued = eval_k4["transport_pass_among_issued"]["rate"]
    c1_rate = bool(l3_rate >= 0.50 - 1e-12)
    c1_binom = bool(eval_k4["L3plus_binom_p_gt_030"] < 0.05)
    c1_transport = bool(
        trans_issued is not None and trans_issued >= 0.75 - 1e-12
    )
    c1_pass = bool(c1_rate and c1_binom and c1_transport)
    sc6_top = eval_k4["frozen_SC6_rankavg"]["top25_L3"]
    c2_cov = bool(
        sc6_top["coverage"] is not None
        and sc6_top["coverage"] >= 0.25 - 1e-12
        and sc6_top["selected"] >= int(math.ceil(0.25 * n))
    )
    c2_prec = bool(
        sc6_top["L3_precision"] is not None
        and sc6_top["L3_precision"] >= 0.80 - 1e-12
    )
    c2_pass = bool(c2_cov and c2_prec)

    report: dict[str, Any] = {
        "status": "complete_confirmatory_one_shot",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": hashlib.sha256(
            Path(__file__).resolve().read_bytes()
        ).hexdigest(),
        "frozen_artifacts": {
            "consensus_implementation": {
                "path": CONSENSUS_SCRIPT,
                "sha256": _sha256_path(CONSENSUS_SCRIPT),
            },
            "sc6_reference": {
                "path": SC6_REFERENCE,
                "sha256": _sha256_path(SC6_REFERENCE),
            },
        },
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "burn_note": (
            "Computers official TEST was opened once for this frozen "
            "confirmatory protocol; do not reuse for exploratory tuning."
        ),
        "git_head_before_test": git_head,
        "dataset": DATASET_KEY,
        "aeon_name": AEON_NAME,
        "primary_model": MODEL_NAME,
        "primary_config": CONFIG_NAME,
        "target_selection": "fixed_second_best",
        "candidate_selection": "length_balanced",
        "ks_evaluated": list(KS),
        "config": {
            "lengths": list(LENGTHS),
            "budget": 25,
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_intervals": 1,
            "beam_width": 15,
            "max_changed_fraction": 0.35,
            "taper": 2,
            "noise_std_fraction": 0.10,
            "noise_repeats": 5,
            "delay_fraction": 0.10,
            "candidate_selection": "length_balanced",
            "per_case_seed": "20262101 + case_index",
            "budget_cap_windows_per_case": BUDGET_CAP,
        },
        "split": {
            "train_split_seed": TRAIN_SPLIT_SEED,
            "donor_split_seed": DONOR_SPLIT_SEED,
            "test_sample_seed": TEST_SAMPLE_SEED,
            "n_official_train": int(len(y)),
            "n_tr": int(len(tr)),
            "n_va": int(len(va)),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_official_test": int(len(y_test)),
            "n_selected_test_cases": int(len(selected_idx)),
            "cap_per_class": CAP_PER_CLASS,
            "min_per_class_abort": MIN_PER_CLASS,
            "min_total_abort": MIN_TOTAL,
            "selected_per_class": selected_per_class,
            "classes_train_order": [str(c) for c in classes],
            "test_class_counts": {
                str(c): int((y_test == c).sum())
                for c in range(len(classes))
            },
        },
        "selected_test_indices": selected_idx.tolist(),
        "selected_test_windows_sha256": subset_sha,
        "loader_guard_self_test": guard_selftest,
        "train_preflight": preflight,
        "test_opened_utc": test_open_utc,
        "model_diagnostics": {
            "val_accuracy": val_acc,
            "donor_accuracy": donor_acc,
            "test_accuracy_on_selected": test_acc,
            "n_test_cases_correctly_classified": int(sum(
                int(np.argmax(model.predict_proba(X_cases), axis=1)[i]
                    == y_cases[i])
                for i in range(len(X_cases))
            )),
            "fit_seconds": float(fit_seconds),
        },
        "primary_criteria": {
            "criterion1_validity_and_mechanism": {
                "definition": (
                    "L3+ rate >= 0.50 AND one-sided exact binomial p<0.05 "
                    "vs H0 p=0.30 AND transport pass among issued >= 0.75"
                ),
                "L3plus_rate_ge_0.50": c1_rate,
                "binom_p_lt_0.05_vs_0.30": c1_binom,
                "transport_among_issued_ge_0.75": c1_transport,
                "passed": c1_pass,
                "L3plus_count": l3_hits,
                "L3plus_rate": l3_rate,
                "L3plus_wilson95": eval_k4["L3plus_wilson95"],
                "L3plus_binom_p_gt_030": eval_k4["L3plus_binom_p_gt_030"],
                "transport_among_issued": eval_k4[
                    "transport_pass_among_issued"
                ],
            },
            "criterion2_selective_SC6": {
                "definition": (
                    "Frozen SC6_rankavg top-25% (15/60) L3+ precision "
                    ">= 0.80 at coverage >= 0.25"
                ),
                "coverage_ge_0.25": c2_cov,
                "precision_ge_0.80": c2_prec,
                "passed": c2_pass,
                "top25": sc6_top,
            },
            "both_passed": bool(c1_pass and c2_pass),
        },
        "primary_consensus_k4": eval_k4,
        "baseline_consensus_k2": eval_k2,
        "paired_k4_vs_k2": paired,
        "primary_rows": rows_k4,
        "baseline_rows": rows_k2,
        "run_started_utc": started_utc,
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": float(time.time() - t_start),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(
            consensus._json_clean(report),
            indent=2, ensure_ascii=False, allow_nan=False,
        ) + "\n"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("train-preflight", "test"),
        default="train-preflight",
    )
    p.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument(
        "--confirm-burn-computers-test", action="store_true",
        help="required together with --mode test; acknowledges TEST burn",
    )
    args = p.parse_args()
    if args.mode == "train-preflight":
        res = train_preflight(args.aeon_cache)
        print(json.dumps(consensus._json_clean(res), indent=2))
        return
    if not args.confirm_burn_computers_test:
        raise SystemExit(
            "--mode test requires --confirm-burn-computers-test"
        )
    r = run_test(args.out, args.aeon_cache)
    if r.get("status") == "protocol_aborted_after_opening_test":
        print(json.dumps(r, indent=2))
        return
    print(json.dumps({
        "official_test_arrays_read": r["official_test_arrays_read"],
        "primary_criteria": r["primary_criteria"],
        "k4": {
            "issued": r["primary_consensus_k4"]["issued_count"],
            "L3plus": r["primary_consensus_k4"]["L3plus_count"],
            "L4plus": r["primary_consensus_k4"]["L4plus_count"],
            "L5plus": r["primary_consensus_k4"]["L5plus_count"],
            "transport_among_issued": r["primary_consensus_k4"][
                "transport_pass_among_issued"
            ],
        },
        "k2": {
            "issued": r["baseline_consensus_k2"]["issued_count"],
            "L3plus": r["baseline_consensus_k2"]["L3plus_count"],
            "L4plus": r["baseline_consensus_k2"]["L4plus_count"],
            "L5plus": r["baseline_consensus_k2"]["L5plus_count"],
            "transport_among_issued": r["baseline_consensus_k2"][
                "transport_pass_among_issued"
            ],
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
