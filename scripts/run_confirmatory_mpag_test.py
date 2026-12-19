#!/usr/bin/env python3
"""One-shot confirmatory MiddlePhalanxOutlineAgeGroup official TEST protocol.

Protocol: artifacts/confirmatory_mpag_test_protocol_2026-12-19.md
Official TEST is loaded once here after protocol freeze.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts.run_beacon_explainer_benchmark import _aggregate, _card_summary, _json_safe, _load_train
from scripts.run_confirmatory_test import _wilson
from scripts.run_model_agnostic_benchmark import _valid_portable
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/confirmatory_mpag_test_protocol_2026-12-19.md"
AEON_NAME = "MiddlePhalanxOutlineAgeGroup"
DATASET_KEY = "middle_phalanx_outline_age_group"
TRAIN_SPLIT_SEED = 20262101
DONOR_SPLIT_SEED = 20262102
CASE_SEED = 20262101
CAP_PER_CLASS = 20
N_CLASSES = 3
MIN_PER_CLASS = 8
MIN_TOTAL = 48
LENGTHS_PRIMARY = (5, 7, 9, 12, 16, 20, 24)
LENGTHS_SECONDARY = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
MODEL_PATH = ROOT / "artifacts/next_clean_candidate_2026_12_19/selective_model_short7.json"
MODEL_SHA_EXPECTED = "31c869f2c449d6f6970a361bfbdfbb16b4f3f518503e612bd05dd8c6f2c7dcdc"
FEATURE_FILE = ROOT / "artifacts/next_clean_candidate_2026_12_19/features/middle_phalanx_outline_age_group__extra_trees_current12__short7_b25__length_balanced.json"
FEATURE_SHA_EXPECTED = "4915b25ac3e50a2175e3d3eed318d0b63cc9607f2bcbf64ecd11587ff2203bc3"


def _load_ndev():
    path = ROOT / "artifacts/next_clean_candidate_2026_12_19/run_dev.py"
    spec = importlib.util.spec_from_file_location("next_dev_mpag", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["next_dev_mpag"] = mod
    spec.loader.exec_module(mod)
    return mod


ndev = _load_ndev()


def _load_official_test(aeon_name: str, cache: Path, classes: list[str]):
    from aeon.datasets import load_classification

    x_raw, y_raw = load_classification(
        name=aeon_name, split="test", extract_path=str(cache)
    )
    X = np.asarray(x_raw, dtype=float).transpose(0, 2, 1)
    labels = [str(v) for v in y_raw.tolist()]
    mapping = {label: i for i, label in enumerate(classes)}
    if any(label not in mapping for label in set(labels)):
        raise ValueError("official TEST contains labels unseen in TRAIN")
    y = np.asarray([mapping[label] for label in labels], dtype=int)
    return np.ascontiguousarray(X), y


def _select_test_cases(y_test: np.ndarray):
    chosen: list[int] = []
    counts: dict[str, int] = {}
    for c in range(N_CLASSES):
        ids = np.flatnonzero(y_test == c)
        if len(ids) == 0:
            raise ValueError(f"class {c} has zero TEST windows; abort")
        n_c = int(min(CAP_PER_CLASS, len(ids)))
        if n_c < MIN_PER_CLASS:
            raise ValueError(
                f"class {c} has only {len(ids)} TEST windows (<{MIN_PER_CLASS}); abort"
            )
        rng = np.random.default_rng(CASE_SEED + c)
        pick = np.sort(rng.choice(ids, size=n_c, replace=False))
        chosen.extend(int(i) for i in pick)
        counts[str(c)] = n_c
    if len(chosen) < MIN_TOTAL:
        raise ValueError(f"total selected {len(chosen)} < {MIN_TOTAL}; abort")
    return np.asarray(chosen, dtype=int), counts


def _score_features(feature_rows: list[dict[str, Any]], issued: np.ndarray, model: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    names = model["feature_names"]
    med = np.asarray(model["median"], dtype=float)
    mu = np.asarray(model["mean"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    coef = np.asarray(model["coef_standardized"], dtype=float)
    intercept = float(model["intercept_standardized"])
    iso_x = np.asarray(model["isotonic_X"], dtype=float)
    iso_y = np.asarray(model["isotonic_y"], dtype=float)
    X = np.full((len(feature_rows), len(names)), np.nan, dtype=float)
    for i, fd in enumerate(feature_rows):
        for j, name in enumerate(names):
            v = fd.get(name)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                X[i, j] = fv
    Xf = np.where(np.isfinite(X), X, med[None, :])
    Xs = (Xf - mu[None, :]) / sd[None, :]
    logits = intercept + Xs @ coef
    raw_prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    cal = np.asarray(np.interp(raw_prob, iso_x, iso_y), dtype=float)
    cal = np.clip(cal, 1e-6, 1.0 - 1e-6)
    raw_all = np.where(issued, raw_prob, -1.0)
    cal_all = np.where(issued, cal, -1.0)
    return raw_all, cal_all


def _selective_with_topup(
    scores: np.ndarray, issued: np.ndarray, label: np.ndarray,
    *, threshold: float = 0.50,
) -> dict[str, Any]:
    n = len(scores)
    k_min = int(math.ceil(0.25 * n))
    sel = issued & (scores >= threshold - 1e-12)
    topup_added = 0
    if int(sel.sum()) < k_min:
        order = sorted(
            range(n), key=lambda i: (-float(scores[i]), int(i))
        )
        for i in order:
            if int(sel.sum()) >= k_min:
                break
            if not sel[i]:
                sel[i] = True
                topup_added += 1
    k = int(sel.sum())
    hits = int(label[sel].sum())
    return {
        "threshold": threshold,
        "min_coverage_k": k_min,
        "selected": k,
        "coverage": k / n if n else None,
        "hits": hits,
        "precision": hits / k if k else None,
        "precision_wilson95": _wilson(hits, k),
        "recall": hits / int(label.sum()) if label.sum() else None,
        "topup_added": int(topup_added),
        "selected_indices": [int(i) for i in np.flatnonzero(sel)],
        "selected_issued": int(issued[sel].sum()),
        "selected_unissued": int((~issued[sel]).sum()),
    }


def _top_k_metrics(
    scores: np.ndarray, issued: np.ndarray, label: np.ndarray, k: int
) -> dict[str, Any]:
    order = sorted(
        range(len(scores)), key=lambda i: (-float(scores[i]), int(i))
    )[:k]
    sel = np.zeros(len(scores), dtype=bool)
    sel[order] = True
    hits = int(label[sel].sum())
    return {
        "k": k,
        "coverage": k / len(scores) if len(scores) else None,
        "hits": hits,
        "precision": hits / k if k else None,
        "precision_wilson95": _wilson(hits, k),
        "recall": hits / int(label.sum()) if label.sum() else None,
        "selected_issued": int(issued[sel].sum()),
    }


def _threshold_w_metrics(
    cards: list[dict[str, Any]], label: np.ndarray, issued: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    w = np.asarray([
        float(c["working_confidence"])
        if c["issued"] and c["working_confidence"] is not None else -1.0
        for c in cards
    ])
    sel = issued & (w >= tau - 1e-12)
    k = int(sel.sum())
    hits = int(label[sel].sum())
    return {
        "threshold": tau,
        "selected": k,
        "coverage": k / len(cards) if cards else None,
        "hits": hits,
        "precision": hits / k if k else None,
        "precision_wilson95": _wilson(hits, k),
        "recall": hits / int(label.sum()) if label.sum() else None,
    }


def _evaluate_cards(
    cards, attributes, label_names, scores_raw, scores_cal,
    *, include_primary_policy: bool,
) -> dict[str, Any]:
    n = len(cards)
    issued = np.asarray([bool(c["issued"]) for c in cards])
    l3 = np.asarray([bool(label_names[i]["L3"]) for i in range(n)], dtype=int)
    l4 = np.asarray([bool(label_names[i]["L4"]) for i in range(n)], dtype=int)
    l5 = np.asarray([bool(label_names[i]["L5"]) for i in range(n)], dtype=int)
    l3_hits = int(l3.sum())
    l4_hits = int(l4.sum())
    l5_hits = int(l5.sum())
    p_l3 = binomtest(l3_hits, n, 0.20, alternative="greater")
    p_l4 = binomtest(l4_hits, n, 0.20, alternative="greater")
    w_values = np.asarray([
        float(c["working_confidence"])
        if c["issued"] and c["working_confidence"] is not None else -1.0
        for c in cards
    ])
    k25 = int(math.ceil(0.25 * n))
    base_summary = _aggregate(cards)
    out: dict[str, Any] = {
        "n": n,
        "issued": int(issued.sum()),
        "L3plus_count": l3_hits,
        "L3plus_rate": l3_hits / n,
        "L3plus_wilson95": _wilson(l3_hits, n),
        "L3plus_binom_p_gt_020": float(p_l3.pvalue),
        "L4plus_count": l4_hits,
        "L4plus_rate": l4_hits / n,
        "L4plus_wilson95": _wilson(l4_hits, n),
        "L4plus_binom_p_gt_020": float(p_l4.pvalue),
        "L5plus_count": l5_hits,
        "L5plus_rate": l5_hits / n,
        "L5plus_wilson95": _wilson(l5_hits, n),
        "level_counts": base_summary["level_counts"],
        "mean_level": base_summary["mean_level"],
        "failure_reason_counts": {
            str(k): int(sum(1 for c in cards if c["failure_reason"] == k))
            for k in sorted(set(c["failure_reason"] for c in cards))
        },
        "selective_W": {
            str(t): _threshold_w_metrics(cards, l3, issued, t)
            for t in (0.5, 0.75, 1.0)
        },
        "selective_W_top25_L3": _top_k_metrics(w_values, issued, l3, k25),
        "selective_W_top25_L4": _top_k_metrics(w_values, issued, l4, k25),
        "average_precision_W_L3": (
            float(average_precision_score(l3[issued], w_values[issued]))
            if issued.any() and 0 < l3[issued].sum() < issued.sum() else None
        ),
        "raw_SC_top25_L3": _top_k_metrics(scores_raw, issued, l3, k25),
        "raw_SC_threshold_0.6_L3": _selective_with_topup(
            scores_raw, issued, l3, threshold=0.6
        ),
        "mean_model_calls": float(np.mean([a["model_calls"] for a in attributes])),
        "mean_seconds_per_card": float(np.mean([a["seconds"] for a in attributes])),
        "per_class": {},
    }
    for cls in sorted(set(int(a["true_class"]) for a in attributes)):
        idx = [i for i in range(n) if int(attributes[i]["true_class"]) == cls]
        cc = [cards[i] for i in idx]
        out["per_class"][str(cls)] = {
            "n": len(cc),
            "issued": int(sum(c["issued"] for c in cc)),
            "L3plus": int(sum(bool(label_names[i]["L3"]) for i in idx)),
            "L4plus": int(sum(bool(label_names[i]["L4"]) for i in idx)),
            "L5plus": int(sum(bool(label_names[i]["L5"]) for i in idx)),
            "refusals": int(sum(not c["issued"] for c in cc)),
        }
    if include_primary_policy:
        sel = _selective_with_topup(scores_cal, issued, l3, threshold=0.50)
        out["primary_selective_policy"] = sel
        out["selective_L4_using_primary_set"] = (
            int(l4[np.asarray(sel["selected_indices"], dtype=int)].sum())
            if sel["selected_indices"] else 0
        )
        if issued.any():
            p = np.clip(scores_cal[issued], 0.0, 1.0)
            out["calibration_diagnostics"] = {
                "brier_issued": float(np.mean((p - l3[issued]) ** 2)),
                "log_loss_issued": float(log_loss(l3[issued], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
                "roc_auc_issued": (
                    float(roc_auc_score(l3[issued], scores_cal[issued]))
                    if 0 < l3[issued].sum() < issued.sum() else None
                ),
            }
    return out


def run(out: Path, *, cache: Path) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / PROTOCOL
    if not protocol_path.exists():
        raise FileNotFoundError(PROTOCOL)
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    model_bytes = MODEL_PATH.read_bytes()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    if model_sha != MODEL_SHA_EXPECTED:
        raise RuntimeError("frozen selective model SHA mismatch")
    feature_sha = hashlib.sha256(FEATURE_FILE.read_bytes()).hexdigest()
    if feature_sha != FEATURE_SHA_EXPECTED:
        raise RuntimeError("frozen TRAIN feature file SHA mismatch")
    frozen_model = json.loads(model_bytes)

    d = _load_train(AEON_NAME, cache)
    windows, y, classes = d["windows"], d["y"], d["classes"]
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
    X_fit, y_fit = windows[fit_idx], y[fit_idx]
    X_donor, y_donor = windows[donor_idx], y[donor_idx]

    # Single opening of official TEST after protocol freeze.
    X_test, y_test = _load_official_test(AEON_NAME, cache, classes)
    try:
        selected_idx, selected_per_class = _select_test_cases(y_test)
    except ValueError as exc:
        aborted = {
            "status": "protocol_aborted_after_opening_test",
            "protocol": PROTOCOL,
            "protocol_sha256": protocol_sha,
            "official_test_arrays_read": True,
            "official_test_burned": True,
            "cards_evaluated": 0,
            "reason": str(exc),
            "run_started_utc": started_utc,
            "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (out / "aborted_report.json").write_text(json.dumps(aborted, indent=2) + "\n")
        return aborted
    X_cases, y_cases = X_test[selected_idx], y_test[selected_idx]
    subset_sha = hashlib.sha256(np.ascontiguousarray(X_cases).tobytes()).hexdigest()

    t_fit = time.time()
    model = base.FeatureExtraTrees(300, base.SEED).fit(X_fit, y_fit)
    fit_seconds = time.time() - t_fit
    va_acc = float(np.mean(
        np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]
    ))
    donor_acc = float(np.mean(
        np.argmax(model.predict_proba(X_donor), axis=1) == y_donor
    ))
    test_acc = float(np.mean(
        np.argmax(model.predict_proba(X_cases), axis=1) == y_cases
    ))
    print(json.dumps({
        "phase": "model_fit", "val_acc": round(va_acc, 3),
        "donor_acc": round(donor_acc, 3), "test_acc": round(test_acc, 3),
    }), flush=True)

    def run_config(lengths: tuple[int, ...], *, include_primary_policy: bool):
        cfg = BeaconConfig(
            lengths=tuple(lengths), budget=25, n_random=100,
            specificity_threshold=0.10, selector="ranked_cal",
            max_intervals=1, seed=CASE_SEED, taper=2,
            max_changed_fraction=0.35, noise_std_fraction=0.10,
            noise_repeats=5, delay_fraction=0.10, beam_width=15,
            candidate_selection="length_balanced",
        )
        ex = BeaconExplainer(model, X_donor, y_donor, config=cfg)
        cards, summaries, attributes, labels, feats = [], [], [], [], []
        for ci in range(len(X_cases)):
            x = X_cases[ci]
            ex.config.seed = CASE_SEED + ci
            calls0 = ex.model_calls
            t0 = time.time()
            card = ex.explain_best_target(
                x, source_id=ci, selection="working"
            )
            seconds = time.time() - t0
            calls = ex.model_calls - calls0
            bank_dist = np.mean((ex.X_train - x[None]) ** 2, axis=(1, 2))
            fd = ndev.extract_independent_features(
                card, ex=ex, x=x, bank_dist=bank_dist,
                donor_accuracy=donor_acc,
            )
            cards.append(card)
            summaries.append(_card_summary(card))
            labels.append(ndev._labels(card))
            feats.append(fd)
            attributes.append({
                "case_index": int(ci),
                "official_test_index": int(selected_idx[ci]),
                "true_class": int(y_cases[ci]),
                "predicted_class": int(card.predicted_class),
                "target_class": int(card.target_class),
                "issued": bool(card.issued),
                "verification_level": int(card.verification_level),
                "strong_except_delay": bool(card.strong_except_delay),
                "strong_with_delay": bool(card.strong_with_delay),
                "working_confidence": card.working_confidence,
                "failure_reason": card.failure_reason,
                "intervals": card.intervals,
                "gates": card.gates,
                "features": fd,
                "model_calls": int(calls),
                "seconds": float(seconds),
            })
        issued = np.asarray([bool(s["issued"]) for s in summaries])
        if include_primary_policy:
            raw_scores, cal_scores = _score_features(
                feats, issued, frozen_model
            )
            for i, a in enumerate(attributes):
                a["sc_raw_probability"] = (
                    None if raw_scores[i] < 0 else float(raw_scores[i])
                )
                a["sc_calibrated_probability"] = (
                    None if cal_scores[i] < 0 else float(cal_scores[i])
                )
        else:
            raw_scores = np.full(len(cards), -1.0)
            cal_scores = np.full(len(cards), -1.0)
        evaluation = _evaluate_cards(
            summaries, attributes, labels, raw_scores, cal_scores,
            include_primary_policy=include_primary_policy,
        )
        if include_primary_policy:
            selected = evaluation["primary_selective_policy"]["selected_indices"]
            for i, a in enumerate(attributes):
                a["selected_by_primary_policy"] = bool(i in selected)
        return evaluation, attributes, summaries

    primary_eval, primary_rows, primary_cards = run_config(
        LENGTHS_PRIMARY, include_primary_policy=True
    )
    primary_eval["config_name"] = "short7_b25"
    primary_eval["lengths"] = list(LENGTHS_PRIMARY)
    primary_eval["accuracy_on_test_cases"] = test_acc
    primary_eval["internal_val_accuracy"] = va_acc
    primary_eval["donor_accuracy"] = donor_acc
    primary_eval["model_fit_seconds"] = float(fit_seconds)
    print(json.dumps({
        "phase": "primary_done",
        "L3plus": primary_eval["L3plus_count"],
        "L4plus": primary_eval["L4plus_count"],
        "L5plus": primary_eval["L5plus_count"],
        "W1": primary_eval["selective_W"]["1.0"],
        "primary_selective": primary_eval["primary_selective_policy"],
    }), flush=True)

    secondary_eval, secondary_rows, secondary_cards = run_config(
        LENGTHS_SECONDARY, include_primary_policy=False
    )
    secondary_eval["config_name"] = "mixed_b25"
    secondary_eval["lengths"] = list(LENGTHS_SECONDARY)
    secondary_eval["accuracy_on_test_cases"] = test_acc
    secondary_eval["internal_val_accuracy"] = va_acc
    secondary_eval["donor_accuracy"] = donor_acc
    secondary_eval["note"] = "descriptive secondary config only; no model-based selective claim"
    print(json.dumps({
        "phase": "secondary_done",
        "L3plus": secondary_eval["L3plus_count"],
        "L4plus": secondary_eval["L4plus_count"],
        "L5plus": secondary_eval["L5plus_count"],
        "W1": secondary_eval["selective_W"]["1.0"],
    }), flush=True)

    psel = primary_eval["primary_selective_policy"]
    crit1 = bool(
        primary_eval["L3plus_rate"] >= 0.30
        and primary_eval["L3plus_binom_p_gt_020"] < 0.05
    )
    crit2 = bool(
        psel["coverage"] is not None and psel["coverage"] >= 0.25
        and psel["precision"] is not None and psel["precision"] >= 0.80
    )
    report = {
        "status": "complete_confirmatory_one_shot",
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_sha,
        "official_test_arrays_read": True,
        "official_test_burned": True,
        "burn_note": (
            "MiddlePhalanxOutlineAgeGroup official TEST was opened once for "
            "this frozen confirmatory protocol; do not reuse for exploratory tuning."
        ),
        "dataset": DATASET_KEY,
        "aeon_name": AEON_NAME,
        "primary_model": "extra_trees_current12",
        "primary_config": "short7_b25",
        "candidate_selection": "length_balanced",
        "target_selection": "working",
        "frozen_model": {
            "path": str(MODEL_PATH.relative_to(ROOT)),
            "sha256": model_sha,
            "feature_file": str(FEATURE_FILE.relative_to(ROOT)),
            "feature_file_sha256": feature_sha,
            "threshold": 0.50,
            "topup_to_min_coverage": 0.25,
        },
        "split": {
            "train_split_seed": TRAIN_SPLIT_SEED,
            "donor_split_seed": DONOR_SPLIT_SEED,
            "n_official_train": int(len(y)),
            "n_tr": int(len(tr)), "n_va": int(len(va)),
            "n_fit": int(len(fit_idx)), "n_donor": int(len(donor_idx)),
            "n_official_test": int(len(y_test)),
            "n_selected_test_cases": int(len(selected_idx)),
            "selected_per_class_cap": CAP_PER_CLASS,
            "selected_per_class_actual": selected_per_class,
            "case_seed": CASE_SEED,
        },
        "selected_test_indices": selected_idx.tolist(),
        "selected_test_windows_sha256": subset_sha,
        "primary_criteria": {
            "criterion1_L3plus_rate_ge_030_and_binom_p_lt_005_vs_020": {
                "passed": crit1,
                "rate": primary_eval["L3plus_rate"],
                "wilson95": primary_eval["L3plus_wilson95"],
                "binom_p": primary_eval["L3plus_binom_p_gt_020"],
            },
            "criterion2_selective_L3plus_precision_ge_080_coverage_ge_025": {
                "passed": crit2,
                "selected": psel["selected"],
                "coverage": psel["coverage"],
                "hits": psel["hits"],
                "precision": psel["precision"],
                "precision_wilson95": psel["precision_wilson95"],
                "topup_added": psel["topup_added"],
            },
            "both_passed": bool(crit1 and crit2),
        },
        "primary": primary_eval,
        "primary_rows": primary_rows,
        "secondary_mixed_b25": secondary_eval,
        "secondary_rows": secondary_rows,
        "model_diagnostics": {
            "val_accuracy": va_acc, "donor_accuracy": donor_acc,
            "test_accuracy_on_selected": test_acc,
            "fit_seconds": float(fit_seconds),
        },
        "run_started_utc": started_utc,
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": float(time.time() - t_start),
    }
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path,
        default=Path("artifacts/confirmatory_mpag_test_2026_12_19"),
    )
    p.add_argument("--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache"))
    args = p.parse_args()
    r = run(args.out, cache=args.aeon_cache)
    if r.get("status") == "protocol_aborted_after_opening_test":
        print(json.dumps(r, indent=2))
        return
    print(json.dumps({
        "official_test_arrays_read": r["official_test_arrays_read"],
        "primary_model": r["primary_model"],
        "primary_criteria": r["primary_criteria"],
        "primary": {
            "L3plus": r["primary"]["L3plus_count"],
            "L4plus": r["primary"]["L4plus_count"],
            "L5plus": r["primary"]["L5plus_count"],
            "W1": r["primary"]["selective_W"]["1.0"],
            "primary_selective": r["primary"]["primary_selective_policy"],
        },
        "secondary_mixed": {
            "L3plus": r["secondary_mixed_b25"]["L3plus_count"],
            "L4plus": r["secondary_mixed_b25"]["L4plus_count"],
            "L5plus": r["secondary_mixed_b25"]["L5plus_count"],
        },
        "wall_seconds": round(r["wall_seconds"], 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
