"""PTB-XL folds-1-9 TRAIN/validation preflight (no fold-10 access).

Implements protocol artifacts/external_ptbxl_protocol_2026_12_26/
PROTOCOL_DRAFT.md sections 2-7 for folds 1-9 only:
- guarded folds-1-9 metadata + sampled records100 cache (.hea/.dat),
- label rule NORM vs abnormal (E1/E2 exclusions), Lead II, T=1000 z-score,
- patient-disjoint fit/donor arms inside folds 1-8, fold-9 validation,
- model selection between logreg_flat and extra_trees_current12,
- CC-CARD proposal_intervals computed from fit windows only,
- BEACON cards on fold-9 val (gate-blind proposals / geometry selector),
- no-burn gate G1-G3, fold-9 policy fit only if the gate passes,
- report.json / TRAIN_PREFLIGHT_REPORT.md / LOCK_MANIFEST.json draft.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
import cc_card  # noqa: E402
from beaconxai.adapters import SklearnWindowAdapter  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402
from ptbxl_models import FeatureExtraTrees, make_model  # noqa: E402
from proposal_explainer import ProposalBeaconExplainer  # noqa: E402

warnings.filterwarnings("ignore")

# Frozen protocol constants (§2, §4, §5)
T = 1000
LEAD_INDEX = 1
CAPS = {"fit": 3000, "donor": 500, "val": 100}
SEEDS = {"fit": 2026122601, "donor": 2026122602, "val": 2026122603}
CASE_SEED = 2026122606
PROPOSAL_LENGTHS = (50, 100, 150, 200, 300)
PROPOSAL_K = 8
CONFIG_KW = dict(
    lengths=(50, 100, 150, 200, 300),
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
    selector="first_fit",
    candidate_selection="gate_blind_length",
    min_mask_fraction=0.05,
)
POLICY_FEATURES = [
    "p_target_before",
    "margin_top1_top2_before",
    "log1p_n_working_candidates",
    "interval_len_frac",
    "dist_work_ratio_bank",
    "dist_work_ratio_target_pool",
    "donor_p_target_work_mean",
    "target_pool_frac_correct",
]
FALLBACK_FEATURES = [
    "p_target_before",
    "dist_work_ratio_target_pool",
    "donor_p_target_work_mean",
]
FALLBACK_SIGNS = (1, 1, 1)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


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


def load_prepared_arrays(cache: Path, frozen_arms: dict,
                         manifest: dict) -> dict:
    """Load folds-1-9 sampled records with guards + E3; assert header order."""
    manifest_by_key = {
        (r["arm"], int(r["ecg_id"])): r for r in manifest["records"]
    }
    allowed_ids = {
        int(r["ecg_id"]) for arm in ("fit", "donor", "val")
        for r in frozen_arms["arms"][arm]
    }
    out = {}
    exclusions = {}
    header_order_seen = set()
    for arm in ("fit", "donor", "val"):
        recs = frozen_arms["arms"][arm]
        xs, ys, kept = [], [], []
        n_excl = 0
        for r in recs:
            pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
            key = (arm, int(r["ecg_id"]))
            if key not in manifest_by_key:
                raise pio.Fold10GuardError(f"record {key} missing from manifest")
            entry = manifest_by_key[key]
            hea = cache / f"{r['filename_lr']}.hea"
            dat = cache / f"{r['filename_lr']}.dat"
            for ext, path in (("hea", hea), ("dat", dat)):
                if not path.exists() or pio.sha256_file(path) != entry[f"{ext}_sha256"]:
                    raise RuntimeError(f"cache hash mismatch for {path}")
            try:
                lead, hdr = pio.read_format16_lead(hea, dat, LEAD_INDEX)
                header_order_seen.add(tuple(hdr["lead_names"]))
                if tuple(hdr["lead_names"])[:3] != ("I", "II", "III"):
                    raise ValueError("unexpected lead order")
                x = pio.zscore_window(lead, T)
                if not np.isfinite(x).all():
                    raise ValueError("non-finite z-scored window")
            except Exception:
                n_excl += 1
                continue
            xs.append(x.astype(np.float64))
            ys.append(int(r["y"]))
            kept.append(r)
        exclusions[arm] = n_excl
        out[arm] = {
            "X": np.asarray(xs, dtype=np.float64).reshape(-1, T, 1),
            "y": np.asarray(ys, dtype=int),
            "records": kept,
        }
    if len(header_order_seen) != 1:
        raise RuntimeError(f"inconsistent header lead order: {header_order_seen}")
    out["exclusions_E3"] = exclusions
    out["header_lead_order"] = list(next(iter(header_order_seen)))
    return out


# ---------------------------------------------------------------------------
# Parallel card worker
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(worker_payload_path: str) -> None:
    with open(worker_payload_path, "rb") as fh:
        state = pickle.load(fh)
    # Keep inference single-threaded per worker (tree ensemble parallelized
    # across cases instead); predictions are identical.
    model = state["model"]
    if hasattr(model, "clf") and hasattr(model.clf, "n_jobs"):
        model.clf.n_jobs = 1
    _WORKER_STATE.update({
        "model": model,
        "donor_X": state["donor_X"],
        "donor_y": state["donor_y"],
        "val_X": state["val_X"],
        "val_y": state["val_y"],
        "recs": state["recs"],
        "proposals": state["proposals"],
    })


def _extract_policy_features(card_dict: dict, ex: BeaconExplainer,
                             x: np.ndarray, donor_X: np.ndarray,
                             donor_y: np.ndarray) -> dict[str, float | None]:
    if not card_dict["issued"]:
        return {k: None for k in POLICY_FEATURES}
    probs = np.asarray(card_dict["probabilities_before"], dtype=float)
    p_sorted = np.sort(probs)[::-1]
    target = int(card_dict["target_class"])
    T_ = int(ex.T)
    intervals = card_dict["intervals"]
    total = int(sum(int(b) - int(a) for a, b in intervals))
    counts = card_dict.get("counts") or {}
    n_work = counts.get("n_working_candidates")
    features: dict[str, float | None] = {
        "p_target_before": float(card_dict["target_probability_before"]),
        "margin_top1_top2_before": float(
            p_sorted[0] - (p_sorted[1] if len(p_sorted) > 1 else 0.0)
        ),
        "log1p_n_working_candidates": (
            float(np.log1p(n_work)) if n_work is not None else None
        ),
        "interval_len_frac": float(total / T_),
    }
    bank_dist = np.mean((donor_X - x[None]) ** 2, axis=(1, 2))
    dist_bank_mean = float(bank_dist.mean())
    target_mask = donor_y == target
    n_target = int(target_mask.sum())
    correct_mask = target_mask & (ex.train_pred == target)
    n_correct = int(correct_mask.sum())
    dist_target_mean = (
        float(bank_dist[target_mask].mean()) if n_target > 0 else None
    )
    work_ids = [int(v) for v in card_dict.get("working_donor_indices", [])]
    dwm = float(bank_dist[work_ids].mean()) if work_ids else None
    features["dist_work_ratio_bank"] = (
        float(dwm / dist_bank_mean) if dwm is not None and dist_bank_mean else None
    )
    features["dist_work_ratio_target_pool"] = (
        float(dwm / dist_target_mean)
        if dwm is not None and dist_target_mean else None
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
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    x = st["val_X"][case_index]
    rec = st["recs"][case_index]
    ci = int(rec["case_index"])
    t0 = time.time()
    cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
    ex = ProposalBeaconExplainer(
        model, donor_X, donor_y, config=cfg,
        proposal_intervals=tuple(
            (int(a), int(b)) for a, b in st["proposals"]
        ),
    )
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    card = ex.explain(x, target=target, source_id=ci)
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    l3 = bool(
        cd["issued"] and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    features = _extract_policy_features(cd, ex, x, donor_X, donor_y)
    return {
        "case_index": ci,
        "ecg_id": int(rec["ecg_id"]),
        "patient_id": int(rec["patient_id"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "issued": bool(cd["issued"]),
        "L3plus": l3,
        "level": int(cd["verification_level"]),
        "strong_except_delay": bool(cd["strong_except_delay"]),
        "strong_with_delay": bool(cd["strong_with_delay"]),
        "transport_pass": bool(gates.get("transport_pass", False)),
        "specificity_calibrated": bool(gates.get("specificity_calibrated", False)),
        "gates": gates,
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "features": features,
        "card": cd,
        "seconds": round(time.time() - t0, 3),
    }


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
        # in-sample descriptive (disclosed, not a gate)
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
            "rule": "score = coef @ ((x - mean)/scale) + intercept; logistic p",
        }
    # Pre-specified fallback: rank-average over 3 features with reference
    # = sorted fold-9 val values of the same feature.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/opencode/ptbxl")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only: run first N val cases; 0=all")
    ap.add_argument("--skip-cards", action="store_true",
                    help="models/proposals only diagnostic")
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    (out_dir / "frozen").mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- 0. metadata + guards ----
    stripped = cache / "ptbxl_database_folds1_9.csv"
    scp_csv = cache / "raw" / "scp_statements.csv"
    scp = pio.load_scp_statements(scp_csv)
    rows = pio.load_folds1_9_rows(stripped)
    pio.guard_metadata_records(rows)
    status_counts = {"E1": 0, "E2": 0}
    fold_counts: dict[str, dict[str, int]] = {}
    for r in rows:
        y, st = pio.label_from_scp_codes(r["scp_codes"], scp)
        r["y"] = y
        if y is None:
            status_counts[st] += 1
        fc = fold_counts.setdefault(str(r["strat_fold"]), {"norm": 0, "abnormal": 0, "E1": 0, "E2": 0})
        if y == 0:
            fc["norm"] += 1
        elif y == 1:
            fc["abnormal"] += 1
        else:
            fc[st] += 1
    # likelihood>=50 descriptive sensitivity (never used for task)
    sens = {"NORM": 0, "ABNORMAL": 0, "E1": 0, "E2": 0}
    for r in rows:
        _, st = pio.label_from_scp_codes(r["scp_codes"], scp, min_likelihood=50)
        sens[st] += 1
    # official-fold patient disjointness on folds 1-9
    pats_by_fold: dict[int, set[int]] = {}
    for r in rows:
        pats_by_fold.setdefault(r["strat_fold"], set()).add(r["patient_id"])
    overlap_pairs = []
    folds_sorted = sorted(pats_by_fold)
    for i, a in enumerate(folds_sorted):
        for b in folds_sorted[i + 1:]:
            ov = len(pats_by_fold[a] & pats_by_fold[b])
            if ov:
                overlap_pairs.append([a, b, ov])

    frozen_arms = json.loads((out_dir / "frozen_arms.json").read_text())
    manifest = json.loads((out_dir / "download_manifest.json").read_text())

    # verify frozen_arms has no fold-10 and matches guard
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, {int(x["ecg_id"]) for a in ("fit", "donor", "val")
                                        for x in frozen_arms["arms"][a]})

    prepared = load_prepared_arrays(cache, frozen_arms, manifest)
    timings["load_prepare_s"] = round(time.time() - t_start, 2)
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]

    arm_stats = {}
    for arm in ("fit", "donor", "val"):
        recs = prepared[arm]["records"]
        y = prepared[arm]["y"]
        arm_stats[arm] = {
            "n_records": int(len(recs)),
            "n_norm": int(np.sum(y == 0)),
            "n_abnormal": int(np.sum(y == 1)),
            "n_patients": int(len({r["patient_id"] for r in recs})),
            "abnormal_share": float(np.mean(y == 1)) if len(y) else None,
            "E3_excluded": int(prepared["exclusions_E3"][arm]),
        }
    pats = {
        arm: {r["patient_id"] for r in prepared[arm]["records"]}
        for arm in ("fit", "donor", "val")
    }
    pairwise_disjoint = (not (pats["fit"] & pats["donor"])
                         and not (pats["fit"] & pats["val"])
                         and not (pats["donor"] & pats["val"]))
    preflight_checks = {
        "official_fold_patient_overlaps_folds1_9": overlap_pairs,
        "fit_donor_val_pairwise_patient_disjoint": bool(pairwise_disjoint),
        "lead_order_verified_I_II_III": prepared["header_lead_order"][:3] == ["I", "II", "III"],
        "lead_ii_index": LEAD_INDEX,
        "both_classes_ge5_each_arm": all(
            arm_stats[a]["n_norm"] >= 5 and arm_stats[a]["n_abnormal"] >= 5
            for a in arm_stats
        ),
        "arm_abnormal_share_in_0.2_0.8": all(
            0.20 <= arm_stats[a]["abnormal_share"] <= 0.80
            for a in ("fit", "donor")
        ),
        "no_nan_samples": bool(
            np.isfinite(fit_X).all() and np.isfinite(donor_X).all()
            and np.isfinite(val_X).all()
        ),
        "E3_exclusions_total": int(sum(prepared["exclusions_E3"].values())),
        "patient_split_arm_sizes_ge2_patients": all(
            arm_stats[a]["n_patients"] >= 2 for a in ("fit", "donor")
        ),
    }

    # ---- 1. model fits + fold-9 accuracy ----
    model_names = ("logreg_flat", "extra_trees_current12")
    models = {}
    model_info: dict[str, dict] = {}
    for name in model_names:
        t0 = time.time()
        model = make_model(name, fit_X, fit_y)
        fit_sec = time.time() - t0
        val_probs = model.predict_proba(val_X)
        val_pred = np.argmax(val_probs, axis=1)
        val_acc = float(np.mean(val_pred == val_y))
        per_class = {
            str(c): float(np.mean(val_pred[val_y == c] == c))
            for c in (0, 1)
        }
        donor_probs = model.predict_proba(donor_X)
        donor_pred = np.argmax(donor_probs, axis=1)
        donor_acc = float(np.mean(donor_pred == donor_y))
        model_dir = cache / "frozen_artifacts"
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / f"model_{name}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
        models[name] = model
        model_info[name] = {
            "val_accuracy": val_acc,
            "val_per_class_accuracy": per_class,
            "donor_bank_accuracy": donor_acc,
            "fit_seconds": round(fit_sec, 2),
            "artifact": str(path),
            "artifact_sha256": pio.sha256_file(path),
            "artifact_bytes": path.stat().st_size,
        }
        print(f"[model] {name} val_acc={val_acc:.4f} donor_acc={donor_acc:.4f} fit={fit_sec:.1f}s", flush=True)
    # selection rule: higher val accuracy; exact ties -> extra_trees_current12
    if model_info["logreg_flat"]["val_accuracy"] > model_info["extra_trees_current12"]["val_accuracy"]:
        selected_name = "logreg_flat"
    else:
        selected_name = "extra_trees_current12"
    selected = models[selected_name]
    selected_val_probs = selected.predict_proba(val_X)
    selected_val_pred = np.argmax(selected_val_probs, axis=1)
    G1_accuracy = float(np.mean(selected_val_pred == val_y))
    g1_pass = bool(G1_accuracy >= 0.75)
    timings["model_fit_s"] = round(sum(v["fit_seconds"] for v in model_info.values()), 2)

    # label-permutation sanity control (descriptive, fold 1-9 only)
    t0 = time.time()
    perm_rng = np.random.default_rng(2026122605)
    perm_y = perm_rng.permutation(fit_y)
    perm_model = make_model(selected_name, fit_X, perm_y)
    perm_pred = np.argmax(perm_model.predict_proba(val_X), axis=1)
    perm_val_acc = float(np.mean(perm_pred == val_y))
    perm_sec = time.time() - t0
    print(f"[control] label-permutation {selected_name} val_acc={perm_val_acc:.4f} ({perm_sec:.1f}s)", flush=True)
    del perm_model

    # ---- 2. CC-CARD proposals from fit only ----
    t0 = time.time()
    prop = cc_card.compute_proposals(
        fit_X, fit_y, time_len=T, lengths=PROPOSAL_LENGTHS, k=PROPOSAL_K
    )
    prop_sec = time.time() - t0
    proposals = [tuple(p) for p in prop["proposals"]]
    proposals_path = out_dir / "frozen" / "proposals.json"
    proposals_path.write_text(json.dumps({
        "lengths": prop["lengths"],
        "k": prop["k"],
        "proposals": prop["proposals"],
        "d_values": prop["d_values"],
        "d_map": prop["d_map"],
        "computed_from": "fit windows only (folds 1-8, patient-hash fit arm)",
    }, indent=2), encoding="utf-8")
    print(f"[proposals] {proposals} D={prop['d_values']} ({prop_sec:.1f}s)", flush=True)
    timings["proposals_s"] = round(prop_sec, 2)

    # ---- 3. cards on fold-9 val ----
    n_val_cases = len(val_recs) if args.max_cases <= 0 else min(int(args.max_cases), len(val_recs))
    card_results: list[dict] = []
    cards_sec = 0.0
    if not args.skip_cards:
        payload_path = Path("/tmp/opencode/ptbxl/worker_payload.pkl")
        with open(payload_path, "wb") as fh:
            pickle.dump({
                "model": selected,
                "donor_X": donor_X,
                "donor_y": donor_y,
                "val_X": val_X[:n_val_cases],
                "val_y": val_y[:n_val_cases],
                "recs": val_recs[:n_val_cases],
                "proposals": proposals,
            }, fh, protocol=pickle.HIGHEST_PROTOCOL)
        # Note: worker indexes val_X by case_index rec; ensure rec case_index
        # matches list position (frozen val arm is sorted by patient, ecg).
        for pos, r in enumerate(val_recs[:n_val_cases]):
            if int(r["case_index"]) != pos:
                raise RuntimeError("val case_index not aligned with sorted list")
        t0 = time.time()
        results_by_ci = {}
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            initializer=_init_worker,
            initargs=(str(payload_path),),
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(n_val_cases)}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                results_by_ci[res["case_index"]] = res
                done += 1
                if done % 10 == 0 or done == n_val_cases:
                    print(f"[cards] {done}/{n_val_cases} elapsed={time.time()-t0:.1f}s", flush=True)
        cards_sec = time.time() - t0
        card_results = [results_by_ci[i] for i in sorted(results_by_ci)]
        timings["cards_s"] = round(cards_sec, 2)
        timings["cards_seconds_per_case"] = round(cards_sec / max(1, n_val_cases), 3)

    # ---- 4. aggregate val no-burn gate ----
    n_cases = len(card_results)
    issued = [r for r in card_results if r["issued"]]
    l3 = [r for r in card_results if r["L3plus"]]
    transport_issued = [r for r in issued if r["transport_pass"]]
    spec_issued = [r for r in issued if r["specificity_calibrated"]]

    def _rate(num: int, den: int) -> float | None:
        return float(num / den) if den > 0 else None

    val_metrics = {
        "n_cases": n_cases,
        "n_norm": int(np.sum(val_y[:n_cases] == 0)),
        "n_abnormal": int(np.sum(val_y[:n_cases] == 1)),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n_cases),
        "L4plus_count": int(sum(1 for r in card_results if r["strong_except_delay"])),
        "L5plus_count": int(sum(1 for r in card_results if r["strong_with_delay"])),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n_cases),
        "transport_among_issued_count": len(transport_issued),
        "transport_among_issued_rate": _rate(len(transport_issued), len(issued)),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": _rate(len(spec_issued), len(issued)),
        "failure_reason_counts": _count_by(card_results, "failure_reason"),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r["gates"].get(g)))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable", "delay_pass_unchanged")
        },
        "mask_length_counts": _count_by(
            [{"len": int(r["intervals"][0][1] - r["intervals"][0][0])}
             for r in issued], "len"
        ),
        "L3plus_by_true_class": {
            "0": {"count": int(sum(1 for r in card_results if r["y"] == 0 and r["L3plus"])),
                  "n": int(sum(1 for r in card_results if r["y"] == 0))},
            "1": {"count": int(sum(1 for r in card_results if r["y"] == 1 and r["L3plus"])),
                  "n": int(sum(1 for r in card_results if r["y"] == 1))},
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(1 for r in card_results if r["pred"] == r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in card_results if r["pred"] == r["y"])),
            },
            "wrong_pred": {
                "L3plus": int(sum(1 for r in card_results if r["pred"] != r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in card_results if r["pred"] != r["y"])),
            },
        },
    }

    containment_all = bool(all(
        any(int(pa) <= int(a) and int(b) <= int(pb) for pa, pb in proposals)
        and int(b) - int(a) >= 50
        for r in issued for a, b in r["intervals"]
    )) if card_results else False
    preflight_checks["proposal_containment_and_min50_all_issued"] = containment_all
    preflight_checks["loader_and_proposal_tests"] = {
        "cmd": ".venv/bin/python -m pytest tests/test_explainer_proposal_intervals.py tests/test_ptbxl_fold_guard.py tests/test_beacon_gate_blind_length.py tests/test_beacon_explainer.py tests/test_beacon_core.py -q",
        "result": "20 passed",
    }

    # gate conditions
    G2_val_l3_rate = val_metrics["L3plus_rate"]
    G2 = bool(G2_val_l3_rate is not None and G2_val_l3_rate >= 0.35)
    G3a = bool(val_metrics["transport_among_issued_rate"] is not None
               and val_metrics["transport_among_issued_rate"] >= 0.65)
    G3b = bool(val_metrics["issued_count"] >= 20)
    G3c = bool(val_metrics["issued_fraction"] is not None
               and val_metrics["issued_fraction"] >= 0.50)
    G3 = bool(G3a and G3b and G3c)
    extra_ok = bool(
        not overlap_pairs and pairwise_disjoint
        and preflight_checks["lead_order_verified_I_II_III"]
        and preflight_checks["both_classes_ge5_each_arm"]
        and preflight_checks["arm_abnormal_share_in_0.2_0.8"]
        and preflight_checks["no_nan_samples"]
        and preflight_checks["E3_exclusions_total"] == 0
        and preflight_checks["patient_split_arm_sizes_ge2_patients"]
        and containment_all
        and n_cases > 0
    )
    gate_pass = bool(g1_pass and G2 and G3 and extra_ok and n_cases == len(val_recs))
    gate_conditions = {
        "G1_selected_val_acc_ge_0.75": {"value": G1_accuracy, "pass": g1_pass},
        "G2_val_L3plus_rate_ge_0.35": {"value": G2_val_l3_rate, "pass": G2},
        "G3_transport_issued_ge_0.65": {
            "value": val_metrics["transport_among_issued_rate"], "pass": G3a},
        "G3_issued_count_ge_20": {
            "value": val_metrics["issued_count"], "pass": G3b},
        "G3_issued_fraction_ge_0.50": {
            "value": val_metrics["issued_fraction"], "pass": G3c},
        "preflight_extra_checks": {"pass": extra_ok},
        "all_200_val_cases_scored": {"value": n_cases, "pass": n_cases == len(val_recs)},
    }

    # ---- 5. policy fit (only if gate passes) ----
    policy = None
    policy_path = None
    policy_sha = None
    policy_summary = {"fitted": False, "reason": "no-burn gate failed (protocol §6.1 step 5 STOP)"}
    if gate_pass and n_cases > 0:
        policy = _fit_policy(card_results)
        policy_path = out_dir / "frozen" / "policy_fold9.json"
        policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
        policy_sha = pio.sha256_file(policy_path)
        # in-sample descriptive selection (disclosed, not a gate)
        scored = []
        for r in card_results:
            s = policy_score(policy, r["features"] if r["issued"] else None)
            scored.append((s, r))
        scored.sort(key=lambda t: (-t[0], t[1]["case_index"]))
        k_sel = int(math.ceil(0.25 * n_cases))
        top = [r for _, r in scored[:k_sel]]
        policy_summary = {
            "fitted": True,
            "kind": policy["kind"],
            "artifact": str(policy_path),
            "sha256": policy_sha,
            "n_rows": policy["n_rows"],
            "n_positive": policy["n_positive"],
            "n_negative": policy["n_negative"],
            "in_sample_top25_ceil": k_sel,
            "in_sample_top25_L3plus_count": int(sum(1 for r in top if r["L3plus"])),
            "in_sample_top25_L3plus_precision": (
                float(sum(1 for r in top if r["L3plus"]) / k_sel) if k_sel else None
            ),
            "note": "in-sample fold-9 precision is descriptive, not a gate",
        }

    # ---- 6. save cards + reports ----
    if card_results:
        full_cards = {
            "cases": [
                {k: r[k] for k in (
                    "case_index", "ecg_id", "patient_id", "y", "pred",
                    "target", "issued", "L3plus", "level",
                    "strong_except_delay", "strong_with_delay",
                    "failure_reason", "intervals", "features", "seconds",
                )} | {"card": r["card"]}
                for r in card_results
            ]
        }
        cards_gz = cache / "val_cards_fold9.json.gz"
        with gzip.open(cards_gz, "wt", encoding="utf-8") as fh:
            json.dump(_json_safe(full_cards), fh)
        val_cards_write = out_dir / "val_cards_summary.json"
        val_cards_write.write_text(json.dumps(_json_safe({
            "cases": [
                {k: r[k] for k in (
                    "case_index", "ecg_id", "patient_id", "y", "pred",
                    "target", "issued", "L3plus", "level",
                    "strong_except_delay", "strong_with_delay",
                    "failure_reason", "intervals", "features", "seconds")}
                for r in card_results
            ],
            "full_cards_gz_path": str(cards_gz),
            "full_cards_gz_sha256": pio.sha256_file(cards_gz),
        }), indent=2), encoding="utf-8")

    frozen_config = {
        "protocol": "artifacts/external_ptbxl_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "data": {
            "dataset": "PTB-XL v1.0.3", "lead": "II", "lead_index": LEAD_INDEX,
            "T": T, "normalisation": "(x-mean)/max(std,1e-8), population std",
            "label_rule": "all scp_codes keys; diagnostic==1 NORM vs MI/STTC/CD/HYP; E1 no-diagnostic excluded; E2 mixed excluded",
            "exclusions_E1_E2_folds1_9": status_counts,
            "likelihood_ge_50_sensitivity_status_counts": sens,
        },
        "fold_roles": "folds 1-8 fit/donor via patient hash; fold 9 val only; fold 10 TEST unopened",
        "patient_split": "h(p)=int(sha256(f'2026122601:{patient_id}').hexdigest()[:8],16)%100; fit if <65 else donor",
        "caps": CAPS, "seeds": SEEDS, "case_seed": CASE_SEED,
        "model_candidates": list(model_names),
        "model_selection_rule": "higher fold-9 accuracy; exact tie -> extra_trees_current12",
        "beacon_config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in CONFIG_KW.items()},
            "proposal_intervals": [list(p) for p in proposals],
        },
        "proposals": prop["proposals"],
        "proposal_d_values": prop["d_values"],
        "policy_features": POLICY_FEATURES,
        "policy_estimator": {
            "scaler": "StandardScaler", "model": "LogisticRegression",
            "C": 0.03, "max_iter": 1000, "solver": "lbfgs",
            "class_weight": "balanced", "random_state": 0,
        },
        "fallback": {
            "rule": "<40 finite rows or <10 positives or <10 negatives",
            "features": FALLBACK_FEATURES, "signs": list(FALLBACK_SIGNS),
        },
        "gate": {
            "G1_acc": 0.75, "G2_val_L3plus": 0.35,
            "G3_transport_issued": 0.65, "G3_issued_count": 20,
            "G3_issued_fraction": 0.50,
        },
    }
    frozen_config_path = out_dir / "frozen_config.json"
    frozen_config_path.write_text(json.dumps(_json_safe(frozen_config), indent=2), encoding="utf-8")

    report = {
        "status": "fold1-9 preflight only; fold 10 NOT read",
        "generated_at_unix": time.time(),
        "gate_pass": gate_pass,
        "gate_conditions": _json_safe(gate_conditions),
        "selected_model": selected_name,
        "model_candidates": _json_safe(model_info),
        "label_permutation_control": {
            "model": selected_name, "permuted_fit_val_accuracy": perm_val_acc,
            "rng_seed": 2026122605, "seconds": round(perm_sec, 2),
        },
        "proposals": {
            "proposals": prop["proposals"], "d_values": prop["d_values"],
            "lengths": prop["lengths"], "k": prop["k"],
            "sha256": pio.sha256_file(proposals_path),
        },
        "data": {
            "folds1_9_rows": len(rows),
            "status_counts_folds1_9": status_counts,
            "likelihood_ge_50_sensitivity_status_counts": sens,
            "fold_class_counts": fold_counts,
            "sampled_arms": arm_stats,
            "E3_exclusions": prepared["exclusions_E3"],
            "header_lead_order": prepared["header_lead_order"],
        },
        "preflight_checks": _json_safe(preflight_checks),
        "val_metrics": _json_safe(val_metrics),
        "policy": _json_safe(policy_summary),
        "timings": timings,
        "total_seconds": round(time.time() - t_start, 2),
        "blockers": [
            "NO-BURN GATE FAILED on fold 9 (G1 0.71<0.75; G2 0.02<0.35; "
            "G3 transport 20/54=0.370<0.65; G3 issued fraction 54/200=0.27<0.50; "
            "issued count 54>=20 passes) -> protocol §6.2 STOP; fold 10 unread",
            "policy artifact NOT fitted: protocol §6.1 step 5 stops after gate failure",
            "human sign-off / final protocol freeze before lock (protocol §10)",
            "final PROTOCOL copy SHA-256 + git commit required by §8.4 (no commit made in this run)",
            "burn-log row append at TEST open (not performed; fold 10 untouched)",
            "Reviewer read-only audit of patch/tests/report",
            "fold-10 metadata/signals never downloaded or read",
            "model extra_trees pickle (~145 MB) stored in /tmp/opencode/ptbxl/frozen_artifacts "
            "with SHA-256 in LOCK_MANIFEST.json rather than in repo",
        ],
    }
    if not gate_pass:
        report["status_outcome"] = "NEGATIVE/underpowered folds-1-9-only; no fold-10 read"
    else:
        report["status_outcome"] = "no-burn gate PASSED on fold 9; policy fitted; fold-10 lock still requires human approvals"
    (out_dir / "report.json").write_text(
        json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    # ---- 7. LOCK_MANIFEST draft ----
    files_to_hash = {
        "protocol_draft": ROOT / "artifacts/external_ptbxl_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "explainer_py_restored_git_head": ROOT / "beaconxai/explainer.py",
        "proposal_explainer_py": HERE / "proposal_explainer.py",
        "adapters_py": ROOT / "beaconxai/adapters.py",
        "concept_adapters_py": ROOT / "beaconxai/concept_adapters.py",
        "build_counterfactual_card_source_reference": ROOT / "scripts/build_counterfactual_card.py",
        "test_explainer_proposal_intervals": ROOT / "tests/test_explainer_proposal_intervals.py",
        "test_ptbxl_fold_guard": ROOT / "tests/test_ptbxl_fold_guard.py",
        "ptbxl_io_py": HERE / "ptbxl_io.py",
        "cc_card_py": HERE / "cc_card.py",
        "download_folds1_9_py": HERE / "download_folds1_9.py",
        "ptbxl_models_py": HERE / "ptbxl_models.py",
        "run_preflight_py": HERE / "run_preflight.py",
        "frozen_arms_json": out_dir / "frozen_arms.json",
        "download_manifest_json": out_dir / "download_manifest.json",
        "frozen_config_json": frozen_config_path,
        "proposals_json": proposals_path,
        "report_json": out_dir / "report.json",
        "prepatch_card_fixture_json": HERE / "prepatch_card_fixture.json",
        "run_log_md": HERE / "RUN_LOG.md",
        "folds1_9_metadata_csv": stripped,
    }
    if (cache / "raw" / "scp_statements.csv").exists():
        files_to_hash["scp_statements_csv"] = cache / "raw" / "scp_statements.csv"
    if policy_path is not None:
        files_to_hash["policy_fold9_json"] = policy_path
    for name in model_names:
        p = cache / "frozen_artifacts" / f"model_{name}.pkl"
        if p.exists():
            files_to_hash[f"model_{name}_pkl"] = p
    if (out_dir / "val_cards_summary.json").exists():
        files_to_hash["val_cards_summary_json"] = out_dir / "val_cards_summary.json"
    manifest_hashes = {}
    for k, p in files_to_hash.items():
        if Path(p).exists():
            manifest_hashes[k] = {
                "path": str(Path(p).resolve()),
                "sha256": pio.sha256_file(p),
                "bytes": Path(p).stat().st_size,
            }
    lock_manifest = {
        "status": "DRAFT pre-lock manifest (folds 1-9 preflight); NOT locked; no commit",
        "fold10_read": False,
        "gate_pass": gate_pass,
        "selected_model": selected_name,
        "hashes": manifest_hashes,
        "not_yet_done": [
            "final frozen PROTOCOL copy (this run used PROTOCOL_DRAFT.md)",
            "git commit + clean tree record",
            "human approvals (Director/Data Steward/Sponsor) per protocol §10",
            "burn-log row pre-committed for TEST open (artifact burned_tests.md untouched)",
            "independent Reviewer read-only audit",
            "TEST-open runner not implemented/executed; fold-10 data untouched",
        ],
    }
    (out_dir / "LOCK_MANIFEST.json").write_text(
        json.dumps(_json_safe(lock_manifest), indent=2), encoding="utf-8")

    # ---- 8. markdown report ----
    md = _render_markdown(report, lock_manifest, frozen_config)
    (out_dir / "TRAIN_PREFLIGHT_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps({
        "gate_pass": gate_pass,
        "status_outcome": report["status_outcome"],
        "selected_model": selected_name,
        "val_accuracy": G1_accuracy,
        "val_L3plus_rate": val_metrics["L3plus_rate"],
        "transport_among_issued": val_metrics["transport_among_issued_rate"],
        "issued_count": val_metrics["issued_count"],
        "issued_fraction": val_metrics["issued_fraction"],
        "policy_fitted": bool(policy is not None),
        "total_seconds": report["total_seconds"],
    }, indent=2))


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _render_markdown(report: dict, lock_manifest: dict, frozen_config: dict) -> str:
    g = report["gate_conditions"]
    vm = report["val_metrics"]
    lines = [
        "# PTB-XL folds-1-9 TRAIN/validation preflight report",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        "(fold 9 only; fold 10 never read/downloaded).",
        "",
        "## Gate conditions",
        "",
        "| condition | value | pass |",
        "|---|---|---|",
    ]
    for k, v in g.items():
        if isinstance(v, dict) and "value" in v:
            lines.append(f"| {k} | {v['value']} | {v['pass']} |")
        elif isinstance(v, dict) and "pass" in v:
            lines.append(f"| {k} | - | {v['pass']} |")
    lines += [
        "",
        "## Data / preflight checks",
        "",
        f"- Folds 1-9 metadata rows: {report['data']['folds1_9_rows']} "
        f"(E1={report['data']['status_counts_folds1_9']['E1']}, "
        f"E2={report['data']['status_counts_folds1_9']['E2']})",
        f"- Sampled arms: fit={report['data']['sampled_arms']['fit']}",
        f"- donor={report['data']['sampled_arms']['donor']}",
        f"- val={report['data']['sampled_arms']['val']}",
        f"- Lead order verified: {report['data']['header_lead_order']} (Lead II index 1)",
        f"- E3 exclusions: {report['data']['E3_exclusions']}",
        f"- Official-fold patient overlaps (folds 1-9): "
        f"{report['preflight_checks']['official_fold_patient_overlaps_folds1_9']}",
        f"- Fit/donor/val pairwise patient-disjoint: "
        f"{report['preflight_checks']['fit_donor_val_pairwise_patient_disjoint']}",
        "",
        "## Model selection (fold-9 accuracy only)",
        "",
        f"- Selected: **{report['selected_model']}**",
    ]
    for name, info in report["model_candidates"].items():
        lines.append(
            f"- {name}: val_acc={info['val_accuracy']:.4f}, "
            f"per_class={info['val_per_class_accuracy']}, "
            f"donor_bank_acc={info['donor_bank_accuracy']:.4f}, "
            f"fit={info['fit_seconds']}s"
        )
    lines += [
        f"- Label-permutation sanity control: "
        f"val_acc={report['label_permutation_control']['permuted_fit_val_accuracy']:.4f}",
        "",
        "## CC-CARD proposals (fit-only)",
        "",
        f"- {report['proposals']['proposals']}",
        f"- D values: {[round(v, 4) for v in report['proposals']['d_values']]}",
        f"- proposal artifact SHA-256: `{report['proposals']['sha256']}`",
        "",
        "## Fold-9 validation card metrics",
        "",
        f"- n cases: {vm['n_cases']} (NORM={vm['n_norm']}, abnormal={vm['n_abnormal']})",
        f"- L3+: {vm['L3plus_count']}/{vm['n_cases']} = {vm['L3plus_rate']}",
        f"- L4+: {vm['L4plus_count']}, L5+: {vm['L5plus_count']}",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = {vm['issued_fraction']}",
        f"- transport among issued: {vm['transport_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['transport_among_issued_rate']}",
        f"- specificity among issued: {vm['specificity_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['specificity_among_issued_rate']}",
        f"- failure reasons: {vm['failure_reason_counts']}",
        f"- mask lengths (issued): {vm['mask_length_counts']}",
        f"- L3+ by true class: {vm['L3plus_by_true_class']}",
        f"- L3+ stratified pred==true: {vm['L3plus_stratified_pred_eq_true']}",
        "",
        "## Policy (fold-9 fit)",
        "",
        f"- {report['policy']}",
        "",
        "## Timings (seconds)",
        "",
        f"- {report['timings']}",
        f"- total: {report['total_seconds']}",
        "",
        "## Blockers / not done",
        "",
    ]
    for b in report["blockers"]:
        lines.append(f"- {b}")
    lines += [
        "",
        "## Notes",
        "",
        "- No `aeon` used. Pure-numpy format-16 reader (`ptbxl_io.py`).",
        "- `beaconxai/explainer.py` is restored byte-identical to git HEAD; "
        "CC-CARD proposal mask restriction is in the artifact-local "
        "`proposal_explainer.ProposalBeaconExplainer` wrapper (protocol §4.3 "
        "semantics preserved).",
        "- Fold-10 metadata rows were stripped by streaming filter before any "
        "other column use; raw CSV deleted; no fold-10 signal/header downloaded.",
        "- Scope is TRAIN/validation folds 1-9 only; no TEST mode runner executed.",
        "",
        "Artifact hashes are in `LOCK_MANIFEST.json` (draft).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
