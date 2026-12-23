"""UCI 287 (chest accelerometer) TRAIN-only preflight (TEST subjects never read).

Implements protocol artifacts/external_uci287_protocol_2026_12_26/PROTOCOL_DRAFT.md
sections 1-3 for TRAIN subjects only:
- guarded zip listing (stems from central directory only), re-applied hash split,
- guarded reading of the 12 fit/donor/val CSVs (TEST stems 11,15,14 untouched),
- non-overlapping T=104 windows of labels 3 (Standing, class 0) vs 4 (Walking,
  class 1), per-channel z-score, E1/E2 exclusions,
- subject-disjoint fit/donor/val arms with protocol caps and seeds,
- primary extra_trees_current12 + descriptive logreg_flat, label-permutation control,
- BEACON cards on val with frozen standard BeaconConfig and explicit
  target=1-pred; gate-blind policy fit/evaluation on val (descriptive),
- no-burn gate G1-G3, report.json / TRAIN_PREFLIGHT_REPORT.md /
  LOCK_MANIFEST.json draft / RUN_LOG.md.

No aeon.  No edits to frozen artifacts/docs/.research.  No commit.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import os
import pickle
import platform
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

ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00287/"
    "Activity%20Recognition%20from%20Single%20Chest-Mounted%20Accelerometer.zip"
)
ZIP_SHA256_EXPECTED = "0a056f0032e2e06e7af2309998af21bd3bdeee43bb3c0eff877f54e944198eed"

T = uio.T
C = uio.C
CAPS = {"fit": 800, "donor": 300, "val": 100}
CAP_SEED_BASE = {"fit": 2026122701, "donor": 2026122702, "val": 2026122703}
CASE_SEED = 2026122706
RANDOM_CONTROL_SEED = 2026122707
BOOTSTRAP_SEED = 2026122710
PERMUTATION_SEED = 2026122705

PRIMARY_MODEL = "extra_trees_current12"

# Frozen BeaconConfig defaults from protocol §2 / F2.
CONFIG_KW = dict(
    lengths=(5, 7, 9, 12, 16, 20, 24),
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
    selector="ranked_cal",
    candidate_selection="length_balanced",
    min_mask_fraction=0.0,
)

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


# ---------------------------------------------------------------------------
# Parallel card worker
# ---------------------------------------------------------------------------
_WORKER_STATE: dict[str, Any] = {}


def _init_worker(worker_payload_path: str) -> None:
    with open(worker_payload_path, "rb") as fh:
        state = pickle.load(fh)
    model = state["model"]
    if hasattr(model, "clf") and hasattr(model.clf, "n_jobs"):
        model.clf.n_jobs = 1
    donor_X = state["donor_X"]
    donor_y = state["donor_y"]
    # Build the explainer once per worker (train_prob on donor bank is fixed);
    # per-case seed is switched via a fresh validated BeaconConfig.
    ex = BeaconExplainer(
        model, donor_X, donor_y, config=BeaconConfig(**CONFIG_KW)
    )
    _WORKER_STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": state["val_X"],
        "val_y": state["val_y"],
        "recs": state["recs"],
        "ex": ex,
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
    work_ids = [int(v) for v in card_dict.get("working_donor_indices", [])]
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
    x = st["val_X"][case_index]
    rec = st["recs"][case_index]
    ci = int(rec["case_index"])
    if ci != case_index:
        raise RuntimeError("val case_index not aligned with sorted list")
    t0 = time.time()
    cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED + ci))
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
        "specificity_calibrated": bool(gates.get("specificity_calibrated", False)),
        "gates": gates,
        "failure_reason": str(cd["failure_reason"]),
        "intervals": cd["intervals"],
        "specificity": cd.get("specificity") or {},
        "counts": cd.get("counts") or {},
        "features": features,
        "card": cd,
        "seconds": round(time.time() - t0, 3),
    }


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


def _cluster_bootstrap_l3(rows: list[dict], seed: int,
                          n_boot: int = 10000) -> dict[str, Any]:
    by_subj: dict[str, list[int]] = {}
    for r in rows:
        by_subj.setdefault(str(r["subject"]), []).append(1 if r["L3plus"] else 0)
    subjects = sorted(by_subj)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="/tmp/opencode/uci287/uci287.zip")
    ap.add_argument("--cache", default="/tmp/opencode/uci287")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only: run first N val cases; 0=all")
    ap.add_argument("--skip-cards", action="store_true",
                    help="data/models only diagnostic")
    ap.add_argument("--guard-tests-result", default="not recorded")
    args = ap.parse_args()
    zip_path = Path(args.zip)
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    timings: dict[str, float] = {}

    # ---- 0. zip listing (central directory only), split from stems ----
    listing = uio.list_zip_stems(zip_path)
    stems = listing["stems"]
    if listing["zip_sha256"] != ZIP_SHA256_EXPECTED:
        raise RuntimeError(
            f"zip SHA mismatch: {listing['zip_sha256']} != {ZIP_SHA256_EXPECTED}"
        )
    split = uio.deterministic_subject_split(stems)
    arms_sets = {k: set(map(str, v)) for k, v in split["arms"].items()}
    split_matches_expected = bool(
        set(stems) == uio.EXPECTED_STEMS
        and all(arms_sets[k] == uio.EXPECTED_SPLIT[k]
                for k in ("fit", "donor", "val", "TEST"))
    )
    allowed_stems = set().union(arms_sets["fit"], arms_sets["donor"], arms_sets["val"])
    test_stems = set(arms_sets["TEST"])
    if allowed_stems & test_stems:
        raise RuntimeError("split overlap between TRAIN arms and TEST")
    if set(stems) != (allowed_stems | test_stems):
        raise RuntimeError("split does not partition actual stems")
    bindir = uio.ZIP_BASE_DIR
    for stem in sorted(allowed_stems, key=uio.subject_sort_key):
        if stem not in listing["subject_members"]:
            raise RuntimeError(f"missing zip member for stem {stem}")
        if listing["subject_members"][stem]["member"] != f"{bindir}/{stem}.csv":
            raise RuntimeError(f"unexpected member for stem {stem}")
    for stem in test_stems:
        # record central-directory metadata only; never read TEST member bytes
        if stem not in listing["subject_members"]:
            raise RuntimeError(f"missing zip member for TEST stem {stem}")

    # ---- 1. guarded reading of allowed subjects only + windowing ----
    t0 = time.time()
    subject_results: dict[str, dict[str, Any]] = {}
    data_members: dict[str, Any] = {}
    readme_sha = None
    readme_bytes = None
    with zipfile.ZipFile(zip_path, "r") as zf:
        readme_raw = zf.read(uio.README_MEMBER)  # metadata only, allowed
        readme_sha = uio.sha256_bytes(readme_raw)
        readme_bytes = len(readme_raw)
        for stem in sorted(allowed_stems, key=uio.subject_sort_key):
            member = listing["subject_members"][stem]["member"]
            raw = uio.read_member_guarded(
                zf, member, stem, allowed_stems, test_stems=test_stems
            )
            res = uio.window_subject_csv(raw, stem)
            res["_record_pos"] = {
                (str(stem), int(r["window_index"])): i
                for i, r in enumerate(res["records"])
            }
            subject_results[stem] = res
            data_members[stem] = {
                "member": member,
                "bytes": len(raw),
                "sha256": uio.sha256_bytes(raw),
                "n_rows": int(res["n_rows"]),
                "n_windows": int(len(res["y"])),
                "n_class0": int(np.sum(res["y"] == 0)),
                "n_class1": int(np.sum(res["y"] == 1)),
                "label_sample_counts": res["label_sample_counts"],
                "exclusions": res["exclusions"],
                "read": True,
            }
    # Explicit guard assertions: TEST stems never read, only allowed loaded.
    if set(subject_results) != allowed_stems:
        raise RuntimeError("loaded subjects differ from allowed split")
    if set(subject_results) & test_stems:
        raise RuntimeError("TEST subject was loaded")
    for stub in sorted(test_stems, key=uio.subject_sort_key):
        data_members[stub] = {
            "member": listing["subject_members"][stub]["member"],
            "bytes": int(listing["subject_members"][stub]["bytes"]),
            "read": False,
            "sha256": None,
            "note": "TEST subject: central-directory listing only, never opened",
        }
    timings["load_window_s"] = round(time.time() - t0, 2)

    # ---- 2. frozen arms with caps/seeds ----
    arm_records: dict[str, list[dict[str, Any]]] = {}
    arm_stats: dict[str, Any] = {}
    arm_sets: dict[str, set[str]] = {}
    prepared: dict[str, dict[str, Any]] = {}
    for role in ("fit", "donor", "val"):
        pool: list[dict[str, Any]] = []
        for stem in sorted(arms_sets[role], key=uio.subject_sort_key):
            for r in subject_results[stem]["records"]:
                rr = dict(r)
                rr["arm"] = role
                pool.append(rr)
        chosen = uio.sample_cap(pool, CAPS[role], CAP_SEED_BASE[role])
        for ci, r in enumerate(chosen):
            r["case_index"] = ci
        arm_records[role] = chosen
        X, y = uio.assemble_arm_arrays(subject_results, chosen)
        prepared[role] = {"X": X, "y": y, "records": chosen}
        arm_sets[role] = {str(r["subject"]) for r in chosen}
        arm_stats[role] = {
            "n_records": int(len(chosen)),
            "n_class0_standing": int(np.sum(y == 0)),
            "n_class1_walking": int(np.sum(y == 1)),
            "n_subjects": int(len(arm_sets[role])),
            "subjects": sorted(arm_sets[role], key=uio.subject_sort_key),
            "pool_windows_class0": int(sum(1 for r in pool if int(r["y"]) == 0)),
            "pool_windows_class1": int(sum(1 for r in pool if int(r["y"]) == 1)),
            "windows_subject_breakdown": {
                s: {
                    "0": int(sum(1 for r in chosen
                                 if str(r["subject"]) == s and int(r["y"]) == 0)),
                    "1": int(sum(1 for r in chosen
                                 if str(r["subject"]) == s and int(r["y"]) == 1)),
                }
                for s in sorted(arm_sets[role], key=uio.subject_sort_key)
            },
        }
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]

    pairwise_disjoint = bool(
        not (arm_sets["fit"] & arm_sets["donor"])
        and not (arm_sets["fit"] & arm_sets["val"])
        and not (arm_sets["donor"] & arm_sets["val"])
    )
    preflight_checks = {
        "zip_stems": stems,
        "stems_equal_expected_1_to_15": bool(set(stems) == uio.EXPECTED_STEMS),
        "split_rule_reapplied_to_actual_stems": True,
        "split_matches_protocol_expected": split_matches_expected,
        "split": {k: sorted(map(str, v), key=uio.subject_sort_key)
                  for k, v in split["arms"].items()},
        "loaded_subjects": sorted(subject_results, key=uio.subject_sort_key),
        "test_subjects_never_read": bool(not (set(subject_results) & test_stems)),
        "fit_donor_val_pairwise_subject_disjoint": pairwise_disjoint,
        "both_classes_ge5_each_arm": all(
            arm_stats[a]["n_class0_standing"] >= 5
            and arm_stats[a]["n_class1_walking"] >= 5
            for a in ("fit", "donor", "val")
        ),
        "no_nan_samples": bool(
            np.isfinite(fit_X).all() and np.isfinite(donor_X).all()
            and np.isfinite(val_X).all()
        ),
        "val_case_index_aligned": bool(all(
            int(r["case_index"]) == i for i, r in enumerate(val_recs)
        )),
        "val_records_all_used_unless_max_cases": True,
    }

    # ---- 3. models + val accuracy + controls ----
    t0 = time.time()
    model_names = ("logreg_flat", "extra_trees_current12")
    models = {}
    model_info: dict[str, dict] = {}
    model_dir = cache / "frozen_artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in model_names:
        mt0 = time.time()
        model = make_model(name, fit_X, fit_y)
        fit_sec = time.time() - mt0
        val_pred = np.argmax(model.predict_proba(val_X), axis=1)
        val_acc = float(np.mean(val_pred == val_y))
        per_class = {
            str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)
        }
        donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
        donor_acc = float(np.mean(donor_pred == donor_y))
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
            "artifact_sha256": uio.sha256_file(path),
            "artifact_bytes": int(path.stat().st_size),
            "role": "primary" if name == PRIMARY_MODEL else "descriptive_baseline",
        }
        print(f"[model] {name} val_acc={val_acc:.4f} donor_acc={donor_acc:.4f} fit={fit_sec:.1f}s", flush=True)
    primary = models[PRIMARY_MODEL]
    G1_accuracy = float(model_info[PRIMARY_MODEL]["val_accuracy"])
    g1_pass = bool(G1_accuracy >= 0.75)
    timings["model_fit_s"] = round(time.time() - t0, 2)

    # label-permutation control (descriptive)
    t0 = time.time()
    perm_rng = np.random.default_rng(PERMUTATION_SEED)
    perm_y = perm_rng.permutation(fit_y)
    perm_model = make_model(PRIMARY_MODEL, fit_X, perm_y)
    perm_pred = np.argmax(perm_model.predict_proba(val_X), axis=1)
    perm_val_acc = float(np.mean(perm_pred == val_y))
    perm_sec = time.time() - t0
    del perm_model
    print(f"[control] label-permutation {PRIMARY_MODEL} val_acc={perm_val_acc:.4f} ({perm_sec:.1f}s)", flush=True)

    # ---- 4. BEACON cards on val ----
    n_val_cases = len(val_recs) if args.max_cases <= 0 else min(int(args.max_cases), len(val_recs))
    card_results: list[dict] = []
    cards_sec = 0.0
    if not args.skip_cards and n_val_cases > 0:
        payload_path = cache / "worker_payload.pkl"
        with open(payload_path, "wb") as fh:
            pickle.dump({
                "model": primary,
                "donor_X": donor_X,
                "donor_y": donor_y,
                "val_X": val_X[:n_val_cases],
                "val_y": val_y[:n_val_cases],
                "recs": val_recs[:n_val_cases],
            }, fh, protocol=pickle.HIGHEST_PROTOCOL)
        for pos, r in enumerate(val_recs[:n_val_cases]):
            if int(r["case_index"]) != pos:
                raise RuntimeError("val case_index not aligned with sorted list")
        t0 = time.time()
        results_by_ci: dict[int, dict] = {}
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(args.workers)),
            initializer=_init_worker,
            initargs=(str(payload_path),),
        ) as pool:
            futs = {pool.submit(_run_case, i): i for i in range(n_val_cases)}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                results_by_ci[int(res["case_index"])] = res
                done += 1
                if done % 10 == 0 or done == n_val_cases:
                    print(f"[cards] {done}/{n_val_cases} elapsed={time.time()-t0:.1f}s", flush=True)
        cards_sec = time.time() - t0
        card_results = [results_by_ci[i] for i in sorted(results_by_ci)]
        timings["cards_s"] = round(cards_sec, 2)
        timings["cards_seconds_per_case"] = round(cards_sec / max(1, n_val_cases), 3)

    # ---- 5. aggregate val metrics ----
    n_cases = len(card_results)
    issued = [r for r in card_results if r["issued"]]
    l3 = [r for r in card_results if r["L3plus"]]
    l4 = [r for r in card_results if r["L4plus"]]
    l5 = [r for r in card_results if r["L5plus"]]
    transport_issued = [r for r in issued if r["transport_pass"]]
    spec_issued = [r for r in issued if r["specificity_calibrated"]]
    wilson_l3 = uio.wilson_ci(len(l3), n_cases)
    val_metrics = {
        "n_cases": n_cases,
        "n_class0_standing": int(np.sum(val_y[:n_cases] == 0)),
        "n_class1_walking": int(np.sum(val_y[:n_cases] == 1)),
        "L3plus_count": len(l3),
        "L3plus_rate": _rate(len(l3), n_cases),
        "L3plus_wilson95": list(wilson_l3),
        "L4plus_count": len(l4),
        "L4plus_rate": _rate(len(l4), n_cases),
        "L5plus_count": len(l5),
        "L5plus_rate": _rate(len(l5), n_cases),
        "issued_count": len(issued),
        "issued_fraction": _rate(len(issued), n_cases),
        "transport_among_issued_count": len(transport_issued),
        "transport_among_issued_rate": _rate(len(transport_issued), len(issued)),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": _rate(len(spec_issued), len(issued)),
        "failure_reason_counts": _count_by(card_results, "failure_reason"),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r["gates"].get(g)))
            for g in ("transport_pass", "specificity_calibrated", "minimal",
                      "seam_pass", "noise_stable", "delay_pass_unchanged")
        },
        "mask_length_counts_issued": _count_by(
            [{"len": int(r["intervals"][0][1] - r["intervals"][0][0])}
             for r in issued if r["intervals"]],
            "len",
        ),
        "L3plus_by_true_class": {
            "0_standing": {
                "count": int(sum(1 for r in card_results if r["y"] == 0 and r["L3plus"])),
                "n": int(sum(1 for r in card_results if r["y"] == 0)),
            },
            "1_walking": {
                "count": int(sum(1 for r in card_results if r["y"] == 1 and r["L3plus"])),
                "n": int(sum(1 for r in card_results if r["y"] == 1)),
            },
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
        "subject_breakdown": {},
        "specificity_random_flip_rate_mean_issued": (
            float(np.mean([
                float(r["specificity"].get("random_flip_rate_interval", 0.0))
                for r in issued
            ])) if issued else None
        ),
    }
    # proper mask length counts across all intervals
    ml: dict[str, int] = {}
    for r in issued:
        for (a, b) in r["intervals"]:
            key = str(int(b) - int(a))
            ml[key] = ml.get(key, 0) + 1
    val_metrics["mask_length_counts_all_issued_intervals"] = dict(sorted(ml.items()))
    for s in sorted({str(r["subject"]) for r in card_results}):
        rs = [r for r in card_results if str(r["subject"]) == s]
        val_metrics["subject_breakdown"][s] = {
            "n": len(rs),
            "L3plus": int(sum(1 for r in rs if r["L3plus"])),
            "issued": int(sum(1 for r in rs if r["issued"])),
            "transport_pass_issued": int(sum(1 for r in rs if r["issued"] and r["transport_pass"])),
            "specificity_calibrated_issued": int(sum(1 for r in rs if r["issued"] and r["specificity_calibrated"])),
            "accuracy": (float(np.mean([r["pred"] == r["y"] for r in rs])) if rs else None),
        }
    bootstrap = _cluster_bootstrap_l3(card_results, BOOTSTRAP_SEED, 10000) if card_results else None

    # ---- 6. gate-blind policy fit + val evaluation (descriptive) ----
    policy = _fit_policy(card_results) if card_results else {"fitted": False}
    policy_path = out_dir / "frozen_policy_val.json"
    policy_path.write_text(json.dumps(_json_safe(policy), indent=2), encoding="utf-8")
    policy_sha = uio.sha256_file(policy_path)
    policy_summary: dict[str, Any] = {
        "fitted": bool(card_results),
        "kind": policy.get("kind"),
        "status": policy.get("status"),
        "artifact": str(policy_path),
        "sha256": policy_sha,
        "n_rows": policy.get("n_rows"),
        "n_positive": policy.get("n_positive"),
        "n_negative": policy.get("n_negative"),
        "features": policy.get("features"),
        "fallback_signs": policy.get("signs"),
        "in_sample_fit": True,
        "note": "fit and evaluated on the same TRAIN-val cards; descriptive only, optimistic/overfit caveat",
    }
    if card_results:
        scored = []
        for r in card_results:
            s = policy_score(policy, r["features"] if r["issued"] else None)
            scored.append((float(s), r))
        scored.sort(key=lambda t: (-t[0], int(t[1]["case_index"])))
        k_sel = int(math.ceil(0.25 * n_cases))
        top = [r for _, r in scored[:k_sel]]
        top_l3 = int(sum(1 for r in top if r["L3plus"]))
        top_issued = int(sum(1 for r in top if r["issued"]))
        # also among-issued only top-k
        issued_scored = [(s, r) for s, r in scored if r["issued"]]
        k_i = min(k_sel, len(issued_scored))
        top_i = [r for _, r in issued_scored[:k_i]]
        top_i_l3 = int(sum(1 for r in top_i if r["L3plus"]))
        # random top-k negative control (seed 2026122707)
        rrng = np.random.default_rng(RANDOM_CONTROL_SEED)
        r_idx = rrng.choice(n_cases, size=k_sel, replace=False)
        random_l3 = int(sum(1 for j in r_idx if card_results[int(j)]["L3plus"]))
        policy_summary.update({
            "top25_ceil_k": k_sel,
            "coverage": float(k_sel / n_cases) if n_cases else None,
            "top25_L3plus_count": top_l3,
            "top25_precision": float(top_l3 / k_sel) if k_sel else None,
            "top25_issued_count": top_issued,
            "top25_selects_at_least_k_issued": bool(len(issued) >= k_sel and top_issued == k_sel),
            "top25_wilson95": list(uio.wilson_ci(top_l3, k_sel)),
            "among_issued_top_k": k_i,
            "among_issued_top_L3plus_count": top_i_l3,
            "among_issued_top_precision": float(top_i_l3 / k_i) if k_i else None,
            "issued_count": len(issued),
            "random_top25_control_seed": RANDOM_CONTROL_SEED,
            "random_top25_L3plus_count": random_l3,
            "random_top25_precision": float(random_l3 / k_sel) if k_sel else None,
        })

    # ---- 7. no-burn gate ----
    G2_val_l3_rate = val_metrics["L3plus_rate"]
    G2 = bool(G2_val_l3_rate is not None and G2_val_l3_rate >= 0.35)
    G3a = bool(val_metrics["transport_among_issued_rate"] is not None
               and val_metrics["transport_among_issued_rate"] >= 0.65)
    G3b = bool(val_metrics["issued_count"] >= 20)
    G3c = bool(val_metrics["issued_fraction"] is not None
               and val_metrics["issued_fraction"] >= 0.50)
    G3 = bool(G3a and G3b and G3c)
    extra_ok = bool(
        preflight_checks["test_subjects_never_read"]
        and preflight_checks["fit_donor_val_pairwise_subject_disjoint"]
        and preflight_checks["both_classes_ge5_each_arm"]
        and preflight_checks["no_nan_samples"]
        and preflight_checks["val_case_index_aligned"]
        and n_cases > 0
    )
    gate_pass = bool(
        g1_pass and G2 and G3 and extra_ok
        and (n_cases == len(val_recs) if not args.skip_cards else False)
    )
    gate_conditions = {
        "G1_primary_val_acc_ge_0.75": {"value": G1_accuracy, "pass": g1_pass},
        "G2_val_L3plus_rate_ge_0.35": {"value": G2_val_l3_rate, "pass": G2},
        "G3_transport_issued_ge_0.65": {
            "value": val_metrics["transport_among_issued_rate"], "pass": G3a},
        "G3_issued_count_ge_20": {"value": val_metrics["issued_count"], "pass": G3b},
        "G3_issued_fraction_ge_0.50": {"value": val_metrics["issued_fraction"], "pass": G3c},
        "preflight_extra_checks": {"pass": extra_ok},
        "all_val_cases_scored": {"value": n_cases,
                                  "expected": len(val_recs),
                                  "pass": bool(n_cases == len(val_recs) and not args.skip_cards)},
    }

    # ---- 8. save frozen arms / config / data manifest / cards ----
    frozen_arms = {
        "split": {
            k: sorted(map(str, v), key=uio.subject_sort_key)
            for k, v in split["arms"].items()
        },
        "split_matches_protocol_expected": split_matches_expected,
        "caps": CAPS,
        "cap_seed_base": CAP_SEED_BASE,
        "arms": {
            role: [
                {
                    "case_index": int(r["case_index"]),
                    "subject": str(r["subject"]),
                    "window_index": int(r["window_index"]),
                    "y": int(r["y"]),
                    "run_start_row": int(r["run_start_row"]),
                    "window_in_run": int(r["window_in_run"]),
                }
                for r in arm_records[role]
            ]
            for role in ("fit", "donor", "val")
        },
        "test_subjects_never_read": sorted(test_stems, key=uio.subject_sort_key),
    }
    frozen_arms_path = out_dir / "frozen_arms.json"
    frozen_arms_path.write_text(json.dumps(_json_safe(frozen_arms), indent=2),
                                encoding="utf-8")

    data_manifest = {
        "dataset": "UCI 287 Activity Recognition from Single Chest-Mounted Accelerometer",
        "doi": "10.24432/C56P5J",
        "source_url_used": ZIP_URL,
        "zip_sha256": listing["zip_sha256"],
        "zip_bytes": int(zip_path.stat().st_size),
        "readme_member": uio.README_MEMBER,
        "readme_sha256": readme_sha,
        "readme_bytes": readme_bytes,
        "frequency_hz": 52,
        "label_map": {"3": "Standing (class 0)", "4": "Walking (class 1)"},
        "test_subjects_never_read": sorted(test_stems, key=uio.subject_sort_key),
        "members": data_members,
    }
    data_manifest_path = out_dir / "data_manifest.json"
    data_manifest_path.write_text(json.dumps(_json_safe(data_manifest), indent=2),
                                  encoding="utf-8")

    val_cards_path = None
    full_cards_gz = None
    if card_results:
        full_cards = {
            "cases": [
                {k: r[k] for k in (
                    "case_index", "subject", "window_index", "y", "pred",
                    "target", "issued", "L3plus", "L4plus", "L5plus", "level",
                    "transport_pass", "specificity_calibrated",
                    "failure_reason", "intervals", "specificity", "counts",
                    "features", "seconds",
                )} | {"card": r["card"]}
                for r in card_results
            ]
        }
        full_cards_gz = cache / "val_cards_full.json.gz"
        with gzip.open(full_cards_gz, "wt", encoding="utf-8") as fh:
            json.dump(_json_safe(full_cards), fh)
        val_cards_path = out_dir / "val_cards_summary.json"
        val_cards_path.write_text(json.dumps(_json_safe({
            "cases": [
                {k: r[k] for k in (
                    "case_index", "subject", "window_index", "y", "pred",
                    "target", "issued", "L3plus", "L4plus", "L5plus", "level",
                    "transport_pass", "specificity_calibrated",
                    "failure_reason", "intervals", "features", "seconds",
                )}
                for r in card_results
            ],
            "full_cards_gz_path": str(full_cards_gz),
            "full_cards_gz_sha256": uio.sha256_file(full_cards_gz),
        }), indent=2), encoding="utf-8")

    frozen_config = {
        "protocol": "artifacts/external_uci287_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "data": {
            "dataset": "UCI 287", "doi": "10.24432/C56P5J",
            "zip_sha256": listing["zip_sha256"], "source_url": ZIP_URL,
            "frequency_hz": 52, "T": T, "C": C, "channels": ["x", "y", "z"],
            "label_map": {"3": 0, "4": 1},
            "normalisation": "(x-mean_c)/max(std_c,1e-8), population std per window per channel; exclude windows with std_c<=1e-12 all channels",
            "windowing": "per contiguous same-label run, non-overlapping T=104 stride 104, remainder dropped",
            "exclusions": "E1 non-finite, length<104, all-channel degenerate, label not in {3,4}; E2 labels 1,2,5,6,7",
            "split_stems": frozen_arms["split"],
            "split_ranked": split["ranked"],
            "split_salt": uio.SPLIT_SALT,
            "split_rule": split["rule"],
            "split_matches_protocol_expected": split_matches_expected,
            "test_subjects_never_read": frozen_arms["test_subjects_never_read"],
        },
        "caps": CAPS, "cap_seed_base": CAP_SEED_BASE,
        "case_seed": CASE_SEED, "seeds": {
            "label_permutation": PERMUTATION_SEED,
            "random_top25_control": RANDOM_CONTROL_SEED,
            "bootstrap": BOOTSTRAP_SEED,
        },
        "model_primary": PRIMARY_MODEL,
        "model_primary_spec": {
            "n_estimators": 300, "seed": 20261219,
            "features": "time_series_window_features(x, n_fft_bands=4) (36 features)",
        },
        "model_baseline_descriptive": "logreg_flat",
        "beacon_config": {
            "lengths": list(CONFIG_KW["lengths"]),
            **{k: v for k, v in CONFIG_KW.items() if k != "lengths"},
            "target": "1-pred",
            "explain_best_target": "forbidden",
        },
        "policy": {
            "features": POLICY_FEATURES,
            "estimator": {
                "scaler": "StandardScaler", "model": "LogisticRegression",
                "C": 0.03, "max_iter": 1000, "solver": "lbfgs",
                "class_weight": "balanced", "random_state": 0,
            },
            "label": "L3plus",
            "drop_missing": True,
            "refused_score": -1.0,
            "top_fraction": 0.25,
            "fallback": {
                "rule": "<40 finite rows or <10 positives or <10 negatives",
                "features": FALLBACK_FEATURES,
                "signs": list(FALLBACK_SIGNS),
                "signs_note": "signs not specified in protocol; mirrors prior protocol",
            },
        },
        "gate": {
            "G1_primary_val_acc": 0.75,
            "G2_val_L3plus_rate": 0.35,
            "G3_transport_among_issued": 0.65,
            "G3_issued_count": 20,
            "G3_issued_fraction": 0.50,
            "preflight_min_per_class_each_arm": 5,
        },
    }
    frozen_config_path = out_dir / "frozen_config.json"
    frozen_config_path.write_text(json.dumps(_json_safe(frozen_config), indent=2),
                                  encoding="utf-8")

    # ---- 9. report.json ----
    if not gate_pass:
        status_outcome = "TRAIN-only preflight STOPPED: no-burn gate FAILED; TEST subjects unread, no re-split"
    else:
        status_outcome = "TRAIN-only preflight: no-burn gate PASSED on val; TEST subjects still unread; lock/freeze needs human approvals + commit"
    blockers = []
    if not gate_pass:
        failed = [k for k, v in gate_conditions.items()
                  if isinstance(v, dict) and v.get("pass") is False]
        blockers.append(
            "NO-BURN GATE FAILED on TRAIN val: "
            + "; ".join(
                f"{k}={gate_conditions[k].get('value') if 'value' in gate_conditions[k] else 'False'}"
                for k in failed
            )
            + " -> protocol STOP; TEST unread; no re-split"
        )
    blockers.extend([
        "final frozen PROTOCOL copy not written (coordinator instruction: report only); used PROTOCOL_DRAFT.md",
        "human sign-off / final protocol freeze before lock (protocol §4 SHA-lock checklist)",
        "git commit + clean tree record not made (no commit in this run)",
        "burn-log row append at TEST open not performed; artifacts/burned_tests.md untouched",
        "independent Reviewer read-only audit pending",
        "TEST-open runner not implemented/executed; TEST subject stems "
        f"{sorted(test_stems, key=uio.subject_sort_key)} never opened/read",
        "policy val precision is in-sample (fit and scored on same val cards) -> descriptive only, overfit caveat",
    ])
    if policy.get("kind") == "rank_average_fallback":
        blockers.append(
            "policy fallback triggered (<40 rows or <10/class); rank-average over first 3 features used; protocol did not specify fallback signs -> used (1,1,1) as disclosed"
        )
    report = {
        "status": "UCI 287 TRAIN-only preflight; TEST subjects never read",
        "generated_at_unix": time.time(),
        "gate_pass": gate_pass,
        "status_outcome": status_outcome,
        "gate_conditions": _json_safe(gate_conditions),
        "selected_model": PRIMARY_MODEL,
        "model_candidates": _json_safe(model_info),
        "label_permutation_control": {
            "model": PRIMARY_MODEL, "permuted_fit_val_accuracy": perm_val_acc,
            "rng_seed": PERMUTATION_SEED, "seconds": round(perm_sec, 2),
        },
        "data": {
            "zip_sha256": listing["zip_sha256"],
            "stems": stems,
            "stems_equal_expected_1_to_15": preflight_checks["stems_equal_expected_1_to_15"],
            "split_matches_protocol_expected": split_matches_expected,
            "split": frozen_arms["split"],
            "split_ranked": split["ranked"],
            "test_subjects_never_read": frozen_arms["test_subjects_never_read"],
            "sampled_arms": _json_safe(arm_stats),
            "subject_window_exclusions": {
                s: subject_results[s]["exclusions"] for s in sorted(subject_results)
            },
            "subject_label_sample_counts": {
                s: subject_results[s]["label_sample_counts"]
                for s in sorted(subject_results)
            },
        },
        "preflight_checks": _json_safe(preflight_checks),
        "val_metrics": _json_safe(val_metrics),
        "subject_cluster_bootstrap_L3plus": _json_safe(bootstrap),
        "policy": _json_safe(policy_summary),
        "timings": timings,
        "total_seconds": round(time.time() - t_start, 2),
        "guard_tests_result": args.guard_tests_result,
        "blockers": blockers,
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    # ---- 10. RUN_LOG.md ----
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__,
        "sklearn": __import__("sklearn").__version__,
        "scipy": __import__("scipy").__version__,
    }
    cmdline = " ".join([sys.executable] + sys.argv)
    log_lines = [
        "# RUN_LOG — UCI 287 TRAIN-only preflight (2026-12-26 protocol draft)",
        "",
        "## Environment",
        f"- venv: `.venv`; python {env['python']}; numpy {env['numpy']}; "
        f"scikit-learn {env['sklearn']}; scipy {env['scipy']}; no aeon; no GPU.",
        "- `beaconxai/explainer.py`, `adapters.py`, `concept_adapters.py` untouched "
        "(standard `BeaconExplainer` + frozen `BeaconConfig` used).",
        "- No commit; frozen artifacts/docs/.research untouched.",
        "",
        "## Data acquisition (exact commands / URLs)",
        "- UCI API metadata id=287 (checked): 15 participants, 7 activities, "
        "52 Hz, uncalibrated tri-axial CSV `seq,x,y,z,label`, labels 1..7.",
        "- `https://archive.ics.uci.edu/static/public/287/activity+recognition+"
        "from+single+chest+mounted+accelerometer.zip` returned HTTP 404; "
        "downloaded the archive's legacy URL instead:",
        f"  `{ZIP_URL}`",
        f"- Saved `/tmp/opencode/uci287/uci287.zip`, {zip_path.stat().st_size} bytes, "
        f"SHA-256 `{listing['zip_sha256']}` (matches expected `{ZIP_SHA256_EXPECTED}`).",
        "- Zip members listed from central directory only; README read (metadata); "
        "TEST CSV members never opened.",
        "",
        "## Split (re-applied to actual zip stems, hash rule)",
        f"- Stems: {stems}",
        f"- Matches expected 1..15 and protocol expected split: {split_matches_expected}",
        f"- fit={frozen_arms['split']['fit']}, donor={frozen_arms['split']['donor']}, "
        f"val={frozen_arms['split']['val']}, TEST={frozen_arms['split']['TEST']} (never read)",
        "",
        "## Preflight command",
        f"`{cmdline}`",
        "",
        "## Results (TRAIN/validation only; TEST unread)",
        f"- Models: {json.dumps(_json_safe(model_info))}",
        f"- Label-permutation control val_acc: {perm_val_acc:.4f} (seed {PERMUTATION_SEED})",
        f"- Val n={n_cases}; issued={len(issued)} ({val_metrics['issued_fraction']}); "
        f"L3+={len(l3)} ({val_metrics['L3plus_rate']}); L4+={len(l4)}; L5+={len(l5)}",
        f"- transport among issued={val_metrics['transport_among_issued_count']}/"
        f"{val_metrics['issued_count']}={val_metrics['transport_among_issued_rate']}; "
        f"specificity among issued={val_metrics['specificity_among_issued_count']}/"
        f"{val_metrics['issued_count']}={val_metrics['specificity_among_issued_rate']}",
        f"- failure reasons: {val_metrics['failure_reason_counts']}",
        f"- mask lengths (issued): {val_metrics['mask_length_counts_all_issued_intervals']}",
        f"- policy: {json.dumps(_json_safe(policy_summary))}",
        f"- gate: {json.dumps(_json_safe(gate_conditions))}",
        f"- gate_pass={gate_pass}; outcome: {status_outcome}",
        "",
        "## Tests",
        "- Guard/loader tests command: "
        "`.venv/bin/python -m pytest artifacts/external_uci287_2026_12_26/test_uci287_guard.py -q`",
        f"- Result: {args.guard_tests_result}",
        "",
        "## Artifacts",
        "- `report.json`, `TRAIN_PREFLIGHT_REPORT.md`, `LOCK_MANIFEST.json` (draft), "
        "`frozen_config.json`, `frozen_arms.json`, `data_manifest.json`, "
        "`frozen_policy_val.json`, `val_cards_summary.json`; full cards gz in cache.",
    ]
    run_log_path = out_dir / "RUN_LOG.md"
    run_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # ---- 12. TRAIN_PREFLIGHT_REPORT.md (rendered before manifest hashing) ----
    md = _render_markdown(report, frozen_config, policy, val_metrics,
                          gate_conditions, arm_stats, preflight_checks,
                          data_manifest, {}, args)
    report_md_path = out_dir / "TRAIN_PREFLIGHT_REPORT.md"
    report_md_path.write_text(md, encoding="utf-8")

    # ---- 11. LOCK_MANIFEST draft ----
    files_to_hash: dict[str, Path] = {
        "protocol_draft": ROOT / "artifacts/external_uci287_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "explainer_py": ROOT / "beaconxai/explainer.py",
        "adapters_py": ROOT / "beaconxai/adapters.py",
        "concept_adapters_py": ROOT / "beaconxai/concept_adapters.py",
        "uci287_io_py": HERE / "uci287_io.py",
        "uci287_models_py": HERE / "uci287_models.py",
        "run_preflight_py": HERE / "run_preflight.py",
        "test_uci287_guard_py": HERE / "test_uci287_guard.py",
        "zip_file": zip_path,
        "frozen_config_json": frozen_config_path,
        "frozen_arms_json": frozen_arms_path,
        "data_manifest_json": data_manifest_path,
        "frozen_policy_val_json": policy_path,
        "report_json": report_path,
        "train_preflight_report_md": report_md_path,
        "run_log_md": run_log_path,
    }
    if val_cards_path is not None:
        files_to_hash["val_cards_summary_json"] = val_cards_path
    if full_cards_gz is not None:
        files_to_hash["val_cards_full_gz_cache"] = full_cards_gz
    for name in model_names:
        p = model_dir / f"model_{name}.pkl"
        if p.exists():
            files_to_hash[f"model_{name}_pkl_cache"] = p
    manifest_hashes = {}
    for k, p in files_to_hash.items():
        if Path(p).exists():
            manifest_hashes[k] = {
                "path": str(Path(p).resolve()),
                "sha256": uio.sha256_file(Path(p)),
                "bytes": int(Path(p).stat().st_size),
            }
    lock_manifest = {
        "status": "DRAFT pre-lock manifest (UCI 287 TRAIN-only preflight); NOT locked; no commit",
        "test_subjects_read": False,
        "test_subjects": sorted(test_stems, key=uio.subject_sort_key),
        "loaded_subjects": sorted(subject_results, key=uio.subject_sort_key),
        "split_matches_protocol_expected": split_matches_expected,
        "gate_pass": gate_pass,
        "selected_model": PRIMARY_MODEL,
        "hashes": manifest_hashes,
        "not_yet_done": [
            "final frozen PROTOCOL copy (this run used PROTOCOL_DRAFT.md; coordinator said report only)",
            "git commit + clean tree record",
            "human approvals per protocol human-decisions line",
            "burn-log row pre-committed for TEST open (artifacts/burned_tests.md untouched)",
            "independent Reviewer read-only audit",
            "TEST-open runner not implemented/executed; TEST subjects 11,15,14 untouched",
        ],
    }
    lock_manifest_path = out_dir / "LOCK_MANIFEST.json"
    lock_manifest_path.write_text(json.dumps(_json_safe(lock_manifest), indent=2),
                                  encoding="utf-8")

    print(json.dumps({
        "gate_pass": gate_pass,
        "status_outcome": status_outcome,
        "stems": stems,
        "split": frozen_arms["split"],
        "selected_model": PRIMARY_MODEL,
        "val_accuracy": G1_accuracy,
        "val_L3plus_rate": val_metrics["L3plus_rate"],
        "val_L4plus_count": len(l4),
        "val_L5plus_count": len(l5),
        "issued_count": len(issued),
        "issued_fraction": val_metrics["issued_fraction"],
        "transport_among_issued": val_metrics["transport_among_issued_rate"],
        "specificity_among_issued": val_metrics["specificity_among_issued_rate"],
        "policy_top25_precision": policy_summary.get("top25_precision"),
        "policy_top25_coverage": policy_summary.get("coverage"),
        "total_seconds": report["total_seconds"],
    }, indent=2))


def _render_markdown(report: dict, frozen_config: dict, policy: dict,
                     vm: dict, g: dict, arm_stats: dict, checks: dict,
                     data_manifest: dict, lock_manifest: dict,
                     args: argparse.Namespace) -> str:
    split = frozen_config["data"]["split_stems"]
    lines = [
        "# UCI 287 chest-accelerometer TRAIN-only preflight report",
        "",
        f"**Outcome:** `{report['status_outcome']}`",
        f"**No-burn gate:** {'PASS' if report['gate_pass'] else 'FAIL'} "
        f"(TRAIN val only; TEST subjects {split['TEST']} never opened/read).",
        "",
        "## Stems and split (hash rule re-applied before any CSV content read)",
        "",
        f"- Zip stems: `{checks['zip_stems']}` "
        f"(equal 1..15: {checks['stems_equal_expected_1_to_15']})",
        f"- Split matches protocol expected: {checks['split_matches_protocol_expected']} "
        f"(ranked order: `{frozen_config['data'].get('split_ranked')}`)",
        f"- fit: `{split['fit']}`; donor: `{split['donor']}`; "
        f"val: `{split['val']}`; TEST (unread): `{split['TEST']}`",
        f"- Subjects loaded: `{checks['loaded_subjects']}`; "
        f"TEST never read: {checks['test_subjects_never_read']}",
        f"- Zip SHA-256: `{data_manifest['zip_sha256']}` "
        f"(source URL legacy archive path; static/public URL was 404)",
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
        f"- Windows (T=104, stride 104, non-overlap, per-channel z-score): "
        f"fit={arm_stats['fit']['n_class0_standing']}+{arm_stats['fit']['n_class1_walking']} "
        f"({arm_stats['fit']['n_subjects']} subjects), "
        f"donor={arm_stats['donor']['n_class0_standing']}+{arm_stats['donor']['n_class1_walking']} "
        f"({arm_stats['donor']['n_subjects']}), "
        f"val={arm_stats['val']['n_class0_standing']}+{arm_stats['val']['n_class1_walking']} "
        f"({arm_stats['val']['n_subjects']})",
        f"- Per-arm class counts/types: {json.dumps(arm_stats)}",
        f"- Pairwise subject-disjoint fit/donor/val: "
        f"{checks['fit_donor_val_pairwise_subject_disjoint']}",
        f"- Both classes >=5 each arm: {checks['both_classes_ge5_each_arm']}",
        f"- No non-finite samples: {checks['no_nan_samples']}",
        "",
        "## Model (primary fixed by protocol, not selected on val)",
        "",
        f"- Primary: **{report['selected_model']}**",
    ]
    for name, info in report["model_candidates"].items():
        lines.append(
            f"- {name} ({info['role']}): val_acc={info['val_accuracy']:.4f}, "
            f"per_class={info['val_per_class_accuracy']}, "
            f"donor_bank_acc={info['donor_bank_accuracy']:.4f}, "
            f"fit={info['fit_seconds']}s, sha={info['artifact_sha256'][:12]}..."
        )
    lines += [
        f"- Label-permutation control ({report['label_permutation_control']['model']}, "
        f"seed {report['label_permutation_control']['rng_seed']}): "
        f"val_acc={report['label_permutation_control']['permuted_fit_val_accuracy']:.4f}",
        "",
        "## Val card metrics (standard BeaconExplainer, frozen BeaconConfig)",
        "",
        f"- n cases: {vm['n_cases']} (Standing={vm['n_class0_standing']}, "
        f"Walking={vm['n_class1_walking']})",
        f"- L3+: {vm['L3plus_count']}/{vm['n_cases']} = {vm['L3plus_rate']} "
        f"(Wilson 95% CI {vm['L3plus_wilson95']})",
        f"- L4+: {vm['L4plus_count']}/{vm['n_cases']} = {vm['L4plus_rate']}",
        f"- L5+: {vm['L5plus_count']}/{vm['n_cases']} = {vm['L5plus_rate']}",
        f"- issued: {vm['issued_count']}/{vm['n_cases']} = {vm['issued_fraction']}",
        f"- transport among issued: {vm['transport_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['transport_among_issued_rate']}",
        f"- specificity among issued: {vm['specificity_among_issued_count']}/"
        f"{vm['issued_count']} = {vm['specificity_among_issued_rate']}",
        f"- failure reasons (all cards): {vm['failure_reason_counts']}",
        f"- failure reasons (issued): {vm['failure_reason_counts_issued']}",
        f"- mask lengths (issued intervals): {vm['mask_length_counts_all_issued_intervals']}",
        f"- L3+ by true class: {vm['L3plus_by_true_class']}",
        f"- L3+ stratified pred==true: {vm['L3plus_stratified_pred_eq_true']}",
        f"- subject breakdown: {json.dumps(vm['subject_breakdown'])}",
        f"- specificity random flip rate mean (issued): "
        f"{vm['specificity_random_flip_rate_mean_issued']}",
        f"- subject-clustered bootstrap L3+ (10,000, seed {frozen_config['seeds']['bootstrap']}): "
        f"{json.dumps(report.get('subject_cluster_bootstrap_L3plus'))}",
        "",
        "## Gate-blind pre-edit policy (fit on TRAIN val; in-sample descriptive)",
        "",
        f"- kind: {policy.get('kind')}, status: {policy.get('status')}, "
        f"n_rows={policy.get('n_rows')}, n_pos={policy.get('n_positive')}, "
        f"n_neg={policy.get('n_negative')}",
        f"- features: {policy.get('features')}",
    ]
    if policy.get("kind") == "logistic_regression":
        lines.append(
            f"- coef: {[round(float(v), 4) for v in policy['coef']]}, "
            f"intercept: {round(float(policy['intercept']), 4)}"
        )
    if policy.get("kind") == "rank_average_fallback":
        lines.append(f"- fallback signs: {policy.get('signs')} (protocol omitted signs; disclosed)")
    lines += [
        f"- val top-25% (k={report['policy'].get('top25_ceil_k')}): "
        f"precision={report['policy'].get('top25_precision')} "
        f"({report['policy'].get('top25_L3plus_count')}/"
        f"{report['policy'].get('top25_ceil_k')}), "
        f"coverage={report['policy'].get('coverage')}",
        f"- selects >=k issued: {report['policy'].get('top25_selects_at_least_k_issued')}; "
        f"issued in top-k={report['policy'].get('top25_issued_count')}",
        f"- among-issued top-k precision: "
        f"{report['policy'].get('among_issued_top_precision')} "
        f"({report['policy'].get('among_issued_top_L3plus_count')}/"
        f"{report['policy'].get('among_issued_top_k')})",
        f"- random top-25% control (seed {frozen_config['seeds']['random_top25_control']}): "
        f"precision={report['policy'].get('random_top25_precision')}",
        "- Caveat: policy is fit and evaluated on the same val cards; precision is optimistic/in-sample, not a gate.",
        "",
        "## Timings (seconds)",
        "",
        f"- {report['timings']}",
        f"- total: {report['total_seconds']}",
        "",
        "## Guard tests",
        "",
        f"- Command: `.venv/bin/python -m pytest artifacts/external_uci287_2026_12_26/test_uci287_guard.py -q`",
        f"- Result: {args.guard_tests_result}",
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
        "- No `aeon` used. No files outside `artifacts/external_uci287_2026_12_26/` "
        "modified (no commit; frozen artifacts/docs/.research untouched).",
        "- Standard `beaconxai.explainer.BeaconExplainer` / `BeaconConfig` defaults "
        "used unchanged; explicit `explain(x, target=1-pred, source_id=ci)`.",
        "- TEST subject CSVs (11, 15, 14) were never opened, hashed or parsed; "
        "only central-directory file names/sizes and README/metadata were inspected.",
        "- `extra_trees_current12` model pickles and full val cards gz are in "
        "`/tmp/opencode/uci287` (hashes in `LOCK_MANIFEST.json` draft).",
        "- `LOCK_MANIFEST.json` is a DRAFT pre-lock manifest; no SHA lock / commit yet.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
