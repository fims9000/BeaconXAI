"""Exploratory fold-9 beat-level PTB-XL variant diagnostic (folds 1-9 ONLY).

Pre-specified variants (see PROTOCOL.md):
  A) t80_logreg_flat: make_model("logreg_flat") on the same T=80 beats as
     artifacts/ptbxl_beat_diag_2026_12_26/.
  B) t80_et_current12_plus_anfis: ExtraTrees(n_estimators=300,
     max_features="sqrt", min_samples_leaf=1, random_state=20261219) on
     time_series_window_features(n_fft_bands=4) + _anfis_features, on the
     same T=80 beats (exact feature code from
     artifacts/ptbxl_mlp_diag_2026_12_26/run_rich_et_cards.py).
  C) t120_<best of A/B>: T=120 samples [p-60, p+60), same R-peak detector,
     same frozen arms/caps/seeds/sampling; model = higher fold-9 val accuracy
     of A vs B on T=80 (tie -> B).

Guards / scope:
- Fold 10 (strat_fold == 10) metadata/signals never read, downloaded or
  listed; frozen folds-1-9 arms and SHA-256-verified cache only.
- Cards: standard BeaconExplainer, beat-diagnostic config unchanged, only if
  fold-9 val accuracy >= 0.70; 600 s cap per variant; partial runs reported.
- EXPLORATORY fold-9 diagnostic only, NOT confirmatory.
- Writes ONLY into artifacts/ptbxl_beat_variants_diag_2026_12_26/ (or --out-dir).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
BEAT_DIAG = ROOT / "artifacts" / "ptbxl_beat_diag_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BEAT_DIAG))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.models import _anfis_features  # noqa: E402
import run_beat_diag as bdiag  # noqa: E402

SEED = 20261219
KIND = "current12_plus_anfis"
VAL_ACC_THRESHOLD = 0.70
STAGE_GATE = {
    "val_accuracy": 0.75,
    "L3plus_rate": 0.35,
    "transport_among_issued_rate": 0.50,
    "specificity_among_issued_rate": 0.85,
    "issued_fraction": 0.50,
}


class RichFeatureExtraTrees:
    """Exact feature definition from run_rich_et_cards.py (current12+anfis)."""

    def __init__(self, n_estimators: int = 300, seed: int = SEED,
                 kind: str = KIND, n_jobs: int = -1):
        self.kind = kind
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=n_jobs,
        )

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        a = time_series_window_features(arr, n_fft_bands=4)
        b = _anfis_features(arr)
        return np.concatenate([a, b], axis=1)

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "RichFeatureExtraTrees":
        self.clf.fit(self._features(windows), y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.clf.predict_proba(self._features(windows)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]

    @property
    def feature_dim(self) -> int:
        return int(self.clf.n_features_in_)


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


def extract_window_dataset(
    arm: str,
    recs: list[dict[str, Any]],
    cache: Path,
    manifest_by_key: dict[tuple[str, int], dict],
    allowed_ids: set[int],
    T: int,
    verify_hashes: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]],
           np.ndarray, np.ndarray]:
    """Extract beats with window T reusing run_beat_diag extraction exactly."""
    old_T, old_half = bdiag.T_BEAT, bdiag.HALF
    bdiag.T_BEAT, bdiag.HALF = int(T), int(T) // 2
    try:
        meta, wins, stats = bdiag.build_beat_pool(
            arm, recs, cache, manifest_by_key, allowed_ids,
            verify_hashes=verify_hashes,
        )
        meta_s, X = bdiag.sample_beats(
            meta, wins, bdiag.CAPS[arm], bdiag.SEEDS[arm]
        )
    finally:
        bdiag.T_BEAT, bdiag.HALF = old_T, old_half
    y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
    if arm == "val":
        for pos, m in enumerate(meta_s):
            if int(m["case_index"]) != pos:
                raise RuntimeError("val case_index not aligned")
            if int(m["strat_fold"]) != 9:
                raise pio.Fold10GuardError("sampled val beat not fold 9")
    if X.shape[1] != int(T):
        raise RuntimeError(f"window shape mismatch {X.shape}")
    sample_stats = {
        "n": int(len(y_s)),
        "n_norm": int(np.sum(y_s == 0)),
        "n_abnormal": int(np.sum(y_s == 1)),
        "unique_patients": int(len({int(m["patient_id"]) for m in meta_s})),
        "unique_records": int(len({int(m["ecg_id"]) for m in meta_s})),
    }
    return stats, sample_stats, meta_s, X, y_s


def load_dataset(
    T: int,
    cache: Path,
    frozen_arms: dict,
    manifest_by_key: dict,
    allowed_ids: set[int],
    verify_hashes: bool,
) -> dict[str, Any]:
    extraction = {}
    sample_stats = {}
    sampled = {}
    for arm in ("fit", "donor", "val"):
        t0 = time.time()
        stats, sm, meta_s, X, y_s = extract_window_dataset(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, T, verify_hashes,
        )
        stats["seconds"] = round(time.time() - t0, 2)
        extraction[arm] = stats
        sample_stats[arm] = sm
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        print(f"[T={T}:{arm}] pool={stats['total_beats_kept']} "
              f"sampled={sm} seconds={stats['seconds']}", flush=True)
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled beat patient overlap {a}/{b}")
    return {
        "T": int(T),
        "extraction": extraction,
        "sample_stats": sample_stats,
        "fit_X": sampled["fit"]["X"], "fit_y": sampled["fit"]["y"],
        "donor_X": sampled["donor"]["X"], "donor_y": sampled["donor"]["y"],
        "val_X": sampled["val"]["X"], "val_y": sampled["val"]["y"],
        "val_recs": sampled["val"]["meta"],
    }


def build_wrapper(kind: str, fit_X: np.ndarray, fit_y: np.ndarray):
    t0 = time.time()
    if kind == "A_logreg_flat":
        model = make_model("logreg_flat", fit_X, fit_y)
    elif kind == "B_et_current12_plus_anfis":
        model = RichFeatureExtraTrees(300, SEED, KIND, n_jobs=-1).fit(
            fit_X, fit_y
        )
    else:
        raise ValueError(kind)
    return model, time.time() - t0


def evaluate_fit(model, kind: str, fit_s: float, ds: dict[str, Any]) -> dict[str, Any]:
    val_X, val_y = ds["val_X"], ds["val_y"]
    donor_X, donor_y = ds["donor_X"], ds["donor_y"]
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    if isinstance(model, RichFeatureExtraTrees):
        dim = model.feature_dim
    else:
        dim = int(val_X.shape[1] * val_X.shape[2])
    return {
        "kind": kind,
        "window_T": int(ds["T"]),
        "feature_dim": int(dim),
        "fit_seconds": round(float(fit_s), 2),
        "val_accuracy": val_acc,
        "donor_accuracy": donor_acc,
        "val_per_class_accuracy": {
            str(c): float(np.mean(val_pred[val_y == c] == c))
            if np.sum(val_y == c) > 0 else None
            for c in (0, 1)
        },
        "val_confusion_rows_true_cols_pred": [
            [int(np.sum((val_y == t) & (val_pred == p))) for p in (0, 1)]
            for t in (0, 1)
        ],
    }


def run_cards(
    variant_key: str, model, ds: dict[str, Any], workers: int,
    max_cases: int, time_cap_s: float, out_dir: Path,
) -> dict[str, Any]:
    val_recs = ds["val_recs"]
    val_X = ds["val_X"]
    donor_X, donor_y = ds["donor_X"], ds["donor_y"]
    n_cases = len(val_recs) if max_cases <= 0 else min(int(max_cases), len(val_recs))

    if isinstance(model, RichFeatureExtraTrees):
        # Keep card workers single-threaded; fit already used n_jobs=-1.
        model.clf.n_jobs = 1

    bdiag._STATE.clear()
    bdiag._STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": val_X,
        "recs": val_recs,
        "config_kw": bdiag.CONFIG_KW,
    })
    results_by_index: dict[int, dict] = {}
    t0 = time.time()
    deadline = t0 + float(time_cap_s)
    partial = False
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(
        max_workers=max(1, int(workers)), mp_context=ctx
    ) as pool:
        futs = {pool.submit(bdiag._run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs):
            res = fut.result()
            results_by_index[res["case_index"]] = res
            done += 1
            if done % 10 == 0 or done == n_cases:
                print(f"[cards:{variant_key}] {done}/{n_cases} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)
            if time.time() > deadline:
                partial = True
                for f in futs:
                    f.cancel()
                break
    wall = round(time.time() - t0, 2)
    partial = bool(partial or len(results_by_index) < n_cases)
    results = [results_by_index[i] for i in sorted(results_by_index)]
    metrics = bdiag._summarize(results, n_cases)
    print(f"[cards:{variant_key}] wall={wall}s done={len(results)}/{n_cases} "
          f"partial={partial} acc={metrics['accuracy']} "
          f"issued={metrics['issued_count']} L3+={metrics['L3plus_count']} "
          f"transport={metrics['transport_among_issued_rate']} "
          f"spec={metrics['specificity_among_issued_rate']}", flush=True)
    with gzip.open(out_dir / f"cases_{variant_key}.json.gz", "wt",
                   encoding="utf-8") as fh:
        json.dump(_json_safe(results), fh)
    return {
        "wall_seconds": wall,
        "partial": partial,
        "n_cases_run": len(results),
        "n_cases_expected": n_cases,
        "metrics": metrics,
    }


def stage_gate_verdict(m: dict[str, Any], val_acc: float) -> dict[str, Any]:
    checks = {
        "val_accuracy": val_acc >= STAGE_GATE["val_accuracy"],
        "L3plus_rate": (m.get("L3plus_rate") or 0.0) >= STAGE_GATE["L3plus_rate"],
        "transport_among_issued_rate": (
            (m.get("transport_among_issued_rate") or 0.0)
            >= STAGE_GATE["transport_among_issued_rate"]
        ),
        "specificity_among_issued_rate": (
            (m.get("specificity_among_issued_rate") or 0.0)
            >= STAGE_GATE["specificity_among_issued_rate"]
        ),
        "issued_fraction": (
            (m.get("issued_fraction") or 0.0) >= STAGE_GATE["issued_fraction"]
        ),
    }
    return {
        "thresholds": dict(STAGE_GATE),
        "checks": checks,
        "all_pass": bool(all(checks.values())),
        "candidate_for_new_frozen_protocol": bool(all(checks.values())),
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# PTB-XL beat-level variant diagnostic, fold 9 (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection/evaluation on "
        "fold 9); NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        f"- Frozen arms: fit 6000 beats (3000/class), donor 1000 (500/500), "
        f"val 200 (100/100, fold 9), patient-disjoint, same caps/seeds as "
        f"`ptbxl_beat_diag_2026_12_26`.",
        f"- R-peak detector: `scipy.signal.find_peaks(distance={bdiag.PEAK_DISTANCE}, "
        f"prominence={bdiag.PEAK_PROMINENCE})` on z-scored full-record Lead II; "
        f"interior peaks only; per-beat z-score (population std, max(std,1e-8)).",
        f"- Cards: standard BeaconExplainer, beat-diagnostic config unchanged, "
        f"run only if val acc >= {VAL_ACC_THRESHOLD}; case seed "
        f"`{bdiag.CASE_SEED}+ci`; target `1-pred`; per-variant cap "
        f"{report['card_time_cap_s']} s.",
        f"- Stage gate: {STAGE_GATE}",
        "",
        "## Variants",
        "",
    ]
    for key in ("A_t80_logreg_flat", "B_t80_et_current12_plus_anfis",
                report["variant_C_key"]):
        v = report["variants"][key]
        ev = v["model"]
        lines += [
            f"### {key}",
            "",
            f"- window T={ev['window_T']}, feature_dim={ev['feature_dim']}, "
            f"model={v['definition']}",
            f"- fit={ev['fit_seconds']} s; fold-9 val acc = "
            f"**{ev['val_accuracy']}** (per-class "
            f"{ev['val_per_class_accuracy']}); donor acc "
            f"{ev['donor_accuracy']}; confusion "
            f"{ev['val_confusion_rows_true_cols_pred']}",
        ]
        if not v["card_run_executed"]:
            lines += [
                f"- cards SKIPPED (val acc {ev['val_accuracy']} < "
                f"{VAL_ACC_THRESHOLD}).",
                "",
            ]
            continue
        c = v["cards"]
        m = c["metrics"]
        sg = v["stage_gate"]
        lines += [
            f"- cards: cases {m['n_cases']}/{m['n_expected']} "
            f"(complete={m['complete_all_expected']}, partial={c['partial']}), "
            f"wall={c['wall_seconds']} s (mean {m['seconds_per_case']['mean']}, "
            f"median {m['seconds_per_case']['median']}, "
            f"max {m['seconds_per_case']['max']})",
            f"- val acc={m['accuracy']}; issued {m['issued_count']}/"
            f"{m['n_cases']} = {m['issued_fraction']}",
            f"- L3+ {m['L3plus_count']}/{m['n_cases']} = {m['L3plus_rate']}; "
            f"L4+ {m['L4plus_count']} ({m['L4plus_rate']}); "
            f"L5+ {m['L5plus_count']} ({m['L5plus_rate']})",
            f"- transport among issued "
            f"{m['transport_among_issued_count']}/{m['issued_count']} = "
            f"{m['transport_among_issued_rate']}; specificity among issued "
            f"{m['specificity_among_issued_count']}/{m['issued_count']} = "
            f"{m['specificity_among_issued_rate']}",
            f"- failure reasons (all): {m['failure_reason_counts']}",
            f"- failure reasons issued: {m['failure_reason_counts_issued']}",
            f"- mask lengths issued: {m['mask_length_counts_issued']}; dist "
            f"{m['mask_length_dist_issued']}",
            f"- gates on issued: {m['gate_pass_counts_issued']}",
            f"- stage gate: {sg['checks']} -> all_pass={sg['all_pass']}",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Exploratory fold-9 diagnostic only; any config choice informed by "
        "fold-9 results requires a NEW protocol freeze before a one-shot "
        "fold-10 test. Fold 10 untouched; no tuning after fold 10.",
        "- No frozen artifact or `.research` file edited; no commit; no aeon.",
        "- Writes only into artifacts/ptbxl_beat_variants_diag_2026_12_26/.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only; 0 = all 200 val beats")
    ap.add_argument("--card-time-cap-s", type=float, default=600.0)
    ap.add_argument("--no-hash-check", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    t_start = time.time()

    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    manifest_by_key = {
        (r["arm"], int(r["ecg_id"])): r for r in manifest["records"]
    }
    allowed_ids = {
        int(r["ecg_id"]) for arm in ("fit", "donor", "val")
        for r in frozen_arms["arms"][arm]
    }
    # Guards: folds 1-9 only, val fold 9 only, patient-disjointness.
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
    for r in frozen_arms["arms"]["val"]:
        entry = manifest_by_key[("val", int(r["ecg_id"]))]
        if int(entry["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val arm contains non-fold-9 record")
    pats = {
        arm: {int(r["patient_id"]) for r in frozen_arms["arms"][arm]}
        for arm in ("fit", "donor", "val")
    }
    overlap = {
        "fit_donor": len(pats["fit"] & pats["donor"]),
        "fit_val": len(pats["fit"] & pats["val"]),
        "donor_val": len(pats["donor"] & pats["val"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"patient overlap across frozen arms: {overlap}")

    verify = not args.no_hash_check
    ds80 = load_dataset(80, cache, frozen_arms, manifest_by_key, allowed_ids, verify)
    ds120 = load_dataset(120, cache, frozen_arms, manifest_by_key, allowed_ids, verify)

    variants: dict[str, Any] = {}
    # ---- A: logreg_flat on T=80 ----
    key_a = "A_t80_logreg_flat"
    model_a, fit_s = build_wrapper("A_logreg_flat", ds80["fit_X"], ds80["fit_y"])
    ev_a = evaluate_fit(model_a, "A_logreg_flat", fit_s, ds80)
    variants[key_a] = {
        "definition": "make_model('logreg_flat') = SklearnWindowAdapter("
                      "LogisticRegression(C=1.0, max_iter=500, random_state=0), scale=True)",
        "model": ev_a,
        "card_run_executed": False,
        "cards": None,
        "stage_gate": None,
    }
    print(f"[model] {key_a}: val_acc={ev_a['val_accuracy']:.4f} "
          f"donor_acc={ev_a['donor_accuracy']:.4f} fit={ev_a['fit_seconds']}s",
          flush=True)
    if ev_a["val_accuracy"] >= VAL_ACC_THRESHOLD:
        cards_a = run_cards(key_a, model_a, ds80, args.workers,
                            args.max_cases, args.card_time_cap_s, out_dir)
        variants[key_a]["card_run_executed"] = True
        variants[key_a]["cards"] = cards_a
        variants[key_a]["stage_gate"] = stage_gate_verdict(
            cards_a["metrics"], ev_a["val_accuracy"]
        )
    else:
        print(f"[cards:{key_a}] SKIPPED val_acc<{VAL_ACC_THRESHOLD}", flush=True)
    del model_a

    # ---- B: ET on current12+anfis features, T=80 ----
    key_b = "B_t80_et_current12_plus_anfis"
    model_b, fit_s = build_wrapper(
        "B_et_current12_plus_anfis", ds80["fit_X"], ds80["fit_y"]
    )
    ev_b = evaluate_fit(model_b, "B_et_current12_plus_anfis", fit_s, ds80)
    variants[key_b] = {
        "definition": "ExtraTreesClassifier(n_estimators=300, "
                      "max_features='sqrt', min_samples_leaf=1, "
                      "random_state=20261219) on "
                      "time_series_window_features(n_fft_bands=4) + "
                      "_anfis_features",
        "model": ev_b,
        "card_run_executed": False,
        "cards": None,
        "stage_gate": None,
    }
    print(f"[model] {key_b}: val_acc={ev_b['val_accuracy']:.4f} "
          f"donor_acc={ev_b['donor_accuracy']:.4f} fit={ev_b['fit_seconds']}s",
          flush=True)
    if ev_b["val_accuracy"] >= VAL_ACC_THRESHOLD:
        cards_b = run_cards(key_b, model_b, ds80, args.workers,
                            args.max_cases, args.card_time_cap_s, out_dir)
        variants[key_b]["card_run_executed"] = True
        variants[key_b]["cards"] = cards_b
        variants[key_b]["stage_gate"] = stage_gate_verdict(
            cards_b["metrics"], ev_b["val_accuracy"]
        )
    else:
        print(f"[cards:{key_b}] SKIPPED val_acc<{VAL_ACC_THRESHOLD}", flush=True)
    del model_b

    # ---- C: T=120 with best of A/B (tie -> B), fixed before fitting C ----
    use_b = ev_b["val_accuracy"] >= ev_a["val_accuracy"]
    kind_c = "B_et_current12_plus_anfis" if use_b else "A_logreg_flat"
    key_c = "C_t120_" + ("et_current12_plus_anfis" if use_b else "logreg_flat")
    model_c, fit_s = build_wrapper(kind_c, ds120["fit_X"], ds120["fit_y"])
    ev_c = evaluate_fit(model_c, kind_c, fit_s, ds120)
    variants[key_c] = {
        "definition": (
            "T=120; selected model/features = "
            + ("B (ET on current12+anfis), because val_acc_B >= val_acc_A on T=80"
               if use_b else
               "A (logreg_flat), because val_acc_A > val_acc_B on T=80")
        ),
        "model": ev_c,
        "card_run_executed": False,
        "cards": None,
        "stage_gate": None,
    }
    print(f"[model] {key_c}: val_acc={ev_c['val_accuracy']:.4f} "
          f"donor_acc={ev_c['donor_accuracy']:.4f} fit={ev_c['fit_seconds']}s",
          flush=True)
    if ev_c["val_accuracy"] >= VAL_ACC_THRESHOLD:
        cards_c = run_cards(key_c, model_c, ds120, args.workers,
                            args.max_cases, args.card_time_cap_s, out_dir)
        variants[key_c]["card_run_executed"] = True
        variants[key_c]["cards"] = cards_c
        variants[key_c]["stage_gate"] = stage_gate_verdict(
            cards_c["metrics"], ev_c["val_accuracy"]
        )
    else:
        print(f"[cards:{key_c}] SKIPPED val_acc<{VAL_ACC_THRESHOLD}", flush=True)
    del model_c

    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 beat-level variant diagnostic (selection on "
            "fold 9); NOT confirmatory; fold 10 untouched (folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "workers": int(args.workers),
        "max_cases": int(args.max_cases),
        "card_time_cap_s": float(args.card_time_cap_s),
        "fs": 100,
        "lead": "II",
        "rpeak_detector": {
            "method": "scipy.signal.find_peaks",
            "signal": "full-record Lead II z-scored (population std)",
            "distance_samples": bdiag.PEAK_DISTANCE,
            "prominence_std": bdiag.PEAK_PROMINENCE,
        },
        "caps_per_class": bdiag.CAPS,
        "seeds": bdiag.SEEDS,
        "case_seed": bdiag.CASE_SEED,
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in bdiag.CONFIG_KW.items()},
            "seed": f"{bdiag.CASE_SEED}+ci",
            "explainer": "beaconxai.explainer.BeaconExplainer",
            "target": "1-pred",
        },
        "patient_overlap": overlap,
        "datasets": {
            "T80": {
                "extraction": ds80["extraction"],
                "beat_samples": ds80["sample_stats"],
            },
            "T120": {
                "extraction": ds120["extraction"],
                "beat_samples": ds120["sample_stats"],
            },
        },
        "variant_C_key": key_c,
        "variants": variants,
        "total_seconds": round(time.time() - t_start, 2),
    }
    (out_dir / "report_beat_variants.json").write_text(
        json.dumps(_json_safe(report), indent=2), encoding="utf-8"
    )
    (out_dir / "REPORT_BEAT_VARIANTS.md").write_text(_render_markdown(report))
    print(f"[done] total={report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
