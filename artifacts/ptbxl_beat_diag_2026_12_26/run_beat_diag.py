"""Exploratory fold-9 beat-level PTB-XL diagnostic (folds 1-9 ONLY).

Scope / guards
--------------
- Fold 10 (strat_fold == 10) metadata/signals are NEVER read, downloaded or
  listed. Only the frozen folds-1-9 arms in
  artifacts/external_ptbxl_2026_12_26/frozen_arms.json are used; every
  metadata row and record path is re-checked with ptbxl_io guards.
- Cached Lead II records100 signals are read from /tmp/opencode/ptbxl and
  verified against download_manifest.json SHA-256 hashes.
- Beat-level variant: PTB-XL record-level T=1000 gave low transport; here we
  extract single-beat windows of T=80 samples (0.8 s at 100 Hz) centered on
  deterministic R-peak detections, z-score each window, label = record-level
  NORM vs abnormal, and keep the frozen patient-disjoint fit/donor/val arms
  (fold 9 validation only).
- Model: extra_trees_current12 via ptbxl_models.make_model.
- Explainer: standard beaconxai.explainer.BeaconExplainer, config with lengths
  scaled to T=80, budget=25, n_random=100, specificity_threshold=0.10,
  max_intervals=1, max_changed_fraction=0.35, selector="ranked_cal",
  candidate_selection="length_balanced", target=1-pred.
- Skip the card run entirely if val accuracy < 0.70.
- EXPLORATORY fold-9 diagnostic only (selection on fold 9), NOT confirmatory.
- Writes ONLY into artifacts/ptbxl_beat_diag_2026_12_26/.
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
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE_DEFAULT = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from ptbxl_models import make_model  # noqa: E402
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

# ---- beat-level protocol constants ----------------------------------------
T_BEAT = 80                 # 0.8 s at 100 Hz
FS = 100
LEAD_INDEX = 1              # Lead II
PEAK_DISTANCE = 30          # 0.3 s => at most 200 bpm
PEAK_PROMINENCE = 0.8       # in units of full-record Lead II population std
HALF = T_BEAT // 2          # 40 samples before / after peak

CAPS = {"fit": 3000, "donor": 500, "val": 100}   # per class, as frozen
SEEDS = {"fit": 2026122601, "donor": 2026122602, "val": 2026122603}
CASE_SEED = 2026122606

BEAT_LENGTHS = (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
CONFIG_KW = dict(
    lengths=BEAT_LENGTHS,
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

_STATE: dict[str, Any] = {}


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


def _zscore_1d(a: np.ndarray) -> np.ndarray:
    mu = float(np.mean(a))
    sd = float(np.std(a))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise ValueError("flatline beat window")
    return (a - mu) / max(sd, 1e-8)


def detect_r_peaks(lead: np.ndarray) -> np.ndarray:
    """Deterministic R-peak detector on a 10 s Lead II record.

    Full-record Lead II is z-scored (population std); scipy.signal.find_peaks
    is called with distance=30 samples (0.3 s) and prominence=0.8 std.
    Returns peak sample indices, sorted ascending.
    """
    x = np.asarray(lead, dtype=np.float64)
    if x.shape != (1000,):
        raise ValueError(f"expected 1000 samples, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("non-finite record")
    sd = float(np.std(x))
    if sd <= 1e-12:
        return np.asarray([], dtype=int)
    xn = (x - float(np.mean(x))) / max(sd, 1e-8)
    peaks, _ = find_peaks(xn, distance=PEAK_DISTANCE,
                          prominence=PEAK_PROMINENCE)
    return np.asarray(peaks, dtype=int)


def extract_beats_from_lead(lead: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Return [(peak_idx, z-scored beat window T=80)] for interior peaks."""
    out: list[tuple[int, np.ndarray]] = []
    for p in detect_r_peaks(lead):
        start = int(p) - HALF
        stop = start + T_BEAT
        if start < 0 or stop > len(lead):
            continue
        win = np.asarray(lead[start:stop], dtype=np.float64)
        if not np.isfinite(win).all():
            continue
        try:
            z = _zscore_1d(win)
        except ValueError:
            continue
        out.append((int(p), z.astype(np.float64)))
    return out


def build_beat_pool(
    arm: str,
    recs: list[dict[str, Any]],
    cache: Path,
    manifest_by_key: dict[tuple[str, int], dict],
    allowed_ids: set[int],
    verify_hashes: bool = True,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, Any]]:
    """Extract all valid beat windows from one frozen arm (read-only)."""
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    stats = {
        "records_in_arm": len(recs),
        "records_loaded": 0,
        "records_without_beats": 0,
        "total_peaks_raw": 0,
        "total_peaks_interior": 0,
        "total_beats_kept": 0,
        "load_errors": 0,
        "hash_verified": 0,
    }
    # Deterministic record order.
    ordered = sorted(
        recs, key=lambda r: (int(r["patient_id"]), int(r["ecg_id"]))
    )
    for r in ordered:
        pio.guard_signal_request(r, allowed_ids, mode="TRAIN_VALIDATION")
        if int(r["strat_fold"]) not in pio.FOLDS_1_9:
            raise pio.Fold10GuardError("non-folds-1-9 record in arm")
        key = (arm, int(r["ecg_id"]))
        if key not in manifest_by_key:
            raise pio.Fold10GuardError(f"record {key} missing from manifest")
        hea = cache / f"{r['filename_lr']}.hea"
        dat = cache / f"{r['filename_lr']}.dat"
        if verify_hashes:
            entry = manifest_by_key[key]
            for ext, path in (("hea", hea), ("dat", dat)):
                if not path.exists():
                    raise RuntimeError(f"missing cache file {path}")
                if pio.sha256_file(path) != entry[f"{ext}_sha256"]:
                    raise RuntimeError(f"cache hash mismatch for {path}")
            stats["hash_verified"] += 1
        try:
            lead, hdr = pio.read_format16_lead(hea, dat, LEAD_INDEX)
            if tuple(hdr["lead_names"])[:3] != ("I", "II", "III"):
                raise ValueError("unexpected lead order")
            stats["records_loaded"] += 1
            peaks = detect_r_peaks(lead)
            stats["total_peaks_raw"] += int(len(peaks))
            beats = extract_beats_from_lead(lead)
            stats["total_peaks_interior"] += int(len(beats))
        except Exception:
            stats["load_errors"] += 1
            stats["records_without_beats"] += 1
            continue
        if not beats:
            stats["records_without_beats"] += 1
            continue
        for peak_idx, win in beats:
            meta.append({
                "arm": arm,
                "ecg_id": int(r["ecg_id"]),
                "patient_id": int(r["patient_id"]),
                "strat_fold": int(r["strat_fold"]),
                "y": int(r["y"]),
                "filename_lr": str(r["filename_lr"]),
                "peak_idx": int(peak_idx),
            })
            wins.append(win)
        stats["total_beats_kept"] += len(beats)
    return meta, wins, stats


def sample_beats(meta: list[dict[str, Any]], wins: list[np.ndarray],
                 cap_per_class: int, seed_base: int) -> tuple[list[dict], np.ndarray]:
    """Deterministic per-class sampling over the beat pool (as frozen)."""
    chosen_meta: list[dict[str, Any]] = []
    chosen_wins: list[np.ndarray] = []
    for c in (0, 1):
        idx_pool = sorted(
            [i for i, m in enumerate(meta) if int(m["y"]) == c],
            key=lambda i: (
                int(meta[i]["patient_id"]),
                int(meta[i]["ecg_id"]),
                int(meta[i]["peak_idx"]),
            ),
        )
        if not idx_pool:
            continue
        k = min(int(cap_per_class), len(idx_pool))
        rng = np.random.default_rng(int(seed_base) + c)
        pick = np.sort(rng.choice(len(idx_pool), size=k, replace=False))
        for j in pick:
            i = idx_pool[int(j)]
            m = dict(meta[i])
            m["case_index"] = len(chosen_meta)
            chosen_meta.append(m)
            chosen_wins.append(wins[i])
    # Order by (patient_id, ecg_id, peak_idx); reassign case_index.
    order = sorted(
        range(len(chosen_meta)),
        key=lambda i: (
            int(chosen_meta[i]["patient_id"]),
            int(chosen_meta[i]["ecg_id"]),
            int(chosen_meta[i]["peak_idx"]),
        ),
    )
    chosen_meta = [chosen_meta[i] for i in order]
    chosen_wins = [chosen_wins[i] for i in order]
    for pos, m in enumerate(chosen_meta):
        m["case_index"] = pos
    X = np.asarray(chosen_wins, dtype=np.float64).reshape(-1, T_BEAT, 1)
    return chosen_meta, X


def _run_case(ci: int) -> dict[str, Any]:
    st = _STATE
    model = st["model"]
    donor_X = st["donor_X"]
    donor_y = st["donor_y"]
    x = st["val_X"][ci]
    rec = st["recs"][ci]
    if int(rec["case_index"]) != ci:
        raise RuntimeError("val case_index not aligned")
    if int(rec["strat_fold"]) != 9:
        raise pio.Fold10GuardError("non-fold-9 validation beat")
    t0 = time.time()
    probs = model.predict_proba(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    cfg = BeaconConfig(**st["config_kw"], seed=int(CASE_SEED + ci))
    ex = BeaconExplainer(model, donor_X, donor_y, config=cfg)
    card = ex.explain(x, target=target, source_id=ci)
    sec = time.time() - t0
    cd = card.to_dict()
    gates = cd.get("gates") or {}
    l3 = bool(
        cd["issued"]
        and gates.get("transport_pass", False)
        and gates.get("specificity_calibrated", False)
    )
    return {
        "case_index": ci,
        "ecg_id": int(rec["ecg_id"]),
        "patient_id": int(rec["patient_id"]),
        "strat_fold": int(rec["strat_fold"]),
        "peak_idx": int(rec["peak_idx"]),
        "y": int(rec["y"]),
        "pred": pred,
        "target": target,
        "probs_before": [float(v) for v in probs],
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
        "specificity": cd.get("specificity", {}),
        "audit": cd.get("audit", {}),
        "counts": cd.get("counts", {}),
        "working_donor_indices": cd.get("working_donor_indices", []),
        "heldout_donor_indices": cd.get("heldout_donor_indices", []),
        "target_probability_before": cd["target_probability_before"],
        "target_probability_after": cd["target_probability_after"],
        "seconds": round(sec, 3),
    }


def _count_by(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = str(it.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _summarize(results: list[dict], expected: int) -> dict[str, Any]:
    n = len(results)
    issued = [r for r in results if r["issued"]]
    l3 = [r for r in results if r["L3plus"]]
    transport_issued = [r for r in issued if r["transport_pass"]]
    spec_issued = [r for r in issued if r["specificity_calibrated"]]

    def rate(num: int, den: int) -> float | None:
        return float(num / den) if den > 0 else None

    confusion = [[0, 0], [0, 0]]
    for r in results:
        confusion[int(r["y"])][int(r["pred"])] += 1
    acc = rate(sum(1 for r in results if r["pred"] == r["y"]), n)
    per_class = {
        str(c): rate(
            sum(1 for r in results if r["y"] == c and r["pred"] == c),
            sum(1 for r in results if r["y"] == c),
        )
        for c in (0, 1)
    }
    mask_lengths = [
        int(r["intervals"][0][1] - r["intervals"][0][0])
        for r in issued if r["intervals"]
    ]
    mask_counts: dict[str, int] = {}
    for L in mask_lengths:
        mask_counts[str(L)] = mask_counts.get(str(L), 0) + 1

    return {
        "n_cases": n,
        "n_expected": expected,
        "complete_all_expected": n == expected and n > 0,
        "n_norm": int(sum(1 for r in results if r["y"] == 0)),
        "n_abnormal": int(sum(1 for r in results if r["y"] == 1)),
        "issued_count": len(issued),
        "issued_fraction": rate(len(issued), n),
        "L3plus_count": len(l3),
        "L3plus_rate": rate(len(l3), n),
        "L4plus_count": int(sum(1 for r in results if r["strong_except_delay"])),
        "L4plus_rate": rate(
            int(sum(1 for r in results if r["strong_except_delay"])), n
        ),
        "L5plus_count": int(sum(1 for r in results if r["strong_with_delay"])),
        "L5plus_rate": rate(
            int(sum(1 for r in results if r["strong_with_delay"])), n
        ),
        "transport_among_issued_count": len(transport_issued),
        "transport_among_issued_rate": rate(len(transport_issued), len(issued)),
        "specificity_among_issued_count": len(spec_issued),
        "specificity_among_issued_rate": rate(len(spec_issued), len(issued)),
        "failure_reason_counts": _count_by(results, "failure_reason"),
        "failure_reason_counts_unissued": _count_by(
            [r for r in results if not r["issued"]], "failure_reason"
        ),
        "failure_reason_counts_issued": _count_by(issued, "failure_reason"),
        "level_counts": _count_by(
            [{"level": int(r["level"])} for r in results], "level"
        ),
        "gate_pass_counts_issued": {
            g: int(sum(1 for r in issued if r["gates"].get(g)))
            for g in (
                "transport_pass", "specificity_calibrated", "minimal",
                "seam_pass", "noise_stable", "delay_pass_unchanged",
            )
        },
        "mask_length_counts_issued": dict(sorted(
            mask_counts.items(), key=lambda kv: int(kv[0])
        )),
        "mask_length_dist_issued": {
            "n": len(mask_lengths),
            "min": int(min(mask_lengths)) if mask_lengths else None,
            "max": int(max(mask_lengths)) if mask_lengths else None,
            "mean": float(np.mean(mask_lengths)) if mask_lengths else None,
            "median": float(np.median(mask_lengths)) if mask_lengths else None,
        },
        "confusion_matrix_rows_true_cols_pred": confusion,
        "accuracy": acc,
        "per_class_accuracy": per_class,
        "L3plus_by_true_class": {
            str(c): {
                "count": int(sum(1 for r in results if r["y"] == c and r["L3plus"])),
                "n": int(sum(1 for r in results if r["y"] == c)),
            }
            for c in (0, 1)
        },
        "L3plus_stratified_pred_eq_true": {
            "correct_pred": {
                "L3plus": int(sum(1 for r in results if r["pred"] == r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in results if r["pred"] == r["y"])),
            },
            "wrong_pred": {
                "L3plus": int(sum(1 for r in results if r["pred"] != r["y"] and r["L3plus"])),
                "n": int(sum(1 for r in results if r["pred"] != r["y"])),
            },
        },
        "seconds_per_case": {
            "mean": float(np.mean([r["seconds"] for r in results])) if results else None,
            "median": float(np.median([r["seconds"] for r in results])) if results else None,
            "max": float(max(r["seconds"] for r in results)) if results else None,
        },
    }


def _render_markdown(report: dict) -> str:
    lines = [
        "# PTB-XL beat-level fold-9 diagnostic (EXPLORATORY)",
        "",
        "**Status:** exploratory fold-9 diagnostic (selection on fold 9); "
        "NOT confirmatory. Fold 10 untouched; folds 1-9 only.",
        "",
        f"- Generated at unix: {report['generated_at_unix']}",
        f"- Window: T={T_BEAT} samples (0.8 s at 100 Hz), Lead II, "
        f"R-peak centered ([p-{HALF}, p+{HALF})), per-beat z-score "
        f"(population std, max(std,1e-8)).",
        f"- R-peak detector: full-record Lead II z-scored; "
        f"`scipy.signal.find_peaks(distance={PEAK_DISTANCE}, "
        f"prominence={PEAK_PROMINENCE})`; interior peaks only.",
        f"- Frozen arms (patient-disjoint): fit/donor folds 1-8, val fold 9.",
        f"- Caps per class: {CAPS}.",
        f"- Model: `{report['model']['name']}`; fold-9 val acc = "
        f"{report['model']['val_accuracy']} (threshold 0.70 -> "
        f"{'card run executed' if report['card_run_executed'] else 'card run SKIPPED'}).",
        f"- Case seed: `{CASE_SEED}+ci`; target = `1-pred`.",
        f"- Config: `{report['config']}`",
        "",
        "## Beat extraction",
        "",
    ]
    for arm in ("fit", "donor", "val"):
        ex = report["beat_extraction"][arm]
        sm = report["beat_samples"][arm]
        lines += [
            f"- {arm}: records={ex['records_in_arm']}, "
            f"loaded={ex['records_loaded']}, "
            f"without_beats={ex['records_without_beats']}, "
            f"load_errors={ex['load_errors']}, "
            f"peaks_raw={ex['total_peaks_raw']}, "
            f"peaks_interior={ex['total_peaks_interior']}, "
            f"pool_beats={ex['total_beats_kept']} -> "
            f"sampled={sm['n']} (NORM {sm['n_norm']}, ABNORMAL {sm['n_abnormal']})",
        ]
    lines += [
        f"- Patient overlap fit∩donor={report['patient_overlap']['fit_donor']}, "
        f"fit∩val={report['patient_overlap']['fit_val']}, "
        f"donor∩val={report['patient_overlap']['donor_val']}.",
        "",
    ]
    if not report["card_run_executed"]:
        lines += [
            "## Card run skipped",
            "",
            f"Val accuracy {report['model']['val_accuracy']} < 0.70 threshold; "
            "no BeaconExplainer cards were run.",
            "",
        ]
    else:
        m = report["cards"]["metrics"]
        lines += [
            "## Card metrics (200 fold-9 val beats, 100/class)",
            "",
            f"- cases: {m['n_cases']}/{m['n_expected']} "
            f"(complete={m['complete_all_expected']})",
            f"- val accuracy: {m['accuracy']} "
            f"(per-class {m['per_class_accuracy']})",
            f"- confusion matrix rows=true cols=pred: "
            f"{m['confusion_matrix_rows_true_cols_pred']}",
            f"- issued: {m['issued_count']}/{m['n_cases']} = "
            f"{m['issued_fraction']}",
            f"- L3+: {m['L3plus_count']}/{m['n_cases']} = {m['L3plus_rate']}",
            f"- L4+: {m['L4plus_count']} ({m['L4plus_rate']}), "
            f"L5+: {m['L5plus_count']} ({m['L5plus_rate']})",
            f"- transport among issued: {m['transport_among_issued_count']}/"
            f"{m['issued_count']} = {m['transport_among_issued_rate']}",
            f"- specificity among issued: {m['specificity_among_issued_count']}/"
            f"{m['issued_count']} = {m['specificity_among_issued_rate']}",
            f"- failure reasons (all): {m['failure_reason_counts']}",
            f"- failure reasons unissued: {m['failure_reason_counts_unissued']}",
            f"- failure reasons issued: {m['failure_reason_counts_issued']}",
            f"- mask length counts (issued): {m['mask_length_counts_issued']}",
            f"- mask length dist (issued): {m['mask_length_dist_issued']}",
            f"- L3+ by true class: {m['L3plus_by_true_class']}",
            f"- L3+ stratified pred==true: "
            f"{m['L3plus_stratified_pred_eq_true']}",
            f"- gates on issued: {m['gate_pass_counts_issued']}",
            f"- wall seconds: {report['cards']['wall_seconds']} "
            f"(per-case mean {m['seconds_per_case']['mean']}, "
            f"median {m['seconds_per_case']['median']}, "
            f"max {m['seconds_per_case']['max']})",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Exploratory fold-9 diagnostic only; any config choice informed by "
        "fold-9 results requires a NEW protocol freeze before a one-shot "
        "fold-10 test.",
        "- Fold-10 metadata/signals never read/downloaded; no frozen artifact "
        "or `.research` file edited; no commit; no aeon.",
        "- Writes only into artifacts/ptbxl_beat_diag_2026_12_26/.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE_DEFAULT))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-cases", type=int, default=0,
                    help="smoke-test only; 0 = all 200 val beats")
    ap.add_argument("--time-cap-s", type=float, default=1800.0)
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
    # Guard: no fold 10, val is fold 9 only, and arm patient-disjointness.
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
    extraction = {}
    sample_stats = {}
    sampled = {}
    for arm in ("fit", "donor", "val"):
        t0 = time.time()
        meta, wins, stats = build_beat_pool(
            arm, frozen_arms["arms"][arm], cache, manifest_by_key,
            allowed_ids, verify_hashes=verify,
        )
        meta_s, X = sample_beats(
            meta, wins, CAPS[arm], SEEDS[arm]
        )
        y_s = np.asarray([int(m["y"]) for m in meta_s], dtype=int)
        if arm == "val":
            for pos, m in enumerate(meta_s):
                if int(m["case_index"]) != pos:
                    raise RuntimeError("val case_index not aligned")
                if int(m["strat_fold"]) != 9:
                    raise pio.Fold10GuardError("sampled val beat not fold 9")
        sampled[arm] = {"meta": meta_s, "X": X, "y": y_s}
        stats["seconds"] = round(time.time() - t0, 2)
        extraction[arm] = stats
        sample_stats[arm] = {
            "n": int(len(y_s)),
            "n_norm": int(np.sum(y_s == 0)),
            "n_abnormal": int(np.sum(y_s == 1)),
            "unique_patients": int(len({int(m["patient_id"]) for m in meta_s})),
            "unique_records": int(len({int(m["ecg_id"]) for m in meta_s})),
        }
        print(f"[beats:{arm}] pool={stats['total_beats_kept']} "
              f"sampled={sample_stats[arm]} seconds={stats['seconds']}",
              flush=True)

    fit_X, fit_y = sampled["fit"]["X"], sampled["fit"]["y"]
    donor_X, donor_y = sampled["donor"]["X"], sampled["donor"]["y"]
    val_X, val_y = sampled["val"]["X"], sampled["val"]["y"]
    val_recs = sampled["val"]["meta"]

    # patient disjointness of actual sampled beats
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        pa = {int(m["patient_id"]) for m in sampled[a]["meta"]}
        pb = {int(m["patient_id"]) for m in sampled[b]["meta"]}
        if pa & pb:
            raise RuntimeError(f"sampled beat patient overlap {a}/{b}")

    # ---- fit model ----
    t0 = time.time()
    model = make_model("extra_trees_current12", fit_X, fit_y)
    fit_s = time.time() - t0
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    print(f"[model] extra_trees_current12 fit={fit_s:.2f}s "
          f"val_acc={val_acc:.4f} n_val={len(val_y)}", flush=True)

    card_run = bool(val_acc >= 0.70)
    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 beat-level diagnostic (selection on fold 9); "
            "NOT confirmatory; fold 10 untouched (folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "workers": int(args.workers),
        "window_T": T_BEAT,
        "fs": FS,
        "lead_index": LEAD_INDEX,
        "lead": "II",
        "half_window": HALF,
        "zscore": "per-beat (x-mean)/max(std,1e-8), population std",
        "rpeak_detector": {
            "method": "scipy.signal.find_peaks",
            "signal": "full-record Lead II z-scored (population std)",
            "distance_samples": PEAK_DISTANCE,
            "prominence_std": PEAK_PROMINENCE,
            "interior_rule": f"peak_idx-{HALF} >= 0 and peak_idx+{HALF} <= 1000",
        },
        "caps_per_class": CAPS,
        "seeds": SEEDS,
        "case_seed": CASE_SEED,
        "beat_extraction": extraction,
        "beat_samples": sample_stats,
        "patient_overlap": overlap,
        "model": {
            "name": "extra_trees_current12",
            "source": "ptbxl_models.make_model",
            "fit_seconds": round(fit_s, 2),
            "val_accuracy": val_acc,
            "val_accuracy_threshold": 0.70,
            "per_class_accuracy": {
                str(c): float(np.mean(val_pred[val_y == c] == c))
                if np.sum(val_y == c) > 0 else None
                for c in (0, 1)
            },
            "confusion_matrix_rows_true_cols_pred": [
                [int(np.sum((val_y == t) & (val_pred == p)))
                 for p in (0, 1)]
                for t in (0, 1)
            ],
        },
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in CONFIG_KW.items()},
            "seed": f"{CASE_SEED}+ci",
            "explainer": "beaconxai.explainer.BeaconExplainer",
            "target": "1-pred",
        },
        "card_run_executed": card_run,
        "cards": None,
    }

    if not card_run:
        print("[cards] SKIPPED: val acc below 0.70 threshold", flush=True)
        report["total_seconds"] = round(time.time() - t_start, 2)
        (out_dir / "report_beat_diag.json").write_text(
            json.dumps(_json_safe(report), indent=2)
        )
        (out_dir / "REPORT_BEAT_DIAG.md").write_text(_render_markdown(report))
        return

    n_cases = len(val_recs) if args.max_cases <= 0 else min(
        int(args.max_cases), len(val_recs)
    )
    _STATE.clear()
    _STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": val_X,
        "recs": val_recs,
        "config_kw": CONFIG_KW,
    })

    results_by_index: dict[int, dict] = {}
    t0 = time.time()
    deadline = t_start + float(args.time_cap_s)
    partial = False
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)), mp_context=ctx
    ) as pool:
        futs = {pool.submit(_run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs):
            res = fut.result()
            results_by_index[res["case_index"]] = res
            done += 1
            if done % 10 == 0 or done == n_cases:
                print(f"[cards] {done}/{n_cases} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)
            if time.time() > deadline:
                partial = True
                for f in futs:
                    f.cancel()
                break
    wall = round(time.time() - t0, 2)
    partial = bool(partial or len(results_by_index) < n_cases)
    results = [results_by_index[i] for i in sorted(results_by_index)]
    metrics = _summarize(results, n_cases)
    report["cards"] = {
        "metrics": metrics,
        "wall_seconds": wall,
        "partial": partial,
        "n_cases_run": len(results),
    }
    report["total_seconds"] = round(time.time() - t_start, 2)
    print(f"[cards] wall={wall}s done={len(results)}/{n_cases} "
          f"partial={partial}", flush=True)

    (out_dir / "report_beat_diag.json").write_text(
        json.dumps(_json_safe(report), indent=2)
    )
    (out_dir / "REPORT_BEAT_DIAG.md").write_text(_render_markdown(report))
    with gzip.open(out_dir / "cases_beat_diag.json.gz", "wt",
                   encoding="utf-8") as fh:
        json.dump(_json_safe(results), fh)
    print(f"[done] total={report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
