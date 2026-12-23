#!/usr/bin/env python3
"""Extract TRAIN-only Apnea-ECG per-minute windows (§2.4-§2.5).

Reads only the 20 fixed TRAIN records from the guarded cache.  Applies
physical-unit channel-0 read, 100->25 Hz polyphase decimation, minute-window
z-scoring, A/N label decoding from .apn at minute starts, drops, and
record-disjoint fit/donor/val caps with frozen seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from apnea_common import (  # noqa: E402
    CACHE_DIR,
    DECIM,
    DONOR_CAP_PER_CLASS,
    DONOR_RECORDS,
    DONOR_SAMPLE_SEED_BASE,
    FIT_RECORDS,
    MINUTE_SAMPLES,
    POLICY_VA_CAP_PER_CLASS,
    POLICY_VA_SAMPLE_SEED_BASE,
    SAMPLING_RATE,
    T,
    TARGET_FS,
    TRAIN_CAP_PER_CLASS,
    TRAIN_RECORDS,
    TRAIN_SAMPLE_SEED_BASE,
    VAL_RECORDS,
    ApneaAccessError,
    assert_no_forbidden_files,
    guard_train_record,
    sha256_file,
    split_config_hash,
)

SIGNAL_LABEL_MAP = {"A": 1, "N": 0}


def zscore_window(window: np.ndarray) -> np.ndarray:
    """Per-window population z-score with std floor 1e-8 (§2.4)."""
    x = np.asarray(window, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("window contains non-finite values")
    return (x - float(x.mean())) / max(float(x.std(ddof=0)), 1e-8)


def decimate_signal(raw: np.ndarray) -> np.ndarray:
    """100 Hz -> 25 Hz via resample_poly(up=1, down=4), applied per record."""
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 1:
        return np.asarray(
            resample_poly(arr, up=1, down=DECIM), dtype=float
        )
    if arr.ndim != 2:
        raise ValueError("raw signal must be 1-D or [N, C]")
    return np.asarray(
        resample_poly(arr, up=1, down=DECIM, axis=0), dtype=float
    )


def decode_minute_labels(
    ann_samples: np.ndarray,
    ann_symbols: list[str] | tuple[str, ...],
    n_minutes: int,
) -> tuple[list[int | None], dict[str, int]]:
    """Decode .apn labels at minute starts (m*60 s = m*6000 samples)."""
    by_minute: dict[int, str] = {}
    non_aligned = 0
    out_of_range = 0
    for s, sym in zip(np.asarray(ann_samples, dtype=int).tolist(),
                      list(ann_symbols)):
        if int(s) % MINUTE_SAMPLES != 0:
            non_aligned += 1
            continue
        m = int(s) // MINUTE_SAMPLES
        if m < 0 or m >= int(n_minutes):
            out_of_range += 1
            continue
        by_minute[m] = str(sym)
    labels: list[int | None] = []
    other_symbols: Counter[str] = Counter()
    for m in range(int(n_minutes)):
        if m not in by_minute:
            labels.append(None)
            continue
        sym = by_minute[m]
        if sym in SIGNAL_LABEL_MAP:
            labels.append(int(SIGNAL_LABEL_MAP[sym]))
        else:
            labels.append(None)
            other_symbols[sym] += 1
    stats = {
        "annotations_non_minute_aligned": int(non_aligned),
        "annotations_out_of_minute_range": int(out_of_range),
        "other_symbol_counts": dict(sorted(other_symbols.items())),
    }
    return labels, stats


def read_apn(record_path: Path):
    """Read WFDB .apn annotation samples/symbols."""
    import wfdb
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        ann = wfdb.rdann(str(record_path), "apn")
    return (
        np.asarray(ann.sample, dtype=int),
        [str(s) for s in ann.symbol],
    )


def preprocess_minutes(
    raw_signal: np.ndarray,
    n_minutes: int,
    labels: list[int | None],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Decimate once per record and build eligible z-scored minute windows."""
    raw = np.asarray(raw_signal, dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 1:
        raise ValueError("raw_signal must have shape [N, >=1]")
    channel0 = raw[:, 0]
    down = decimate_signal(channel0)
    if down.ndim != 1:
        down = down.reshape(-1)
    expected = int(n_minutes) * T
    if len(down) < expected:
        raise RuntimeError(
            f"decimated length {len(down)} < expected {expected}"
        )
    minutes: list[dict[str, Any]] = []
    dropped = Counter()
    for m in range(int(n_minutes)):
        y = labels[m] if m < len(labels) else None
        if y is None:
            dropped["missing_or_other_label"] += 1
            continue
        seg = np.asarray(down[m * T:(m + 1) * T], dtype=float)
        if len(seg) != T:
            dropped["short_window"] += 1
            continue
        if not np.isfinite(seg).all():
            dropped["non_finite"] += 1
            continue
        # "zero variance" is evaluated numerically (constant signals can
        # carry ~1e-16 floating roundoff after polyphase resampling).
        if float(seg.std(ddof=0)) <= 1e-12:
            dropped["zero_variance"] += 1
            continue
        z = zscore_window(seg)
        minutes.append({
            "minute": int(m),
            "y": int(y),
            "window": z.astype(float),
        })
    return minutes, {
        "dropped": dict(sorted(dropped.items())),
        "decimated_len": int(len(down)),
        "n_minutes": int(n_minutes),
    }


def load_record_minutes(
    record_id: str,
    cache_dir: Path = CACHE_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Guarded loader for one TRAIN record -> eligible z-scored minutes."""
    rid = guard_train_record(record_id)
    cache_dir = Path(cache_dir)
    p = cache_dir / rid
    for sfx in (".hea", ".dat", ".apn"):
        if not (cache_dir / f"{rid}{sfx}").is_file():
            raise FileNotFoundError(f"missing TRAIN file: {rid}{sfx}")
    import wfdb

    header = wfdb.rdheader(str(p))
    if int(round(float(header.fs))) != SAMPLING_RATE:
        raise RuntimeError(
            f"{rid}: fs={header.fs} != {SAMPLING_RATE}"
        )
    if int(header.n_sig) < 1:
        raise RuntimeError(f"{rid}: no signal channels")
    n_samples = int(header.sig_len)
    rec = wfdb.rdrecord(str(p), channels=[0], physical=True)
    raw_signal = np.asarray(rec.p_signal, dtype=float)
    if raw_signal.ndim != 2 or raw_signal.shape[1] != 1:
        raise RuntimeError(
            f"{rid}: unexpected physical signal shape {raw_signal.shape}"
        )
    if raw_signal.shape[0] != n_samples:
        raise RuntimeError(
            f"{rid}: signal length {raw_signal.shape[0]} != header {n_samples}"
        )
    n_minutes = int(n_samples // MINUTE_SAMPLES)
    ann_samples, ann_symbols = read_apn(p)
    labels, label_stats = decode_minute_labels(
        ann_samples, ann_symbols, n_minutes
    )
    minutes, proc_stats = preprocess_minutes(
        raw_signal, n_minutes, labels
    )
    for item in minutes:
        item["record_id"] = rid
    eligible_counts = Counter(int(item["y"]) for item in minutes)
    meta = {
        "record_id": rid,
        "fs": int(round(float(header.fs))),
        "n_sig": int(header.n_sig),
        "sig_len": n_samples,
        "n_minutes": n_minutes,
        "n_annotations": int(len(ann_samples)),
        "sig_name": list(getattr(header, "sig_name", []) or []),
        "units": list(getattr(header, "units", []) or []),
        "adc_gain": [
            float(v) for v in (getattr(header, "adc_gain", []) or [])
        ],
        "baseline": [
            float(v) for v in (getattr(header, "baseline", []) or [])
        ],
        "label_symbol_counts": dict(sorted(
            Counter(ann_symbols).items()
        )),
        "eligible_N": int(eligible_counts.get(0, 0)),
        "eligible_A": int(eligible_counts.get(1, 0)),
        "label_stats": label_stats,
        "preprocess_stats": proc_stats,
        "raw_finite": bool(np.isfinite(raw_signal).all()),
        "raw_min": float(np.nanmin(raw_signal)) if raw_signal.size else None,
        "raw_max": float(np.nanmax(raw_signal)) if raw_signal.size else None,
    }
    return minutes, meta


def sample_capped_class(
    items: list[dict[str, Any]],
    cls: int,
    *,
    cap: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Uniform without replacement over items sorted by (record, minute)."""
    pool = sorted(
        (it for it in items if int(it["y"]) == int(cls)),
        key=lambda it: (str(it["record_id"]), int(it["minute"])),
    )
    if not pool:
        return []
    rng = np.random.default_rng(int(seed_base) + int(cls))
    n_sel = min(int(cap), len(pool))
    pick = rng.choice(len(pool), size=n_sel, replace=False)
    pick = np.sort(np.asarray(pick, dtype=int))
    return [pool[int(i)] for i in pick.tolist()]


def _arm_sample(
    eligible: list[dict[str, Any]],
    records: tuple[str, ...],
    *,
    cap_per_class: int,
    seed_base: int,
) -> dict[int, list[dict[str, Any]]]:
    rec_set = set(records)
    subset = [it for it in eligible if it["record_id"] in rec_set]
    return {
        c: sample_capped_class(
            subset, c, cap=cap_per_class, seed_base=seed_base
        )
        for c in (0, 1)
    }


def build_train_dataset(
    cache_dir: Path = CACHE_DIR,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cache_dir = Path(cache_dir)
    assert_no_forbidden_files(cache_dir)
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    all_minutes: list[dict[str, Any]] = []
    per_record: list[dict[str, Any]] = []
    for rid in TRAIN_RECORDS:
        minutes, meta = load_record_minutes(rid, cache_dir)
        all_minutes.extend(minutes)
        per_record.append(meta)

    arm_records = {
        "fit": FIT_RECORDS,
        "donor": DONOR_RECORDS,
        "val": VAL_RECORDS,
    }
    # Assert arms are record-disjoint and cover TRAIN.
    sets = {k: set(v) for k, v in arm_records.items()}
    assert not (sets["fit"] & sets["donor"])
    assert not (sets["fit"] & sets["val"])
    assert not (sets["donor"] & sets["val"])
    assert sets["fit"] | sets["donor"] | sets["val"] == set(TRAIN_RECORDS)

    arm_specs = {
        "fit": (TRAIN_CAP_PER_CLASS, TRAIN_SAMPLE_SEED_BASE),
        "donor": (DONOR_CAP_PER_CLASS, DONOR_SAMPLE_SEED_BASE),
        "val": (POLICY_VA_CAP_PER_CLASS, POLICY_VA_SAMPLE_SEED_BASE),
    }
    selected: dict[str, list[dict[str, Any]]] = {}
    available_by_arm: dict[str, dict[str, int]] = {}
    selected_by_arm: dict[str, dict[str, int]] = {}
    for arm, records in arm_records.items():
        rec_set = set(records)
        avail = [it for it in all_minutes if it["record_id"] in rec_set]
        available_by_arm[arm] = {
            "N": int(sum(1 for it in avail if int(it["y"]) == 0)),
            "A": int(sum(1 for it in avail if int(it["y"]) == 1)),
        }
        cap, seed_base = arm_specs[arm]
        by_class = _arm_sample(
            all_minutes, records, cap_per_class=cap, seed_base=seed_base
        )
        # Deterministic final order: class 0 then class 1, each sorted.
        arm_items = sorted(
            by_class[0] + by_class[1],
            key=lambda it: (
                int(it["y"]),
                str(it["record_id"]),
                int(it["minute"]),
            ),
        )
        selected[arm] = arm_items
        selected_by_arm[arm] = {
            "N": int(sum(1 for it in arm_items if int(it["y"]) == 0)),
            "A": int(sum(1 for it in arm_items if int(it["y"]) == 1)),
        }
        if not (by_class[0] and by_class[1]):
            raise RuntimeError(f"arm {arm!r} lacks one class after sampling")

    ordered: list[dict[str, Any]] = []
    split_idx: dict[str, list[int]] = {}
    for arm in ("fit", "donor", "val"):
        start = len(ordered)
        ordered.extend(selected[arm])
        split_idx[arm] = list(range(start, len(ordered)))
    windows = np.stack([it["window"] for it in ordered])[:, :, None]
    y = np.asarray([it["y"] for it in ordered], dtype=np.int64)
    record_ids = np.asarray([it["record_id"] for it in ordered])
    minutes_arr = np.asarray([it["minute"] for it in ordered], dtype=np.int64)
    ds = {
        "windows": windows,
        "y": y,
        "record_ids": record_ids,
        "minutes": minutes_arr,
    }
    split = {
        "train_records": list(TRAIN_RECORDS),
        "fit_records": list(FIT_RECORDS),
        "donor_records": list(DONOR_RECORDS),
        "val_records": list(VAL_RECORDS),
        "fit_idx": split_idx["fit"],
        "donor_idx": split_idx["donor"],
        "val_idx": split_idx["val"],
        "counts": {
            "n_total": int(len(y)),
            "n_fit": len(split_idx["fit"]),
            "n_donor": len(split_idx["donor"]),
            "n_val": len(split_idx["val"]),
        },
        "class_counts": {
            arm: {
                "N": int(np.sum(y[split_idx[arm]] == 0)),
                "A": int(np.sum(y[split_idx[arm]] == 1)),
            }
            for arm in ("fit", "donor", "val")
        },
        "disjoint": True,
        "split_config_hash": split_config_hash(),
    }
    available_total = {
        "N": int(sum(1 for it in all_minutes if int(it["y"]) == 0)),
        "A": int(sum(1 for it in all_minutes if int(it["y"]) == 1)),
    }
    eligible_by_record = {
        r["record_id"]: {
            "N": r["eligible_N"], "A": r["eligible_A"],
        }
        for r in per_record
    }
    meta = {
        "status": "TRAIN_ONLY_EXTRACTED",
        "official_test_arrays_read": False,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": float(time.time() - t0),
        "wfdb_version": __import__("wfdb").__version__,
        "train_records": list(TRAIN_RECORDS),
        "n_records": len(TRAIN_RECORDS),
        "n_eligible_total": int(len(all_minutes)),
        "eligible_by_class_total": available_total,
        "eligible_by_record": eligible_by_record,
        "available_by_arm": available_by_arm,
        "selected_by_arm": selected_by_arm,
        "caps": {
            "fit_per_class": TRAIN_CAP_PER_CLASS,
            "donor_per_class": DONOR_CAP_PER_CLASS,
            "val_per_class": POLICY_VA_CAP_PER_CLASS,
        },
        "seeds": {
            "fit_base": TRAIN_SAMPLE_SEED_BASE,
            "donor_base": DONOR_SAMPLE_SEED_BASE,
            "val_base": POLICY_VA_SAMPLE_SEED_BASE,
        },
        "window_shape": list(windows.shape),
        "preprocessing": {
            "fs_in": SAMPLING_RATE,
            "fs_out": TARGET_FS,
            "decim": DECIM,
            "decimator": "scipy.signal.resample_poly(up=1, down=4) per record",
            "minute_samples_in": MINUTE_SAMPLES,
            "T": T,
            "label_rule": "annotation at sample=6000*m (m*60 s); A->1,N->0, else drop",
            "normalisation": "(x-mean)/max(std,1e-8), population std",
        },
        "per_record": per_record,
        "split_config_hash": split_config_hash(),
        "min_mask_fraction": 0.10,
        "lengths": [150, 225, 330, 450],
    }
    return ds, meta, split


def save_dataset_bundle(
    out_dir: Path,
    ds: dict[str, Any],
    meta: dict[str, Any],
    split: dict[str, Any],
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "apnea_train_dataset.npz"
    np.savez_compressed(
        npz_path,
        windows=ds["windows"],
        y=ds["y"],
        record_ids=ds["record_ids"],
        minutes=ds["minutes"],
    )
    split_path = out_dir / "apnea_train_split.json"
    split_path.write_text(json.dumps(split, indent=2) + "\n")
    meta = dict(meta)
    meta["dataset_npz_sha256"] = sha256_file(npz_path)
    meta["split_json_sha256"] = sha256_file(split_path)
    meta["split_counts"] = split["counts"]
    meta["split_class_counts"] = split["class_counts"]
    meta_path = out_dir / "apnea_train_dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    ds, meta, split = build_train_dataset(args.cache_dir)
    meta = save_dataset_bundle(args.out_dir, ds, meta, split)
    print(json.dumps({
        "status": meta["status"],
        "n_eligible_total": meta["n_eligible_total"],
        "eligible_by_class_total": meta["eligible_by_class_total"],
        "available_by_arm": meta["available_by_arm"],
        "selected_by_arm": meta["selected_by_arm"],
        "split_counts": split["counts"],
        "window_shape": meta["window_shape"],
        "seconds": meta["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
