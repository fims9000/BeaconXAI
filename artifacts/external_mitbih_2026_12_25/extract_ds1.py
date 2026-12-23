#!/usr/bin/env python3
"""Extract MIT-BIH DS1 beats exactly per protocol §2 and build §3 splits.

TRAIN-only by construction: every record path is passed through
`guard_train_record` before wfdb is called, and the cache is checked for any
DS2-named files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from common import (  # noqa: E402
    AAMI_MAP,
    CACHE_DIR,
    CLASS_NAMES,
    DS1_RECORDS,
    DONOR_SPLIT_SEED,
    HALF_WINDOW,
    LEAD,
    LEAD_SELECTION,
    SAMPLING_RATE,
    T,
    TRAIN_CAP_PER_CLASS,
    TRAIN_MIN_ELIGIBLE_PER_CLASS,
    TRAIN_SAMPLE_SEED_BASE,
    TRAIN_SPLIT_SEED,
    assert_no_ds2_files,
    guard_train_record,
    sha256_file,
    split_config_hash,
)


def map_symbol(symbol: str) -> int | None:
    return AAMI_MAP.get(str(symbol))


def zscore_window(window: np.ndarray) -> np.ndarray:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != T:
        raise ValueError(f"window must be 1-D length {T}")
    if not np.isfinite(arr).all():
        raise ValueError("window contains non-finite values")
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    return (arr - mean) / max(std, 1e-8)


def extract_beats_from_arrays(
    signal: np.ndarray,
    peak_samples: np.ndarray,
    symbols: list[str],
    record_id: int,
    *,
    record_guard=guard_train_record,
) -> list[dict[str, Any]]:
    """Pure beat extractor used by the loader and synthetic unit tests."""
    rid = record_guard(record_id)
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 2 and sig.shape[1] == 1:
        sig = sig[:, 0]
    if sig.ndim != 1 or not np.isfinite(sig).all():
        raise ValueError("signal must be finite 1-D or [N,1]")
    peaks = np.asarray(peak_samples, dtype=int)
    syms = list(symbols)
    if len(peaks) != len(syms):
        raise ValueError("peak_samples/symbols length mismatch")
    n = int(len(sig))
    out: list[dict[str, Any]] = []
    for r, sym in zip(peaks.tolist(), syms):
        cls = map_symbol(sym)
        if cls is None:
            continue
        r = int(r)
        if r - HALF_WINDOW < 0 or r + HALF_WINDOW > n:
            continue
        window = sig[r - HALF_WINDOW: r + HALF_WINDOW]
        if len(window) != T:
            continue
        z = zscore_window(window)
        out.append({
            "window": z,
            "y": int(cls),
            "record_id": rid,
            "peak_sample": r,
        })
    return out


def load_record_beats(
    record_path: Path,
    record_id: int,
    *,
    channel_policy: str = "mlii_by_name",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import wfdb

    rid = guard_train_record(record_id)
    p = Path(record_path)
    if int(p.name[:3]) != rid:
        raise ValueError(f"path {p} does not match record id {rid}")
    header = wfdb.rdheader(str(p))
    sig_names = [str(v) for v in header.sig_name]
    if channel_policy not in {"mlii_by_name", "mlii_by_name_legacy_alias"}:
        raise ValueError(
            f"unknown channel_policy: {channel_policy}; amended protocol §2 "
            "requires MLII selection by header channel name"
        )
    if int(header.n_sig) < 1 or LEAD not in sig_names:
        raise ValueError(
            f"DS1 record {rid}: no {LEAD!r} lead by header name in "
            f"{sig_names!r}; aborting preflight per amended protocol §2"
        )
    channel_used = int(sig_names.index(LEAD))
    if int(round(float(header.fs))) != SAMPLING_RATE:
        raise ValueError(
            f"DS1 record {rid}: fs={header.fs}, expected {SAMPLING_RATE}"
        )
    rec = wfdb.rdrecord(
        str(p), channels=[channel_used], physical=True
    )
    signal = np.asarray(rec.p_signal, dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] != 1:
        raise ValueError(f"DS1 record {rid}: unexpected signal shape {signal.shape}")
    ann = wfdb.rdann(str(p), "atr")
    beats = extract_beats_from_arrays(
        signal=signal,
        peak_samples=np.asarray(ann.sample, dtype=int),
        symbols=list(ann.symbol),
        record_id=rid,
    )
    info = {
        "header_sig_names": sig_names,
        "channel_used": int(channel_used),
        "has_mlii_by_name": True,
        "channel0_is_mlii": bool(len(sig_names) > 0 and sig_names[0] == LEAD),
    }
    return beats, info


def sample_capped_class(
    beats: list[dict[str, Any]],
    class_index: int,
    *,
    cap: int = TRAIN_CAP_PER_CLASS,
    seed_base: int = TRAIN_SAMPLE_SEED_BASE,
) -> tuple[list[dict[str, Any]], list[int]]:
    ordered = sorted(
        beats, key=lambda b: (int(b["record_id"]), int(b["peak_sample"]))
    )
    n = len(ordered)
    n_sel = min(int(cap), n)
    if n_sel == 0:
        return [], []
    rng = np.random.default_rng(int(seed_base) + int(class_index))
    picked = rng.choice(n, size=n_sel, replace=False)
    picked = np.sort(np.asarray(picked, dtype=int))
    return [ordered[int(i)] for i in picked], picked.tolist()


def build_ds1_dataset(
    cache_dir: Path = CACHE_DIR,
    *,
    channel_policy: str = "mlii_by_name",
) -> tuple[dict[str, Any], dict[str, Any]]:
    cache_dir = Path(cache_dir)
    assert_no_ds2_files(cache_dir)
    per_record: list[dict[str, Any]] = []
    eligible: dict[int, list[dict[str, Any]]] = {c: [] for c in range(4)}
    all_beats: list[dict[str, Any]] = []
    mlii_by_name_all = True
    channel0_mlii_all = True
    for rid in DS1_RECORDS:
        guard_train_record(rid)
        rec_path = cache_dir / f"{rid}.hea"
        if not rec_path.is_file():
            raise FileNotFoundError(f"missing DS1 cache file: {rec_path}")
        beats, info = load_record_beats(
            cache_dir / str(rid), rid, channel_policy=channel_policy
        )
        mlii_by_name_all = mlii_by_name_all and bool(info["has_mlii_by_name"])
        channel0_mlii_all = channel0_mlii_all and bool(info["channel0_is_mlii"])
        counts = {CLASS_NAMES[c]: 0 for c in range(4)}
        for b in beats:
            counts[CLASS_NAMES[int(b["y"])]] += 1
            eligible[int(b["y"])].append(b)
        all_beats.extend(beats)
        per_record.append({
            "record": int(rid),
            **info,
            "eligible_total": len(beats),
            "eligible_by_class": counts,
        })
    eligible_counts = {
        CLASS_NAMES[c]: len(eligible[c]) for c in range(4)
    }
    too_small = {
        CLASS_NAMES[c]: n for c, n in eligible_counts.items()
        if n < TRAIN_MIN_ELIGIBLE_PER_CLASS
    }
    if too_small:
        raise RuntimeError(
            f"DS1 eligible beats below {TRAIN_MIN_ELIGIBLE_PER_CLASS}: "
            f"{too_small}; aborting preflight"
        )
    selected: list[dict[str, Any]] = []
    selected_counts: dict[str, int] = {}
    for c in range(4):
        chosen, _ = sample_capped_class(eligible[c], c)
        selected.extend(chosen)
        selected_counts[CLASS_NAMES[c]] = len(chosen)
    windows = np.stack([b["window"] for b in selected], axis=0)[:, :, None]
    y = np.asarray([b["y"] for b in selected], dtype=np.int64)
    record_ids = np.asarray(
        [b["record_id"] for b in selected], dtype=np.int64
    )
    peak_samples = np.asarray(
        [b["peak_sample"] for b in selected], dtype=np.int64
    )
    ds = {
        "windows": windows.astype(np.float64),
        "y": y,
        "record_ids": record_ids,
        "peak_samples": peak_samples,
    }
    meta = {
        "status": "DS1_TRAIN_EXTRACTED",
        "official_test_arrays_read": False,
        "wfdb_version": __import__("wfdb").__version__,
        "ds1_records": list(DS1_RECORDS),
        "n_records": len(DS1_RECORDS),
        "n_eligible_total": int(len(all_beats)),
        "eligible_by_class": eligible_counts,
        "selected_by_class": selected_counts,
        "n_selected": int(len(y)),
        "window_shape": list(windows.shape),
        "lead": LEAD,
        "lead_selection": LEAD_SELECTION,
        "channel_policy": channel_policy,
        "protocol_mlii_by_name_preflight_passed": bool(mlii_by_name_all),
        "historical_channel0_mlii_all": bool(channel0_mlii_all),
        "sampling_rate": SAMPLING_RATE,
        "T": T,
        "half_window": HALF_WINDOW,
        "window_rule": "[r-130, r+130)",
        "normalisation": "(x - mean(x)) / max(std(x), 1e-8), population std",
        "cap_per_class": TRAIN_CAP_PER_CLASS,
        "sample_seed_base": TRAIN_SAMPLE_SEED_BASE,
        "per_record": per_record,
        "split_config_hash": split_config_hash(),
    }
    return ds, meta


def make_splits(y: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=TRAIN_SPLIT_SEED
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    fit_idx, donor_idx = train_test_split(
        tr, test_size=0.30, stratify=y[tr],
        random_state=DONOR_SPLIT_SEED,
    )
    fit_idx = np.sort(fit_idx.astype(int))
    donor_idx = np.sort(donor_idx.astype(int))
    if (
        set(fit_idx) & set(donor_idx)
        or set(fit_idx) & set(va)
        or set(donor_idx) & set(va)
    ):
        raise AssertionError("fit/donor/val overlap")
    if len(fit_idx) + len(donor_idx) != len(tr):
        raise AssertionError("tr != fit union donor")
    if len(tr) + len(va) != len(y):
        raise AssertionError("split does not cover dataset")
    return {
        "train_split_seed": TRAIN_SPLIT_SEED,
        "donor_split_seed": DONOR_SPLIT_SEED,
        "tr": tr.tolist(),
        "va": va.tolist(),
        "fit_idx": fit_idx.tolist(),
        "donor_idx": donor_idx.tolist(),
        "counts": {
            "n_total": int(len(y)),
            "n_tr": int(len(tr)),
            "n_va": int(len(va)),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
        },
        "class_counts": {
            "fit": {
                CLASS_NAMES[c]: int(np.sum(y[fit_idx] == c))
                for c in range(4)
            },
            "donor": {
                CLASS_NAMES[c]: int(np.sum(y[donor_idx] == c))
                for c in range(4)
            },
            "va": {
                CLASS_NAMES[c]: int(np.sum(y[va] == c))
                for c in range(4)
            },
        },
        "disjoint": True,
        "split_config_hash": split_config_hash(),
    }


def save_dataset_bundle(
    out_dir: Path,
    ds: dict[str, Any],
    meta: dict[str, Any],
    split: dict[str, Any],
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "ds1_dataset.npz"
    np.savez_compressed(
        npz_path,
        windows=ds["windows"],
        y=ds["y"],
        record_ids=ds["record_ids"],
        peak_samples=ds["peak_samples"],
    )
    split_path = out_dir / "ds1_split.json"
    split_path.write_text(
        json.dumps(split, indent=2) + "\n"
    )
    meta = dict(meta)
    meta["dataset_npz_sha256"] = sha256_file(npz_path)
    meta["split_json_sha256"] = sha256_file(split_path)
    meta["split_counts"] = split["counts"]
    meta["split_class_counts"] = split["class_counts"]
    meta_path = out_dir / "ds1_dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument(
        "--channel-policy",
        choices=("mlii_by_name",),
        default="mlii_by_name",
        help=(
            "amended protocol §2: select MLII by header channel name for "
            "every DS1 record; abort if any record lacks MLII by name."
        ),
    )
    args = ap.parse_args()
    ds, meta = build_ds1_dataset(
        args.cache_dir, channel_policy=args.channel_policy
    )
    split = make_splits(ds["y"])
    meta = save_dataset_bundle(args.out_dir, ds, meta, split)
    print(json.dumps({
        "n_selected": meta["n_selected"],
        "eligible_by_class": meta["eligible_by_class"],
        "selected_by_class": meta["selected_by_class"],
        "split_counts": split["counts"],
        "dataset_npz_sha256": meta["dataset_npz_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
