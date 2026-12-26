"""HARTH continuous Parquet -> non-overlapping T=100 z-scored windows.

Frozen protocol rules (PROTOCOL_DRAFT.md sections 2.3-2.4):
- activities by exact name: walking -> y=1; sitting/standing -> y=0;
  all other activity names excluded;
- contiguous runs broken by activity change, empty activity, recording change,
  or time_s jump > 0.1 s; remainder of a run after the last full 100-row block
  dropped;
- windows are non-overlapping 100-row blocks; per-window per-channel population
  z-score; exclude non-finite windows and any window with a channel
  std_pop <= 1e-12;
- arm pool sorted by (subject_id, recording, window_start), per-class RNG
  sample without replacement up to cap, re-sort, case_index = 0..n-1.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

import harth_io as h

T = h.T
SELECTED = list(h.SELECTED_ACTIVITY_TO_Y)


def _str_col(series) -> np.ndarray:
    return np.asarray(
        ["" if v is None else str(v) for v in series.tolist()],
        dtype=object,
    )


def build_subject_windows(
    subject_id: str,
    table: Any,
    allowed_ids: Iterable[str] | None = None,
    cache_dir: str | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Extract all eligible z-scored T=100 windows for one allowed subject."""
    h.guard_subject(subject_id, allowed_ids)
    names = [str(c) for c in table.column_names]
    if names != h.COLUMNS:
        raise RuntimeError(
            f"schema mismatch for {subject_id}: {names} != {h.COLUMNS}")
    df = table.to_pandas()
    n = len(df)
    if n == 0:
        raise RuntimeError(f"empty table for {subject_id}")
    time_s = df["time_s"].to_numpy(dtype=np.float64)
    rec = _str_col(df["recording"])
    act = _str_col(df["activity"])
    vals = df[h.CHANNELS].to_numpy(dtype=np.float64)
    if not np.isfinite(time_s).all():
        raise RuntimeError(f"non-finite time_s in {subject_id}")
    dt = np.diff(time_s) if n > 1 else np.zeros(0, dtype=np.float64)
    if len(dt) and np.any(dt < 0):
        raise RuntimeError(f"time_s not nondecreasing in {subject_id}")
    unknown = sorted(set(act.tolist()) - {""} - h.EXPECTED_ACTIVITIES)
    if unknown:
        raise RuntimeError(
            f"unknown activity names in {subject_id}: {unknown}")

    valid = np.isin(act, SELECTED)
    new_run = np.zeros(n, dtype=bool)
    new_run[0] = True
    if n > 1:
        new_run[1:] = (
            (valid[1:] != valid[:-1])
            | (act[1:] != act[:-1])
            | (rec[1:] != rec[:-1])
            | (dt > h.GAP_THRESHOLD)
        )
    starts = np.flatnonzero(new_run)
    ends = np.append(starts[1:], n)

    meta: list[dict[str, Any]] = []
    z_list: list[np.ndarray] = []
    counts_by_activity: dict[str, int] = {}
    rem_rows = 0
    nonfinite_windows = 0
    flatline_windows = 0
    valid_runs = 0
    selected_runs = 0
    pre_std_by_class: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for s, e in zip(starts.tolist(), ends.tolist()):
        if not valid[s]:
            continue
        activity = act[s]
        y = int(h.SELECTED_ACTIVITY_TO_Y[activity])
        valid_runs += 1
        selected_runs += 1
        L = e - s
        nwin = L // T
        rem_rows += L - T * nwin
        if nwin <= 0:
            continue
        starts_w = s + T * np.arange(nwin, dtype=np.int64)
        idx = starts_w[:, None] + np.arange(T, dtype=np.int64)[None, :]
        w = np.asarray(vals[idx], dtype=np.float64)  # [nwin, T, C]
        fin = np.isfinite(w).all(axis=(1, 2))
        nonfinite_windows += int((~fin).sum())
        if not fin.any():
            continue
        w = w[fin]
        starts_w = starts_w[fin]
        mean = w.mean(axis=1, keepdims=True)
        std = w.std(axis=1, ddof=0, keepdims=True)
        ok = np.isfinite(std[:, 0, :]).all(axis=1) & (
            std[:, 0, :] > 1e-12).all(axis=1)
        flatline_windows += int((~ok).sum())
        if not ok.any():
            continue
        w = w[ok]
        starts_w = starts_w[ok]
        mean = mean[ok]
        std = std[ok]
        sd_mean = std[:, 0, :].mean(axis=1)
        pre_std_by_class[y].append(sd_mean)
        z = (w - mean) / np.maximum(std, 1e-8)
        z_list.append(z)
        counts_by_activity[activity] = (
            counts_by_activity.get(activity, 0) + len(z))
        rec_name = rec[s]
        for k in range(len(z)):
            row_start = int(starts_w[k])
            meta.append({
                "subject_id": subject_id,
                "recording": str(rec_name),
                "activity": str(activity),
                "y": y,
                "window_start": row_start,
                "window_start_time_s": float(time_s[row_start]),
                "pre_z_std": float(sd_mean[k]),
            })

    X = (np.concatenate(z_list, axis=0) if z_list
         else np.zeros((0, T, len(h.CHANNELS)), dtype=np.float64))
    stats: dict[str, Any] = {
        "rows": int(n),
        "columns_exact_A1": True,
        "selected_activity_rows": int(valid.sum()),
        "other_activity_rows": int((~valid).sum()),
        "empty_activity_rows": int((act == "").sum()),
        "time_s_median_diff": float(np.median(dt)) if len(dt) else None,
        "time_gaps_over_0.1s": int((dt > h.GAP_THRESHOLD).sum()),
        "selected_runs": int(selected_runs),
        "remainder_rows_dropped": int(rem_rows),
        "windows_excluded_nonfinite": int(nonfinite_windows),
        "windows_excluded_flatline": int(flatline_windows),
        "windows_kept": int(len(X)),
        "windows_by_activity": dict(sorted(counts_by_activity.items())),
        "windows_by_class": {
            str(c): int(sum(1 for m in meta if m["y"] == c))
            for c in (0, 1)
        },
        "pre_z_std_by_class": {
            str(c): (
                {
                    "median": float(np.median(np.concatenate(
                        pre_std_by_class[c]))),
                    "p05": float(np.percentile(np.concatenate(
                        pre_std_by_class[c]), 5)),
                    "min": float(np.min(np.concatenate(
                        pre_std_by_class[c]))),
                }
                if pre_std_by_class[c] else None
            )
            for c in (0, 1)
        },
    }
    return meta, X, stats


def build_arm_pool(
    arm: str,
    cache_dir: str,
    allowed_ids: Iterable[str],
) -> dict[str, Any]:
    """Read every allowed subject file in an arm and pool eligible windows."""
    allowed = set(allowed_ids)
    subjects = sorted(h.ARMS[arm])
    if arm == "TEST" or any(s in h.TEST_SUBJECTS for s in subjects):
        raise h.TestGuardError(f"TEST arm/files are forbidden: {arm}")
    metas: list[dict[str, Any]] = []
    xs: list[np.ndarray] = []
    per_subject: dict[str, Any] = {}
    for subject_id in subjects:
        h.guard_subject(subject_id, allowed)
        table = h.load_allowed_parquet(
            subject_id, cache_dir=cache_dir, allowed_ids=allowed)
        m, X, st = build_subject_windows(
            subject_id, table, allowed_ids=allowed)
        metas.extend(m)
        if len(X):
            xs.append(X)
        per_subject[subject_id] = st
    X_all = (np.concatenate(xs, axis=0) if xs
             else np.zeros((0, T, len(h.CHANNELS)), dtype=np.float64))
    avail_by_class = {
        str(c): int(sum(1 for m in metas if m["y"] == c))
        for c in (0, 1)
    }
    avail_subjects_by_class = {
        str(c): sorted({
            m["subject_id"] for m in metas if m["y"] == c})
        for c in (0, 1)
    }
    stats = {
        "arm": arm,
        "subjects_read": subjects,
        "n_subjects_read": len(subjects),
        "windows_available_total": len(metas),
        "windows_available_by_class": avail_by_class,
        "subjects_with_windows_by_class": avail_subjects_by_class,
        "per_subject": per_subject,
        "exclusions": {
            "other_activity_rows": int(sum(
                st["other_activity_rows"] for st in per_subject.values())),
            "empty_activity_rows": int(sum(
                st["empty_activity_rows"] for st in per_subject.values())),
            "remainder_rows_dropped": int(sum(
                st["remainder_rows_dropped"]
                for st in per_subject.values())),
            "windows_excluded_nonfinite": int(sum(
                st["windows_excluded_nonfinite"]
                for st in per_subject.values())),
            "windows_excluded_flatline": int(sum(
                st["windows_excluded_flatline"]
                for st in per_subject.values())),
        },
    }
    return {"meta": metas, "X": X_all, "stats": stats}


def sample_arm(
    pool: dict[str, Any],
    cap_per_class: int,
    seed_base: int,
) -> dict[str, Any]:
    """Per-class sorted pool, RNG without replacement, re-sort, case_index."""
    meta = pool["meta"]
    X = pool["X"]
    chosen_meta: list[dict[str, Any]] = []
    chosen_X: list[np.ndarray] = []
    for c in (0, 1):
        idx_pool = sorted(
            [i for i, m in enumerate(meta) if int(m["y"]) == c],
            key=lambda i: (
                meta[i]["subject_id"], meta[i]["recording"],
                int(meta[i]["window_start"]),
            ),
        )
        if not idx_pool:
            continue
        k = min(int(cap_per_class), len(idx_pool))
        rng = np.random.default_rng(int(seed_base) + c)
        pick = np.sort(rng.choice(len(idx_pool), size=k, replace=False))
        for j in pick:
            i = idx_pool[int(j)]
            chosen_meta.append(dict(meta[i]))
            chosen_X.append(X[i])
    order = sorted(
        range(len(chosen_meta)),
        key=lambda i: (
            chosen_meta[i]["subject_id"], chosen_meta[i]["recording"],
            int(chosen_meta[i]["window_start"]),
        ),
    )
    chosen_meta = [chosen_meta[i] for i in order]
    chosen_X = [chosen_X[i] for i in order]
    for pos, m in enumerate(chosen_meta):
        m["case_index"] = pos
    X_sel = (np.asarray(chosen_X, dtype=np.float64).reshape(
        -1, T, len(h.CHANNELS)) if chosen_X
        else np.zeros((0, T, len(h.CHANNELS)), dtype=np.float64))
    ys = np.asarray([int(m["y"]) for m in chosen_meta], dtype=int)
    out = dict(pool)
    out.update({
        "meta": chosen_meta,
        "X": X_sel,
        "y": ys,
        "sampled_by_class": {
            str(c): int(np.sum(ys == c)) for c in (0, 1)
        },
        "n_sampled": int(len(chosen_meta)),
        "n_subjects_sampled": len({
            m["subject_id"] for m in chosen_meta}),
        "subjects_sampled": sorted({
            m["subject_id"] for m in chosen_meta}),
        "subjects_sampled_by_class": {
            str(c): sorted({
                m["subject_id"] for m in chosen_meta if m["y"] == c})
            for c in (0, 1)
        },
    })
    return out
