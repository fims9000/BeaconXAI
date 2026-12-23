"""Guarded UCI 287 (chest accelerometer) loader, split, and windowing.

HARD RULE (protocol 2026-12-26): TEST subjects are never opened/read before
SHA lock.  This module derives the subject split from zip *file names only*
(re-applying the protocol hash rule to actual stems), and every CSV read goes
through ``guard_subject_request`` which rejects TEST or unfrozen stems before
any zip member is opened.

Only the 12 TRAIN-fit/donor/val subject CSVs are read in the TRAIN-only
preflight.  TEST subject stems {11, 15, 14} (for the expected 1..15 stems) are
listed from the zip central directory (name/size) but their content is never
opened, hashed, or parsed here.
"""
from __future__ import annotations

import hashlib
import io
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ZIP_BASE_DIR = "Activity Recognition from Single Chest-Mounted Accelerometer"
README_MEMBER = f"{ZIP_BASE_DIR}/README"
SPLIT_SALT = "2026122701"
T = 104
C = 3
LABEL_MAP = {3: 0, 4: 1}  # 0=Standing, 1=Walking
E2_LABELS = {1, 2, 5, 6, 7}
EXPECTED_STEMS = {str(i) for i in range(1, 16)}
EXPECTED_SPLIT = {
    "fit": {"12", "4", "1", "10", "8", "2"},
    "donor": {"3", "9", "6", "5"},
    "val": {"7", "13"},
    "TEST": {"11", "15", "14"},
}
CAPS = {"fit": 800, "donor": 300, "val": 100, "TEST": 30}
CAP_SEED_BASE = {
    "fit": 2026122701,
    "donor": 2026122702,
    "val": 2026122703,
    "TEST": 2026122704,
}


class TestSubjectGuardError(RuntimeError):
    """Raised when a TEST/unfrozen subject is requested before protocol lock."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subject_sort_key(stem: str) -> tuple[int, str]:
    try:
        return (0, f"{int(stem):06d}")
    except (TypeError, ValueError):
        return (1, str(stem))


def deterministic_subject_split(stems: list[str] | set[str]) -> dict[str, Any]:
    """Label-blind protocol hash split on actual stems.

    Rank all stems by sha256("2026122701:"+stem) hex digest (ascending).
    Ranks 1-6 fit, 7-10 donor, 11-12 val, 13-15 TEST (0-based slices below).
    """
    stems_sorted = sorted({str(s) for s in stems})
    if not stems_sorted:
        raise ValueError("no stems supplied")
    ranked = sorted(
        stems_sorted,
        key=lambda s: hashlib.sha256(f"{SPLIT_SALT}:{s}".encode()).hexdigest(),
    )
    if len(ranked) < 13:
        raise ValueError(f"expected 15 participants, got {len(ranked)}")
    arms = {
        "fit": ranked[:6],
        "donor": ranked[6:10],
        "val": ranked[10:12],
        "TEST": ranked[12:],
    }
    seen: set[str] = set()
    for role in ("fit", "donor", "val", "TEST"):
        for s in arms[role]:
            if s in seen:
                raise ValueError(f"duplicate stem {s} in split")
            seen.add(s)
    return {
        "salt": SPLIT_SALT,
        "rule": "rank by sha256('2026122701:'+stem); 1-6 fit, 7-10 donor, 11-12 val, 13-15 TEST",
        "stems": ranked,
        "ranked": ranked,
        "arms": arms,
        "test_stems": list(arms["TEST"]),
    }


def list_zip_stems(zip_path: Path) -> dict[str, Any]:
    """List subject CSV stems from the zip central directory only (no reads)."""
    members: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith("/"):
                continue
            if not name.startswith(ZIP_BASE_DIR + "/"):
                continue
            rel = name[len(ZIP_BASE_DIR) + 1:]
            if rel == "README":
                continue
            if not rel.endswith(".csv"):
                continue
            stem = rel[:-4]
            if rel != f"{stem}.csv":
                continue
            members[stem] = {
                "member": name,
                "bytes": int(info.file_size),
                "compress_size": int(info.compress_size),
            }
    return {
        "zip_path": str(zip_path),
        "zip_sha256": sha256_file(zip_path),
        "subject_members": members,
        "stems": sorted(members, key=subject_sort_key),
    }


def guard_subject_request(
    stem: str,
    allowed_stems: set[str] | list[str] | tuple[str, ...],
    *,
    mode: str = "TRAIN_VALIDATION",
    test_stems: set[str] | list[str] | tuple[str, ...] | None = None,
) -> None:
    """Reject TEST/unfrozen subject access before any I/O."""
    stem = str(stem)
    if mode != "TRAIN_VALIDATION":
        raise TestSubjectGuardError(
            f"only TRAIN_VALIDATION access is permitted before SHA lock (mode={mode!r})"
        )
    test_set = set(map(str, test_stems)) if test_stems is not None else set(EXPECTED_SPLIT["TEST"])
    if stem in test_set:
        raise TestSubjectGuardError(f"refusing TEST subject stem {stem!r} before SHA lock")
    if stem not in set(map(str, allowed_stems)):
        raise TestSubjectGuardError(f"refusing unfrozen subject stem {stem!r}")
    if "/" in stem or "\\" in stem or ".." in stem:
        raise TestSubjectGuardError(f"refusing unsafe subject stem {stem!r}")


def guard_member_name(member: str, stem: str) -> None:
    expected = f"{ZIP_BASE_DIR}/{stem}.csv"
    if member != expected or ".." in member or member.startswith("/"):
        raise TestSubjectGuardError(f"unexpected zip member {member!r} for stem {stem!r}")


def read_member_guarded(
    zf: zipfile.ZipFile,
    member: str,
    stem: str,
    allowed_stems: set[str] | list[str] | tuple[str, ...],
    *,
    test_stems: set[str] | list[str] | tuple[str, ...] | None = None,
) -> bytes:
    """Guard first, then read exactly one allowed subject CSV member."""
    guard_subject_request(stem, allowed_stems, mode="TRAIN_VALIDATION",
                          test_stems=test_stems)
    guard_member_name(member, stem)
    return zf.read(member)


def zscore_window(xw: np.ndarray) -> np.ndarray | None:
    """Per-channel z-score: (x-mean_c)/max(std_c,1e-8), population std.

    Returns None when all channels are degenerate (std <= 1e-12).
    """
    arr = np.asarray(xw, dtype=np.float64)
    if arr.shape != (T, C):
        raise ValueError(f"expected window {(T, C)}, got {arr.shape}")
    if not np.isfinite(arr).all():
        return None
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0)  # population std (ddof=0)
    if bool(np.all(sd <= 1e-12)):
        return None
    return (arr - mu) / np.maximum(sd, 1e-8)


def window_subject_csv(
    data: bytes,
    stem: str,
    *,
    t_len: int = T,
) -> dict[str, Any]:
    """Parse one subject CSV and build non-overlapping T=104 same-label windows."""
    arr = np.loadtxt(io.BytesIO(data), delimiter=",", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"subject {stem}: expected 5 columns, got {arr.shape}")
    n_rows = int(arr.shape[0])
    seq = arr[:, 0]
    xyz = arr[:, 1:4]
    labels_raw = arr[:, 4]
    finite_rows = np.isfinite(xyz).all(axis=1) & np.isfinite(labels_raw) & np.isfinite(seq)
    e1_nonfinite = int((~finite_rows).sum())
    labels_int = np.rint(labels_raw).astype(np.int64)
    code = np.where(finite_rows, labels_int, -2)
    change = np.empty(len(code), dtype=bool)
    if len(code):
        change[0] = True
        change[1:] = code[1:] != code[:-1]
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], len(code)]
    else:
        starts = np.array([], dtype=int)
        ends = np.array([], dtype=int)

    windows: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    label_sample_counts: dict[str, int] = {}
    exclusions = {
        "E1_nonfinite_rows": e1_nonfinite,
        "E1_label_not_in_3_4_rows": 0,
        "E2_labels_1_2_5_6_7_rows": 0,
        "E1_runs_shorter_than_T": 0,
        "E1_degenerate_windows": 0,
        "remainder_samples_dropped": 0,
    }
    n_runs_valid_label = 0
    window_index = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        lab = int(code[s])
        run_len = int(e - s)
        if lab == -2:
            continue
        label_sample_counts[str(lab)] = label_sample_counts.get(str(lab), 0) + run_len
        if lab in LABEL_MAP:
            n_runs_valid_label += 1
            n_win = run_len // t_len
            exclusions["remainder_samples_dropped"] += run_len - n_win * t_len
            if run_len < t_len:
                exclusions["E1_runs_shorter_than_T"] += 1
                continue
            for k in range(n_win):
                a = s + k * t_len
                b = a + t_len
                z = zscore_window(xyz[a:b])
                if z is None:
                    exclusions["E1_degenerate_windows"] += 1
                    continue
                y = int(LABEL_MAP[lab])
                windows.append(z)
                records.append({
                    "subject": str(stem),
                    "window_index": int(window_index),
                    "run_start_row": int(s),
                    "window_in_run": int(k),
                    "y": y,
                    "label_raw": int(lab),
                })
                window_index += 1
        elif lab in E2_LABELS:
            exclusions["E2_labels_1_2_5_6_7_rows"] += run_len
        else:
            exclusions["E1_label_not_in_3_4_rows"] += run_len

    X = (np.asarray(windows, dtype=np.float64)
         if windows else np.zeros((0, t_len, C), dtype=np.float64))
    y = np.asarray([r["y"] for r in records], dtype=int)
    return {
        "subject": str(stem),
        "n_rows": n_rows,
        "label_sample_counts": dict(sorted(label_sample_counts.items())),
        "n_runs_valid_label": int(n_runs_valid_label),
        "X": X,
        "y": y,
        "records": records,
        "exclusions": exclusions,
    }


def sample_cap(
    records: list[dict[str, Any]],
    cap_per_class: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Deterministic per-class cap, sorted by (subject, window_index)."""
    chosen: list[dict[str, Any]] = []
    for c in (0, 1):
        pool = sorted(
            [r for r in records if int(r["y"]) == c],
            key=lambda r: (subject_sort_key(str(r["subject"])), int(r["window_index"])),
        )
        if not pool:
            continue
        k = min(int(cap_per_class), len(pool))
        rng = np.random.default_rng(int(seed_base) + int(c))
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        chosen.extend(pool[int(i)] for i in idx)
    chosen.sort(key=lambda r: (subject_sort_key(str(r["subject"])), int(r["window_index"])))
    return chosen


def assemble_arm_arrays(
    subject_results: dict[str, dict[str, Any]],
    arm_records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Gather [N,T,C] windows for frozen arm records (preserving order)."""
    xs = []
    ys = []
    for r in arm_records:
        stem = str(r["subject"])
        res = subject_results[stem]
        # records are aligned with X rows by construction; find via index map
        row = res["_record_pos"][(stem, int(r["window_index"]))]
        xs.append(res["X"][row])
        ys.append(int(r["y"]))
        if int(r["y"]) != int(res["y"][row]):
            raise RuntimeError("label mismatch when assembling arm")
    X = (np.asarray(xs, dtype=np.float64)
         if xs else np.zeros((0, T, C), dtype=np.float64))
    y = np.asarray(ys, dtype=int)
    return X, y


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
