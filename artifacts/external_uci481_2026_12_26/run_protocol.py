#!/usr/bin/env python3
"""TRAIN-only preflight for UCI 481 EMG Data for Gestures (rest vs fist).

Implements artifacts/external_uci481_protocol_2026_12_26/PROTOCOL_DRAFT.md
preflight steps 1-9 (TRAIN-only). HARD RULE: TEST subjects
{04,10,11,26,30,33} are never opened/decompressed/parsed before protocol
lock + human sign-off + one-shot burn. Only central-directory names (metadata)
and fit/donor/val members + README.txt are readable here. There is NO test
mode in this file.

Writes only inside artifacts/external_uci481_2026_12_26/ (plus zip/metadata
cache in /tmp/opencode/uci481/). No edits to frozen/, .research/, or
beaconxai/explainer.py; no aeon; no commit.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    M_DONORS,
    K_THRESHOLD,
    PooledTransportExplainer,
)

ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/481/"
    "emg+data+for+gestures.zip"
)
EXPECTED_ZIP_SHA256 = (
    "e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee"
)
ZIP_BYTES_EXPECTED = 17699840
CACHE = Path("/tmp/opencode/uci481")
ZIP_PATH = CACHE / "uci481.zip"
METADATA_PATH = CACHE / "metadata_api.json"
PAGE_PATH = CACHE / "page.html"
EXPECTED_DOI = "10.24432/C5ZP5C"
WRAPPER_SHA_EXPECTED = (
    "adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61"
)
PROTOCOL_DIR = HERE.parent / "external_uci481_protocol_2026_12_26"
MANIFEST_PATH = PROTOCOL_DIR / "subject_split_manifest.json"
ARCHIVE_ROOT = "EMG_data_for_gestures-master/"
README_MEMBER = ARCHIVE_ROOT + "README.txt"
MEMBER_RE = re.compile(
    r"^EMG_data_for_gestures-master/(0[1-9]|[12][0-9]|3[0-6])/"
    r"([12])_raw_data_.*\.txt$"
)
SUBJECT_DIR_RE = re.compile(
    r"^EMG_data_for_gestures-master/(0[1-9]|[12][0-9]|3[0-6])/$"
)

ALL_SUBJECTS = [f"{i:02d}" for i in range(1, 37)]
TEST_SUBJECTS = {"04", "10", "11", "26", "30", "33"}
SPLIT_SALT = "2026122602"
EXPECTED_ARMS = {
    "fit": ["02", "03", "07", "08", "12", "13", "14", "15", "18", "19",
            "25", "27", "28", "29", "31", "34", "35", "36"],
    "donor": ["05", "09", "21", "22", "24", "32"],
    "val": ["01", "06", "16", "17", "20", "23"],
    "TEST": ["04", "10", "11", "26", "30", "33"],
}

T = 80
# Amendment 1 (pre-freeze, TRAIN-only): observed median dt = 1.0 ms
# (~1000 Hz) in all 60 fit/donor/val files, not ~200 Hz.
FS_RAW_EXPECTED = 1000
FS_RAW = 1000
RAW_GRID_MS = 1.0
DOWN = 10
CAPS = {"fit": 108, "donor": 36, "val": 36, "TEST": 36}
# PROTOCOL_DRAFT §1.4 says rng=default_rng(seed_arm + g) but does not print
# numeric seed_arm values; the sequence 2026122602 (split salt), 2026122607
# (case), 2026122608 (random policy), 2026122609 (perm), 2026122610
# (bootstrap) leaves 2026122603..06 for fit/donor/val/TEST. Recorded in
# config.json as an explicit assumption; not exercised on this STOP run.
SEEDS = {
    "fit": 2026122603,
    "donor": 2026122604,
    "val": 2026122605,
    "TEST": 2026122606,
}
CASE_SEED_BASE = 2026122607
RANDOM_POLICY_SEED = 2026122608
PERM_SEED = 2026122609
BOOTSTRAP_SEED = 2026122610
MODEL_SEED = 20261219

# Frozen standard T=80 card config (protocol F4).
CONFIG_KW = dict(
    lengths=(4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24),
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

# Coordinator-brief gate thresholds (used for the requested PASS/FAIL).
GATE_BRIEF = {"G1_acc": 0.75, "G2_l3": 0.35, "G3_transport": 0.50,
              "G4_spec": 0.85, "G5_issued_frac": 0.50, "G5_issued_min": 20}
# PROTOCOL_DRAFT.md §3 gate thresholds (stricter G3/G4).
GATE_PROTOCOL = {"G1_acc": 0.75, "G2_l3": 0.35, "G3_transport": 0.65,
                 "G4_spec": 0.80, "G5_issued_frac": 0.50, "G5_issued_min": 20}

FS_GUARD_MEDIAN_RANGE = (0.9, 1.1)
FS_GUARD_FRAC_WITHIN = 0.95
FS_GUARD_TOL_MS = 1.0


class TestSubjectGuardError(RuntimeError):
    """Raised on any attempted pre-lock access to a TEST subject member."""


class PreflightStop(RuntimeError):
    """Blocking preflight check failure (STOP, TEST unread, no re-split)."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Download / metadata / central-directory listing / guarded loader
# --------------------------------------------------------------------------
def ensure_zip(cache: Path = CACHE) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    zp = cache / "uci481.zip"
    if not zp.exists() or zp.stat().st_size == 0:
        with urllib.request.urlopen(ZIP_URL, timeout=180) as resp:
            data = resp.read()
        if not data:
            raise PreflightStop("empty zip download")
        tmp = zp.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(zp)
    return zp


def verify_zip_sha(zip_path: Path, expected: str = EXPECTED_ZIP_SHA256) -> str:
    sha = _sha256_file(zip_path)
    if sha != expected:
        raise PreflightStop(
            f"zip SHA mismatch: {sha} != expected {expected} "
            "(no silent URL switch; record blocker)"
        )
    if zip_path.stat().st_size != ZIP_BYTES_EXPECTED:
        raise PreflightStop(
            f"zip size mismatch: {zip_path.stat().st_size} != "
            f"{ZIP_BYTES_EXPECTED}"
        )
    return sha


def load_metadata() -> dict[str, Any]:
    """Read cached UCI API metadata + page license evidence (no signals)."""
    meta: dict[str, Any] = {"api_metadata_present": False,
                            "page_present": False}
    if METADATA_PATH.exists():
        d = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        data = d.get("data", d)
        meta.update({
            "api_metadata_present": True,
            "uci_id": data.get("uci_id"),
            "name": data.get("name"),
            "doi": data.get("dataset_doi"),
            "license_api": data.get("license"),
            "creators": data.get("creators"),
            "year_created": data.get("year_of_dataset_creation"),
            "last_updated": data.get("last_updated"),
            "num_instances": data.get("num_instances"),
            "num_features": data.get("num_features"),
            "repository_url": data.get("repository_url"),
        })
        if data.get("dataset_doi") != EXPECTED_DOI:
            raise PreflightStop(
                f"metadata DOI mismatch: {data.get('dataset_doi')}"
            )
    else:
        raise PreflightStop("cached UCI API metadata missing")
    if PAGE_PATH.exists():
        h = PAGE_PATH.read_text(encoding="utf-8", errors="replace")
        meta.update({
            "page_present": True,
            "page_license_cc_by_4_0": bool(
                "CC BY 4.0" in h
                and "creativecommons.org/licenses/by/4.0" in h
            ),
            "page_doi_present": EXPECTED_DOI in h,
        })
    return meta


def list_zip_member_names(zip_path: Path) -> list[str]:
    """Central-directory names only; no member content is read."""
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(zf.namelist())


def guard_member(name: str, allowed: set[str]) -> None:
    """Hard TEST guard: must fire before any zip member read."""
    m = MEMBER_RE.match(name)
    if m and m.group(1) in TEST_SUBJECTS:
        raise TestSubjectGuardError(
            f"pre-lock access to TEST member forbidden: {name}"
        )
    if name in allowed:
        return
    raise TestSubjectGuardError(f"member not in allowed arms: {name}")


def read_member_bytes(zip_path: Path, name: str, allowed: set[str]) -> bytes:
    """Read one allowed member; guard runs before opening the zip."""
    guard_member(name, allowed)
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(name)


def scan_zip_structure(names: list[str]) -> dict[str, Any]:
    """Verify exact member layout (metadata only, no content read)."""
    files = [n for n in names if not n.endswith("/")]
    dirs = [n for n in names if n.endswith("/")]
    ignored = [n for n in files if "__MACOSX" in n or n.endswith(".DS_Store")]
    files_eff = [n for n in files if n not in ignored]
    expected_files = {README_MEMBER}
    by_subject: dict[str, list[str]] = {s: [] for s in ALL_SUBJECTS}
    unexpected_files = []
    for n in files_eff:
        if n == README_MEMBER:
            continue
        m = MEMBER_RE.match(n)
        if not m:
            unexpected_files.append(n)
            continue
        by_subject[m.group(1)].append(n)
        expected_files.add(n)
    subject_file_errors = {}
    for s in ALL_SUBJECTS:
        ms = sorted(by_subject[s])
        preds = sorted(Path(x).name.split("_")[0] for x in ms)
        if len(ms) != 2 or preds != ["1", "2"]:
            subject_file_errors[s] = ms
    expected_dirs = [ARCHIVE_ROOT] + [
        f"{ARCHIVE_ROOT}{s}/" for s in ALL_SUBJECTS
    ]
    unexpected_dirs = sorted(set(dirs) - set(expected_dirs))
    missing_dirs = sorted(set(expected_dirs) - set(dirs))
    missing_files = sorted(expected_files - set(files_eff))
    ok = (
        not unexpected_files
        and not subject_file_errors
        and not unexpected_dirs
        and not missing_dirs
        and not missing_files
        and README_MEMBER in files_eff
    )
    return {
        "n_members_total": len(names),
        "n_file_members": len(files_eff),
        "n_dir_entries": len(dirs),
        "ignored_macos_or_ds_store": ignored,
        "unexpected_files": unexpected_files,
        "unexpected_dirs": unexpected_dirs,
        "missing_dirs": missing_dirs,
        "missing_files": missing_files,
        "subject_file_errors": subject_file_errors,
        "subjects_present": sorted(by_subject.keys()),
        "files_per_subject": {s: sorted(Path(x).name for x in by_subject[s])
                              for s in ALL_SUBJECTS},
        "test_subject_files_listed_by_name_only": {
            s: sorted(Path(x).name for x in by_subject[s])
            for s in sorted(TEST_SUBJECTS)
        },
        "ok": bool(ok),
    }


def compute_hash_split() -> dict[str, Any]:
    """Recompute protocol §1.5 label-blind hash split from IDs only."""
    scored = []
    for s in ALL_SUBJECTS:
        h = hashlib.sha256(f"{SPLIT_SALT}|{s}".encode()).hexdigest()
        scored.append((h, s))
    scored.sort(key=lambda t: (t[0], t[1]))
    arms = {
        "fit": sorted(s for _, s in scored[0:18]),
        "donor": sorted(s for _, s in scored[18:24]),
        "val": sorted(s for _, s in scored[24:30]),
        "TEST": sorted(s for _, s in scored[30:36]),
    }
    hashes = {s: h for h, s in scored}
    return {"arms": arms, "hashes": hashes}


def verify_split() -> dict[str, Any]:
    split = compute_hash_split()
    for arm, expected in EXPECTED_ARMS.items():
        if sorted(split["arms"][arm]) != sorted(expected):
            raise PreflightStop(
                f"hash split differs from protocol table in arm {arm}: "
                f"{split['arms'][arm]} vs {expected}"
            )
    sets = {a: set(split["arms"][a]) for a in EXPECTED_ARMS}
    for i, a in enumerate(EXPECTED_ARMS):
        for b in list(EXPECTED_ARMS)[i + 1:]:
            if sets[a] & sets[b]:
                raise PreflightStop(f"split arms overlap: {a}/{b}")
    if set().union(*sets.values()) != set(ALL_SUBJECTS):
        raise PreflightStop("split union != 36 subjects")
    if sets["TEST"] != TEST_SUBJECTS:
        raise PreflightStop("TEST subject set mismatch")
    manifest_match = None
    if MANIFEST_PATH.exists():
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        man_arms = {a: sorted(man["arms"][a]) for a in EXPECTED_ARMS}
        manifest_match = all(
            man_arms[a] == sorted(split["arms"][a]) for a in EXPECTED_ARMS
        )
        if not manifest_match:
            raise PreflightStop("split differs from subject_split_manifest")
    return {
        "salt": SPLIT_SALT,
        "rule": "sha256(f'{salt}|{subject_id}') hex ascending; "
                "ranks 0-17 fit, 18-23 donor, 24-29 val, 30-35 TEST",
        "arms": split["arms"],
        "hashes": split["hashes"],
        "manifest_match": manifest_match,
        "disjoint": True,
        "union_36": True,
    }


# --------------------------------------------------------------------------
# Strict parser + sampling guard (fit/donor/val members only)
# --------------------------------------------------------------------------
def _runs_of(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Maximal constant runs (label, start, end_exclusive)."""
    n = len(labels)
    if n == 0:
        return []
    change = np.flatnonzero(np.diff(labels) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    return [(int(labels[a]), int(a), int(b)) for a, b in zip(starts, ends)]


def parse_member_bytes(raw: bytes, name: str,
                       return_array: bool = False):
    """Strict parser with pre-freeze Amendment 3.

    Lines that are not exactly 10 numeric columns are dropped and counted
    (disclosed), not treated as a hard STOP. Remaining hard violations
    (non-finite channels, non-integer/out-of-range class, non-monotonic time)
    still STOP. Applied identically at TEST.
    """
    violations: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        violations.append({"file_line": None, "kind": "utf8_decode_error"})
    lines = text.splitlines()
    header_present = False
    start = 0
    header_fields = None
    if lines:
        first = lines[0].strip()
        if first:
            tok0 = first.split()
            ok_numeric = True
            for tok in tok0:
                try:
                    float(tok)
                except ValueError:
                    ok_numeric = False
                    break
            if not ok_numeric:
                header_present = True
                header_fields = len(tok0)
                start = 1
    rows: list[list[float]] = []
    missing_rows = 0
    nonnumeric_rows = 0
    for j in range(start, len(lines)):
        ln = lines[j]
        if ln.strip() == "":
            if j >= len(lines) - 1:
                continue
            dropped.append({
                "file_line": j + 1, "kind": "blank_row", "n_cols": 0,
            })
            missing_rows += 1
            continue
        parts = ln.strip().split()
        if len(parts) != 10:
            dropped.append({
                "file_line": j + 1, "kind": "wrong_column_count",
                "n_cols": len(parts), "preview": ln.strip()[:120],
            })
            if len(parts) < 10:
                missing_rows += 1
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            dropped.append({
                "file_line": j + 1, "kind": "non_numeric_token",
                "n_cols": len(parts), "preview": ln.strip()[:120],
            })
            nonnumeric_rows += 1
            continue
        rows.append(vals)
    arr = (np.asarray(rows, dtype=np.float64)
           if rows else np.zeros((0, 10), dtype=np.float64))

    time_monotonic = True
    nonfinite_rows = 0
    class_bad_rows = 0
    if len(arr):
        dt_all = np.diff(arr[:, 0])
        time_monotonic = bool(np.all(dt_all >= 0))
        nonfinite_rows = int(np.sum(~np.isfinite(arr[:, 1:9]).all(axis=1)))
        cls = arr[:, 9]
        class_bad = (
            (~np.isfinite(cls))
            | (np.abs(cls - np.round(cls)) > 1e-9)
            | (cls < 0) | (cls > 7)
        )
        class_bad_rows = int(np.sum(class_bad))
    if not time_monotonic:
        violations.append({"file_line": None, "kind": "time_non_monotonic"})
    if nonfinite_rows:
        violations.append({"file_line": None, "kind": "nonfinite_channels",
                           "n_rows": nonfinite_rows})
    if class_bad_rows:
        violations.append({"file_line": None, "kind": "class_out_of_range",
                           "n_rows": class_bad_rows})

    diag: dict[str, Any] = {
        "member": name,
        "sha256": _sha256_bytes(raw),
        "header_present": header_present,
        "header_fields": header_fields,
        "n_rows_valid": int(len(arr)),
        "n_rows_total_lines": int(len(lines) - start),
        "dropped_rows": dropped,
        "n_dropped_rows": len(dropped),
        "parse_violations": violations,
        "n_parse_violations": len(violations),
        "missing_rows": int(missing_rows),
        "nonnumeric_rows": int(nonnumeric_rows),
        "nonfinite_rows": int(nonfinite_rows),
        "class_bad_rows": int(class_bad_rows),
        "time_monotonic": time_monotonic,
    }
    if len(arr):
        t = arr[:, 0]
        dt = np.diff(t)
        u, c = np.unique(dt, return_counts=True)
        med = float(np.median(dt)) if len(dt) else None
        frac = (float(np.mean(np.abs(dt - med) <= FS_GUARD_TOL_MS))
                if len(dt) else None)
        cls_vals, cls_counts = np.unique(
            arr[:, 9].astype(int), return_counts=True
        )
        ch = arr[:, 1:9]
        diag.update({
            "n_rows_parsed": int(len(arr)),
            "time_min_ms": float(t[0]),
            "time_max_ms": float(t[-1]),
            "time_span_ms": float(t[-1] - t[0]),
            "dt_median_ms": med,
            "dt_min_ms": float(dt.min()) if len(dt) else None,
            "dt_max_ms": float(dt.max()) if len(dt) else None,
            "dt_frac_within_1ms_of_median": frac,
            "dt_unique_first10": {
                str(float(a)): int(b) for a, b in list(zip(u, c))[:10]
            },
            "observed_fs_hz_from_median_dt": (
                float(1000.0 / med) if med else None
            ),
            "class_counts": {
                str(int(k)): int(v) for k, v in zip(cls_vals, cls_counts)
            },
            "channel_min": [float(v) for v in ch.min(axis=0)],
            "channel_max": [float(v) for v in ch.max(axis=0)],
            "channel_median": [float(v) for v in np.median(ch, axis=0)],
        })
        # Diagnostic raw-label run stats for classes 1 (rest) and 2 (fist).
        run_stats: dict[str, Any] = {}
        if len(violations) == 0:
            labels = arr[:, 9].astype(int)
            for g in (1, 2):
                runs = [(a, b) for gg, a, b in _runs_of(labels) if gg == g]
                lens = [b - a for a, b in runs]
                durs = [float(t[b - 1] - t[a]) for a, b in runs]
                run_stats[str(g)] = {
                    "n_runs": len(runs),
                    "lengths_samples": lens,
                    "durations_ms": durs,
                    "total_samples": int(sum(lens)),
                }
        diag["raw_run_stats_classes_1_2"] = run_stats
    else:
        diag["raw_run_stats_classes_1_2"] = {}
    if len(arr) > 0:
        med = diag.get("dt_median_ms")
        frac = diag.get("dt_frac_within_1ms_of_median")
        diag["fs_guard_pass"] = bool(
            med is not None and frac is not None
            and FS_GUARD_MEDIAN_RANGE[0] <= med <= FS_GUARD_MEDIAN_RANGE[1]
            and frac >= FS_GUARD_FRAC_WITHIN
        )
    else:
        diag["fs_guard_pass"] = False
    diag["parse_guard_pass"] = len(violations) == 0
    if return_array:
        return diag, arr
    return diag


# --------------------------------------------------------------------------
# Signal/labels/windows (§1.4) — used only if structural guards pass
# --------------------------------------------------------------------------
def derive_univariate(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-file per-channel median centering -> mean |x| over 8 channels."""
    X = arr[:, 1:9]
    b = np.median(X, axis=0)
    u = np.mean(np.abs(X - b[None, :]), axis=1)
    return u, arr[:, 9].astype(int)


def resample_to_100hz(u: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """Amendment 1: uniform 1000 Hz grid (t0+1ms*k) -> resample_poly(1,10)=100Hz."""
    t0 = float(t_ms[0])
    span = float(t_ms[-1] - t0)
    n1000 = int(math.floor(span / RAW_GRID_MS)) + 1
    grid1000 = t0 + RAW_GRID_MS * np.arange(n1000)
    u1000 = np.interp(grid1000, t_ms, u)
    return np.asarray(resample_poly(u1000, up=1, down=DOWN),
                      dtype=np.float64)


def labels_at_100hz(cls: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    t0 = float(t_ms[0])
    span = float(t_ms[-1] - t0)
    n100 = int(math.floor(span / 10.0)) + 1
    grid100 = t0 + 10.0 * np.arange(n100)
    idx = np.searchsorted(t_ms, grid100, side="right") - 1
    idx = np.clip(idx, 0, len(cls) - 1)
    return cls[idx].astype(int)


def zscore_window(u: np.ndarray) -> np.ndarray:
    mean = float(np.mean(u))
    std = float(np.std(u))  # population std
    return (u - mean) / max(std, 1e-8)


def build_file_windows(
    subject: str, series: int, arr: np.ndarray, t_ms: np.ndarray
) -> tuple[list[dict], dict]:
    """Windows fully inside maximal class-1/class-2 runs (protocol §1.4)."""
    u, cls = derive_univariate(arr)
    u100 = resample_to_100hz(u, t_ms)
    l100 = labels_at_100hz(cls, t_ms)
    n = min(len(u100), len(l100))
    u100, l100 = u100[:n], l100[:n]
    rows: list[dict] = []
    exclusions = {"nonfinite": 0, "flatline": 0}
    run_hist = {"1": [], "2": []}
    for g, a, b in _runs_of(l100):
        if g not in (1, 2):
            continue
        L = b - a
        run_hist[str(g)].append(int(L))
        if L < T:
            continue
        nwin = L // T
        for w in range(nwin):
            s = a + T * w
            v = u100[s:s + T]
            if v.shape != (T,):
                raise PreflightStop("bad T=80 window shape")
            if not np.isfinite(v).all():
                exclusions["nonfinite"] += 1
                continue
            if float(np.std(v)) <= 1e-12:
                exclusions["flatline"] += 1
                continue
            rows.append({
                "subject": subject,
                "series": int(series),
                "run_start": int(a),
                "run_length": int(L),
                "window_start": int(s),
                "label_g": int(g),
                "y": 0 if g == 1 else 1,
                "x": zscore_window(v),
            })
    return rows, {"exclusions": exclusions,
                  "run_lengths_100hz_by_class": run_hist,
                  "n_windows": len(rows)}


def sample_arm(rows: list[dict], arm: str):
    """Per-class sample without replacement (seed_arm+g), then canonical sort."""
    cap = CAPS[arm]
    selected: list[dict] = []
    per_class: dict[int, dict[str, int]] = {}
    for g in (1, 2):
        cand = [r for r in rows if r["label_g"] == g]
        cand.sort(key=lambda r: (
            r["subject"], r["series"], r["run_start"], r["window_start"]
        ))
        k = min(cap, len(cand))
        per_class[g] = {"available": len(cand), "sampled": k}
        if k == 0:
            continue
        rng = np.random.default_rng(SEEDS[arm] + g)
        idx = rng.choice(len(cand), size=k, replace=False)
        chosen = [cand[int(i)] for i in idx]
        selected.extend(chosen)
    selected.sort(key=lambda r: (
        r["y"], r["subject"], r["series"], r["run_start"], r["window_start"]
    ))
    for ci, r in enumerate(selected):
        r["case_index"] = ci
    if selected:
        X = np.stack([r["x"] for r in selected]).astype(np.float64)[:, :, None]
    else:
        X = np.zeros((0, T, 1), dtype=np.float64)
    y = np.asarray([r["y"] for r in selected], dtype=int)
    meta = [{k: v for k, v in r.items() if k != "x"} for r in selected]
    return meta, X, y, per_class


# --------------------------------------------------------------------------
# Model (extra_trees_current12)
# --------------------------------------------------------------------------
class FeatureExtraTrees:
    """extra_trees_current12: ET(300, seed=20261219) on 12 window features."""

    def __init__(self, n_estimators: int = 300, seed: int = MODEL_SEED):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        )
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "FeatureExtraTrees":
        X = time_series_window_features(windows, n_fft_bands=4)
        if X.shape[1] != 12:
            raise RuntimeError(f"expected 12 features, got {X.shape[1]}")
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def make_logreg_flat():
    return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")


# --------------------------------------------------------------------------
# Fixed gate-blind selective policy (no fit, unissued = -inf)
# --------------------------------------------------------------------------
def policy_scores(cards: list[dict]) -> list[float]:
    return [
        float(c["margin_top1_top2_before"]) if c["issued"] else -math.inf
        for c in cards
    ]


def select_top_k(cards: list[dict], k: int) -> list[int]:
    scores = policy_scores(cards)
    order = sorted(
        range(len(cards)),
        key=lambda i: (-scores[i], int(cards[i]["case_index"])),
    )
    return order[:k]


def evaluate_policy(cards: list[dict], k: int | None = None) -> dict[str, Any]:
    n = len(cards)
    if k is None:
        k = int(math.ceil(0.25 * n))
    sel = select_top_k(cards, k)
    n_issued_sel = sum(1 for i in sel if cards[i]["issued"])
    n_l3_sel = sum(1 for i in sel if cards[i]["L3plus_pool"])
    coverage = n_issued_sel / n if n else 0.0
    precision = n_l3_sel / k if k else 0.0
    return {
        "k": int(k),
        "selected_indices": [int(cards[i]["case_index"]) for i in sel],
        "n_selected_issued": int(n_issued_sel),
        "n_selected_L3plus_pool": int(n_l3_sel),
        "coverage": float(coverage),
        "precision": float(precision),
        "criterion2_pass": bool(coverage >= 0.25 and precision >= 0.80),
    }


def random_topk_control(cards: list[dict], k: int, n_draws: int = 10000,
                        seed: int = RANDOM_POLICY_SEED) -> dict[str, Any]:
    n = len(cards)
    l3 = np.asarray([1 if c["L3plus_pool"] else 0 for c in cards], dtype=int)
    rng = np.random.default_rng(seed)
    prec = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        sel = rng.choice(n, size=k, replace=False)
        prec[i] = l3[sel].mean() if k else 0.0
    return {
        "n_draws": n_draws,
        "mean_precision": float(prec.mean()),
        "p95_precision": float(np.quantile(prec, 0.95)),
        "max_precision": float(prec.max()),
    }


# --------------------------------------------------------------------------
# Cards on val (only reached if preflight structural guards pass)
# --------------------------------------------------------------------------
def run_cards(model, donor_X, donor_y, donor_records, cases_X, cases_meta):
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for ci, rec in enumerate(cases_meta):
        x = cases_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED_BASE + ci))
        ex = PooledTransportExplainer(
            model, donor_X, donor_y,
            donor_records=donor_records, config=cfg,
        )
        card = ex.explain(x, target=target, source_id=ci)
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv),
            None,
        )
        issued = bool(cd.get("issued"))
        if issued and cand is None:
            raise RuntimeError(
                f"case {ci}: issued card without selected candidate"
            )
        cand = cand or {}
        tp = bool(cand.get("transport_pass", False))
        spec = bool(gates.get("specificity_calibrated", False))
        l3 = bool(issued and tp and spec)
        l4 = bool(issued and cand.get("strong_except_delay", False))
        l5 = bool(issued and cand.get("strong_with_delay", False))
        pooled_recs = cand.get("pooled_heldout_donor_records") or []
        results.append({
            "case_index": int(ci),
            "subject": rec["subject"],
            "series": int(rec["series"]),
            "run_start": int(rec["run_start"]),
            "window_start": int(rec["window_start"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "issued": issued,
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "minimal": bool(cand.get("minimal", False)),
            "seam_pass": bool(cand.get("seam_pass", False)),
            "noise_stable": bool(cand.get("noise_stable", False)),
            "delay_pass_unchanged": bool(gates.get("delay_pass_unchanged", False)),
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_m": cand.get("pooled_transport_m"),
            "pooled_k": cand.get("pooled_transport_k"),
            "pooled_records": pooled_recs,
            "n_distinct_pooled_records": int(len(set(pooled_recs))),
            "interval_len": int(sum(int(b) - int(a) for a, b in sel_iv)),
            "intervals": sel_iv,
            "margin_top1_top2_before": margin,
            "probabilities_before": [float(v) for v in probs],
            "failure_reason": str(cd.get("failure_reason")),
            "verification_level": int(cd.get("verification_level", 0)),
            "gates": gates,
        })
    return results, round(time.time() - t0, 2)


# --------------------------------------------------------------------------
# Preflight main
# --------------------------------------------------------------------------
def _base_config() -> dict[str, Any]:
    return {
        "T": T, "C": 1,
        "fs_raw_expected": FS_RAW_EXPECTED, "fs_raw": FS_RAW,
        "raw_grid_ms": RAW_GRID_MS,
        "downsample": DOWN, "fs_target": 100,
        "resample": "Amendment 1: linear interp to uniform 1000Hz grid "
                    "(t0+1ms*k) then resample_poly(up=1, down=10) -> 100Hz "
                    "(anti-aliased, Nyquist 50Hz)",
        "fs_guard": {
            "median_dt_ms_range": list(FS_GUARD_MEDIAN_RANGE),
            "frac_within_1ms_ge": FS_GUARD_FRAC_WITHIN,
        },
        "derivation": "per-file per-channel median b_c over all rows; "
                      "u_i = mean_c |X_ic - b_c| (8 channels); label-blind",
        "labels": "forward fill: l_k = class of last raw sample with "
                  "t_i <= t0 + 10ms*k",
        "windows": "Amendment 2: maximal label runs g in {1,2} at 100Hz; "
                   "for runs with L>=80, w=0..floor(L/80)-1 non-overlapping "
                   "T=80 windows from run start (multiple windows/run); "
                   "tail <80 dropped; y=0 rest(1), y=1 fist(2); per-window "
                   "z-score pop-std floor 1e-8; exclude std<=1e-12",
        "parser": "Amendment 3: drop lines not parseable as exactly 10 "
                  "numeric columns (count/disclose per file); hard STOP "
                  "remains for nonfinite channels, class outside {0..7}, "
                  "non-monotonic time; identical rule at TEST",
        "caps_per_class": CAPS,
        "seeds_arm": SEEDS,
        "case_seed_base": CASE_SEED_BASE,
        "random_policy_seed": RANDOM_POLICY_SEED,
        "perm_seed": PERM_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "model": "FeatureExtraTrees(n_estimators=300, max_features='sqrt', "
                 "min_samples_leaf=1, random_state=20261219) on "
                 "time_series_window_features(x, n_fft_bands=4) (12 feats)",
        "logreg_flat": "StandardScaler+LogisticRegression(C=1.0) on "
                       "flattened 80-dim window (val descriptive only)",
        "BeaconConfig": {k: list(v) if isinstance(v, tuple) else v
                         for k, v in CONFIG_KW.items()},
        "gate_wrapper": {
            "gate_version": GATE_VERSION, "m": M_DONORS,
            "k": K_THRESHOLD,
            "wrapper_sha256": _sha256_file(HERE / "pool_transport_wrapper.py"),
            "expected_sha256": WRAPPER_SHA_EXPECTED,
        },
        "policy": "s_i = margin_top1_top2_before if issued else -inf; "
                  "descending; ties case_index asc; K=ceil(0.25n); "
                  "coverage=|Q∩issued|/n; precision=|Q∩L3+pool|/K",
        "L3plus_pool": "issued & pooled_transport_pass & specificity_calibrated",
        "amendments": [
            "Amendment 1: sampling ~1000Hz -> 100Hz via uniform 1ms grid "
            "then resample_poly(up=1, down=10); fs guard median dt in "
            "[0.9,1.1] ms and >=95% within 1ms (pre-freeze, TRAIN-only).",
            "Amendment 2: run/window acceptance at 100Hz with multiple "
            "non-overlapping T=80 windows per run; caps max values kept; "
            "explicit seed_arm fit/donor/val/TEST=2026122603..06.",
            "Amendment 3: drop lines with !=10 numeric columns, count and "
            "disclose per file, do not drop subject; hard guards retained; "
            "identical rule at TEST.",
        ],
        "test_subjects": sorted(TEST_SUBJECTS),
        "test_read": False,
    }


def _write_artifacts(report: dict[str, Any]) -> None:
    _write_json(HERE / "preflight_report.json", report)
    _write_json(HERE / "config.json", report["config"])


def _base_report(
    *,
    status: str,
    decision: str,
    zip_sha: str,
    zip_path: Path,
    meta: dict[str, Any],
    struct: dict[str, Any],
    split: dict[str, Any],
    readme_bytes: bytes,
    readme_text: str,
    files_diag: dict[str, Any],
    all_violations: list[dict[str, Any]],
    fs_fail_files: list[str],
    med_dts: list[float],
    fracs: list[float],
    headers_present: list[bool],
    run_durs_1: list[float],
    run_durs_2: list[float],
    run_lens_1: list[int],
    run_lens_2: list[int],
    files_with_12: dict[str, int],
    blockers: list[dict[str, Any]],
    config: dict[str, Any],
    wrapper_sha: str,
    t_start: float,
) -> dict[str, Any]:
    dropped_total = [
        {"file": k, **v} for k, d in files_diag.items()
        for v in (d.get("dropped_rows") or [])
    ]
    return {
        "status": status,
        "decision": decision,
        "protocol": str(PROTOCOL_DIR / "PROTOCOL_DRAFT.md"),
        "protocol_sha256": (
            _sha256_file(PROTOCOL_DIR / "PROTOCOL_DRAFT.md")
            if (PROTOCOL_DIR / "PROTOCOL_DRAFT.md").exists() else None
        ),
        "coordinator_brief": "TRAIN-only preflight after pre-freeze "
                             "Amendments 1-3; no TEST read",
        "prior_stop_retained": {
            "file": "prior_stop_report.json",
            "status": "STOP_PREFLIGHT_STRUCTURAL",
            "blockers": ["B1_sampling_rate_mismatch",
                         "B2_parse_violation",
                         "B3_run_length_mismatch_observation"],
            "note": "Prior STOP kept in REPORT_prior_stop.md and "
                    "prior_stop_report.json; amendments documented in "
                    "PROTOCOL_DRAFT.md §9.",
        },
        "test_subject_read": False,
        "test_subjects": sorted(TEST_SUBJECTS),
        "test_unread_assert": True,
        "dataset": {
            "uci_id": 481,
            "name": "EMG Data for Gestures",
            "doi": EXPECTED_DOI,
            "license_api": meta.get("license_api"),
            "license_page_cc_by_4_0": meta.get(
                "page_license_cc_by_4_0", False
            ),
            "license_note": "UCI API license field is null; dataset page "
                            "carries CC BY 4.0 "
                            "(creativecommons.org/licenses/by/4.0) and DOI "
                            "10.24432/C5ZP5C (checked 2026-12-25).",
            "creators": meta.get("creators"),
            "year_created": meta.get("year_created"),
            "last_updated": meta.get("last_updated"),
            "api_num_instances": meta.get("num_instances"),
            "api_num_features": meta.get("num_features"),
            "api_metadata_present": meta.get("api_metadata_present"),
            "zip_url": ZIP_URL,
            "zip_sha256": zip_sha,
            "zip_sha256_expected": EXPECTED_ZIP_SHA256,
            "zip_bytes": zip_path.stat().st_size,
            "cache_path": str(zip_path),
            "readme_sha256": _sha256_bytes(readme_bytes),
            "readme_excerpt": readme_text[:1200],
        },
        "zip_structure": struct,
        "split": split,
        "loaded_member_sha256": {
            k: v["sha256"] for k, v in files_diag.items()
        },
        "n_loaded_members": len(files_diag),
        "headers_present_all": bool(all(headers_present)),
        "sampling_guard": {
            "amendment": "Amendment 1",
            "required_median_dt_ms_range": list(FS_GUARD_MEDIAN_RANGE),
            "required_frac_within_1ms_ge": FS_GUARD_FRAC_WITHIN,
            "n_files_checked": len(files_diag),
            "n_files_pass": len(files_diag) - len(fs_fail_files),
            "n_files_fail": len(fs_fail_files),
            "median_dt_ms_min": min(med_dts) if med_dts else None,
            "median_dt_ms_max": max(med_dts) if med_dts else None,
            "frac_within_1ms_range": [min(fracs), max(fracs)]
            if fracs else None,
            "pass": len(fs_fail_files) == 0,
        },
        "parse_guard": {
            "amendment": "Amendment 3",
            "n_files_checked": len(files_diag),
            "n_hard_violations": len(all_violations),
            "hard_violations": all_violations,
            "n_dropped_rows_total": len(dropped_total),
            "dropped_rows_total": dropped_total,
            "pass": len(all_violations) == 0,
        },
        "run_stats_raw_ms": {
            "label_1_n_runs": len(run_durs_1),
            "label_2_n_runs": len(run_durs_2),
            "label_1_duration_ms_range": [min(run_durs_1),
                                          max(run_durs_1)]
            if run_durs_1 else None,
            "label_2_duration_ms_range": [min(run_durs_2),
                                          max(run_durs_2)]
            if run_durs_2 else None,
            "label_1_samples_range": [min(run_lens_1), max(run_lens_1)]
            if run_lens_1 else None,
            "label_2_samples_range": [min(run_lens_2), max(run_lens_2)]
            if run_lens_2 else None,
            "files_with_class_1_runs": files_with_12["1"],
            "files_with_class_2_runs": files_with_12["2"],
        },
        "blockers": blockers,
        "files": files_diag,
        "config": config,
        "wrapper_sha256": wrapper_sha,
        "seconds": round(time.time() - t_start, 2),
    }


def train_preflight() -> dict[str, Any]:
    t_start = time.time()
    wrapper_sha = _sha256_file(HERE / "pool_transport_wrapper.py")
    if wrapper_sha != WRAPPER_SHA_EXPECTED:
        raise PreflightStop(
            f"wrapper SHA mismatch: {wrapper_sha} != {WRAPPER_SHA_EXPECTED}"
        )
    zip_path = ensure_zip()
    zip_sha = verify_zip_sha(zip_path)
    meta = load_metadata()
    names = list_zip_member_names(zip_path)
    struct = scan_zip_structure(names)
    split = verify_split()
    if not struct["ok"]:
        raise PreflightStop(f"zip structure mismatch: {struct}")

    # Allowed pre-lock members: README + 30 fit/donor/val files only.
    allowed = {README_MEMBER}
    member_map: list[tuple[str, str, str]] = []
    member_by_sr: dict[tuple[str, int], str] = {}
    for arm in ("fit", "donor", "val"):
        for s in split["arms"][arm]:
            ms = [n for n in names if n.startswith(f"{ARCHIVE_ROOT}{s}/")
                  and MEMBER_RE.match(n)]
            for nm in sorted(ms):
                allowed.add(nm)
                member_map.append((arm, s, nm))
                r = int(Path(nm).name.split("_")[0])
                member_by_sr[(s, r)] = nm
    for nm in allowed:
        m = MEMBER_RE.match(nm)
        if m and m.group(1) in TEST_SUBJECTS:
            raise PreflightStop(f"TEST member in allowed set: {nm}")

    readme_bytes = read_member_bytes(zip_path, README_MEMBER, allowed)
    readme_text = readme_bytes.decode("utf-8", errors="replace")

    files_diag: dict[str, Any] = {}
    all_violations: list[dict[str, Any]] = []
    fs_fail_files: list[str] = []
    med_dts: list[float] = []
    fracs: list[float] = []
    headers_present: list[bool] = []
    for arm, s, nm in member_map:
        raw = read_member_bytes(zip_path, nm, allowed)
        d = parse_member_bytes(raw, nm)
        short = f"{s}/{Path(nm).name}"
        d["arm"] = arm
        d["subject"] = s
        d["series"] = int(Path(nm).name.split("_")[0])
        files_diag[short] = d
        headers_present.append(bool(d["header_present"]))
        if d["n_parse_violations"]:
            all_violations.extend(
                {"file": short, **v} for v in d["parse_violations"]
            )
        if d.get("dt_median_ms") is not None:
            med_dts.append(float(d["dt_median_ms"]))
            fracs.append(float(d["dt_frac_within_1ms_of_median"]))
        if not d["fs_guard_pass"]:
            fs_fail_files.append(short)

    run_durs_1: list[float] = []
    run_durs_2: list[float] = []
    run_lens_1: list[int] = []
    run_lens_2: list[int] = []
    files_with_12 = {"1": 0, "2": 0}
    for d in files_diag.values():
        rs = d.get("raw_run_stats_classes_1_2") or {}
        if "1" in rs:
            if rs["1"]["n_runs"] > 0:
                files_with_12["1"] += 1
            run_durs_1.extend(rs["1"]["durations_ms"])
            run_lens_1.extend(rs["1"]["lengths_samples"])
        if "2" in rs:
            if rs["2"]["n_runs"] > 0:
                files_with_12["2"] += 1
            run_durs_2.extend(rs["2"]["durations_ms"])
            run_lens_2.extend(rs["2"]["lengths_samples"])

    parse_ok = len(all_violations) == 0
    fs_ok = len(fs_fail_files) == 0
    blockers: list[dict[str, Any]] = []
    if not parse_ok:
        blockers.append({
            "id": "B2_hard_parse_violation",
            "protocol_rule": "PROTOCOL_DRAFT §2 step 4 as amended 3 "
                             "(hard checks: nonfinite, class 0..7, "
                             "non-monotonic time)",
            "observed": all_violations,
            "consequence": "STOP (pre-TEST; TEST unread).",
        })
    if not fs_ok:
        blockers.append({
            "id": "B1_fs_guard_fail",
            "protocol_rule": "PROTOCOL_DRAFT §2 step 5 as amended 1 "
                             "(median dt in [0.9,1.1] ms, >=95% within 1ms)",
            "observed": {
                "n_files_checked": len(files_diag),
                "n_files_fail": len(fs_fail_files),
                "median_dt_ms_min": min(med_dts) if med_dts else None,
                "median_dt_ms_max": max(med_dts) if med_dts else None,
                "frac_within_1ms_min": min(fracs) if fracs else None,
                "frac_within_1ms_max": max(fracs) if fracs else None,
                "example_files": fs_fail_files[:5],
            },
            "consequence": "STOP (pre-TEST; TEST unread).",
        })

    config = _base_config()
    if blockers:
        report = _base_report(
            status="STOP_PREFLIGHT_STRUCTURAL",
            decision="STOP (pre-TEST, TEST unread, dataset unburned, "
                     "no retry/re-split)",
            zip_sha=zip_sha, zip_path=zip_path, meta=meta, struct=struct,
            split=split, readme_bytes=readme_bytes, readme_text=readme_text,
            files_diag=files_diag, all_violations=all_violations,
            fs_fail_files=fs_fail_files, med_dts=med_dts, fracs=fracs,
            headers_present=headers_present, run_durs_1=run_durs_1,
            run_durs_2=run_durs_2, run_lens_1=run_lens_1,
            run_lens_2=run_lens_2, files_with_12=files_with_12,
            blockers=blockers, config=config, wrapper_sha=wrapper_sha,
            t_start=t_start,
        )
        _write_artifacts(report)
        return report

    # ------------------------------------------------------------------
    # Steps 6-9: windows, arms, model fit, val cards, gate (TRAIN only).
    # ------------------------------------------------------------------
    arms: dict[str, Any] = {}
    exclusions_total: dict[str, Any] = {}
    for arm in ("fit", "donor", "val"):
        rows_all: list[dict] = []
        exclusions_total[arm] = {}
        for s in split["arms"][arm]:
            for r in (1, 2):
                nm = member_by_sr[(s, r)]
                raw = read_member_bytes(zip_path, nm, allowed)
                diag, arr = parse_member_bytes(raw, nm, return_array=True)
                if diag["n_parse_violations"]:
                    raise PreflightStop(
                        f"{arm}/{s}/{r}: hard parse violation on reread"
                    )
                rows, info = build_file_windows(s, r, arr, arr[:, 0])
                rows_all.extend(rows)
                exclusions_total[arm][f"{s}/{r}"] = {
                    "n_windows": len(rows),
                    "exclusions": info["exclusions"],
                    "run_lengths_100hz_by_class":
                        info["run_lengths_100hz_by_class"],
                }
        meta_rows, X, y, per_class = sample_arm(rows_all, arm)
        if X.shape[1:] != (T, 1):
            raise PreflightStop(f"{arm}: bad X shape {X.shape}")
        for g in (1, 2):
            if per_class[g]["available"] < 5:
                raise PreflightStop(
                    f"{arm}: class {g} available < 5 "
                    f"({per_class[g]['available']})"
                )
            if per_class[g]["sampled"] < 5:
                raise PreflightStop(
                    f"{arm}: class {g} sampled < 5 "
                    f"({per_class[g]['sampled']})"
                )
        arms[arm] = {
            "meta": meta_rows, "X": X, "y": y,
            "per_class": per_class,
            "subjects": sorted(split["arms"][arm]),
            "n_available": {
                "rest_label_1": per_class[1]["available"],
                "fist_label_2": per_class[2]["available"],
            },
            "n_sampled": {
                "rest_label_1": per_class[1]["sampled"],
                "fist_label_2": per_class[2]["sampled"],
            },
        }
    for g in (1, 2):
        if arms["donor"]["per_class"][g]["available"] < 10:
            raise PreflightStop(
                f"donor arm class {g} available <10 "
                f"({arms['donor']['per_class'][g]['available']})"
            )
    if len({m["subject"] for m in arms["donor"]["meta"]}) < 2:
        raise PreflightStop("donor arm has <2 subjects")

    subjects_sampled = {arm: {m["subject"] for m in arms[arm]["meta"]}
                        for arm in ("fit", "donor", "val")}
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if subjects_sampled[a] & subjects_sampled[b]:
            raise PreflightStop(f"sampled subject overlap {a}/{b}")

    fit_X, fit_y = arms["fit"]["X"], arms["fit"]["y"]
    donor_X, donor_y = arms["donor"]["X"], arms["donor"]["y"]
    donor_meta = arms["donor"]["meta"]
    donor_records = np.asarray(
        [int(m["subject"]) for m in donor_meta], dtype=int
    )
    val_X, val_y = arms["val"]["X"], arms["val"]["y"]
    val_meta = arms["val"]["meta"]

    report = _base_report(
        status="PREFLIGHT_IN_PROGRESS",
        decision="preflight running",
        zip_sha=zip_sha, zip_path=zip_path, meta=meta, struct=struct,
        split=split, readme_bytes=readme_bytes, readme_text=readme_text,
        files_diag=files_diag, all_violations=all_violations,
        fs_fail_files=fs_fail_files, med_dts=med_dts, fracs=fracs,
        headers_present=headers_present, run_durs_1=run_durs_1,
        run_durs_2=run_durs_2, run_lens_1=run_lens_1,
        run_lens_2=run_lens_2, files_with_12=files_with_12,
        blockers=blockers, config=config, wrapper_sha=wrapper_sha,
        t_start=t_start,
    )
    report["arms"] = {
        arm: {
            "subjects": arms[arm]["subjects"],
            "n": int(len(arms[arm]["y"])),
            "n_available": arms[arm]["n_available"],
            "n_sampled": arms[arm]["n_sampled"],
            "per_class": arms[arm]["per_class"],
            "exclusions": exclusions_total[arm],
        }
        for arm in ("fit", "donor", "val")
    }

    model = FeatureExtraTrees(n_estimators=300, seed=MODEL_SEED)
    model.fit(fit_X, fit_y)
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))

    scaler = StandardScaler().fit(fit_X[:, :, 0])
    lr = make_logreg_flat()
    lr.fit(scaler.transform(fit_X[:, :, 0]), fit_y)
    lr_val_acc = float(np.mean(
        lr.predict(scaler.transform(val_X[:, :, 0])) == val_y
    ))
    rng_perm = np.random.default_rng(PERM_SEED)
    perm_y = rng_perm.permutation(fit_y)
    perm_model = FeatureExtraTrees(n_estimators=300, seed=MODEL_SEED)
    perm_model.fit(fit_X, perm_y)
    perm_val_acc = float(np.mean(perm_model.predict(val_X) == val_y))

    donor_pred = model.predict(donor_X)
    donor_bank_acc = float(np.mean(donor_pred == donor_y))
    donor_pool_check: dict[str, Any] = {}
    donor_pool_ok = True
    for cls in (0, 1):
        ids = np.flatnonzero(donor_y == cls)
        correct = ids[donor_pred[ids] == cls]
        recs = donor_records[correct]
        donor_pool_check[str(cls)] = {
            "n_class": int(len(ids)),
            "n_correct": int(len(correct)),
            "n_distinct_subjects_correct": int(len(set(recs.tolist()))),
        }
        if len(correct) < 10 or len(set(recs.tolist())) < 2:
            donor_pool_ok = False
    report["model_val"] = {
        "fitted": True,
        "val_acc": val_acc,
        "logreg_flat_val_acc": lr_val_acc,
        "label_permutation_val_acc": perm_val_acc,
        "donor_bank_acc": donor_bank_acc,
        "donor_pool_check": donor_pool_check,
        "donor_records_distinct": int(len(set(donor_records.tolist()))),
        "donor_records_total": int(len(donor_records)),
    }
    if not donor_pool_ok:
        blockers.append({
            "id": "B4_donor_pool_insufficient",
            "protocol_rule": "PROTOCOL_DRAFT §3 (donor eligibility <10 "
                             "correct target-class windows per class STOP)",
            "observed": donor_pool_check,
            "consequence": "STOP (pre-TEST; TEST unread; no cards).",
        })
        report["blockers"] = blockers
        report["val_cards"] = {"computed": False,
                               "reason": "donor pool insufficient"}
        report["gate_brief"] = {"thresholds": GATE_BRIEF,
                                "evaluated": False, "PASS": False}
        report["gate_protocol_draft"] = {"thresholds": GATE_PROTOCOL,
                                         "evaluated": False, "PASS": False}
        report["status"] = "STOP_PREFLIGHT_DONOR_POOL"
        report["decision"] = ("STOP (pre-TEST, TEST unread, dataset "
                              "unburned, no retry/re-split)")
        report["seconds"] = round(time.time() - t_start, 2)
        _write_artifacts(report)
        return report

    cards, card_seconds = run_cards(
        model, donor_X, donor_y, donor_records, val_X, val_meta
    )
    _write_json(HERE / "val_cards.json", cards)

    n = len(cards)
    issued = sum(1 for c in cards if c["issued"])
    l3 = sum(1 for c in cards if c["L3plus_pool"])
    l4 = sum(1 for c in cards if c["L4plus_pool"])
    l5 = sum(1 for c in cards if c["L5plus_pool"])
    tp = sum(1 for c in cards if c["transport_pass"])
    spec = sum(1 for c in cards if c["specificity_calibrated"])
    transport_issued = (
        sum(1 for c in cards if c["issued"] and c["transport_pass"]) / issued
        if issued else 0.0
    )
    spec_issued = (
        sum(1 for c in cards if c["issued"] and c["specificity_calibrated"])
        / issued if issued else 0.0
    )
    issued_frac = issued / n if n else 0.0
    l3_rate = l3 / n if n else 0.0

    fail_counts: dict[str, int] = {}
    for c in cards:
        fr = c["failure_reason"]
        fail_counts[fr] = fail_counts.get(fr, 0) + 1

    policy_val = evaluate_policy(cards)
    random_ctrl = random_topk_control(cards, policy_val["k"])

    issued_cards = [c for c in cards if c["issued"]]
    distinct_pooled = [c["n_distinct_pooled_records"] for c in issued_cards]
    le2_pooled = sum(1 for d in distinct_pooled if d <= 2)
    pooled_m_vals = sorted(set(int(c["pooled_m"]) for c in issued_cards
                               if c["pooled_m"] is not None))
    flip_hist: dict[str, int] = {}
    for c in issued_cards:
        kk = str(c["flip_count"])
        flip_hist[kk] = flip_hist.get(kk, 0) + 1

    per_class_cards: dict[str, Any] = {}
    for yval, name in ((0, "rest_label_1"), (1, "fist_label_2")):
        gc = [c for c in cards if c["y"] == yval]
        per_class_cards[name] = {
            "n": len(gc),
            "acc": float(np.mean([c["pred"] == c["y"] for c in gc]))
            if gc else None,
            "issued": sum(1 for c in gc if c["issued"]),
            "L3plus_pool": sum(1 for c in gc if c["L3plus_pool"]),
            "transport_pass": sum(1 for c in gc if c["transport_pass"]),
            "specificity_calibrated": sum(
                1 for c in gc if c["specificity_calibrated"]
            ),
        }
    per_subject_cards: dict[str, Any] = {}
    for s in sorted({c["subject"] for c in cards}):
        sc = [c for c in cards if c["subject"] == s]
        per_subject_cards[s] = {
            "n": len(sc),
            "acc": float(np.mean([c["pred"] == c["y"] for c in sc])),
            "issued": sum(1 for c in sc if c["issued"]),
            "L3plus_pool": sum(1 for c in sc if c["L3plus_pool"]),
        }

    g1 = val_acc >= GATE_BRIEF["G1_acc"]
    g2 = l3_rate >= GATE_BRIEF["G2_l3"]
    g3_brief = transport_issued >= GATE_BRIEF["G3_transport"]
    g4_brief = spec_issued >= GATE_BRIEF["G4_spec"]
    g5 = (issued >= GATE_BRIEF["G5_issued_min"]
          and issued_frac >= GATE_BRIEF["G5_issued_frac"])
    gate_brief_pass = bool(g1 and g2 and g3_brief and g4_brief and g5)
    g3_proto = transport_issued >= GATE_PROTOCOL["G3_transport"]
    g4_proto = spec_issued >= GATE_PROTOCOL["G4_spec"]
    gate_proto_pass = bool(g1 and g2 and g3_proto and g4_proto and g5)

    if gate_brief_pass and gate_proto_pass:
        status = "TRAIN_PREFLIGHT_GATE_PASS_BRIEF_AND_PROTOCOL"
        decision = ("GATE_PASS_PENDING_FREEZE_HUMAN_SIGNOFF (TEST unread; "
                    "no burn)")
    elif gate_brief_pass:
        status = "TRAIN_PREFLIGHT_GATE_PASS_BRIEF_ONLY"
        decision = ("STOP (draft protocol gate G3/G4 stricter than brief "
                    "failed; TEST unread)")
    else:
        status = "TRAIN_PREFLIGHT_GATE_FAIL"
        decision = ("STOP (pre-TEST, TEST unread, dataset unburned, "
                    "no retry/re-split)")

    report["val_cards"] = {
        "n": n,
        "issued": issued,
        "issued_frac": issued_frac,
        "L3plus_pool": l3,
        "L3plus_pool_rate": l3_rate,
        "L4plus_pool": l4,
        "L5plus_pool": l5,
        "transport_pass": tp,
        "specificity_calibrated": spec,
        "transport_among_issued": transport_issued,
        "spec_among_issued": spec_issued,
        "failure_reasons": fail_counts,
        "per_class": per_class_cards,
        "per_subject": per_subject_cards,
        "n_pred_fist_of_n": int(sum(1 for c in cards if c["pred"] == 1)),
        "pooled_m_values": pooled_m_vals,
        "pooled_k": 4,
        "pooled_flip_count_histogram_issued": flip_hist,
        "pooled_records_distinct_min_issued": min(distinct_pooled)
        if distinct_pooled else 0,
        "pooled_records_distinct_max_issued": max(distinct_pooled)
        if distinct_pooled else 0,
        "pooled_records_distinct_mean_issued": (
            float(np.mean(distinct_pooled)) if distinct_pooled else None
        ),
        "pooled_issued_cards_with_le2_distinct_records": int(le2_pooled),
        "seconds": card_seconds,
        "computed": True,
    }
    report["val_policy_diagnostic"] = {
        "result": policy_val,
        "random_top25_control": random_ctrl,
        "note": "val-only diagnostic; not a gate; must not change rule",
    }
    report["gate_brief"] = {
        "thresholds": GATE_BRIEF,
        "evaluated": True,
        "G1_val_acc": bool(g1), "G2_l3plus_pool": bool(g2),
        "G3_transport": bool(g3_brief), "G4_spec": bool(g4_brief),
        "G5_issued": bool(g5),
        "PASS": bool(gate_brief_pass),
    }
    report["gate_protocol_draft"] = {
        "thresholds": GATE_PROTOCOL,
        "evaluated": True,
        "G1_val_acc": bool(g1), "G2_l3plus_pool": bool(g2),
        "G3_transport": bool(g3_proto), "G4_spec": bool(g4_proto),
        "G5_issued": bool(g5),
        "PASS": bool(gate_proto_pass),
        "note": "PROTOCOL_DRAFT.md §3 lists G3>=0.65 and G4>=0.80; "
                "coordinator brief lists G3>=0.50 and G4>=0.85",
    }
    report["status"] = status
    report["decision"] = decision
    report["seconds"] = round(time.time() - t_start, 2)
    _write_artifacts(report)
    return report


def main() -> int:
    rep = train_preflight()
    print(
        f"[preflight] status={rep['status']} decision={rep['decision']} "
        f"test_read={rep['test_subject_read']} "
        f"n_blockers={len(rep['blockers'])}",
        flush=True,
    )
    if rep.get("model_val", {}).get("fitted"):
        mv = rep["model_val"]
        print(
            f"[preflight] val_acc={mv['val_acc']:.4f} "
            f"logreg_flat={mv['logreg_flat_val_acc']:.4f} "
            f"perm={mv['label_permutation_val_acc']:.4f} "
            f"donor_bank_acc={mv['donor_bank_acc']:.4f}",
            flush=True,
        )
        vc = rep.get("val_cards", {})
        if vc.get("computed"):
            print(
                f"[preflight] issued={vc['issued']}/{vc['n']} "
                f"({vc['issued_frac']:.4f}) "
                f"L3+pool={vc['L3plus_pool']}/{vc['n']} "
                f"({vc['L3plus_pool_rate']:.4f}) "
                f"transport_issued={vc['transport_among_issued']:.4f} "
                f"spec_issued={vc['spec_among_issued']:.4f}",
                flush=True,
            )
            pv = rep["val_policy_diagnostic"]["result"]
            rc = rep["val_policy_diagnostic"]["random_top25_control"]
            print(
                f"[preflight] policy top25 K={pv['k']} "
                f"selected_issued={pv['n_selected_issued']}/{pv['k']} "
                f"coverage={pv['coverage']:.4f} "
                f"precision={pv['precision']:.4f} "
                f"random_mean={rc['mean_precision']:.4f} "
                f"random_p95={rc['p95_precision']:.4f}",
                flush=True,
            )
            gb = rep["gate_brief"]
            gp = rep["gate_protocol_draft"]
            print(
                f"[preflight] gate_brief PASS={gb['PASS']} "
                f"(G1={gb['G1_val_acc']},G2={gb['G2_l3plus_pool']},"
                f"G3={gb['G3_transport']},G4={gb['G4_spec']},"
                f"G5={gb['G5_issued']}) "
                f"gate_draft PASS={gp['PASS']}",
                flush=True,
            )
    for b in rep["blockers"]:
        print(f"  blocker: {b['id']} -> {b['consequence']}", flush=True)
    print(
        f"[preflight] fs_guard={rep['sampling_guard']['pass']} "
        f"parse_guard={rep['parse_guard']['pass']} "
        f"dropped_rows={rep['parse_guard']['n_dropped_rows_total']} "
        f"seconds={rep['seconds']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
