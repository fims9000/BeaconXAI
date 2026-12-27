"""Guarded CirCor v1.0.3 / PhysioNet Challenge 2022 loader (TRAIN-only preflight).

HARD RULE: TEST patient signals, headers and patient .txt files are NEVER
downloaded, extracted or read before protocol lock.  TEST patient IDs appear
only in ``SPLIT_MANIFEST.json`` (IDs only) and are used solely to reject any
access attempt.  TEST rows of ``training_data.csv`` are skipped on the
Patient ID column alone (no label parsed).

Only fit/donor/val WAV/HEA/TXT files are fetched, each SHA-256 verified
against the public CirCor v1.0.3 ``SHA256SUMS.txt``.  No segmentation .tsv.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SALT = "2026122701:circor2022:"
BASE_URL = "https://physionet.org/files/circor-heart-sound/1.0.3"
S3_URL = "https://physionet-open.s3.amazonaws.com/circor-heart-sound/1.0.3"

DATASET_DOI = "10.13026/tshs-mw03"  # CirCor v1.0.3 (record both with challenge DOI)
CHALLENGE_DOI = "10.13026/t49p-5v35"
CHALLENGE_URL = "https://physionet.org/files/challenge-2022/1.0.0/"

METADATA_FILES = {
    "RECORDS": {
        "sha256": "953b0da03a23abb43aba4151088f6dbe97b8805a61f1622c01dc929f14fd167d",
        "bytes": 72827,
        "url": f"{BASE_URL}/RECORDS",
    },
    "SHA256SUMS.txt": {
        "sha256": "9724d3f0fc2fb65edfa29fe22ea7a9f3aceda96d5fd94b649ff8e52b53b2e50c",
        "bytes": 957290,
        "url": f"{BASE_URL}/SHA256SUMS.txt",
    },
    "training_data.csv": {
        "sha256": "ed10e63a2079639d475f72473d0ca1cee49fa82ea7c23fff9c6c6e8b0621d205",
        "bytes": 116962,
        "url": f"{BASE_URL}/training_data.csv",
    },
    "LICENSE.txt": {
        "sha256": "86c0ad300f6d380591298bc03652e30b81f65954bbf22435812bcfd46812ab06",
        "bytes": 20402,
        "url": f"{BASE_URL}/LICENSE.txt",
    },
}
N_RECORDS = 3163
N_PATIENTS = 942
N_SHA_LINES = 10434
N_CSV_ROWS = 942
LOCATIONS = {"AV", "PV", "TV", "MV", "Phc"}
LABELS = {"Present": 1, "Absent": 0, "Unknown": None}
STEM_RE = re.compile(r"^training_data/(\d+)_(AV|PV|TV|MV|Phc)(?:_\d+)?$")
TXT_RE = re.compile(r"^training_data/(\d+)\.txt$")
WAV_RE = re.compile(r"^training_data/(\d+)_(AV|PV|TV|MV|Phc)(?:_\d+)?\.(wav|hea)$")
CSV_HEADER = [
    "Patient ID", "Recording locations:", "Age", "Sex", "Height", "Weight",
    "Pregnancy status", "Murmur", "Murmur locations", "Most audible location",
    "Systolic murmur timing", "Systolic murmur shape",
    "Systolic murmur grading", "Systolic murmur pitch",
    "Systolic murmur quality", "Diastolic murmur timing",
    "Diastolic murmur shape", "Diastolic murmur grading",
    "Diastolic murmur pitch", "Diastolic murmur quality", "Outcome",
    "Campaign", "Additional ID",
]
T = 200
FS_TARGET = 200
DECIM = 20
MIN_WINDOWS_PER_CLASS = 5
MIN_DONOR_WINDOWS_PER_CLASS = 10


class TestGuardError(RuntimeError):
    """Raised on any attempt to access a TEST or non-allowed patient file."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- metadata / split verification ----

def verify_metadata(meta_dir: str | os.PathLike[str]) -> dict[str, str]:
    """Ensure metadata files exist with frozen SHA-256 and return paths."""
    meta_dir = Path(meta_dir)
    meta_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, spec in METADATA_FILES.items():
        p = meta_dir / name
        if not p.exists():
            _curl_download(spec["url"], p, expect_bytes=spec["bytes"])
        got = sha256_file(p)
        if got != spec["sha256"]:
            raise RuntimeError(
                f"metadata {name} SHA mismatch: {got} != {spec['sha256']}"
            )
        if p.stat().st_size != spec["bytes"]:
            raise RuntimeError(
                f"metadata {name} size {p.stat().st_size} != {spec['bytes']}"
            )
        paths[name] = str(p)
    return paths


def verify_split_manifest(manifest_path: str | os.PathLike[str]) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    if m.get("n_patients") != N_PATIENTS or m.get("n_recordings") != N_RECORDS:
        raise RuntimeError("split manifest totals mismatch")
    if m.get("salt") != SALT:
        raise RuntimeError("split manifest salt mismatch")
    if m.get("sizes") != {"fit": 565, "donor": 189, "val": 94, "TEST": 94}:
        raise RuntimeError("split manifest sizes mismatch")
    arms = m["arms"]
    all_ids: set[str] = set()
    total_recs = 0
    for arm in ("fit", "donor", "val", "TEST"):
        a = arms[arm]
        ids = [str(v) for v in a["patient_ids"]]
        if len(ids) != a["n_patients"] or len(set(ids)) != len(ids):
            raise RuntimeError(f"split manifest {arm} patient ids invalid")
        for pid in ids:
            if not pid.isdigit() or not (2530 <= int(pid) <= 85349):
                raise RuntimeError(f"split manifest bad patient id {pid!r}")
        h = hashlib.sha256(
            "\n".join(sorted(ids)).encode()
        ).hexdigest()
        if h != a["patient_ids_sha256_newline_joined"]:
            raise RuntimeError(f"split manifest {arm} fingerprint mismatch")
        rec_map = a["recordings_per_patient"]
        if set(rec_map) != set(ids):
            raise RuntimeError(f"split manifest {arm} recording keys mismatch")
        if sum(int(v) for v in rec_map.values()) != a["n_recordings"]:
            raise RuntimeError(f"split manifest {arm} recording sum mismatch")
        if all_ids & set(ids):
            raise RuntimeError(f"split manifest overlap on {arm}")
        all_ids |= set(ids)
        total_recs += int(a["n_recordings"])
    if len(all_ids) != N_PATIENTS or total_recs != N_RECORDS:
        raise RuntimeError("split manifest union mismatch")
    return m


def test_ids_of(manifest: dict[str, Any]) -> set[str]:
    return {str(v) for v in manifest["arms"]["TEST"]["patient_ids"]}


def allowed_ids_of(manifest: dict[str, Any], arms: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for arm in arms:
        if arm == "TEST":
            raise TestGuardError("TEST arm cannot be an allowed arm")
        out |= {str(v) for v in manifest["arms"][arm]["patient_ids"]}
    return out


def guard_patient(
    pid: str,
    test_ids: set[str],
    allowed_ids: set[str] | None = None,
) -> None:
    if str(pid) in test_ids:
        raise TestGuardError(
            f"TEST patient {pid} access is forbidden pre-lock"
        )
    if allowed_ids is not None and str(pid) not in allowed_ids:
        raise TestGuardError(f"patient {pid} is not in the frozen arm list")


def guard_relpath(
    relpath: str,
    test_ids: set[str],
    allowed_ids: set[str] | None = None,
) -> str:
    if relpath.endswith(".tsv"):
        raise TestGuardError(f"segmentation file access forbidden: {relpath}")
    m = WAV_RE.match(relpath)
    if m:
        pid = m.group(1)
    else:
        m2 = TXT_RE.match(relpath)
        if not m2:
            raise TestGuardError(f"not an allowed file path: {relpath}")
        pid = m2.group(1)
    guard_patient(pid, test_ids, allowed_ids)
    return pid


# ---- metadata parsing ----

def parse_sha256sums(path: str | os.PathLike[str]) -> dict[str, str]:
    sums: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"malformed SHA256SUMS line: {line!r}")
            digest, rel = parts
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"bad digest: {digest!r}")
            if rel in sums:
                raise ValueError(f"duplicate path in SHA256SUMS: {rel}")
            sums[rel] = digest
    if len(sums) != N_SHA_LINES:
        raise RuntimeError(f"SHA256SUMS lines {len(sums)} != {N_SHA_LINES}")
    for name, spec in METADATA_FILES.items():
        if name == "SHA256SUMS.txt":
            continue
        if sums.get(name) != spec["sha256"]:
            raise RuntimeError(f"SHA256SUMS mismatch for top-level {name}")
    return sums


def parse_records(
    path: str | os.PathLike[str],
    manifest: dict[str, Any],
    sums: dict[str, str],
) -> list[dict[str, Any]]:
    """Parse RECORDS into recording stems with patient/location (public metadata)."""
    test_ids = test_ids_of(manifest)
    recs: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            rel = line.strip()
            if not rel:
                continue
            m = STEM_RE.match(rel)
            if not m:
                raise RuntimeError(f"RECORDS stem does not match schema: {rel!r}")
            pid, loc = m.group(1), m.group(2)
            pid_i = int(pid)
            if not (2530 <= pid_i <= 85349):
                raise RuntimeError(f"RECORDS patient id out of range: {pid}")
            if loc not in LOCATIONS:
                raise RuntimeError(f"RECORDS location code bad: {loc}")
            for ext in (".wav", ".hea", ".tsv"):
                if f"{rel}{ext}" not in sums:
                    raise RuntimeError(f"{rel}{ext} missing from SHA256SUMS")
            if f"training_data/{pid}.txt" not in sums:
                raise RuntimeError(f"patient txt missing from SHA256SUMS: {pid}")
            recs.append({
                "rel": rel,
                "patient_id": pid,
                "patient_int": pid_i,
                "location": loc,
                "stem": rel.split("/", 1)[1],
                "is_test": pid in test_ids,
            })
    if len(recs) != N_RECORDS:
        raise RuntimeError(f"RECORDS count {len(recs)} != {N_RECORDS}")
    if len({r["rel"] for r in recs}) != N_RECORDS:
        raise RuntimeError("duplicate RECORDS stems")
    return recs


def verify_records_against_manifest(
    recs: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    by_pid: dict[str, int] = {}
    for r in recs:
        by_pid[r["patient_id"]] = by_pid.get(r["patient_id"], 0) + 1
    all_ids: set[str] = set()
    for arm in ("fit", "donor", "val", "TEST"):
        a = manifest["arms"][arm]
        ids = {str(v) for v in a["patient_ids"]}
        all_ids |= ids
        for pid in ids:
            if by_pid.get(pid, 0) != int(a["recordings_per_patient"][pid]):
                raise RuntimeError(
                    f"RECORDS count mismatch for patient {pid} in {arm}"
                )
    if set(by_pid) != all_ids:
        raise RuntimeError("RECORDS patient IDs do not match split manifest")


def parse_csv_guarded(
    csv_path: str | os.PathLike[str],
    manifest: dict[str, Any],
    allowed_arms: Iterable[str] = ("fit", "donor", "val"),
) -> dict[str, dict[str, Any]]:
    """Read only fit/donor/val rows; TEST rows are skipped by patient id.

    Uses csv.reader and checks the Patient ID cell before inspecting any
    other cell.  Returns pid -> {arm, raw_label, y}.
    """
    test_ids = test_ids_of(manifest)
    allowed_ids = allowed_ids_of(manifest, allowed_arms)
    arm_of: dict[str, str] = {}
    for arm in allowed_arms:
        for pid in manifest["arms"][arm]["patient_ids"]:
            arm_of[str(pid)] = arm
    out: dict[str, dict[str, Any]] = {}
    n_rows = 0
    n_test_rows_skipped = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if header != CSV_HEADER:
            raise RuntimeError("training_data.csv header mismatch")
        id_col = header.index("Patient ID")
        label_col = header.index("Murmur")
        for row in reader:
            if not row:
                continue
            n_rows += 1
            pid = row[id_col].strip()
            if not pid.isdigit():
                raise RuntimeError(f"bad Patient ID cell {pid!r}")
            if pid in test_ids:
                # HARD GUARD: do not read/parse any other column of TEST rows
                n_test_rows_skipped += 1
                continue
            if pid not in allowed_ids:
                raise TestGuardError(f"unexpected patient id in CSV: {pid}")
            raw = row[label_col].strip()
            if raw not in LABELS:
                raise RuntimeError(f"bad Murmur value {raw!r} for {pid}")
            if pid in out:
                raise RuntimeError(f"duplicate Patient ID in CSV: {pid}")
            out[pid] = {
                "patient_id": pid,
                "arm": arm_of[pid],
                "raw_label": raw,
                "y": LABELS[raw],
            }
    if n_rows != N_CSV_ROWS:
        raise RuntimeError(f"training_data.csv data rows {n_rows} != {N_CSV_ROWS}")
    if n_test_rows_skipped != len(test_ids):
        raise RuntimeError(
            f"TEST CSV rows skipped {n_test_rows_skipped} != {len(test_ids)}"
        )
    if set(out) != allowed_ids:
        raise RuntimeError("CSV fit/donor/val patient set mismatch")
    return out


def parse_patient_txt_label(
    txt_path: str | os.PathLike[str],
    pid: str,
    test_ids: set[str],
    allowed_ids: set[str],
) -> str:
    """Extract ONLY the #Murmur line from a fit/donor/val patient .txt."""
    guard_patient(pid, test_ids, allowed_ids)
    label = None
    with open(txt_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#Murmur:"):
                if label is not None:
                    raise RuntimeError(f"duplicate #Murmur line for {pid}")
                label = line.split(":", 1)[1].strip()
                break
    if label not in LABELS:
        raise RuntimeError(f"bad #Murmur value {label!r} for {pid}")
    return label


# ---- file list / download ----

def build_allowed_files(
    recs: list[dict[str, Any]],
    manifest: dict[str, Any],
    arms: Iterable[str] = ("fit", "donor", "val"),
) -> list[dict[str, Any]]:
    """Build guarded allowed file list (wav+hea per recording, txt per patient)."""
    test_ids = test_ids_of(manifest)
    allowed_ids = allowed_ids_of(manifest, arms)
    allowed_arms = tuple(arms)
    pid_arm = {}
    for arm in allowed_arms:
        for pid in manifest["arms"][arm]["patient_ids"]:
            pid_arm[str(pid)] = arm
    files: list[dict[str, Any]] = []
    recs_allowed = [
        r for r in recs if r["patient_id"] not in test_ids
        and r["patient_id"] in allowed_ids
    ]
    for r in recs_allowed:
        pid = r["patient_id"]
        guard_patient(pid, test_ids, allowed_ids)
        for ext in (".wav", ".hea"):
            rel = r["rel"] + ext
            guard_relpath(rel, test_ids, allowed_ids)
            files.append({
                "rel": rel,
                "patient_id": pid,
                "arm": pid_arm[pid],
                "kind": ext[1:],
                "stem": r["stem"],
                "location": r["location"],
            })
    for pid in sorted(allowed_ids, key=int):
        guard_patient(pid, test_ids, allowed_ids)
        rel = f"training_data/{pid}.txt"
        guard_relpath(rel, test_ids, allowed_ids)
        files.append({
            "rel": rel,
            "patient_id": pid,
            "arm": pid_arm[pid],
            "kind": "txt",
            "stem": pid,
            "location": None,
        })
    # hard guard: no TEST patient and no .tsv in allowed list
    for f in files:
        if f["patient_id"] in test_ids:
            raise TestGuardError(f"TEST patient in allowed file list: {f}")
        if f["rel"].endswith(".tsv"):
            raise TestGuardError(f"tsv in allowed file list: {f}")
    return files


def _curl_download(url: str, dest: Path, expect_bytes: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 6):
        cmd = [
            "curl", "-sS", "-L", "--fail", "--retry", "2", "--retry-all-errors",
            "--max-time", "120", "-o", str(tmp), url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp.exists():
            if expect_bytes is not None and tmp.stat().st_size != expect_bytes:
                tmp.unlink(missing_ok=True)
                time.sleep(1.0 * attempt)
                continue
            os.replace(tmp, dest)
            return
        tmp.unlink(missing_ok=True)
        time.sleep(1.0 * attempt)
    raise RuntimeError(f"download failed after retries: {url} ({proc.stderr.strip()[:200]})")


def download_preflight_files(
    files: list[dict[str, Any]],
    sums: dict[str, str],
    data_dir: str | os.PathLike[str],
    *,
    workers: int = 24,
    manifest_out: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Download allowed files to data_dir, verify SHA-256 against public sums."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    def one(f: dict[str, Any]) -> dict[str, Any]:
        rel = f["rel"]
        want = sums.get(rel)
        if want is None:
            raise RuntimeError(f"{rel} missing from SHA256SUMS")
        dest = data_dir / Path(rel).name
        # verify/repair
        for attempt in range(4):
            if dest.exists() and sha256_file(dest) == want:
                break
            url = f"{S3_URL}/{rel}"
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                proc = subprocess.run(
                    ["curl", "-sS", "-L", "--fail", "--max-time", "120",
                     "-o", str(tmp), url],
                    capture_output=True, text=True,
                )
                if proc.returncode != 0 or not tmp.exists():
                    raise RuntimeError(proc.stderr.strip()[:200])
                got = sha256_file(tmp)
                if got != want:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"sha mismatch {rel}")
                os.replace(tmp, dest)
                break
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(1.0 * (attempt + 1))
        if sha256_file(dest) != want:
            raise RuntimeError(f"final SHA mismatch {rel}")
        return {
            "rel": rel,
            "sha256": want,
            "bytes": dest.stat().st_size,
            "patient_id": f["patient_id"],
            "arm": f["arm"],
            "kind": f["kind"],
            "stem": f["stem"],
            "location": f["location"],
            "cache_name": dest.name,
        }

    entries: list[dict[str, Any]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, entry in enumerate(ex.map(one, files), 1):
            entries.append(entry)
            if i % 500 == 0 or i == len(files):
                print(f"[download] {i}/{len(files)} files "
                      f"({time.time() - t0:.1f}s)", flush=True)
    if manifest_out is not None:
        Path(manifest_out).write_text(
            json.dumps(entries, indent=1), encoding="utf-8"
        )
    return entries


# ---- signal reading / windowing ----

def read_wav_checked(path: str | os.PathLike[str]) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a WAV; verify mono/16-bit/4000 Hz per protocol A1."""
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        fs = wf.getframerate()
        n_frames = wf.getnframes()
        comp = wf.getcomptype()
    info = {
        "channels": int(n_ch),
        "sampwidth": int(sampwidth),
        "fs": int(fs),
        "n_frames": int(n_frames),
        "comptype": comp,
        "ok": bool(n_ch == 1 and sampwidth == 2 and fs == 4000
                   and comp == "NONE"),
    }
    if not info["ok"]:
        return np.empty(0, dtype=np.int16), info
    from scipy.io import wavfile
    fs2, data = wavfile.read(str(path))
    info["scipy_fs"] = int(fs2)
    info["dtype"] = str(data.dtype)
    if fs2 != 4000 or data.ndim != 1 or str(data.dtype) != "int16":
        info["ok"] = False
        return np.empty(0, dtype=np.int16), info
    return data, info


def parse_hea(path: str | os.PathLike[str]) -> dict[str, Any]:
    txt = Path(path).read_text(encoding="utf-8").strip().splitlines()
    if len(txt) < 2:
        raise RuntimeError(f"malformed header {path}")
    first = txt[0].split()
    second = txt[1].split()
    if len(first) < 4 or len(second) < 5:
        raise RuntimeError(f"malformed header tokens {path}")
    return {
        "record": first[0],
        "n_sig": int(first[1]),
        "fs": int(first[2]),
        "n_samples": int(first[3]),
        "file": second[0],
        "format": second[1],
        "n_sig2": int(second[2]),
        "sampwidth": int(second[3]),
        "location": second[-1] if len(second) > 5 else None,
    }


def extract_windows(
    x: np.ndarray, pid: str, stem: str, location: str, y: int
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, int]]:
    """4000->200 Hz polyphase resample, T=200 non-overlap z-score windows."""
    from scipy.signal import resample_poly
    stats = {"n_resampled": 0, "n_windows_total": 0, "n_windows_kept": 0,
             "n_windows_nonfinite": 0, "n_windows_flat": 0}
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        return [], np.empty((0, T), dtype=np.float64), stats
    if float(np.std(arr)) <= 1e-12:
        return [], np.empty((0, T), dtype=np.float64), stats
    xr = resample_poly(arr, up=1, down=DECIM)
    stats["n_resampled"] = int(len(xr))
    n_win = len(xr) // T
    stats["n_windows_total"] = int(n_win)
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    for k in range(n_win):
        w = xr[T * k:T * k + T].astype(np.float64)
        if not np.isfinite(w).all():
            stats["n_windows_nonfinite"] += 1
            continue
        sd = float(np.std(w))
        if not np.isfinite(sd) or sd <= 1e-8:
            stats["n_windows_flat"] += 1
            continue
        mu = float(np.mean(w))
        z = (w - mu) / max(sd, 1e-8)
        if not np.isfinite(z).all():
            stats["n_windows_nonfinite"] += 1
            continue
        meta.append({
            "patient_id": pid,
            "patient_int": int(pid),
            "recording_stem": stem,
            "location": location,
            "window_start": int(T * k),
            "y": int(y),
        })
        wins.append(z)
    stats["n_windows_kept"] = len(meta)
    X = (np.asarray(wins, dtype=np.float64).reshape(-1, T)
         if wins else np.empty((0, T), dtype=np.float64))
    return meta, X, stats


def build_arm_pool(
    arm: str,
    manifest: dict[str, Any],
    labels: dict[str, dict[str, Any]],
    recs: list[dict[str, Any]],
    data_dir: str | os.PathLike[str],
    *,
    test_ids: set[str],
    allowed_ids: set[str],
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Load fit/donor/val recordings with guards, verify labels, extract windows."""
    data_dir = Path(data_dir)
    arm_ids = {str(v) for v in manifest["arms"][arm]["patient_ids"]}
    if arm_ids & test_ids:
        raise RuntimeError(f"arm {arm} overlaps TEST ids")
    # A3: verify CSV vs patient .txt label for every patient in arm
    txt_checked = 0
    for pid in sorted(arm_ids, key=int):
        guard_patient(pid, test_ids, allowed_ids)
        row = labels.get(pid)
        if row is None or row["arm"] != arm:
            raise RuntimeError(f"label mapping missing for {pid} ({arm})")
        tpath = data_dir / f"{pid}.txt"
        if not tpath.exists():
            raise RuntimeError(f"missing patient txt: {tpath}")
        raw_txt = parse_patient_txt_label(tpath, pid, test_ids, allowed_ids)
        if raw_txt != row["raw_label"]:
            raise RuntimeError(
                f"A3 disagreement for {pid}: csv={row['raw_label']} "
                f"txt={raw_txt}"
            )
        txt_checked += 1
    # recordings in arm
    arm_recs = sorted(
        [r for r in recs if r["patient_id"] in arm_ids],
        key=lambda r: (r["patient_int"], r["stem"]),
    )
    stats: dict[str, Any] = {
        "arm": arm,
        "patients_label_checked": txt_checked,
        "records_in_arm": len(arm_recs),
        "records_loaded": 0,
        "records_excluded_format": 0,
        "records_excluded_format_details": [],
        "records_hea_mismatch": 0,
        "records_loaded_by_label": {
            "Absent": 0, "Present": 0, "Unknown": 0,
        },
        "records_zero_windows": 0,
        "windows_available_by_class": {"0": 0, "1": 0},
        "unknown_patients_excluded": 0,
        "unknown_records_excluded": 0,
        "windows_flat": 0,
        "windows_nonfinite": 0,
    }
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    for r in arm_recs:
        pid = r["patient_id"]
        guard_patient(pid, test_ids, allowed_ids)
        if pid not in arm_ids:
            raise RuntimeError(f"record {r['stem']} outside arm {arm}")
        row = labels[pid]
        y = row["y"]
        if row["raw_label"] == "Unknown":
            stats["unknown_records_excluded"] += 1
            continue
        wav_path = data_dir / f"{r['stem']}.wav"
        hea_path = data_dir / f"{r['stem']}.hea"
        if not wav_path.exists() or not hea_path.exists():
            raise RuntimeError(f"missing wav/hea for {r['stem']}")
        try:
            x, info = read_wav_checked(wav_path)
        except Exception as exc:
            stats["records_excluded_format"] += 1
            stats["records_excluded_format_details"].append({
                "stem": r["stem"], "error": str(exc)[:200],
            })
            continue
        if not info["ok"]:
            stats["records_excluded_format"] += 1
            stats["records_excluded_format_details"].append({
                "stem": r["stem"], **info,
            })
            continue
        hea = parse_hea(hea_path)
        if (hea["n_sig"] != 1 or hea["fs"] != 4000
                or hea["sampwidth"] != 16
                or hea["location"] != r["location"]
                or hea["n_samples"] != info["n_frames"]):
            stats["records_hea_mismatch"] += 1
        stats["records_loaded"] += 1
        stats["records_loaded_by_label"][row["raw_label"]] += 1
        m, X, es = extract_windows(
            x, pid, r["stem"], r["location"], int(y)
        )
        stats["windows_flat"] += es["n_windows_flat"]
        stats["windows_nonfinite"] += es["n_windows_nonfinite"]
        if not m:
            stats["records_zero_windows"] += 1
            continue
        meta.extend(m)
        wins.append(X)
    stats["windows_available_by_class"] = {
        str(c): sum(1 for m in meta if int(m["y"]) == c) for c in (0, 1)
    }
    for pid in arm_ids:
        if labels[pid]["raw_label"] == "Unknown":
            stats["unknown_patients_excluded"] += 1
    X_all = (np.concatenate(wins, axis=0) if wins
             else np.empty((0, T), dtype=np.float64))
    if len(meta) != len(X_all):
        raise RuntimeError("window metadata/array length mismatch")
    return meta, X_all, stats


def sample_arm(
    arm: str,
    meta: list[dict[str, Any]],
    X: np.ndarray,
    cap_per_class: int,
    seed_arm: int,
    *,
    patient_cap: int = 8,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Protocol 2.4 deterministic sampling: patient cap 8, class cap."""
    chosen_meta: list[dict[str, Any]] = []
    chosen_rows: list[int] = []
    per_class_stats: dict[str, Any] = {}
    for y in (0, 1):
        idx_all = [i for i, m in enumerate(meta) if int(m["y"]) == y]
        # group by patient ascending numeric ID
        by_pid: dict[int, list[int]] = {}
        for i in idx_all:
            by_pid.setdefault(int(meta[i]["patient_int"]), []).append(i)
        rng_pat = np.random.default_rng(int(seed_arm) + y)
        kept: list[int] = []
        n_capped = 0
        for pid_int in sorted(by_pid):
            inds = sorted(
                by_pid[pid_int],
                key=lambda i: (meta[i]["recording_stem"],
                               int(meta[i]["window_start"])),
            )
            if len(inds) > patient_cap:
                n_capped += 1
                pick = rng_pat.choice(
                    len(inds), size=patient_cap, replace=False
                )
                inds = [inds[int(j)] for j in sorted(pick)]
            kept.extend(inds)
        # pool sort by (patient_id numeric, recording_stem, window_start)
        kept_sorted = sorted(
            kept,
            key=lambda i: (int(meta[i]["patient_int"]),
                           meta[i]["recording_stem"],
                           int(meta[i]["window_start"])),
        )
        rng_pool = np.random.default_rng(int(seed_arm) + 100 + y)
        if len(kept_sorted) > cap_per_class:
            pick = rng_pool.choice(
                len(kept_sorted), size=int(cap_per_class), replace=False
            )
            sel = [kept_sorted[int(j)] for j in sorted(pick)]
        else:
            sel = kept_sorted
        sel = sorted(
            sel,
            key=lambda i: (int(meta[i]["patient_int"]),
                           meta[i]["recording_stem"],
                           int(meta[i]["window_start"])),
        )
        chosen_rows.extend(sel)
        per_class_stats[str(y)] = {
            "available_windows": len(idx_all),
            "available_patients": len(by_pid),
            "kept_after_patient_cap": len(kept_sorted),
            "sampled": len(sel),
            "distinct_patients_sampled": len({
                meta[i]["patient_id"] for i in sel
            }),
            "distinct_recordings_sampled": len({
                meta[i]["recording_stem"] for i in sel
            }),
            "patient_cap_seed": int(seed_arm) + y,
            "pool_seed": int(seed_arm) + 100 + y,
            "patients_over_8_capped": int(n_capped),
        }
    # final re-sort by (patient_id, recording_stem, window_start)
    order = sorted(
        range(len(chosen_rows)),
        key=lambda j: (int(meta[chosen_rows[j]]["patient_int"]),
                       meta[chosen_rows[j]]["recording_stem"],
                       int(meta[chosen_rows[j]]["window_start"])),
    )
    chosen_meta: list[dict[str, Any]] = []
    chosen_X_rows: list[np.ndarray] = []
    for pos, j in enumerate(order):
        i = chosen_rows[j]
        m = dict(meta[i])
        m["arm"] = arm
        m["case_index"] = pos
        chosen_meta.append(m)
        chosen_X_rows.append(X[i])
    Xsel = (np.asarray(chosen_X_rows, dtype=np.float64).reshape(-1, T, 1)
            if chosen_X_rows else np.empty((0, T, 1), dtype=np.float64))
    stats = {
        "arm": arm,
        "cap_per_class": int(cap_per_class),
        "patient_cap": int(patient_cap),
        "seed_arm": int(seed_arm),
        "sampled_total": len(chosen_meta),
        "sampled_by_class": {
            str(c): sum(1 for m in chosen_meta if int(m["y"]) == c)
            for c in (0, 1)
        },
        "sampled_patients_by_class": {
            str(c): len({m["patient_id"] for m in chosen_meta
                         if int(m["y"]) == c}) for c in (0, 1)
        },
        "per_class": per_class_stats,
        "per_patient_counts": {
            pid: sum(1 for m in chosen_meta if m["patient_id"] == pid)
            for pid in sorted({m["patient_id"] for m in chosen_meta},
                              key=int)
        },
    }
    return chosen_meta, Xsel, stats
