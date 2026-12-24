"""Guarded PhysioNet/CinC Challenge 2017 loader (TRAIN-only preflight).

HARD RULE: TEST records (split 80-99) signal bodies are NEVER extracted or
read before protocol lock/commit.  The zip archive is kept in cache outside
git; extraction opens ONLY members whose record id is in the frozen
fit/donor/val eligible N/A set.  Every signal load goes through
``guard_not_test`` which rejects any TEST/unknown record.
"""
from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path
from typing import Any, Iterable

SALT = "2026122601:cinc2017:"
ZIP_REL = "training2017.zip"
ZIP_URL = "https://physionet.org/files/challenge-2017/1.0.0/training2017.zip"
ZIP_BYTES = 99226822
ZIP_SHA256 = "25fdbab36bb6724b66a4d2c26ff89f6b9d6ff87e6aed714d24cf5bf071cd1255"
ZIP_MULTIPART_ETAG = "0b7e9b10a089af28f5b1c941f22ff138-12"
REF_URL = "https://physionet.org/files/challenge-2017/1.0.0/REFERENCE-v3.csv"
REF_SHA256 = "ae517e474b0bc89a7517ad876b5b4dadc6c94f680d0665c04746db9432df855b"
REF_ROWS = 8528

ARM_RANGES = {
    "fit": range(0, 58),
    "donor": range(58, 70),
    "val": range(70, 80),
    "TEST": range(80, 100),
}
ZIP_PREFIX = "training2017/"
EXPECTED_COUNTS = {
    "fit": {"records": 4989, "N": 2946, "A": 484, "O": 1402, "~": 157,
            "eligible": 3430},
    "donor": {"records": 1035, "N": 644, "A": 80, "O": 277, "~": 34,
              "eligible": 724},
    "val": {"records": 835, "N": 507, "A": 66, "O": 234, "~": 28,
            "eligible": 573},
    "TEST": {"records": 1669, "N": 979, "A": 128, "O": 502, "~": 60,
             "eligible": 1107},
}
ELIGIBLE_LABELS = {"N": 0, "A": 1}


class TestGuardError(RuntimeError):
    """Raised on any attempt to access a TEST or non-allowed record."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_hash(rec: str) -> int:
    return int(
        hashlib.sha256((SALT + rec).encode()).hexdigest()[:8], 16
    ) % 100


def arm_of(rec: str) -> str:
    h = record_hash(rec)
    for arm, rng in ARM_RANGES.items():
        if h in rng:
            return arm
    raise ValueError(f"record {rec} hash {h} outside split")


def guard_not_test(
    rec: str,
    allowed_ids: Iterable[str] | None = None,
    mode: str = "TRAIN_VALIDATION",
) -> str:
    """Reject any TEST-arm or non-allowed record before signal access."""
    if mode not in ("TRAIN_VALIDATION", "TEST_LOCKED"):
        raise TestGuardError(f"unknown mode {mode}")
    arm = arm_of(rec)
    if arm == "TEST":
        raise TestGuardError(
            f"TEST record {rec} signal access is forbidden pre-lock"
        )
    if allowed_ids is not None and rec not in set(allowed_ids):
        raise TestGuardError(f"record {rec} is not in the frozen arm list")
    return arm


def verify_reference(path: str | os.PathLike[str]) -> list[tuple[str, str]]:
    path = Path(path)
    got = sha256_file(path)
    if got != REF_SHA256:
        raise RuntimeError(
            f"REFERENCE-v3.csv SHA mismatch: {got} != {REF_SHA256}"
        )
    rows: list[tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 2:
                raise ValueError(f"malformed reference row: {line!r}")
            rows.append((parts[0], parts[1]))
    if len(rows) != REF_ROWS or len({r for r, _ in rows}) != REF_ROWS:
        raise ValueError(f"reference rows {len(rows)} != {REF_ROWS}")
    return rows


def verify_zip(path: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(path)
    size = path.stat().st_size
    if size != ZIP_BYTES:
        raise RuntimeError(f"zip size {size} != {ZIP_BYTES}")
    sha = sha256_file(path)
    if sha != ZIP_SHA256:
        raise RuntimeError(f"zip SHA mismatch: {sha} != {ZIP_SHA256}")
    # Also verify S3 multipart ETag (8 MiB part size) as an upstream check.
    part = 8 * 1024 * 1024
    h = hashlib.md5()
    nparts = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(part)
            if not chunk:
                break
            h.update(hashlib.md5(chunk).digest())
            nparts += 1
    etag = f"{h.hexdigest()}-{nparts}"
    if etag != ZIP_MULTIPART_ETAG:
        raise RuntimeError(f"zip ETag mismatch: {etag} != {ZIP_MULTIPART_ETAG}")
    return {"size": size, "sha256": sha, "multipart_etag": etag,
            "parts": nparts}


def split_targets(
    rows: list[tuple[str, str]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Label-blind hash split; returns eligible N/A lists + arm counts."""
    arms: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("fit", "donor", "val", "TEST")
    }
    counts: dict[str, dict[str, Any]] = {
        k: {"records": 0, "N": 0, "A": 0, "O": 0, "~": 0, "eligible": 0}
        for k in ("fit", "donor", "val", "TEST")
    }
    for rec, lab in rows:
        arm = arm_of(rec)
        counts[arm]["records"] += 1
        if lab not in counts[arm]:
            raise ValueError(f"unexpected label {lab!r} for {rec}")
        counts[arm][lab] += 1
        if lab in ELIGIBLE_LABELS:
            counts[arm]["eligible"] += 1
            arms[arm].append({"record_id": rec, "y": ELIGIBLE_LABELS[lab]})
    for arm in counts:
        exp = EXPECTED_COUNTS[arm]
        if counts[arm] != exp:
            raise RuntimeError(
                f"split count mismatch for {arm}: {counts[arm]} != {exp}"
            )
    for arm, lst in arms.items():
        lst.sort(key=lambda r: r["record_id"])
    return arms, counts


def split_fingerprints(
    arms: dict[str, list[dict[str, Any]]]
) -> dict[str, str]:
    out = {}
    for arm, lst in arms.items():
        if arm == "TEST":
            # keep metadata-only id fingerprint for docs; never signal read
            pass
        text = "\n".join(sorted(r["record_id"] for r in lst))
        out[arm] = hashlib.sha256(text.encode()).hexdigest()
    return out


def extract_preflight(
    zip_path: str | os.PathLike[str],
    cache_root: str | os.PathLike[str],
    arms: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Extract ONLY fit/donor/val eligible N/A .mat/.hea members."""
    zip_path = Path(zip_path)
    rec_dir = Path(cache_root) / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    allowed = {
        arm: {r["record_id"] for r in arms[arm]}
        for arm in ("fit", "donor", "val")
    }
    all_allowed = set().union(*allowed.values())
    if any(record_hash(r) >= 80 for r in all_allowed):
        raise TestGuardError("allowed set contains TEST record")
    manifest: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for arm in ("fit", "donor", "val"):
            for r in arms[arm]:
                rec = r["record_id"]
                guard_not_test(rec, all_allowed, mode="TRAIN_VALIDATION")
                if arm_of(rec) != arm:
                    raise RuntimeError(f"arm mismatch for {rec}")
                for ext in ("mat", "hea"):
                    member = f"{ZIP_PREFIX}{rec}.{ext}"
                    if member not in names:
                        raise RuntimeError(f"missing zip member {member}")
                    dest = rec_dir / f"{rec}.{ext}"
                    if not dest.exists():
                        data = zf.read(member)
                        dest.write_bytes(data)
                    manifest.append({
                        "arm": arm,
                        "record_id": rec,
                        "y": int(r["y"]),
                        "file": f"records/{rec}.{ext}",
                        "member": member,
                        "bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                    })
    if any(record_hash(m["record_id"]) >= 80 for m in manifest):
        raise TestGuardError("TEST record leaked into extraction manifest")
    return {
        "n_files": len(manifest),
        "n_records": len(all_allowed),
        "arms": {
            arm: {
                "records": len(allowed[arm]),
                "N": sum(1 for r in arms[arm] if r["y"] == 0),
                "A": sum(1 for r in arms[arm] if r["y"] == 1),
            }
            for arm in ("fit", "donor", "val")
        },
        "files": manifest,
    }


def parse_hea(path: str | os.PathLike[str], rec: str) -> dict[str, Any]:
    lines = [
        ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(lines) < 2:
        raise ValueError("short header")
    f0 = lines[0].split()
    if f0[0] != rec:
        raise ValueError(f"header record {f0[0]} != {rec}")
    n_sig = int(f0[1])
    fs = float(f0[2])
    n_samp = int(f0[3])
    if n_sig != 1 or fs != 300.0:
        raise ValueError(f"unexpected header n_sig={n_sig} fs={fs}")
    return {"n_sig": n_sig, "fs": fs, "n_samp": n_samp,
            "signal_line": lines[1]}


def load_record_mat(
    rec_dir: str | os.PathLike[str], rec: str,
) -> tuple[list[float], float, int]:
    """Load guarded fit/donor/val record signal. Returns raw 1-D values."""
    guard_not_test(rec, mode="TRAIN_VALIDATION")
    import numpy as np
    import scipy.io as sio

    rec_dir = Path(rec_dir)
    hdr = parse_hea(rec_dir / f"{rec}.hea", rec)
    mat = sio.loadmat(str(rec_dir / f"{rec}.mat"))
    if "val" not in mat:
        raise ValueError("mat has no 'val' variable")
    arr = np.asarray(mat["val"]).reshape(-1)
    if arr.size != int(hdr["n_samp"]):
        raise ValueError(
            f"length mismatch val={arr.size} header={hdr['n_samp']}"
        )
    # format 16 header gain 1000/mV is scalar here; z-scoring removes scale.
    return arr.astype(np.float64), float(hdr["fs"]), int(hdr["n_samp"])


def cache_paths(cache_root: str | os.PathLike[str]) -> dict[str, Path]:
    root = Path(cache_root)
    return {
        "root": root,
        "zip": root / ZIP_REL,
        "reference": root / "REFERENCE-v3.csv",
        "records": root / "records",
        "frozen": root / "frozen_artifacts",
    }
