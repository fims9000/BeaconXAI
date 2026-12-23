"""Guarded PTB-XL v1.0.3 folds-1-9 loader and helpers (TRAIN/validation only).

HARD RULE (protocol 2026-12-26): fold 10 (strat_fold == 10) metadata rows and
signals are never read.  ``filter_folds_csv`` is the *only* function allowed to
touch the raw metadata CSV: it inspects **only** the ``strat_fold`` column and
writes a stripped folds-1-9 CSV.  Every downstream loader rejects any row whose
``strat_fold`` is not in 1..9, any ecg_id outside the frozen folds-1-9 list, and
any path that is not a ``records100`` path.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

FOLDS_1_9 = frozenset(range(1, 10))
ALLOWED_FIELDS = (
    "ecg_id",
    "patient_id",
    "scp_codes",
    "strat_fold",
    "filename_lr",
)
DIAGNOSTIC_SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
ABNORMAL_SUPERCLASSES = ("MI", "STTC", "CD", "HYP")


class Fold10GuardError(RuntimeError):
    """Raised whenever fold-10 data or a non-frozen record is about to be used."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def filter_folds_csv(raw_path: str | os.PathLike[str],
                     out_path: str | os.PathLike[str]) -> dict[str, int]:
    """Stream raw metadata CSV -> folds-1-9-only CSV.

    Only ``strat_fold`` is inspected per row; fold-10 rows are dropped without
    parsing or storing any other field.  Returns row counts (aggregate only).
    """
    raw_path, out_path = Path(raw_path), Path(out_path)
    kept = dropped = 0
    with open(raw_path, "r", newline="", encoding="utf-8") as fin, \
            open(out_path, "w", newline="", encoding="utf-8") as fout:
        reader = csv.reader(fin)
        header = next(reader)
        if "strat_fold" not in header:
            raise ValueError("metadata CSV has no strat_fold column")
        fold_idx = header.index("strat_fold")
        writer = csv.writer(fout)
        writer.writerow(header)
        for row in reader:
            if len(row) <= fold_idx:
                raise ValueError("malformed metadata row")
            fold = int(row[fold_idx])
            if fold == 10:
                dropped += 1
                continue
            if fold not in FOLDS_1_9:
                raise ValueError(f"unexpected strat_fold value: {fold}")
            writer.writerow(row)
            kept += 1
    return {"kept_rows": kept, "dropped_fold10_rows": dropped}


def load_folds1_9_rows(
    stripped_csv: str | os.PathLike[str],
    allowed_ecg_ids: Iterable[int] | None = None,
) -> list[dict[str, Any]]:
    """Load folds-1-9 metadata rows, rejecting fold 10 or unknown ecg_ids."""
    allowed = None if allowed_ecg_ids is None else {int(v) for v in allowed_ecg_ids}
    rows: list[dict[str, Any]] = []
    with open(stripped_csv, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise Fold10GuardError("empty metadata CSV")
        missing = [f for f in ALLOWED_FIELDS if f not in reader.fieldnames]
        if missing:
            raise Fold10GuardError(f"missing metadata columns: {missing}")
        for row in reader:
            fold = int(row["strat_fold"])
            if fold not in FOLDS_1_9:
                # This triggers on 10 as well as any other unexpected fold.
                raise Fold10GuardError(
                    f"fold-10/non-folds-1-9 row rejected (strat_fold={fold})"
                )
            ecg_id = int(row["ecg_id"])
            if allowed is not None and ecg_id not in allowed:
                raise Fold10GuardError(
                    f"ecg_id {ecg_id} not in frozen folds-1-9 list"
                )
            filename_lr = row["filename_lr"].strip()
            check_record_path(filename_lr)
            rows.append({
                "ecg_id": ecg_id,
                "patient_id": int(float(row["patient_id"])),
                "scp_codes": row["scp_codes"],
                "strat_fold": fold,
                "filename_lr": filename_lr,
            })
    return rows


def check_record_path(filename_lr: str) -> None:
    """Reject records500 paths, traversal, or nonexistent-looking paths."""
    p = str(filename_lr).replace("\\", "/")
    if "records500" in p or ".." in p or p.startswith("/"):
        raise Fold10GuardError(f"forbidden record path: {filename_lr!r}")
    if not p.startswith("records100/"):
        raise Fold10GuardError(f"path is not a records100 path: {filename_lr!r}")


def load_scp_statements(path: str | os.PathLike[str]) -> dict[str, str]:
    """Map SCP code -> diagnostic superclass for diagnostic == 1 rows."""
    mapping: dict[str, str] = {}
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "diagnostic_class" not in reader.fieldnames:
            raise ValueError("scp_statements.csv missing diagnostic_class")
        for row in reader:
            code = (row.get("") or row.get("scp_code") or "").strip()
            if not code:
                # fall back to first column
                code = str(next(iter(row.values()), "")).strip()
            try:
                diag_val = float(str(row.get("diagnostic", "0")).strip() or 0)
                diag = int(diag_val == 1.0)
            except ValueError:
                diag = 0
            cls = (row.get("diagnostic_class") or "").strip()
            if diag == 1 and cls in DIAGNOSTIC_SUPERCLASSES:
                mapping[code] = cls
    return mapping


def label_from_scp_codes(
    scp_codes: str,
    scp_map: dict[str, str],
    *,
    min_likelihood: float | None = None,
) -> tuple[int | None, str]:
    """Return (y, status).  y in {0,1} or None with status E1/E2.

    ``min_likelihood`` is only for the descriptive sensitivity analysis and is
    never used by the task.
    """
    codes = ast.literal_eval(scp_codes)
    if not isinstance(codes, dict):
        raise ValueError("scp_codes is not a dict literal")
    classes = set()
    for code, lik in codes.items():
        if min_likelihood is not None and float(lik) < float(min_likelihood):
            continue
        cls = scp_map.get(str(code))
        if cls is not None:
            classes.add(cls)
    abnormal = classes.intersection(ABNORMAL_SUPERCLASSES)
    has_norm = "NORM" in classes
    if not classes or (not abnormal and not has_norm):
        return None, "E1"
    if has_norm and abnormal:
        return None, "E2"
    if has_norm:
        return 0, "NORM"
    return 1, "ABNORMAL"


def read_ptbxl_header(hea_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse a PTB-XL .hea header (folds-1-9 records only)."""
    with open(hea_path, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    if not lines:
        raise ValueError("empty header")
    first = lines[0].split()
    n_sig = int(first[1])
    fs = int(first[2])
    n_samples = int(first[3])
    signal_lines = lines[1:1 + n_sig]
    if len(signal_lines) != n_sig:
        raise ValueError("header signal line count mismatch")
    lead_names = [ln.split()[-1] for ln in signal_lines]
    formats = [ln.split()[1] for ln in signal_lines]
    return {
        "n_sig": n_sig,
        "fs": fs,
        "n_samples": n_samples,
        "lead_names": lead_names,
        "formats": formats,
    }


def read_format16_lead(
    hea_path: str | os.PathLike[str],
    dat_path: str | os.PathLike[str],
    lead_index: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read one lead from a PTB-XL format-16 .dat (interleaved int16).

    Returns the raw lead samples as float64 [T] and the parsed header.
    """
    hdr = read_ptbxl_header(hea_path)
    if hdr["n_sig"] != 12 or hdr["fs"] != 100:
        raise ValueError(f"unexpected header n_sig/fs: {hdr['n_sig']}/{hdr['fs']}")
    if any(f != "16" for f in hdr["formats"]):
        raise ValueError(f"unexpected format: {hdr['formats']}")
    raw = np.fromfile(dat_path, dtype="<i2")
    expected = hdr["n_sig"] * hdr["n_samples"]
    if raw.size != expected:
        raise ValueError(f"dat size {raw.size} != expected {expected}")
    # Sample-major interleaving: each time sample has n_sig channels.
    data = raw.reshape(hdr["n_samples"], hdr["n_sig"])
    return data[:, int(lead_index)].astype(np.float64), hdr


def zscore_window(lead: np.ndarray, t_len: int = 1000) -> np.ndarray:
    """Protocol normalisation: (x - mean) / max(std, 1e-8), population std."""
    x = np.asarray(lead, dtype=np.float64)
    if x.shape != (t_len,):
        raise ValueError(f"expected lead length {t_len}, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("non-finite sample")
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= 1e-12:
        raise ValueError("flatline")
    return (x - mu) / max(sd, 1e-8)


def deterministic_patient_split(patient_id: int | str) -> bool:
    """True => fit, False => donor; protocol §2.4 hash, label-blind."""
    h = int(hashlib.sha256(f"2026122601:{patient_id}".encode()).hexdigest()[:8], 16)
    return (h % 100) < 65


def sample_cap(
    records: list[dict[str, Any]],
    cap_per_class: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Deterministic per-class sampling per protocol §2.5."""
    chosen: list[dict[str, Any]] = []
    for c in (0, 1):
        pool = sorted(
            [r for r in records if int(r["y"]) == c],
            key=lambda r: (int(r["patient_id"]), int(r["ecg_id"])),
        )
        if not pool:
            continue
        k = min(int(cap_per_class), len(pool))
        rng = np.random.default_rng(int(seed_base) + c)
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        chosen.extend(pool[int(i)] for i in idx)
    chosen.sort(key=lambda r: (int(r["patient_id"]), int(r["ecg_id"])))
    return chosen


def download_one(
    base_url: str,
    filename_lr: str,
    cache_dir: Path,
    allowed_ecg_ids: set[int],
    ecg_id: int,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download .hea/.dat for one frozen folds-1-9 record, no overwrite."""
    import urllib.request

    if int(ecg_id) not in allowed_ecg_ids:
        raise Fold10GuardError(f"refusing download of unfrozen ecg_id {ecg_id}")
    check_record_path(filename_lr)
    out = {}
    for ext in (".hea", ".dat"):
        rel = f"{filename_lr}{ext}"
        dest = cache_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{base_url.rstrip('/')}/{rel}"
            last_err = None
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=timeout) as resp:
                        data = resp.read()
                    if not data:
                        raise IOError("empty response")
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                    last_err = None
                    break
                except Exception as exc:  # retry network errors
                    last_err = exc
                    import time as _time
                    _time.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raise IOError(f"download failed for {rel}: {last_err}")
        out[ext.lstrip(".")] = {
            "path": str(dest),
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
        }
    return out


# ---------------------------------------------------------------------------
# Static guard helpers (tested without touching any real fold-10 data)
# ---------------------------------------------------------------------------
def guard_metadata_records(rows: list[dict[str, Any]]) -> None:
    """Raise if any in-memory metadata row is fold 10 or malformed."""
    for r in rows:
        fold = int(r.get("strat_fold", -1))
        if fold not in FOLDS_1_9:
            raise Fold10GuardError(f"row strat_fold={fold} rejected")


def guard_signal_request(record: dict[str, Any], frozen_ids: set[int],
                         mode: str = "TRAIN_VALIDATION") -> None:
    """Reject TEST-mode or fold-10/non-frozen signal access before I/O."""
    if mode != "TRAIN_VALIDATION":
        raise Fold10GuardError(f"mode {mode!r} is not allowed in folds-1-9 preflight")
    if int(record.get("strat_fold", -1)) not in FOLDS_1_9:
        raise Fold10GuardError("fold-10/non-folds-1-9 signal request rejected")
    if int(record.get("ecg_id", -1)) not in frozen_ids:
        raise Fold10GuardError("signal request for unfrozen ecg_id rejected")
    check_record_path(str(record.get("filename_lr", "")))
