"""Shared constants and hard TRAIN-only guards for the MIT-BIH protocol.

Nothing in this module downloads or reads DS2 data.  The DS2 id list is kept
only so that the guard can reject it before any file access.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(__file__).resolve().parent
PROTOCOL_PATH = (
    ROOT / "artifacts" / "external_mitbih_protocol_2026_12_25"
    / "protocol.md"
)
# Historical draft path retained for audit only (never used by runner/TEST).
PROTOCOL_DRAFT = (
    ROOT / "artifacts" / "external_mitbih_protocol_2026_12_25"
    / "PROTOCOL_DRAFT.md"
)
CACHE_DIR = Path("/tmp/opencode/mitdb_ds1")

DS1_RECORDS: tuple[int, ...] = (
    101, 106, 108, 109, 112, 114, 115, 116, 118, 119,
    122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230,
)
# TEST ids are listed ONLY for rejection before freeze.  Never pass these to
# any loader in TRAIN/preflight code.
DS2_RECORDS: tuple[int, ...] = (
    100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
    212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
)
DS2_EXCLUDED_FROM_TEST: tuple[int, ...] = (202,)
TEST_RECORDS_ALLOWED_AFTER_FREEZE: tuple[int, ...] = tuple(
    r for r in DS2_RECORDS if r not in DS2_EXCLUDED_FROM_TEST
)

REQUIRED_SUFFIXES: tuple[str, ...] = (".dat", ".hea", ".atr")

T = 260
HALF_WINDOW = 130
SAMPLING_RATE = 360
LEAD = "MLII"
LEAD_SELECTION = "header_channel_name"
# Legacy draft constant kept for historical scripts/tests only; the amended
# protocol selects MLII by header channel name and does not use fixed index 0.
LEAD_CHANNEL = 0

AAMI_MAP: dict[str, int] = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
    "F": 3,
}
CLASS_NAMES: tuple[str, ...] = ("N", "S", "V", "F")
ALL_MAPPED_SYMBOLS: frozenset[str] = frozenset(AAMI_MAP)

TRAIN_CAP_PER_CLASS = 500
TRAIN_MIN_ELIGIBLE_PER_CLASS = 100
TRAIN_SAMPLE_SEED_BASE = 2026122501
TEST_CAP_PER_CLASS = 20
TEST_SAMPLE_SEED_BASE = 2026122502

TRAIN_SPLIT_SEED = 2026122503
DONOR_SPLIT_SEED = 2026122504
POLICY_SAMPLE_SEED = 2026122505
CASE_SEED = 2026122506
RANDOM_TOP25_SEED = 2026122507
BOOTSTRAP_SEED = 2026122508

POLICY_TRAIN_CAP_PER_CLASS = 50
POLICY_MIN_ROWS = 40
POLICY_MIN_POS = 10
POLICY_MIN_NEG = 10

LENGTHS: tuple[int, ...] = (5, 7, 9, 12, 13, 16, 20, 21, 24, 29, 42, 57, 78)
MODEL_NAME = "logreg_flat"


class DS2AccessError(PermissionError):
    """Raised when any DS2 record id/path is requested before TEST freeze."""


def parse_record_id(value: int | str | Path) -> int:
    """Extract a 3-digit MIT-BIH record id from an id or file path."""
    if isinstance(value, bool):
        raise ValueError(f"invalid record id: {value!r}")
    if isinstance(value, int):
        rid = int(value)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("empty record id/path")
        base = Path(text).name
        m = re.match(r"^(\d{3})(?:$|[._-])", base)
        if m is None:
            m = re.match(r"^(\d{3})", text)
        if m is None:
            raise ValueError(f"cannot parse 3-digit record id from {value!r}")
        rid = int(m.group(1))
    return rid


def guard_train_record(value: int | str | Path) -> int:
    """Return a DS1 record id or reject anything else before file access."""
    rid = parse_record_id(value)
    if rid in DS2_RECORDS:
        raise DS2AccessError(
            f"BLOCKED DS2/TEST record id {rid}: only DS1 TRAIN records are "
            "allowed before protocol freeze/TEST lock"
        )
    if rid not in DS1_RECORDS:
        raise DS2AccessError(
            f"BLOCKED record id {rid}: not in the fixed 22-record DS1 list"
        )
    return rid


def guard_train_path(path: str | Path) -> Path:
    """Guard a TRAIN cache path by its record filename prefix."""
    p = Path(path)
    rid = parse_record_id(p)
    guard_train_record(rid)
    return p


def guard_train_filename(filename: str) -> int:
    rid = parse_record_id(filename)
    guard_train_record(rid)
    if not any(str(filename).endswith(sfx) for sfx in REQUIRED_SUFFIXES):
        raise ValueError(f"unexpected DS1 file suffix: {filename}")
    return rid


def assert_no_ds2_files(directory: str | Path) -> None:
    """Fail if a DS2-looking file is present anywhere in a TRAIN cache."""
    root = Path(directory)
    if not root.exists():
        return
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        m = re.match(r"^(\d{3})(?:$|[._-])", p.name)
        if m and int(m.group(1)) in DS2_RECORDS:
            raise DS2AccessError(
                f"BLOCKED DS2 file present in cache: {p}"
            )


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_config_dict() -> dict[str, Any]:
    return {
        "ds1_records": list(DS1_RECORDS),
        "lead": LEAD,
        "lead_selection": LEAD_SELECTION,
        "sampling_rate": SAMPLING_RATE,
        "T": T,
        "half_window": HALF_WINDOW,
        "window": "[r-130, r+130)",
        "normalisation": "per-beat z-score (population std, floor 1e-8)",
        "aami_map": AAMI_MAP,
        "train_cap_per_class": TRAIN_CAP_PER_CLASS,
        "train_min_eligible_per_class": TRAIN_MIN_ELIGIBLE_PER_CLASS,
        "train_sample_seed_base": TRAIN_SAMPLE_SEED_BASE,
        "train_split_seed": TRAIN_SPLIT_SEED,
        "donor_split_seed": DONOR_SPLIT_SEED,
        "policy_sample_seed": POLICY_SAMPLE_SEED,
        "case_seed": CASE_SEED,
        "random_top25_seed": RANDOM_TOP25_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "lengths": list(LENGTHS),
        "model": MODEL_NAME,
    }


def split_config_hash() -> str:
    return sha256_json(split_config_dict())
