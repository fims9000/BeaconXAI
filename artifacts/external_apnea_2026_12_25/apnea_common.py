"""Shared constants and hard TRAIN-only guards for the Apnea-ECG protocol.

Nothing in this module downloads or reads TEST/hidden data.  The TEST and
hidden record ids are kept only so that guards can reject them before any
file access.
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
    ROOT / "artifacts" / "external_apnea_protocol_2026_12_25"
    / "PROTOCOL_DRAFT.md"
)
CACHE_DIR = Path("/tmp/opencode/apnea_train")

DATABASE = "apnea-ecg"
DATABASE_VERSION = "1.0.0"
BASE_URL = "https://physionet.org/files/apnea-ecg/1.0.0/"
LICENSE = "ODC-BY 1.0"
DOI = "10.13026/C23W2R"

TRAIN_RECORDS: tuple[str, ...] = (
    "a01", "a02", "a03", "a04", "a05", "a06", "a07", "a08", "a09", "a10",
    "a11", "a12", "b01", "b02", "b03", "c01", "c02", "c03", "c04", "c05",
)
# Listed ONLY for rejection before freeze.  Never pass these to any loader in
# TRAIN/preflight code.
TEST_RECORDS: tuple[str, ...] = (
    "a13", "a14", "a15", "a16", "a17", "a18", "a19", "a20",
    "b04", "b05", "c06", "c07", "c08", "c09", "c10",
)
HIDDEN_RECORDS: tuple[str, ...] = tuple(f"x{i:02d}" for i in range(1, 36))
LABELLED_RECORDS: tuple[str, ...] = tuple(
    sorted(TRAIN_RECORDS + TEST_RECORDS)
)

REQUIRED_SUFFIXES: tuple[str, ...] = (".hea", ".dat", ".apn")

# Fixed record-disjoint machine split inside TRAIN (§2.3).
FIT_RECORDS: tuple[str, ...] = (
    "a01", "a02", "a03", "a04", "a05", "a06", "a07", "a08",
    "b01", "b02", "c01", "c02", "c03", "c04",
)
DONOR_RECORDS: tuple[str, ...] = ("a09", "a10", "c05")
VAL_RECORDS: tuple[str, ...] = ("a11", "a12", "b03")

# Preprocessing (§2.4).
SAMPLING_RATE = 100
TARGET_FS = 25
DECIM = 4
MINUTE_SAMPLES = 6000  # 60 s at 100 Hz
T = 1500               # 60 s at 25 Hz
N_SEGMENTS_SALIENCY = 12

# Sampling caps and seeds (§2.5).
TRAIN_CAP_PER_CLASS = 300
TRAIN_SAMPLE_SEED_BASE = 2026122601
DONOR_CAP_PER_CLASS = 100
DONOR_SAMPLE_SEED_BASE = 2026122603
TEST_CAP_PER_CLASS = 30
TEST_SAMPLE_SEED_BASE = 2026122602
POLICY_VA_CAP_PER_CLASS = 100
POLICY_VA_SAMPLE_SEED_BASE = 2026122605
CASE_SEED_BASE = 2026122606
RANDOM_TOP25_SEED = 2026122607
BOOTSTRAP_SEED = 2026122608

POLICY_MIN_ROWS = 40
POLICY_MIN_POS = 10
POLICY_MIN_NEG = 10

# Frozen BeaconConfig (§4.1).
LENGTHS: tuple[int, ...] = (150, 225, 330, 450)
BUDGET = 25
N_RANDOM = 100
SPECIFICITY_THRESHOLD = 0.10
TAPER = 2
NOISE_STD_FRACTION = 0.10
NOISE_REPEATS = 5
DELAY_FRACTION = 0.10
MAX_CHANGED_FRACTION = 0.35
MAX_INTERVALS = 1
BEAM_WIDTH = 15
MIN_MASK_FRACTION = 0.10
CANDIDATE_SELECTION = "gate_blind_length"
SELECTOR = "pre_edit_saliency"
MODEL_NAME = "logreg_flat"


class ApneaAccessError(PermissionError):
    """Raised when any TEST/hidden/unknown record is requested."""


_RECORD_RE = re.compile(r"^([abcx])(\d{2})(?:$|[._-])")


def parse_record_id(value: str | Path) -> str:
    """Extract a lowercase record id (e.g. 'a01') from an id or path."""
    if isinstance(value, bool):
        raise ValueError(f"invalid record id: {value!r}")
    text = str(value).strip()
    if not text:
        raise ValueError("empty record id/path")
    base = Path(text).name
    m = _RECORD_RE.match(base)
    if m is None:
        raise ValueError(f"cannot parse apnea record id from {value!r}")
    return f"{m.group(1)}{m.group(2)}"


def guard_train_record(value: str | Path) -> str:
    """Return a TRAIN record id or reject anything else before file access."""
    rid = parse_record_id(value)
    if rid in HIDDEN_RECORDS or rid.startswith("x"):
        raise ApneaAccessError(
            f"BLOCKED hidden/unlabelled record id {rid!r}: hidden records "
            "are never downloaded or opened"
        )
    if rid in TEST_RECORDS:
        raise ApneaAccessError(
            f"BLOCKED TEST record id {rid!r}: only the 20 TRAIN records are "
            "allowed before protocol freeze/TEST lock"
        )
    if rid not in TRAIN_RECORDS:
        raise ApneaAccessError(
            f"BLOCKED record id {rid!r}: not in the fixed 20-record TRAIN list"
        )
    return rid


def guard_train_path(path: str | Path) -> Path:
    """Guard a TRAIN cache path by its record filename prefix."""
    p = Path(path)
    guard_train_record(p)
    return p


def guard_train_filename(filename: str) -> str:
    rid = guard_train_record(filename)
    if not any(str(filename).endswith(sfx) for sfx in REQUIRED_SUFFIXES):
        raise ValueError(f"unexpected apnea file suffix: {filename}")
    return rid


def assert_no_forbidden_files(directory: str | Path) -> None:
    """Fail if any TEST/hidden-looking record file is in a TRAIN cache."""
    root = Path(directory)
    if not root.exists():
        return
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        m = _RECORD_RE.match(p.name)
        if not m:
            continue
        rid = f"{m.group(1)}{m.group(2)}"
        if rid not in TRAIN_RECORDS:
            raise ApneaAccessError(
                f"BLOCKED forbidden record file present in cache: {p}"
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
        "train_records": list(TRAIN_RECORDS),
        "fit_records": list(FIT_RECORDS),
        "donor_records": list(DONOR_RECORDS),
        "val_records": list(VAL_RECORDS),
        "sampling_rate": SAMPLING_RATE,
        "target_fs": TARGET_FS,
        "decim": DECIM,
        "minute_samples": MINUTE_SAMPLES,
        "T": T,
        "normalisation": "per-window z-score (population std, floor 1e-8)",
        "label_rule": "apn annotation at minute start; A->1, N->0, others drop",
        "train_cap_per_class": TRAIN_CAP_PER_CLASS,
        "train_sample_seed_base": TRAIN_SAMPLE_SEED_BASE,
        "donor_cap_per_class": DONOR_CAP_PER_CLASS,
        "donor_sample_seed_base": DONOR_SAMPLE_SEED_BASE,
        "test_cap_per_class": TEST_CAP_PER_CLASS,
        "test_sample_seed_base": TEST_SAMPLE_SEED_BASE,
        "policy_va_cap_per_class": POLICY_VA_CAP_PER_CLASS,
        "policy_va_sample_seed_base": POLICY_VA_SAMPLE_SEED_BASE,
        "case_seed_base": CASE_SEED_BASE,
        "random_top25_seed": RANDOM_TOP25_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "lengths": list(LENGTHS),
        "budget": BUDGET,
        "n_random": N_RANDOM,
        "specificity_threshold": SPECIFICITY_THRESHOLD,
        "taper": TAPER,
        "noise_std_fraction": NOISE_STD_FRACTION,
        "noise_repeats": NOISE_REPEATS,
        "delay_fraction": DELAY_FRACTION,
        "max_changed_fraction": MAX_CHANGED_FRACTION,
        "max_intervals": MAX_INTERVALS,
        "beam_width": BEAM_WIDTH,
        "min_mask_fraction": MIN_MASK_FRACTION,
        "candidate_selection": CANDIDATE_SELECTION,
        "selector": SELECTOR,
        "model": MODEL_NAME,
    }


def split_config_hash() -> str:
    return sha256_json(split_config_dict())
