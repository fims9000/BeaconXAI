"""Guarded UCI 283 (ADL wrist accelerometer) loader, split, windowing.

HARD RULE (protocol 2026-12-26): TEST subjects {f1, m3, m5} are never opened,
read, hashed or parsed before SHA lock.  The archive contains TEST members, so
every read goes through ``read_member_guarded`` which parses and validates the
member name, rejects TEST/unfrozen/unknown volunteers and *_MODEL/unknown
folders BEFORE any ``zipfile.ZipFile.read`` call.

Only central-directory names/sizes (metadata) and documentation
(README.txt/MANUAL.txt) are inspected for the split/fs/layout checks.  Only
canonical non-MODEL selected-activity files of fit/donor/val volunteers are
read in this TRAIN-only preflight.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ZIP_BASE_DIR = "HMP_Dataset"
MANUAL_MEMBER = "HMP_Dataset/MANUAL.txt"
README_MEMBER = "HMP_Dataset/README.txt"
FS_HZ = 32
T = 80
RAW_CHANNELS = 3
SPLIT_SALT = "2026122604:uci283:"

EXPECTED_VOLUNTEERS = [f"f{i}" for i in range(1, 6)] + [
    f"m{i}" for i in range(1, 12)
]
EXPECTED_VOLUNTEER_SET = set(EXPECTED_VOLUNTEERS)
KNOWN_ACTIVITIES = {
    "brush_teeth", "climb_stairs", "comb_hair", "descend_stairs", "drink_glass",
    "eat_meat", "eat_soup", "getup_bed", "liedown_bed", "pour_water",
    "sitdown_chair", "standup_chair", "use_telephone", "walk",
}
AMBULATION = {"walk", "climb_stairs", "descend_stairs"}
SEDENTARY = {"sitdown_chair", "standup_chair", "eat_meat"}
SELECTED_ACTIVITIES = AMBULATION | SEDENTARY
IGNORED_ACTIVITIES = KNOWN_ACTIVITIES - SELECTED_ACTIVITIES
LABEL_MAP = {**{a: 1 for a in AMBULATION}, **{a: 0 for a in SEDENTARY}}

CANONICAL_FOLDER = {
    "brush_teeth": "Brush_teeth",
    "climb_stairs": "Climb_stairs",
    "comb_hair": "Comb_hair",
    "descend_stairs": "Descend_stairs",
    "drink_glass": "Drink_glass",
    "eat_meat": "Eat_meat",
    "eat_soup": "Eat_soup",
    "getup_bed": "Getup_bed",
    "liedown_bed": "Liedown_bed",
    "pour_water": "Pour_water",
    "sitdown_chair": "Sitdown_chair",
    "standup_chair": "Standup_chair",
    "use_telephone": "Use_telephone",
    "walk": "Walk",
}
MODEL_FOLDER = {a: f"{CANONICAL_FOLDER[a]}_MODEL" for a in KNOWN_ACTIVITIES}
FOLDER_TO_ACTIVITY = {v: k for k, v in CANONICAL_FOLDER.items()}
FOLDER_TO_ACTIVITY.update({v: k for k, v in MODEL_FOLDER.items()})

EXPECTED_SPLIT = {
    "fit": {"f2", "f3", "f4", "m1", "m10", "m11", "m2", "m7"},
    "donor": {"f5", "m4", "m6"},
    "val": {"m8", "m9"},
    "TEST": {"f1", "m3", "m5"},
}
EXPECTED_SPLIT_SUBJECT_HASHES = {
    "fit": "bb70f5346073c71bfd1ebefde99419b043df190b3bb19f05d4c53ceafb8af3e9",
    "donor": "1053cfe7dfe3f3fea4e178a1c6a71827403a2ad87c761f8fa269005d3182fc3f",
    "val": "7b50ca9cdeeaff292b6fd05cbc102c0e3b2f9a2c3501a474c507ce734ee00c8c",
    "TEST": "689b3065086b699a94a5cb5eb6776fa9961c53c31779b5679cd32b90e1f38c60",
}
CAPS = {"fit": 300, "donor": 60, "val": 60, "TEST": 30}
CAP_SEED_BASE = {
    "fit": 2026122801,
    "donor": 2026122802,
    "val": 2026122803,
    "TEST": 2026122804,
}
MODEL_SEED = 20261219
BOOTSTRAP_SEED = 2026122805

# Strict documented filename: Accelerometer-[START_TIME]-[HMP]-[VOLUNTEER].txt
# START_TIME = YYYY-MM-DD-HH-MM-SS, VOLUNTEER = [fm]N with canonical known IDs.
_FILENAME_RE = re.compile(
    r"^Accelerometer-(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})-"
    r"([a-z_]+)-([fm][1-9][0-9]*)\.txt$"
)


class TestSubjectGuardError(RuntimeError):
    """Raised when a TEST/unfrozen/unknown member is requested pre-lock."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subject_sort_key(s: str) -> tuple[int, str]:
    s = str(s)
    if len(s) > 1 and s[0] in "fm" and s[1:].isdigit():
        return (0 if s[0] == "f" else 1, f"{int(s[1:]):04d}")
    return (2, s)


def parse_member_name(member: str) -> dict[str, Any]:
    """Strictly parse HMP_Dataset/<folder>/Accelerometer-...-<act>-<vol>.txt.

    Raises ValueError on any deviation from the documented layout/convention
    (no fuzzy matching, no suffix stripping).
    """
    if not isinstance(member, str) or ".." in member or member.startswith("/"):
        raise ValueError(f"unsafe member path {member!r}")
    parts = member.split("/")
    if len(parts) != 3 or parts[0] != ZIP_BASE_DIR:
        raise ValueError(f"unexpected member layout {member!r}")
    folder, base = parts[1], parts[2]
    if folder not in FOLDER_TO_ACTIVITY:
        raise ValueError(f"unknown folder {folder!r} in {member!r}")
    m = _FILENAME_RE.match(base)
    if not m:
        raise ValueError(f"unparseable filename {base!r}")
    ts, act, vol = m.groups()
    if act not in KNOWN_ACTIVITIES:
        raise ValueError(f"unknown activity {act!r}")
    if vol not in EXPECTED_VOLUNTEER_SET:
        raise ValueError(f"volunteer outside 16 known IDs: {vol!r}")
    expected_activity = FOLDER_TO_ACTIVITY[folder]
    if act != expected_activity:
        raise ValueError(
            f"folder/activity mismatch: folder={folder!r} filename_activity={act!r}"
        )
    is_model = folder == MODEL_FOLDER[act]
    return {
        "member": member,
        "folder": folder,
        "is_model": bool(is_model),
        "timestamp": ts,
        "activity": act,
        "volunteer": vol,
        "label": int(LABEL_MAP[act]) if act in LABEL_MAP else None,
    }


def deterministic_subject_split(
    volunteers: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Label-blind protocol hash split: rank sha256(salt + id) ascending.

    First 8 fit, next 3 donor, next 2 val, last 3 TEST.
    """
    vols = sorted(set(volunteers if volunteers is not None else EXPECTED_VOLUNTEERS))
    if set(vols) != EXPECTED_VOLUNTEER_SET:
        raise ValueError(
            f"volunteer set differs from 16 expected IDs: "
            f"missing={sorted(EXPECTED_VOLUNTEER_SET - set(vols))}, "
            f"extra={sorted(set(vols) - EXPECTED_VOLUNTEER_SET)}"
        )
    digests = {
        v: hashlib.sha256(f"{SPLIT_SALT}{v}".encode("utf-8")).hexdigest()
        for v in vols
    }
    ranked = sorted(vols, key=lambda v: digests[v])
    if len({digests[v] for v in ranked}) != len(ranked):
        raise ValueError("hash collision in subject split")
    arms = {
        "fit": ranked[:8],
        "donor": ranked[8:11],
        "val": ranked[11:13],
        "TEST": ranked[13:],
    }
    arm_hashes = {
        k: hashlib.sha256("\n".join(sorted(v)).encode("utf-8")).hexdigest()
        for k, v in arms.items()
    }
    matches = all(set(arms[k]) == EXPECTED_SPLIT[k] for k in EXPECTED_SPLIT)
    hashes_match = all(
        arm_hashes[k] == EXPECTED_SPLIT_SUBJECT_HASHES[k] for k in EXPECTED_SPLIT
    )
    return {
        "salt": SPLIT_SALT,
        "rule": (
            "rank subjects ascending by sha256(salt+subject); "
            "first 8 fit, next 3 donor, next 2 val, last 3 TEST"
        ),
        "digests": digests,
        "ranked": ranked,
        "arms": arms,
        "arm_hashes": arm_hashes,
        "matches_protocol_expected": bool(matches and hashes_match),
        "test_volunteers": list(arms["TEST"]),
    }


def list_zip_layout(zip_path: Path) -> dict[str, Any]:
    """List archive central-directory metadata only; never read member bytes."""
    docs: dict[str, dict[str, Any]] = {}
    data_members: list[dict[str, Any]] = []
    unparseable: list[dict[str, Any]] = []
    non_data_files: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.filename.endswith("/")]
    for info in infos:
        name = info.filename
        if name in (MANUAL_MEMBER, README_MEMBER):
            docs[name] = {"bytes": int(info.file_size)}
            continue
        base = name.rsplit("/", 1)[-1]
        if not (name.startswith(ZIP_BASE_DIR + "/") and base.startswith("Accelerometer-")):
            non_data_files.append({"member": name, "bytes": int(info.file_size)})
            continue
        try:
            parsed = parse_member_name(name)
        except ValueError as exc:
            unparseable.append({
                "member": name,
                "bytes": int(info.file_size),
                "reason": str(exc),
            })
            continue
        parsed["bytes"] = int(info.file_size)
        data_members.append(parsed)

    folders = sorted({m["folder"] for m in data_members} |
                     {"_".join(u["member"].split("/")[1:2]) for u in unparseable})
    model_members = [m for m in data_members if m["is_model"]]
    canonical = [m for m in data_members if not m["is_model"]]
    volunteers = sorted({m["volunteer"] for m in data_members}, key=subject_sort_key)
    activities = sorted({m["activity"] for m in data_members})
    parse_split = deterministic_subject_split(EXPECTED_VOLUNTEERS)
    arm_of = {v: arm for arm, vs in parse_split["arms"].items() for v in vs}
    for m in data_members:
        m["arm"] = arm_of.get(m["volunteer"], None)
    for m in model_members:
        m["arm"] = arm_of.get(m["volunteer"], None)
    unparseable_selected = [
        u for u in unparseable
        if any(
            f"-{a}-" in u["member"] for a in SELECTED_ACTIVITIES
        )
    ]
    return {
        "zip_path": str(zip_path),
        "zip_sha256": sha256_file(zip_path),
        "zip_bytes": int(zip_path.stat().st_size),
        "n_members_non_dir": len(infos),
        "docs": docs,
        "non_data_files": sorted(non_data_files, key=lambda x: x["member"]),
        "data_members": sorted(data_members, key=lambda x: x["member"]),
        "model_members": sorted(model_members, key=lambda x: x["member"]),
        "canonical_members": sorted(canonical, key=lambda x: x["member"]),
        "unparseable_members": sorted(unparseable, key=lambda x: x["member"]),
        "unparseable_selected_activity_members": sorted(
            unparseable_selected, key=lambda x: x["member"]
        ),
        "folders_seen": folders,
        "n_data_files_parsed": len(data_members),
        "n_model_files_parsed": len(model_members),
        "n_canonical_files_parsed": len(canonical),
        "n_unparseable_members": len(unparseable),
        "volunteers_seen": volunteers,
        "activities_seen": activities,
        "layout_strict_pass": bool(len(unparseable) == 0 and len(model_members) == 0),
        "layout_deviations": {
            "model_folders_present": sorted({m["folder"] for m in model_members}),
            "n_model_files": len(model_members),
            "n_unparseable_members": len(unparseable),
            "n_unparseable_selected_activity": len(unparseable_selected),
            "unparseable_reason_counts": _reason_counts(unparseable),
        },
    }


def _reason_counts(items: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        key = str(it.get("reason", ""))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def guard_volunteer_request(
    volunteer: str,
    allowed_volunteers: set[str] | list[str] | tuple[str, ...],
    *,
    mode: str = "TRAIN_VALIDATION",
    test_volunteers: set[str] | list[str] | tuple[str, ...] | None = None,
) -> None:
    """Reject TEST/unfrozen/unknown volunteer access before any I/O."""
    vol = str(volunteer)
    if mode != "TRAIN_VALIDATION":
        raise TestSubjectGuardError(
            f"only TRAIN_VALIDATION access permitted before SHA lock (mode={mode!r})"
        )
    test_set = (
        set(map(str, test_volunteers))
        if test_volunteers is not None else set(EXPECTED_SPLIT["TEST"])
    )
    if vol in test_set:
        raise TestSubjectGuardError(
            f"refusing TEST volunteer {vol!r} before SHA lock"
        )
    if vol not in EXPECTED_VOLUNTEER_SET:
        raise TestSubjectGuardError(f"refusing unknown volunteer {vol!r}")
    if vol not in set(map(str, allowed_volunteers)):
        raise TestSubjectGuardError(f"refusing unfrozen volunteer {vol!r}")
    if any(ch in vol for ch in "/\\") or ".." in vol:
        raise TestSubjectGuardError(f"refusing unsafe volunteer {vol!r}")


def guard_member_for_read(
    member: str,
    allowed_volunteers: set[str] | list[str] | tuple[str, ...],
    *,
    test_volunteers: set[str] | list[str] | tuple[str, ...] | None = None,
    require_selected_activity: bool = True,
) -> dict[str, Any]:
    """Parse+guard a member BEFORE reading; rejects unknown/MODEL/TEST."""
    try:
        parsed = parse_member_name(member)
    except ValueError as exc:
        raise TestSubjectGuardError(str(exc)) from exc
    guard_volunteer_request(
        parsed["volunteer"], allowed_volunteers,
        test_volunteers=test_volunteers,
    )
    if parsed["is_model"]:
        raise TestSubjectGuardError(
            f"refusing *_MODEL member before protocol reconciliation: {member!r}"
        )
    if require_selected_activity and parsed["activity"] not in SELECTED_ACTIVITIES:
        raise TestSubjectGuardError(
            f"refusing non-selected activity member: {member!r}"
        )
    return parsed


def read_member_guarded(
    zf: zipfile.ZipFile,
    member: str,
    allowed_volunteers: set[str] | list[str] | tuple[str, ...],
    *,
    test_volunteers: set[str] | list[str] | tuple[str, ...] | None = None,
    require_selected_activity: bool = True,
) -> tuple[dict[str, Any], bytes]:
    """Guard first (parse + TEST/unknown/MODEL checks), then read one member."""
    parsed = guard_member_for_read(
        member, allowed_volunteers,
        test_volunteers=test_volunteers,
        require_selected_activity=require_selected_activity,
    )
    return parsed, zf.read(member)


def parse_signal_bytes(raw: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse one documented 3-column numeric trial (no header/time column)."""
    text = raw.decode("utf-8", errors="strict")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() != ""]
    if not lines:
        raise ValueError("empty signal file")
    rows = []
    for i, ln in enumerate(lines):
        toks = ln.replace(",", " ").split()
        if len(toks) != RAW_CHANNELS:
            raise ValueError(
                f"row {i}: expected {RAW_CHANNELS} numeric columns, got {len(toks)}"
            )
        rows.append([float(t) for t in toks])
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != RAW_CHANNELS:
        raise ValueError(f"expected (N,3), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite signal values")
    meta = {
        "n_samples": int(arr.shape[0]),
        "coded_min": float(arr.min()),
        "coded_max": float(arr.max()),
        "integer_coded": bool(np.allclose(arr, np.rint(arr))),
        "coded_in_0_63": bool(arr.min() >= 0.0 and arr.max() <= 63.0),
    }
    return arr, meta


def magnitude_decoded_g(arr: np.ndarray) -> np.ndarray:
    """Magnitude from MANUAL §4.2 coded->real mapping (in g units).

    coded 0..63 -> -1.5g..+1.5g; multiplying by a common g constant cancels in
    z-score, so g-units are sufficient.  The affine offset DOES matter, so raw
    coded columns must not be used directly for magnitude.
    """
    real_g = -1.5 + (np.asarray(arr, dtype=np.float64) / 63.0) * 3.0
    return np.sqrt(np.sum(real_g * real_g, axis=1))


def window_file_magnitude(
    raw: bytes,
    parsed: dict[str, Any],
    *,
    t_len: int = T,
) -> dict[str, Any]:
    """Parse file, per-file z-score magnitude, non-overlapping T=80 windows.

    Files with < t_len samples contribute no window; remainder is dropped
    (no padding/cropping/concatenation).  Degenerate std_pop <= 1e-12 files are
    excluded.
    """
    arr, meta = parse_signal_bytes(raw)
    n = int(arr.shape[0])
    mag = magnitude_decoded_g(arr)
    exclusions = {
        "file_shorter_than_T": bool(n < t_len),
        "remainder_samples_dropped": int(n % t_len),
        "degenerate_std_pop_le_1e-12": False,
    }
    if n < t_len:
        return {
            "parsed": parsed, "signal_meta": meta, "X": np.zeros((0, t_len)),
            "windows": [], "exclusions": exclusions,
            "file_mean": None, "file_std_pop": None,
        }
    mu = float(mag.mean())
    sd = float(mag.std(axis=0))  # population std (ddof=0), per file
    if not (sd > 1e-12):
        exclusions["degenerate_std_pop_le_1e-12"] = True
        return {
            "parsed": parsed, "signal_meta": meta, "X": np.zeros((0, t_len)),
            "windows": [], "exclusions": exclusions,
            "file_mean": mu, "file_std_pop": sd,
        }
    z = (mag - mu) / sd
    n_win = n // t_len
    X = z[: n_win * t_len].reshape(n_win, t_len)
    windows = [
        {
            "subject": parsed["volunteer"],
            "activity": parsed["activity"],
            "y": int(parsed["label"]),
            "member": parsed["member"],
            "window_index": int(k),
            "file_window_index": int(k),
        }
        for k in range(n_win)
    ]
    return {
        "parsed": parsed, "signal_meta": meta, "X": X, "windows": windows,
        "exclusions": exclusions, "file_mean": mu, "file_std_pop": sd,
    }


def sample_cap(
    records: list[dict[str, Any]],
    cap_per_class: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Deterministic per-class cap via default_rng(seed_base + class)."""
    chosen: list[dict[str, Any]] = []
    for c in (0, 1):
        pool = sorted(
            [r for r in records if int(r["y"]) == c],
            key=lambda r: (
                subject_sort_key(str(r["subject"])),
                str(r["member"]),
                int(r["window_index"]),
            ),
        )
        if not pool:
            continue
        k = min(int(cap_per_class), len(pool))
        rng = np.random.default_rng(int(seed_base) + int(c))
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        chosen.extend(pool[int(i)] for i in idx)
    chosen.sort(
        key=lambda r: (
            subject_sort_key(str(r["subject"])),
            str(r["member"]),
            int(r["window_index"]),
        )
    )
    return chosen


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
