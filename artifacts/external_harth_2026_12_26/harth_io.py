"""Guarded HARTH (UCI 779) loader for TRAIN-only preflight.

HARD RULE: TEST subjects S012, S024, S025, S026 and windows/windows.npz are
NEVER opened, downloaded, hashed, listed by content, or parsed before lock.
Only fit/donor/val per-subject continuous Parquet files (18 subjects) are
allowed.  Every network access and file read passes through a guard.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

SALT = "2026122602:harth:"
COMMIT = "18d13fc1da2103492454d3f3b5cab443c4c23699"
REPO = "imics-lab-txst/harth"
BASE_URL = (
    f"https://huggingface.co/datasets/{REPO}/resolve/{COMMIT}/"
)

ALL_SUBJECTS = [
    "S006", "S008", "S009", "S010", "S012", "S013", "S014", "S015",
    "S016", "S017", "S018", "S019", "S020", "S021", "S022", "S023",
    "S024", "S025", "S026", "S027", "S028", "S029",
]
TEST_SUBJECTS = {"S012", "S024", "S025", "S026"}
ARMS = {
    "fit": ["S006", "S010", "S014", "S015", "S016", "S018", "S019",
            "S020", "S021", "S023", "S027", "S029"],
    "donor": ["S008", "S009", "S013", "S028"],
    "val": ["S017", "S022"],
    "TEST": ["S012", "S024", "S025", "S026"],
}
FINGERPRINTS = {
    "fit": "ad2e118644c62797b4f7f7131e8d4d1406665c237c25eef79b3649579b207ba7",
    "donor": "76addab6f95ef6d4a4a07417faab3b7f73438629a058710c0c1ee535121d9312",
    "val": "09fe341e3850c70a4a88db9a1b8c8a957bb36d19b92633df745b801db49cc3a3",
    "TEST": "1d81b7d5bdc9743d6a3b61826abad1540f8ce3c2a3acf45992b91c13ac48ab07",
}
COLUMNS = [
    "time_s", "recording",
    "back_acc_x", "back_acc_y", "back_acc_z",
    "right_thigh_acc_x", "right_thigh_acc_y", "right_thigh_acc_z",
    "activity",
]
CHANNELS = [
    "back_acc_x", "back_acc_y", "back_acc_z",
    "right_thigh_acc_x", "right_thigh_acc_y", "right_thigh_acc_z",
]
EXPECTED_ACTIVITIES = {
    "walking", "running", "shuffling", "stairs (ascending)",
    "stairs (descending)", "standing", "sitting", "lying",
    "cycling (sit)", "cycling (stand)", "cycling (sit, inactive)",
    "cycling (stand, inactive)",
}
SELECTED_ACTIVITY_TO_Y = {"walking": 1, "sitting": 0, "standing": 0}
T = 100
GAP_THRESHOLD = 0.1
CACHE_DEFAULT = Path("/tmp/opencode/harth")


class TestGuardError(RuntimeError):
    """Raised on any attempt to access a TEST subject or windows.npz."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(subjects: Iterable[str]) -> str:
    s = "\n".join(sorted(subjects))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def arm_of(subject_id: str) -> str:
    for arm, ids in ARMS.items():
        if subject_id in ids:
            return arm
    raise ValueError(f"unknown subject {subject_id}")


def guardian_check_string(s: str) -> None:
    """Reject any string/path mentioning TEST subjects or windows.npz."""
    low = s.lower()
    if "windows.npz" in low:
        raise TestGuardError("windows.npz access is forbidden pre-lock")
    for t in TEST_SUBJECTS:
        if t in s:
            raise TestGuardError(
                f"TEST subject {t} access is forbidden pre-lock: {s}"
            )


def guard_subject(
    subject_id: str,
    allowed_ids: Iterable[str] | None = None,
    mode: str = "TRAIN_VALIDATION",
) -> str:
    if mode not in ("TRAIN_VALIDATION", "TEST_LOCKED"):
        raise TestGuardError(f"unknown mode {mode}")
    if subject_id in TEST_SUBJECTS:
        raise TestGuardError(
            f"TEST subject {subject_id} access is forbidden pre-lock"
        )
    arm = arm_of(subject_id)
    if arm == "TEST":
        raise TestGuardError(
            f"TEST-arm subject {subject_id} access is forbidden pre-lock"
        )
    if allowed_ids is not None and subject_id not in set(allowed_ids):
        raise TestGuardError(
            f"subject {subject_id} not in frozen allowed arm list")
    return arm


def verify_split_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    if man.get("subject_ids") != ALL_SUBJECTS:
        raise RuntimeError("subject_ids differ from protocol A2")
    for arm in ("fit", "donor", "val", "TEST"):
        ids = sorted(man["arms"][arm]["subjects"])
        if ids != sorted(ARMS[arm]):
            raise RuntimeError(f"arm {arm} IDs differ from frozen split")
        if man["arms"][arm]["n_subjects"] != len(ids):
            raise RuntimeError(f"arm {arm} n_subjects mismatch")
        fp = fingerprint(ids)
        if fp != FINGERPRINTS[arm] or fp != man["arms"][arm][
            "fingerprint_sha256"
        ]:
            raise RuntimeError(f"arm {arm} fingerprint mismatch")
    # pairwise disjoint
    seen: set[str] = set()
    for arm in ("fit", "donor", "val", "TEST"):
        ids = set(ARMS[arm])
        if seen & ids:
            raise RuntimeError(f"arm {arm} overlaps earlier arm")
        seen |= ids
    if seen != set(ALL_SUBJECTS):
        raise RuntimeError("arms do not cover ALL_SUBJECTS")
    # recompute hash ranking label-blind from IDs only
    rank = sorted(
        ALL_SUBJECTS,
        key=lambda u: (
            hashlib.sha256((SALT + u).encode()).hexdigest(), u),
    )
    if rank != man.get("rank_order"):
        raise RuntimeError("rank_order does not match salt/sha256 rule")
    expected_by_rank = {}
    for i, u in enumerate(rank, start=1):
        if i <= 12:
            expected_by_rank[u] = "fit"
        elif i <= 16:
            expected_by_rank[u] = "donor"
        elif i <= 18:
            expected_by_rank[u] = "val"
        else:
            expected_by_rank[u] = "TEST"
    for u, a in expected_by_rank.items():
        if arm_of(u) != a:
            raise RuntimeError(f"rank assignment mismatch for {u}")
    return man


def file_name(subject_id: str) -> str:
    guard_subject(subject_id)
    return f"continuous/sub-{subject_id}__back_thigh.parquet"


def file_url(subject_id: str) -> str:
    rel = file_name(subject_id)
    url = BASE_URL + rel
    guardian_check_string(url)
    return url


def _urlopen(url: str, method: str = "GET", timeout: int = 60):
    guardian_check_string(url)
    req = urllib.request.Request(url, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def head_meta(subject_id: str, retries: int = 4) -> dict[str, Any]:
    url = file_url(subject_id)
    opener = urllib.request.build_opener(_NoRedirect)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            try:
                resp = opener.open(req, timeout=60)
                headers = resp.headers
                resp.close()
            except urllib.error.HTTPError as exc:
                if exc.code not in (301, 302, 303, 307, 308):
                    raise
                headers = exc.headers
            etag = headers.get("x-linked-etag") or ""
            etag = etag.strip().strip('"')
            size = headers.get("x-linked-size")
            if not etag or len(etag) != 64:
                raise RuntimeError(
                    f"missing/invalid x-linked-etag for {subject_id}: "
                    f"{etag!r}")
            return {"sha256": etag.lower(),
                    "size": int(size) if size else None}
        except TestGuardError:
            raise
        except Exception as exc:  # network retry with backoff
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HEAD failed for {subject_id}: {last}")


def download_allowed_subject(
    subject_id: str,
    cache_dir: str | os.PathLike[str] = CACHE_DEFAULT,
    allowed_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Download one allowed subject Parquet and verify SHA-256."""
    guard_subject(subject_id, allowed_ids)
    cache = Path(cache_dir)
    rel = file_name(subject_id)
    dest = cache / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = head_meta(subject_id)
    if dest.exists():
        got = sha256_file(dest)
        if got == meta["sha256"]:
            return {"file": rel, "subject": subject_id,
                    "sha256": got, "size": dest.stat().st_size,
                    "cached": True}
    url = file_url(subject_id)
    part = dest.with_suffix(".parquet.part")
    last: Exception | None = None
    for attempt in range(4):
        try:
            with _urlopen(url, method="GET", timeout=120) as resp, \
                    open(part, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            got = sha256_file(part)
            if got != meta["sha256"]:
                raise RuntimeError(
                    f"SHA mismatch for {subject_id}: {got} != "
                    f"{meta['sha256']}")
            if meta["size"] is not None and part.stat().st_size != meta["size"]:
                raise RuntimeError(
                    f"size mismatch for {subject_id}: "
                    f"{part.stat().st_size} != {meta['size']}")
            part.replace(dest)
            return {"file": rel, "subject": subject_id,
                    "sha256": got, "size": dest.stat().st_size,
                    "cached": False}
        except TestGuardError:
            raise
        except Exception as exc:
            last = exc
            if part.exists():
                part.unlink()
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed for {subject_id}: {last}")


def fetch_json_metadata(relpath: str, retries: int = 4) -> dict[str, Any]:
    """Fetch a public metadata JSON (never windows.npz) from the pinned commit."""
    if "windows.npz" in relpath.lower():
        raise TestGuardError("windows.npz must not be fetched pre-lock")
    url = BASE_URL + relpath
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with _urlopen(url, method="GET", timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except TestGuardError:
            raise
        except Exception as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"metadata fetch failed for {relpath}: {last}")


def load_allowed_parquet(subject_id: str, cache_dir=CACHE_DEFAULT,
                         allowed_ids: Iterable[str] | None = None):
    """Read one allowed subject Parquet table (guard checked)."""
    import sys
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        sys.path.insert(0, "/tmp/opencode/harth_pydeps")
        import pyarrow.parquet as pq
    guard_subject(subject_id, allowed_ids)
    rel = file_name(subject_id)
    path = Path(cache_dir) / rel
    guardian_check_string(str(path))
    if not path.exists():
        raise FileNotFoundError(f"missing cached allowed file {path}")
    pf = pq.ParquetFile(path)
    names = list(pf.schema_arrow.names)
    if names != COLUMNS:
        raise RuntimeError(
            f"schema mismatch for {subject_id}: {names} != {COLUMNS}")
    table = pf.read()
    if table.num_rows == 0:
        raise RuntimeError(f"empty parquet for {subject_id}")
    return table
