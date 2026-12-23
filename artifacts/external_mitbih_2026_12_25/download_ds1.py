#!/usr/bin/env python3
"""Download ONLY the 22 fixed DS1 MIT-BIH records with a hard DS2 guard.

Cache is outside git (`/tmp/opencode/mitdb_ds1`).  The DS2 id list is used
only for rejection; no DS2 path is ever passed to wfdb.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from common import (  # noqa: E402
    CACHE_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    REQUIRED_SUFFIXES,
    assert_no_ds2_files,
    guard_train_filename,
    guard_train_record,
    sha256_file,
)

DATABASE = "mitdb"
DATABASE_VERSION = "1.0.0"
BASE_URL = "https://physionet.org/files/mitdb/1.0.0/"


def build_file_list(records=DS1_RECORDS) -> list[str]:
    guarded = [guard_train_record(r) for r in records]
    files = [
        f"{rid}{suffix}" for rid in guarded for suffix in REQUIRED_SUFFIXES
    ]
    for fn in files:
        guard_train_filename(fn)
        rid = int(fn[:3])
        if rid in DS2_RECORDS:  # defense in depth
            raise RuntimeError(f"DS2 filename constructed: {fn}")
    return files


def download_ds1(
    cache_dir: Path = CACHE_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    files = build_file_list(DS1_RECORDS)
    import wfdb

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Guard the destination path itself is not DS2-named (it is not).
    assert_no_ds2_files(cache_dir)
    wfdb.dl_files(
        db=DATABASE,
        dl_dir=str(cache_dir),
        files=files,
        keep_subdirs=False,
        overwrite=bool(overwrite),
    )
    assert_no_ds2_files(cache_dir)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        raise RuntimeError(f"download incomplete, missing: {missing}")
    entries = []
    for fn in files:
        p = cache_dir / fn
        guard_train_filename(fn)
        entries.append({
            "record": int(fn[:3]),
            "filename": fn,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })
    manifest = {
        "status": "DS1_TRAIN_ONLY_DOWNLOADED",
        "database": DATABASE,
        "database_version": DATABASE_VERSION,
        "base_url": BASE_URL,
        "wfdb_version": getattr(wfdb, "__version__", None),
        "records": list(DS1_RECORDS),
        "ds2_ids_blocked": list(DS2_RECORDS),
        "ds2_files_present": False,
        "cache_dir": str(cache_dir),
        "n_files": len(entries),
        "files": entries,
        "downloaded_or_verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    (cache_dir / "ds1_files_manifest.json").write_text(
        __import__("json").dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def verify_existing(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    files = build_file_list(DS1_RECORDS)
    assert_no_ds2_files(cache_dir)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        raise RuntimeError(f"missing DS1 files: {missing}")
    entries = []
    for fn in files:
        p = cache_dir / fn
        entries.append({
            "record": int(fn[:3]),
            "filename": fn,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })
    return {
        "status": "DS1_TRAIN_ONLY_VERIFIED",
        "records": list(DS1_RECORDS),
        "cache_dir": str(cache_dir),
        "n_files": len(entries),
        "files": entries,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        manifest = verify_existing(args.cache_dir)
    else:
        manifest = download_ds1(args.cache_dir, overwrite=args.overwrite)
    print(json_dumps(manifest))


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
