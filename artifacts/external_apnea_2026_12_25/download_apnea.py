#!/usr/bin/env python3
"""Download ONLY the 20 fixed TRAIN Apnea-ECG records with a hard guard.

Cache is outside git (`/tmp/opencode/apnea_train`).  TEST and hidden id lists
are used only for rejection; no TEST/hidden path is ever passed to wfdb.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from apnea_common import (  # noqa: E402
    BASE_URL,
    CACHE_DIR,
    DATABASE,
    DATABASE_VERSION,
    HIDDEN_RECORDS,
    LICENSE,
    REQUIRED_SUFFIXES,
    TEST_RECORDS,
    TRAIN_RECORDS,
    assert_no_forbidden_files,
    guard_train_filename,
    guard_train_record,
    sha256_file,
)


def build_file_list(records=TRAIN_RECORDS) -> list[str]:
    guarded = [guard_train_record(r) for r in records]
    files = [
        f"{rid}{suffix}" for rid in guarded for suffix in REQUIRED_SUFFIXES
    ]
    for fn in files:
        guard_train_filename(fn)
        rid = fn[:3]
        if rid in TEST_RECORDS or rid in HIDDEN_RECORDS or rid[0] == "x":
            raise RuntimeError(f"forbidden filename constructed: {fn}")
    return files


def _import_wfdb():
    import wfdb  # noqa: WPS433
    return wfdb


def download_train(
    cache_dir: Path = CACHE_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    files = build_file_list(TRAIN_RECORDS)
    wfdb = _import_wfdb()
    cache_dir.mkdir(parents=True, exist_ok=True)
    assert_no_forbidden_files(cache_dir)
    wfdb.dl_files(
        db=DATABASE,
        dl_dir=str(cache_dir),
        files=files,
        keep_subdirs=False,
        overwrite=bool(overwrite),
    )
    assert_no_forbidden_files(cache_dir)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        raise RuntimeError(f"download incomplete, missing: {missing}")
    entries = []
    for fn in files:
        p = cache_dir / fn
        guard_train_filename(fn)
        entries.append({
            "record": fn[:3],
            "filename": fn,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })
    manifest = {
        "status": "TRAIN_ONLY_DOWNLOADED",
        "database": DATABASE,
        "database_version": DATABASE_VERSION,
        "base_url": BASE_URL,
        "license": LICENSE,
        "wfdb_version": getattr(wfdb, "__version__", None),
        "records": list(TRAIN_RECORDS),
        "test_ids_blocked": list(TEST_RECORDS),
        "hidden_ids_blocked": list(HIDDEN_RECORDS),
        "test_or_hidden_files_present": False,
        "cache_dir": str(cache_dir),
        "n_files": len(entries),
        "files": entries,
        "downloaded_or_verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    (cache_dir / "apnea_train_files_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def verify_existing(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    files = build_file_list(TRAIN_RECORDS)
    assert_no_forbidden_files(cache_dir)
    missing = [fn for fn in files if not (cache_dir / fn).is_file()]
    if missing:
        raise RuntimeError(f"missing TRAIN files: {missing}")
    entries = []
    for fn in files:
        p = cache_dir / fn
        guard_train_filename(fn)
        entries.append({
            "record": fn[:3],
            "filename": fn,
            "size_bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        })
    return {
        "status": "TRAIN_ONLY_VERIFIED",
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
        out = verify_existing(args.cache_dir)
    else:
        out = download_train(args.cache_dir, overwrite=args.overwrite)
    print(json.dumps({
        "status": out["status"],
        "n_files": out["n_files"],
        "cache_dir": out["cache_dir"],
    }, indent=2))


if __name__ == "__main__":
    main()
