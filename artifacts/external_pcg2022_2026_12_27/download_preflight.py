#!/usr/bin/env python3
"""Guarded TRAIN-only download for CirCor v1.0.3 preflight.

Downloads metadata + ONLY fit/donor/val WAV/HEA/TXT files (never TEST
patients, never .tsv), verifies every SHA-256 against public SHA256SUMS.txt.
Writes preflight_manifest.json into this artifact directory.  Cache lives
outside git at /tmp/opencode/pcg2022.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_DIR = ROOT / "artifacts" / "external_pcg2022_protocol_2026_12_27"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import pcg_io as pio  # noqa: E402

DEFAULT_CACHE = Path("/tmp/opencode/pcg2022")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    cache = Path(args.cache)
    meta_dir = cache / "metadata"
    data_dir = cache / "training_data"
    cache.mkdir(parents=True, exist_ok=True)

    manifest_path = PROTOCOL_DIR / "SPLIT_MANIFEST.json"
    manifest = pio.verify_split_manifest(manifest_path)
    test_ids = pio.test_ids_of(manifest)
    allowed_ids = pio.allowed_ids_of(manifest, ("fit", "donor", "val"))
    print(f"[guard] TEST patients (blocked): {len(test_ids)}; "
          f"allowed patients: {len(allowed_ids)}")

    meta_paths = pio.verify_metadata(meta_dir)
    sums = pio.parse_sha256sums(meta_paths["SHA256SUMS.txt"])
    print(f"[meta] SHA256SUMS entries={len(sums)}")
    recs = pio.parse_records(meta_paths["RECORDS"], manifest, sums)
    pio.verify_records_against_manifest(recs, manifest)
    print(f"[meta] RECORDS={len(recs)}")
    csv_rows = pio.parse_csv_guarded(
        meta_paths["training_data.csv"], manifest, ("fit", "donor", "val")
    )
    from collections import Counter
    print("[meta] fit/donor/val CSV rows:", len(csv_rows),
          dict(Counter(r["arm"] for r in csv_rows.values())),
          "labels:", dict(Counter(r["raw_label"] for r in csv_rows.values())))

    files = pio.build_allowed_files(recs, manifest, ("fit", "donor", "val"))
    if any(f["patient_id"] in test_ids for f in files):
        raise pio.TestGuardError("TEST patient leaked into allowed file list")
    kinds = Counter(f["kind"] for f in files)
    print(f"[guard] allowed files={len(files)} kinds={dict(kinds)} "
          f"(TEST files=0)")
    # assert counts match manifest
    recs_allowed = [r for r in recs if r["patient_id"] in allowed_ids]
    assert len(recs_allowed) == sum(
        manifest["arms"][a]["n_recordings"] for a in ("fit", "donor", "val")
    )
    assert kinds["wav"] == len(recs_allowed)
    assert kinds["hea"] == len(recs_allowed)
    assert kinds["txt"] == len(allowed_ids)

    out_manifest = HERE / "preflight_manifest.json"
    if args.skip_download:
        entries = json.loads(out_manifest.read_text())
        for e in entries:
            fp = data_dir / e["cache_name"]
            if not fp.exists() or pio.sha256_file(fp) != e["sha256"]:
                raise RuntimeError(f"cached file mismatch: {fp}")
        print(f"[cache] verified {len(entries)} files")
    else:
        entries = pio.download_preflight_files(
            files, sums, data_dir, workers=args.workers,
            manifest_out=out_manifest,
        )
    print(f"[done] files={len(entries)} bytes={sum(e['bytes'] for e in entries)}")
    # final guard on manifest
    assert not any(pio.guard_relpath(e["rel"], test_ids, allowed_ids) in test_ids
                   for e in entries)
    if any(e["patient_id"] in test_ids for e in entries):
        raise pio.TestGuardError("TEST patient in download manifest")
    summary = {
        "dataset": "CirCor v1.0.3 / PhysioNet Challenge 2022 training metadata",
        "license": "ODC-By 1.0 (CirCor v1.0.3 LICENSE.txt); Challenge-2022 page CC BY 4.0",
        "dois": {"circor_v1.0.3": pio.DATASET_DOI,
                 "challenge_2022": pio.CHALLENGE_DOI},
        "metadata_sha256": {k: v["sha256"]
                            for k, v in pio.METADATA_FILES.items()},
        "split_manifest_sha256": pio.sha256_file(manifest_path),
        "n_test_patients_blocked": len(test_ids),
        "n_allowed_patients": len(allowed_ids),
        "n_allowed_recordings": len(recs_allowed),
        "n_allowed_files": len(entries),
        "files_by_kind": dict(kinds),
        "test_files_downloaded": 0,
        "test_label_rows_parsed": 0,
    }
    (HERE / "download_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
