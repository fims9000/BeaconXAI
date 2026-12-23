"""Download frozen folds-1-9 sampled PTB-XL records (never fold 10).

Usage:
  python download_folds1_9.py --cache /tmp/opencode/ptbxl --out-dir <this dir>

Reads only the stripped folds-1-9 CSV (guard enforced), samples per protocol
§2.5 caps/seeds, and downloads only .hea/.dat for the sampled folds-1-9
records.  Never constructs a fold-10 URL.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import ptbxl_io as pio  # noqa: E402

S3_BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"
CAPS = {"fit": 3000, "donor": 500, "val": 100}
SEEDS = {
    "fit": 2026122601,
    "donor": 2026122602,
    "val": 2026122603,
}


def build_sampled_arms(stripped_csv: Path, scp_csv: Path) -> dict:
    scp = pio.load_scp_statements(scp_csv)
    rows = pio.load_folds1_9_rows(stripped_csv)
    pio.guard_metadata_records(rows)
    counts = {"E1": 0, "E2": 0}
    for r in rows:
        y, st = pio.label_from_scp_codes(r["scp_codes"], scp)
        r["y"] = y
        if y is None:
            counts[st] += 1
    eligible = [r for r in rows if r["y"] is not None]
    f18 = [r for r in eligible if r["strat_fold"] <= 8]
    fit_pool = [r for r in f18 if pio.deterministic_patient_split(r["patient_id"])]
    donor_pool = [r for r in f18 if not pio.deterministic_patient_split(r["patient_id"])]
    val_pool = [r for r in eligible if r["strat_fold"] == 9]
    pools = {"fit": fit_pool, "donor": donor_pool, "val": val_pool}
    arms = {}
    for name, pool in pools.items():
        sampled = pio.sample_cap(pool, CAPS[name], SEEDS[name])
        # attach case index (0-based in frozen arm list sorted by patient, ecg)
        for ci, r in enumerate(sampled):
            r["case_index"] = ci
            r["arm"] = name
        arms[name] = sampled
    return {"rows_total": len(rows), "excluded": counts, "arms": arms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/opencode/ptbxl")
    ap.add_argument("--stripped", default="/tmp/opencode/ptbxl/ptbxl_database_folds1_9.csv")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    cache = Path(args.cache)
    out_dir = Path(args.out_dir)
    scp_csv = cache / "raw" / "scp_statements.csv"
    stripped = Path(args.stripped)

    t0 = time.time()
    built = build_sampled_arms(stripped, scp_csv)
    arms = built["arms"]
    all_recs = [r for name in ("fit", "donor", "val") for r in arms[name]]
    all_ids = {int(r["ecg_id"]) for r in all_recs}
    # guard every record before any I/O
    for r in all_recs:
        pio.guard_signal_request(r, all_ids, mode="TRAIN_VALIDATION")
    print(json.dumps({
        "rows_total": built["rows_total"],
        "excluded_E1_E2": built["excluded"],
        "arm_sizes": {k: {
            "n": len(v),
            "y": {str(c): sum(1 for r in v if r["y"] == c) for c in (0, 1)},
            "patients": len({r["patient_id"] for r in v}),
        } for k, v in arms.items()},
        "sampling_seconds": round(time.time() - t0, 2),
    }, indent=2), flush=True)

    # Download with thread pool; no overwrite of existing non-empty files.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _get(rel: str) -> None:
        import urllib.request
        dest = cache / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            return
        url = f"{S3_BASE}/{rel}"
        last = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    data = resp.read()
                if not data:
                    raise IOError("empty")
                tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                return
            except Exception as exc:
                last = exc
                time.sleep(1.0 * (attempt + 1))
        raise IOError(f"failed {rel}: {last}")

    import os
    rels = []
    for r in all_recs:
        pio.check_record_path(r["filename_lr"])
        rels.append(f"{r['filename_lr']}.hea")
        rels.append(f"{r['filename_lr']}.dat")
    missing = [rel for rel in rels if not (cache / rel).exists()]
    print(f"downloading {len(missing)} missing files ({len(rels)} total)", flush=True)
    t1 = time.time()
    done = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_get, rel): rel for rel in missing}
        for fut in as_completed(futs):
            rel = futs[fut]
            try:
                fut.result()
                done += 1
            except Exception as exc:
                errors.append({"file": rel, "error": str(exc)})
                if len(errors) <= 5:
                    print(f"ERR {rel}: {exc}", flush=True)
            if done % 1000 == 0 and done:
                print(f"  {done}/{len(missing)} {time.time()-t1:.1f}s", flush=True)
    dl_sec = round(time.time() - t1, 2)
    if errors:
        (out_dir / "download_errors.json").write_text(
            json.dumps(errors, indent=2), encoding="utf-8")
        raise SystemExit(f"{len(errors)} download errors; see download_errors.json")

    # Build download manifest with hashes + record list.
    manifest = {"base_url": S3_BASE, "files": {}, "records": []}
    for r in all_recs:
        entry = {
            "arm": r["arm"], "case_index": r["case_index"],
            "ecg_id": r["ecg_id"], "patient_id": r["patient_id"],
            "strat_fold": r["strat_fold"], "y": r["y"],
            "filename_lr": r["filename_lr"],
        }
        for ext in (".hea", ".dat"):
            rel = f"{r['filename_lr']}{ext}"
            p = cache / rel
            entry[ext.lstrip(".") + "_sha256"] = pio.sha256_file(p)
            entry[ext.lstrip(".") + "_bytes"] = p.stat().st_size
        manifest["records"].append(entry)
    (out_dir / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    # Frozen arm metadata (labels, case indices, hashes of lists)
    frozen = {
        "rows_total_folds_1_9": built["rows_total"],
        "excluded_E1_E2": built["excluded"],
        "caps": CAPS,
        "seeds": SEEDS,
        "arms": {
            name: [{
                "case_index": r["case_index"], "ecg_id": r["ecg_id"],
                "patient_id": r["patient_id"], "strat_fold": r["strat_fold"],
                "y": r["y"], "filename_lr": r["filename_lr"],
            } for r in arms[name]]
            for name in ("fit", "donor", "val")
        },
    }
    (out_dir / "frozen_arms.json").write_text(
        json.dumps(frozen, indent=2), encoding="utf-8")
    print(json.dumps({
        "downloaded_files": len(missing),
        "download_seconds": dl_sec,
        "total_seconds": round(time.time() - t0, 2),
        "records": len(all_recs),
    }, indent=2))


if __name__ == "__main__":
    main()
