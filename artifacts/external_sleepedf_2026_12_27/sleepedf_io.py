"""Guarded Sleep-EDF Expanded (SC subset) loader for TRAIN-only preflight.

HARD RULE: TEST records (6 records / 298,222,546 bytes) are NEVER downloaded,
listed, parsed or read.  TEST record codes, filenames, byte sizes and SHA-256
values are loaded from SELECTED_RECORDS.tsv only to reject any access attempt.

Pure-Python EDF/EDF+ reader (MNE/pyedflib absent): 16-bit EDF headers, native
EEG Fpz-Cz channel at 100 Hz, EDF+ TAL hypnogram annotations expanded into
30 s epochs, resample_poly(1,4) -> 25 Hz T=750, per-epoch z-score.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_DIR = ROOT / "artifacts" / "external_sleepedf_protocol_2026_12_27"
TSV_PATH = PROTOCOL_DIR / "SELECTED_RECORDS.tsv"
TSV_SHA256 = "947680556b8fc53d95d3974ebd43d88b468a283c5d0ee8eb4145c89bbf73e22f"
PROTOCOL_PATH = PROTOCOL_DIR / "PROTOCOL_DRAFT.md"
PROTOCOL_SHA256 = "d6a99d4575bf8b8e6553e50df46011cbcda69bcd3241ca2424b453b299c3efdc"
BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette"
DATASET_DOI = "10.13026/C2X676"
DEFAULT_CACHE = Path("/tmp/opencode/sleepedf_subset_2026_12_27")

ARMS = ("fit", "donor", "val")
ARM_ORDER = {"fit": 0, "donor": 1, "val": 2, "TEST": 3}
EXPECTED_ROWS = {"fit": 23, "donor": 6, "val": 5, "TEST": 6}
EXPECTED_TOTAL_BYTES = {"fit": 1154737022, "donor": 301289216,
                        "val": 239890380, "TEST": 298222546}
ALLOWED_TOTAL_BYTES = (1154737022 + 301289216 + 239890380)  # 1,695,916,618
ALLOWED_FILES = 34 * 2

CAPS = {"fit": 800, "donor": 200, "val": 100}
PER_RECORD_CAPS = {"fit": 100, "donor": 50, "val": 25}
SEEDS = {"fit": 2026122801, "donor": 2026122802, "val": 2026122803}

T = 750
FS_NATIVE = 100
FS_TARGET = 25
DECIM = 4
EPOCH_NATIVE = 3000
MIN_PER_CLASS = 5
MIN_DONOR_SUBJECTS = 2

STAGE_LABEL = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 1,
    "Sleep stage 3": 1,
    "Sleep stage 4": 1,
    "Sleep stage R": 1,
}


class TestGuardError(RuntimeError):
    """Raised on any attempt to access a TEST or non-allowed record."""


class StructuralStop(RuntimeError):
    """Raised on header/channel/hypnogram structural failure."""


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_selected_records() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify TSV hash, parse rows, build TEST guard with evidence."""
    if sha256_file(TSV_PATH) != TSV_SHA256:
        raise RuntimeError("SELECTED_RECORDS.tsv SHA-256 mismatch")
    if sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("PROTOCOL_DRAFT.md SHA-256 mismatch")
    with open(TSV_PATH, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 40:
        raise RuntimeError(f"expected 40 rows, got {len(rows)}")
    for arm, n in EXPECTED_ROWS.items():
        got = sum(1 for r in rows if r["arm"] == arm)
        if got != n:
            raise RuntimeError(f"arm {arm}: {got} rows != {n}")
        tot = sum(int(r["psg_bytes"]) + int(r["hyp_bytes"])
                  for r in rows if r["arm"] == arm)
        if tot != EXPECTED_TOTAL_BYTES[arm]:
            raise RuntimeError(f"arm {arm}: bytes {tot} != "
                               f"{EXPECTED_TOTAL_BYTES[arm]}")
    subjects = [r["subject"] for r in rows]
    if len(set(subjects)) != 40:
        raise RuntimeError("subjects not distinct across 40 rows")
    test_rows = [r for r in rows if r["arm"] == "TEST"]
    guard = {
        "tsv_path": str(TSV_PATH),
        "tsv_sha256": TSV_SHA256,
        "protocol_path": str(PROTOCOL_PATH),
        "protocol_sha256": PROTOCOL_SHA256,
        "test_record_codes": sorted(r["record_code"] for r in test_rows),
        "test_subjects": sorted(r["subject"] for r in test_rows),
        "test_filenames": sorted(
            [r["psg_file"] for r in test_rows]
            + [r["hyp_file"] for r in test_rows]),
        "test_sha256": sorted(
            [r["psg_sha256"] for r in test_rows]
            + [r["hyp_sha256"] for r in test_rows]),
        "test_bytes": sum(int(r["psg_bytes"]) + int(r["hyp_bytes"])
                          for r in test_rows),
    }
    guard["_codes"] = set(guard["test_record_codes"]) | set(
        guard["test_subjects"])
    guard["_files"] = set(guard["test_filenames"])
    guard["_shas"] = set(guard["test_sha256"])
    guard["blocked_counts"] = {
        "record_codes": 6, "subjects": 6, "filenames": 12, "sha256": 12,
        "bytes": guard["test_bytes"],
    }
    guard["test_files_read"] = 0
    guard["test_bytes_read"] = 0
    return rows, guard


def guard_row(row: dict[str, Any], guard: dict[str, Any],
              action: str) -> None:
    """Reject any TEST / non-allowed record before fetch or read."""
    if row["arm"] not in ARMS:
        raise TestGuardError(
            f"blocked {action}: arm={row['arm']} record={row['record_code']}")
    for key in ("record_code", "subject"):
        if row[key] in guard["_codes"]:
            raise TestGuardError(
                f"blocked {action}: TEST identifier {row[key]}")
    for key in ("psg_file", "hyp_file"):
        if row[key] in guard["_files"]:
            raise TestGuardError(
                f"blocked {action}: TEST filename {row[key]}")
    for key in ("psg_sha256", "hyp_sha256"):
        if row[key] in guard["_shas"]:
            raise TestGuardError(
                f"blocked {action}: TEST sha256 {row[key]}")
    # NOTE: raw byte sizes are NOT unique between arms (a TEST PSG size can
    # equal an allowed PSG size), so size alone is not a guard key; codes,
    # filenames and SHA-256 are.


def guard_url(url: str, guard: dict[str, Any], action: str = "fetch") -> str:
    """Reject any URL whose basename is a TEST filename (fourth guard path)."""
    fname = url.rsplit("/", 1)[-1]
    if fname in guard["_files"] or fname in guard["_codes"]:
        raise TestGuardError(f"blocked {action}: TEST URL basename {fname}")
    if any(tok in url for tok in guard["_codes"]):
        raise TestGuardError(f"blocked {action}: TEST code in URL {url}")
    if any(tok in url for tok in guard["_shas"]):
        raise TestGuardError(f"blocked {action}: TEST sha in URL {url}")
    return fname


def guard_cache_path(path: Path, guard: dict[str, Any],
                     allowed_filenames: set[str]) -> None:
    name = path.name
    if name in guard["_files"]:
        raise TestGuardError(f"refusing TEST filename {name}")
    if name not in allowed_filenames:
        raise TestGuardError(f"refusing unexpected cache file {name}")


def allowed_rows(rows: list[dict[str, Any]], guard: dict[str, Any]
                 ) -> list[dict[str, Any]]:
    out = [r for r in rows if r["arm"] in ARMS]
    if len(out) != 34:
        raise RuntimeError(f"allowed rows {len(out)} != 34")
    for r in out:
        guard_row(r, guard, "select")
    tot = sum(int(r["psg_bytes"]) + int(r["hyp_bytes"]) for r in out)
    if tot != ALLOWED_TOTAL_BYTES:
        raise RuntimeError(f"allowed bytes {tot} != {ALLOWED_TOTAL_BYTES}")
    return out


def _download_one(url: str, dest: Path, expect_bytes: int,
                  expect_sha: str) -> None:
    tmp = dest.with_name(dest.name + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "12", "--retry-all-errors",
         "--retry-delay", "3", "--connect-timeout", "30", "--max-time", "900",
         "-A", "beaconxai-sleepedf-preflight/1.0",
         "-o", str(tmp), url],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    size = tmp.stat().st_size
    if size != expect_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch {dest.name}: {size}!={expect_bytes}")
    sha = sha256_file(tmp)
    if sha != expect_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha mismatch {dest.name}: {sha}!={expect_sha}")
    os.replace(tmp, dest)


def download_preflight(cache: Path, out_dir: Path, workers: int = 6
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch ONLY the 34 fit/donor/val PSG+hyp pairs, verify size+SHA."""
    rows, guard = load_selected_records()
    allowed = allowed_rows(rows, guard)
    cache.mkdir(parents=True, exist_ok=True)
    allowed_names = set()
    tasks = []
    for r in allowed:
        guard_row(r, guard, "download")
        for kind in ("psg", "hyp"):
            fname = r[f"{kind}_file"]
            url = f"{BASE_URL}/{fname}"
            if guard_url(url, guard, "download") != fname:
                raise TestGuardError(f"blocked URL filename {fname}")
            allowed_names.add(fname)
            dest = cache / fname
            if dest.exists():
                if (dest.stat().st_size == int(r[f"{kind}_bytes"])
                        and sha256_file(dest) == r[f"{kind}_sha256"]):
                    continue  # verified already
                dest.unlink()
            tasks.append((url, dest, int(r[f"{kind}_bytes"]),
                          r[f"{kind}_sha256"], fname))
    def run(task):
        url, dest, nb, sha, fname = task
        if fname in guard["_files"]:
            raise TestGuardError(f"blocked {fname}")
        _download_one(url, dest, nb, sha)
        return fname
    if tasks:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(run, tasks))
    # final full verification + unexpected file guard
    entries = []
    for r in allowed:
        guard_row(r, guard, "verify")
        for kind in ("psg", "hyp"):
            fname = r[f"{kind}_file"]
            guard_cache_path(cache / fname, guard, allowed_names)
            fp = cache / fname
            if not fp.exists():
                raise FileNotFoundError(fp)
            size = fp.stat().st_size
            sha = sha256_file(fp)
            if size != int(r[f"{kind}_bytes"]):
                raise RuntimeError(f"{fname} size {size} != {r[f'{kind}_bytes']}")
            if sha != r[f"{kind}_sha256"]:
                raise RuntimeError(f"{fname} sha {sha} != {r[f'{kind}_sha256']}")
            entries.append({
                "arm": r["arm"], "subject": r["subject"],
                "record_code": r["record_code"], "kind": kind,
                "filename": fname, "bytes": int(size), "sha256": sha,
            })
    unexpected = [p.name for p in cache.iterdir()
                  if p.is_file() and p.name not in allowed_names
                  and p.name != "preflight_manifest.json"]
    if unexpected:
        raise TestGuardError(f"unexpected files in cache: {unexpected[:5]}")
    guard_evidence = {k: v for k, v in guard.items()
                      if not k.startswith("_")}
    guard_evidence.update({
        "guard_checked_allowed_rows": len(allowed),
        "guard_blocked_before_fetch": True,
        "allowed_files_expected": ALLOWED_FILES,
        "allowed_files_verified": len(entries),
        "allowed_pairs_verified": len(entries) // 2,
        "allowed_bytes_verified": sum(e["bytes"] for e in entries),
        "test_files_downloaded": 0,
        "test_bytes_downloaded": 0,
        "test_files_read": 0,
    })
    manifest = {
        "entries": entries,
        "guard_evidence": guard_evidence,
        "tsv_sha256": TSV_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
    }
    (out_dir / "preflight_manifest.json").write_text(
        __import__("json").dumps(manifest, indent=2), encoding="utf-8")
    return entries, guard_evidence


def verify_cache(cache: Path, out_dir: Path) -> dict[str, Any]:
    """Re-verify all 34 cached PSG+hyp pairs against SELECTED_RECORDS.tsv."""
    rows, guard = load_selected_records()
    allowed = allowed_rows(rows, guard)
    allowed_names = set()
    verified = 0
    total_bytes = 0
    for r in allowed:
        guard_row(r, guard, "verify")
        for kind in ("psg", "hyp"):
            fname = r[f"{kind}_file"]
            allowed_names.add(fname)
            fp = cache / fname
            if not fp.exists():
                raise FileNotFoundError(fp)
            guard_cache_path(fp, guard, allowed_names)
            size = fp.stat().st_size
            sha = sha256_file(fp)
            if size != int(r[f"{kind}_bytes"]):
                raise RuntimeError(f"{fname} size mismatch")
            if sha != r[f"{kind}_sha256"]:
                raise RuntimeError(f"{fname} sha mismatch")
            verified += 1
            total_bytes += size
    for p in cache.iterdir():
        if p.is_file() and p.name not in allowed_names \
                and p.name != "preflight_manifest.json":
            raise TestGuardError(f"unexpected cache file {p.name}")
    return {
        "allowed_pairs_verified": verified // 2,
        "allowed_files_verified": verified,
        "allowed_bytes_verified": total_bytes,
        "all_34_files_sha_verified": bool(verified == ALLOWED_FILES),
        "test_files_read": 0,
        "test_bytes_read": 0,
    }


# ---- pure-Python EDF/EDF+ reader ----

def read_edf_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "rb") as fh:
        hdr = fh.read(256)
        if len(hdr) != 256:
            raise StructuralStop(f"short EDF header: {path}")
        version = hdr[0:8].decode("latin1").strip()
        patient_id = hdr[8:88].decode("latin1").strip()
        rec_id = hdr[88:168].decode("latin1").strip()
        startdate = hdr[168:176].decode("latin1").strip()
        starttime = hdr[176:184].decode("latin1").strip()
        data_offset = int(hdr[184:192].decode("latin1").strip())
        reserved = hdr[192:236].decode("latin1")
        n_records = int(hdr[236:244].decode("latin1").strip())
        rec_dur = float(hdr[244:252].decode("latin1").strip())
        n_sig = int(hdr[252:256].decode("latin1").strip())
        raw = fh.read(n_sig * 256)
    if n_sig < 1 or len(raw) != n_sig * 256:
        raise StructuralStop(f"bad signal header count: {path}")
    def col(off: int, width: int, n: int = n_sig) -> list[str]:
        return [raw[off + i * width:off + (i + 1) * width]
                .decode("latin1").strip() for i in range(n)]
    labels = col(0, 16)
    # EDF signal header fields, sequential in blocks of n_sig:
    # label 16, transducer 80, phys_dim 8, phys_min 8, phys_max 8,
    # dig_min 8, dig_max 8, prefilter 80, n_samples 8, reserved 32.
    phys_dim = col(96 * n_sig, 8)
    pmin = [float(v) for v in col(104 * n_sig, 8)]
    pmax = [float(v) for v in col(112 * n_sig, 8)]
    dmin = [int(float(v)) for v in col(120 * n_sig, 8)]
    dmax = [int(float(v)) for v in col(128 * n_sig, 8)]
    nsamp = [int(v) for v in col(216 * n_sig, 8)]
    signals = []
    for i in range(n_sig):
        norm = " ".join(labels[i].lower().split())
        fs = (nsamp[i] / rec_dur) if rec_dur > 0 else None
        signals.append({
            "label_raw": labels[i],
            "label_norm": norm,
            "phys_dim": phys_dim[i],
            "pmin": pmin[i],
            "pmax": pmax[i],
            "dmin": dmin[i],
            "dmax": dmax[i],
            "n_samples": nsamp[i],
            "fs": fs,
        })
    return {
        "version": version,
        "patient_id": patient_id,
        "recording_id": rec_id,
        "startdate": startdate,
        "starttime": starttime,
        "data_offset": data_offset,
        "reserved": reserved.strip(),
        "is_discontinuous": ("EDF+D" in reserved),
        "n_records": n_records,
        "rec_dur": rec_dur,
        "n_sig": n_sig,
        "signals": signals,
        "duration_s": float(n_records) * float(rec_dur),
    }


def _parse_start_datetime(hdr: dict[str, Any], path: str):
    from datetime import datetime
    try:
        dd, mo, yy = [int(x) for x in hdr["startdate"].split(".")]
        hh, mi, ss = [int(float(x)) for x in hdr["starttime"].split(".")]
        year = 1900 + yy if yy >= 85 else 2000 + yy
        return datetime(year, mo, dd, hh, mi, ss)
    except Exception as exc:
        raise StructuralStop(
            f"unparseable EDF start time {path.name}: "
            f"{hdr['startdate']!r} {hdr['starttime']!r} ({exc})")


def _verify_16bit_layout(path: Path, hdr: dict[str, Any]) -> None:
    if hdr["is_discontinuous"]:
        raise StructuralStop(f"EDF+D/discontiguous file rejected: {path.name}")
    total_spr = sum(int(s["n_samples"]) for s in hdr["signals"])
    expected = int(hdr["data_offset"]) + int(hdr["n_records"]) * total_spr * 2
    size = path.stat().st_size
    if size != expected:
        raise StructuralStop(
            f"non-16-bit/truncated EDF layout {path.name}: size={size} "
            f"expected={expected} (16-bit records)")


def check_psg_header(path: Path) -> dict[str, Any]:
    hdr = read_edf_header(path)
    _verify_16bit_layout(path, hdr)
    if hdr["rec_dur"] <= 0 or hdr["n_records"] <= 0:
        raise StructuralStop(f"invalid record duration/count: {path}")
    matches = [i for i, s in enumerate(hdr["signals"])
               if s["label_norm"] == "eeg fpz-cz"]
    if len(matches) != 1:
        raise StructuralStop(
            f"expected exactly one 'eeg fpz-cz' channel in {path.name}, "
            f"got {len(matches)}; labels={[s['label_norm'] for s in hdr['signals']]}")
    idx = matches[0]
    sig = hdr["signals"][idx]
    if sig["fs"] is None or abs(float(sig["fs"]) - 100.0) > 1e-9:
        raise StructuralStop(
            f"native fs != 100.0 Hz in {path.name}: {sig['fs']}")
    if (sig["dmax"] - sig["dmin"]) == 0:
        raise StructuralStop(f"degenerate digital range in {path.name}")
    start_dt = _parse_start_datetime(hdr, path)
    return {
        "n_signals": hdr["n_sig"],
        "labels_norm": [s["label_norm"] for s in hdr["signals"]],
        "channel_index": idx,
        "channel_label_raw": sig["label_raw"],
        "fs_native": float(sig["fs"]),
        "n_records": hdr["n_records"],
        "rec_dur": hdr["rec_dur"],
        "duration_s": hdr["duration_s"],
        "n_samples_channel": int(hdr["n_records"]) * int(sig["n_samples"]),
        "start_datetime": start_dt.isoformat(),
        "phys_min": sig["pmin"], "phys_max": sig["pmax"],
        "dig_min": sig["dmin"], "dig_max": sig["dmax"],
        "all_signal_fs": [
            (float(s["fs"]) if s["fs"] is not None else None)
            for s in hdr["signals"]],
    }


def _signal_channel_float64(path: Path, hdr: dict[str, Any],
                            sig_index: int) -> np.ndarray:
    spr = [int(s["n_samples"]) for s in hdr["signals"]]
    n_rec = int(hdr["n_records"])
    total_spr = sum(spr)
    pref = sum(spr[:sig_index])
    need = spr[sig_index]
    total_expected = n_rec * need
    mm = np.memmap(path, dtype="<i2", mode="r",
                   offset=int(hdr["data_offset"]),
                   shape=(n_rec, total_spr))
    digital = np.array(mm[:, pref:pref + need], dtype=np.float64).reshape(-1)
    del mm
    if len(digital) != total_expected:
        raise StructuralStop(
            f"channel samples {len(digital)} != {total_expected}")
    sig = hdr["signals"][sig_index]
    gain = (sig["pmax"] - sig["pmin"]) / float(sig["dmax"] - sig["dmin"])
    return sig["pmin"] + (digital - float(sig["dmin"])) * gain


def _annotation_bytes(path: Path, hdr: dict[str, Any],
                      sig_index: int) -> bytes:
    spr = [int(s["n_samples"]) for s in hdr["signals"]]
    rec_bytes = sum(spr) * 2
    pref = sum(spr[:sig_index]) * 2
    need = spr[sig_index] * 2
    out = bytearray()
    with open(path, "rb") as fh:
        for r in range(hdr["n_records"]):
            fh.seek(hdr["data_offset"] + r * rec_bytes + pref)
            out.extend(fh.read(need))
    return bytes(out)


def parse_tals(raw: bytes) -> list[dict[str, Any]]:
    """Parse EDF+ TALs preserving Decimal onset/duration strings."""
    from decimal import Decimal, InvalidOperation
    tals: list[dict[str, Any]] = []
    for chunk in raw.split(b"\x00"):
        if not chunk.strip(b"\x00").strip():
            continue
        parts = chunk.split(b"\x14")
        first = parts[0].strip(b"\x00 \t\r\n")
        if not first:
            continue
        dur = None
        dur_str = None
        if b"\x15" in first:
            onset_b, dur_b = first.split(b"\x15", 1)
            dur_str = dur_b.decode("latin1").strip()
            try:
                dur = Decimal(dur_str)
            except InvalidOperation:
                continue
        else:
            onset_b = first
        onset_str = onset_b.decode("latin1").strip()
        try:
            onset = Decimal(onset_str)
        except InvalidOperation:
            continue
        descs = []
        for p in parts[1:]:
            ss = p.decode("latin1").strip()
            if ss:
                descs.append(ss)
        if not descs:
            descs = [None]
        for desc in descs:
            tals.append({"onset": onset, "onset_str": onset_str,
                         "duration": dur, "duration_str": dur_str,
                         "description": desc})
    return tals


def parse_hypnogram(path: Path, n_channel_samples: int
                    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse EDF+ hypnogram into 30 s epochs with Decimal onset arithmetic.

    Sleep-EDF hypnograms are run-length encoded: a stage TAL of duration
    30*k s (k>=1) covers k consecutive 30 s epochs, expanded at
    onset + 30*j (Decimal).  TALs whose per-epoch duration is not
    30.0 +/- 0.5 s are excluded; a later annotation overlapping a previously
    kept annotation by > 0.5 s is excluded; epochs with start<0 or
    start+3000 beyond the channel sample count are excluded.
    """
    from decimal import Decimal, ROUND_HALF_EVEN
    hdr = read_edf_header(path)
    if hdr["is_discontinuous"]:
        raise StructuralStop(f"EDF+D/discontiguous hypnogram: {path.name}")
    _verify_16bit_layout(path, hdr)
    ann_idx = [i for i, s in enumerate(hdr["signals"])
               if s["label_norm"] == "edf annotations"]
    if len(ann_idx) != 1:
        raise StructuralStop(
            f"expected one EDF Annotations channel in {path.name}, "
            f"got {len(ann_idx)}")
    raw = _annotation_bytes(path, hdr, ann_idx[0])
    tals = parse_tals(raw)
    stats: dict[str, Any] = {
        "n_tals": len(tals),
        "n_tals_with_description": 0,
        "excluded_label_counts": {},
        "excluded_non30_annotations": 0,
        "excluded_missing_duration": 0,
        "excluded_overlap_annotations": 0,
        "excluded_out_of_range_epochs": 0,
        "kept_annotations": 0,
        "expanded_multiepoch_annotations": 0,
        "kept_epochs": 0,
        "kept_by_stage": {},
        "duration_rule": "run-length TAL duration 30*k expanded to k x 30 s "
                         "epochs; per-epoch duration must be 30.0+/-0.5 s",
        "onset_rounding": "Decimal; int((t*100).to_integral_value("
                          "ROUND_HALF_EVEN))",
    }
    stage_tals = []
    for t in tals:
        desc = t["description"]
        if desc is None:
            continue
        stats["n_tals_with_description"] += 1
        if desc not in STAGE_LABEL:
            stats["excluded_label_counts"][desc] = (
                stats["excluded_label_counts"].get(desc, 0) + 1)
            continue
        dur = t["duration"]
        if dur is None or dur <= 0:
            stats["excluded_missing_duration"] += 1
            continue
        k_dec = (dur / Decimal(30)).to_integral_value(ROUND_HALF_EVEN)
        k = int(k_dec)
        if k < 1 or abs(dur / Decimal(k) - Decimal(30)) > Decimal("0.5"):
            stats["excluded_non30_annotations"] += 1
            continue
        stage_tals.append((t["onset"], dur, k, desc))
    stage_tals.sort(key=lambda z: z[0])
    kept: list[dict[str, Any]] = []
    prev_end = None
    for onset, dur, k, desc in stage_tals:
        if prev_end is not None:
            overlap = prev_end - onset
            if overlap > Decimal("0.5"):
                stats["excluded_overlap_annotations"] += 1
                continue
        ann_end = onset + dur
        prev_end = ann_end if prev_end is None else max(prev_end, ann_end)
        stats["kept_annotations"] += 1
        if k > 1:
            stats["expanded_multiepoch_annotations"] += 1
        y = STAGE_LABEL[desc]
        for j in range(k):
            t0 = onset + Decimal(30) * j
            start = int((t0 * Decimal(100)).to_integral_value(
                ROUND_HALF_EVEN))
            if start < 0 or start + EPOCH_NATIVE > int(n_channel_samples):
                stats["excluded_out_of_range_epochs"] += 1
                continue
            kept.append({
                "onset_decimal": str(t0),
                "onset_s": float(t0),
                "stage": desc,
                "y": int(y),
                "epoch_start_sample": int(start),
            })
            stats["kept_epochs"] += 1
            stats["kept_by_stage"][desc] = (
                stats["kept_by_stage"].get(desc, 0) + 1)
    return kept, stats


def extract_record_epochs(arm: str, row: dict[str, Any], cache: Path
                          ) -> tuple[list[dict[str, Any]],
                                     np.ndarray, dict[str, Any]]:
    """Read one PSG+hyp pair, verify header/alignment, extract 30 s epochs."""
    from scipy.signal import resample_poly
    psg = cache / row["psg_file"]
    hyp = cache / row["hyp_file"]
    stats: dict[str, Any] = {
        "arm": arm, "subject": row["subject"],
        "record_code": row["record_code"],
        "epochs_annotated": 0,
        "excluded_nonfinite": 0,
        "excluded_flat": 0,
        "excluded_bounds": 0,
        "epochs_kept": 0,
        "header": None,
        "start_alignment_s": None,
        "hypnogram": None,
    }
    psg_hdr = read_edf_header(psg)
    info = check_psg_header(psg)
    stats["header"] = info
    hyp_hdr = read_edf_header(hyp)
    psg_dt = _parse_start_datetime(psg_hdr, psg)
    hyp_dt = _parse_start_datetime(hyp_hdr, hyp)
    align = abs((hyp_dt - psg_dt).total_seconds())
    stats["start_alignment_s"] = float(align)
    if align > 1.0:
        raise StructuralStop(
            f"PSG/hypnogram start times differ by {align:.1f}s > 1s: "
            f"{row['record_code']}")
    n_samp = info["n_samples_channel"]
    kept, hstats = parse_hypnogram(hyp, n_samp)
    stats["hypnogram"] = hstats
    stats["epochs_annotated"] = len(kept)
    channel = _signal_channel_float64(psg, psg_hdr, info["channel_index"])
    if len(channel) != n_samp:
        raise StructuralStop("channel length mismatch")
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    for ep in kept:
        start = int(ep["epoch_start_sample"])
        if start < 0 or start + EPOCH_NATIVE > len(channel):
            stats["excluded_bounds"] += 1
            continue
        seg = channel[start:start + EPOCH_NATIVE]
        if len(seg) != EPOCH_NATIVE or not np.isfinite(seg).all():
            stats["excluded_nonfinite"] += 1
            continue
        xr = resample_poly(seg, up=1, down=DECIM)
        if len(xr) != T:
            stats["excluded_bounds"] += 1
            continue
        if not np.isfinite(xr).all():
            stats["excluded_nonfinite"] += 1
            continue
        sd = float(np.std(xr, ddof=0))
        if not math.isfinite(sd) or sd < 1e-8:
            stats["excluded_flat"] += 1
            continue
        z = (xr - float(np.mean(xr))) / sd
        if not np.isfinite(z).all():
            stats["excluded_nonfinite"] += 1
            continue
        meta.append({
            "arm": arm,
            "subject": row["subject"],
            "subject_int": int(row["subject"][2:]),
            "record_code": row["record_code"],
            "onset_s": float(ep["onset_s"]),
            "onset_decimal": ep["onset_decimal"],
            "epoch_start_sample": int(start),
            "stage": ep["stage"],
            "y": int(ep["y"]),
        })
        wins.append(z.astype(np.float32))
    X = (np.asarray(wins, dtype=np.float32).reshape(-1, T)
         if wins else np.empty((0, T), dtype=np.float32))
    stats["epochs_kept"] = len(meta)
    if len(meta) != len(X):
        raise RuntimeError("epoch metadata/array mismatch")
    return meta, X, stats


def build_arm_pool(arm: str, rows: list[dict[str, Any]], cache: Path,
                   guard: dict[str, Any]) -> tuple[list[dict[str, Any]],
                                                    np.ndarray,
                                                    dict[str, Any]]:
    arm_rows = [r for r in rows if r["arm"] == arm]
    arm_rows.sort(key=lambda r: (r["subject"], r["record_code"]))
    stats: dict[str, Any] = {
        "arm": arm,
        "records_in_arm": len(arm_rows),
        "records_loaded": 0,
        "records_failed": [],
        "records": [],
        "epochs_annotated": 0,
        "epochs_kept": 0,
        "excluded_nonfinite": 0,
        "excluded_flat": 0,
        "excluded_bounds": 0,
        "windows_available_by_class": {"0": 0, "1": 0},
        "available_subjects_by_class": {"0": 0, "1": 0},
        "available_by_stage": {},
        "excluded_labels": {},
        "excluded_non30_annotations": 0,
        "excluded_overlap_annotations": 0,
        "excluded_out_of_range_epochs": 0,
        "expanded_multiepoch_annotations": 0,
    }
    meta: list[dict[str, Any]] = []
    wins: list[np.ndarray] = []
    for r in arm_rows:
        guard_row(r, guard, f"read:{arm}")
        if r["arm"] != arm:
            raise RuntimeError("arm mismatch")
        m, X, st = extract_record_epochs(arm, r, cache)
        stats["records_loaded"] += 1
        stats["records"].append(st)
        stats["epochs_annotated"] += st["epochs_annotated"]
        stats["epochs_kept"] += st["epochs_kept"]
        stats["excluded_nonfinite"] += st["excluded_nonfinite"]
        stats["excluded_flat"] += st["excluded_flat"]
        stats["excluded_bounds"] += st["excluded_bounds"]
        h = st["hypnogram"]
        stats["excluded_non30_annotations"] += h[
            "excluded_non30_annotations"]
        stats["excluded_overlap_annotations"] += h[
            "excluded_overlap_annotations"]
        stats["excluded_out_of_range_epochs"] += h[
            "excluded_out_of_range_epochs"]
        stats["expanded_multiepoch_annotations"] += h[
            "expanded_multiepoch_annotations"]
        for k, v in h["excluded_label_counts"].items():
            stats["excluded_labels"][k] = (
                stats["excluded_labels"].get(k, 0) + v)
        for k, v in h["kept_by_stage"].items():
            stats["available_by_stage"][k] = (
                stats["available_by_stage"].get(k, 0) + v)
        meta.extend(m)
        if len(X):
            wins.append(X)
    stats["windows_available_by_class"] = {
        str(c): sum(1 for m in meta if int(m["y"]) == c) for c in (0, 1)
    }
    stats["available_subjects_by_class"] = {
        str(c): len({m["subject"] for m in meta if int(m["y"]) == c})
        for c in (0, 1)
    }
    X_all = (np.concatenate(wins, axis=0)
             if wins else np.empty((0, T), dtype=np.float32))
    if len(meta) != len(X_all):
        raise RuntimeError("pool metadata/array length mismatch")
    return meta, X_all, stats


def sample_arm(arm: str, meta: list[dict[str, Any]], X: np.ndarray
               ) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Exact protocol-locked sampling for each arm/class.

    eligible sorted by (subject code, onset sample); fresh
    default_rng(seed_arm); ONE permutation of the sorted list; round-robin
    over records in order of first shuffled epoch appearance; per-record cap;
    arm-class cap; no other RNG calls.
    """
    cap = CAPS[arm]
    rec_cap = PER_RECORD_CAPS[arm]
    seed_arm = SEEDS[arm]
    chosen_rows: list[int] = []
    per_class: dict[str, Any] = {}
    for y in (0, 1):
        idx = sorted(
            [i for i, m in enumerate(meta) if int(m["y"]) == y],
            key=lambda i: (meta[i]["subject"],
                           int(meta[i]["epoch_start_sample"])))
        rng = np.random.default_rng(int(seed_arm))
        perm = rng.permutation(len(idx))
        shuffled = [idx[int(j)] for j in perm]
        rec_order: list[str] = []
        queues: dict[str, list[int]] = {}
        for i in shuffled:
            subj = meta[i]["subject"]
            if subj not in queues:
                queues[subj] = []
                rec_order.append(subj)
            queues[subj].append(i)
        pos = {s: 0 for s in rec_order}
        taken = {s: 0 for s in rec_order}
        sel: list[int] = []
        progressed = True
        while len(sel) < cap and progressed:
            progressed = False
            for subj in rec_order:
                if len(sel) >= cap:
                    break
                if taken[subj] >= rec_cap:
                    continue
                if pos[subj] < len(queues[subj]):
                    sel.append(queues[subj][pos[subj]])
                    pos[subj] += 1
                    taken[subj] += 1
                    progressed = True
        sel_sorted = sorted(
            sel, key=lambda i: (meta[i]["subject"],
                                int(meta[i]["epoch_start_sample"])))
        chosen_rows.extend(sel_sorted)
        per_class[str(y)] = {
            "available_epochs": len(idx),
            "available_subjects": len({meta[i]["subject"] for i in idx}),
            "sampled": len(sel),
            "distinct_subjects_sampled": len(
                {meta[i]["subject"] for i in sel}),
            "record_cap": int(rec_cap),
            "seed": int(seed_arm),
            "n_rng_permutations": 1,
            "rng_calls": 1,
            "per_record_counts": {
                s: taken[s] for s in rec_order},
        }
    order = sorted(
        chosen_rows,
        key=lambda j: (ARM_ORDER[arm], meta[j]["subject"],
                       int(meta[j]["epoch_start_sample"])))
    chosen_meta: list[dict[str, Any]] = []
    chosen_X: list[np.ndarray] = []
    for pos_i, i in enumerate(order):
        m = dict(meta[i])
        m["case_index"] = pos_i
        chosen_meta.append(m)
        chosen_X.append(X[i])
    Xsel = (np.asarray(chosen_X, dtype=np.float32).reshape(-1, T, 1)
            if chosen_X else np.empty((0, T, 1), dtype=np.float32))
    stats = {
        "arm": arm,
        "cap_per_class": int(cap),
        "per_record_cap": int(rec_cap),
        "seed_arm": int(seed_arm),
        "algorithm": "sorted(subject,onset) -> default_rng(seed) -> "
                     "rng.permutation -> round-robin first-appearance "
                     "records, per-record cap, arm-class cap; no other RNG",
        "sampled_total": len(chosen_meta),
        "sampled_by_class": {
            str(c): sum(1 for m in chosen_meta if int(m["y"]) == c)
            for c in (0, 1)},
        "sampled_subjects_by_class": {
            str(c): len({m["subject"] for m in chosen_meta
                         if int(m["y"]) == c}) for c in (0, 1)},
        "per_class": per_class,
        "per_subject_counts": {
            s: sum(1 for m in chosen_meta if m["subject"] == s)
            for s in sorted({m["subject"] for m in chosen_meta})},
    }
    return chosen_meta, Xsel, stats
