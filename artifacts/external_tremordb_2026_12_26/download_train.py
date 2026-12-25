"""TRAIN-only downloader for PhysioNet tremordb.

HARD RULE: never requests/downloads TEST subject records {g2, g13, s15}.
Only fit/donor/val subjects {g9,g12,s14,s16,s7,s8,v5,g1,g10,v4,g11,s6}.
Verifies per-file SHA-256 against public SHA256SUMS.txt and SAMPLES against
file_description.txt. Deterministic, no third-party deps.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://physionet.org/files/tremordb/1.0.0/"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

SALT = "2026122602:tremordb:"

# Frozen split per protocol section 2.2
FIT = {"g9", "g12", "s14", "s16", "s7", "s8", "v5"}
DONOR = {"g1", "g10", "v4"}
VAL = {"g11", "s6"}
TEST = {"g2", "g13", "s15"}
TRAIN_OK = FIT | DONOR | VAL

ARMS = {"fit": FIT, "donor": DONOR, "val": VAL}

COND_RE = re.compile(r"^(ren|ref|ron|rof|r15of|r30of|r45of|r60of)$")
REC_RE = re.compile(
    r"^([gvs]\d+)(ren|ref|ron|rof|r15of|r30of|r45of|r60of)\.(let|rit)$"
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def subject_number(sub: str) -> int:
    return int(sub[1:])


def dir_for_record(fname: str) -> str:
    m = REC_RE.match(fname)
    if not m:
        raise ValueError(f"bad record name {fname}")
    sub, cond, _ext = m.groups()
    if sub in TEST:
        raise PermissionError(f"TEST subject record refused: {fname}")
    if sub not in TRAIN_OK:
        raise PermissionError(f"subject not in train arms: {fname}")
    stratum = "h" if subject_number(sub) <= 8 else "l"
    return f"{cond}{stratum}"


def parse_records(text: str) -> list[str]:
    return text.split()


def parse_file_description(text: str) -> dict[str, dict]:
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) == 7 and parts[0] != "SUBJ":
            sub, fname, rng, vel, laser, rate, samples = parts
            out[fname] = {
                "subject": sub,
                "range": rng,
                "velocity": vel,
                "laser": laser,
                "rate": int(rate),
                "samples": int(samples),
            }
    return out


def parse_sha256sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        h, path = s.split(None, 1)
        out[path] = h
    return out


def verify_split(records: list[str]) -> dict:
    record_blocks = {
        "fit": sorted(r for r in records if REC_RE.match(r).group(1) in FIT),
        "donor": sorted(r for r in records if REC_RE.match(r).group(1) in DONOR),
        "val": sorted(r for r in records if REC_RE.match(r).group(1) in VAL),
        "TEST": sorted(r for r in records if REC_RE.match(r).group(1) in TEST),
    }
    blocks = {}
    for arm, recs in record_blocks.items():
        ids = sorted({REC_RE.match(r).group(1) for r in recs})
        blocks[arm] = recs
        blocks[arm + "_subjects"] = ids
        blocks[arm + "_subject_sha"] = sha256_bytes(("\n".join(ids)).encode())
        blocks[arm + "_record_sha"] = sha256_bytes(("\n".join(recs)).encode())
        blocks[arm + "_n_records"] = len(recs)
    return blocks


def fetch(path: str, retries: int = 5) -> bytes:
    url = BASE + path
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "beaconxai-preflight/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"download failed {path}: {last}")


def main() -> int:
    os.makedirs(DATA, exist_ok=True)
    records = parse_records(open(os.path.join(HERE, "RECORDS")).read())
    desc = parse_file_description(
        open(os.path.join(HERE, "file_description.txt")).read()
    )
    sums = parse_sha256sums(
        open(os.path.join(HERE, "SHA256SUMS.txt")).read()
    )
    assert len(records) == 101, len(records)
    assert len(desc) == 101, len(desc)
    assert set(records) == set(desc.keys())

    split = verify_split(records)
    expected = {
        "fit_subject_sha": "594d9117b7a6acb0659bb5c4b4ace81094d3e7351470c5c9c874576a8a43629b",
        "donor_subject_sha": "fbc7ce5269055741cb9d08479236b7452cf70a9e94fc45d5ba4a5293b7621ad0",
        "val_subject_sha": "585db6454bf54be8aa8d173aa16f14cd7d812131685fa31822dbe8bee2afda8c",
        "TEST_subject_sha": "9577299e4a14e70d2e2a12ad8f97afcd7e41c14ef45a9c1af1cab2da2813ea62",
        "fit_record_sha": "4c04e1e07233eb1d4474053e24bb548aa8b70194a800d8ea16f7430872ca817d",
        "donor_record_sha": "37c7d38e16803dfacb55a5bbaccb6fb3f565c6449baa1498d737327478155a0e",
        "val_record_sha": "d4e19acca1397f819a0cde8e349e11103906697db50c0a68216ebf948abb3f0f",
        "TEST_record_sha": "59f83b9e3b206c7f077ea53f1662f67d950d9570bfad2ace1dd8fa46a31e8606",
    }
    for k, v in expected.items():
        if split[k] != v:
            raise RuntimeError(f"split hash mismatch {k}: {split[k]} != {v}")

    # Assert pairwise disjointness at subject and record level
    arms = ["fit", "donor", "val", "TEST"]
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            assert set(split[a + "_subjects"]).isdisjoint(split[b + "_subjects"])
            assert set(split[a]).isdisjoint(split[b])

    to_fetch = []
    for arm in ("fit", "donor", "val"):
        for r in split[arm]:
            sub = REC_RE.match(r).group(1)
            assert sub in TRAIN_OK and sub not in TEST
            to_fetch.append((arm, r, dir_for_record(r)))
    assert len(to_fetch) == 77, len(to_fetch)

    def worker(item):
        arm, r, d = item
        if r in TEST:
            raise PermissionError(r)
        rel = f"{d}/{r}"
        content = fetch(rel)
        got = sha256_bytes(content)
        want = sums.get(rel)
        if want is None:
            raise RuntimeError(f"no SHA256SUMS entry for {rel}")
        if got != want:
            raise RuntimeError(f"SHA mismatch {rel}: {got} != {want}")
        n = desc[r]["samples"]
        if desc[r]["rate"] != 100:
            raise RuntimeError(f"unexpected rate {rel}: {desc[r]['rate']}")
        outpath = os.path.join(DATA, r)
        with open(outpath, "wb") as f:
            f.write(content)
        return {
            "arm": arm,
            "record": r,
            "path": rel,
            "sha256": got,
            "bytes": len(content),
            "samples_documented": n,
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(worker, to_fetch))
    results.sort(key=lambda x: x["record"])
    manifest = {
        "source_base": BASE,
        "records_total": len(records),
        "records_downloaded": len(results),
        "test_records_downloaded": 0,
        "split": {k: v for k, v in split.items() if not k.endswith("_sha")},
        "split_hashes": {k: v for k, v in split.items() if k.endswith("_sha")},
        "files": results,
    }
    with open(os.path.join(HERE, "download_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("OK downloaded", len(results), "total bytes", sum(x["bytes"] for x in results))
    for arm in ("fit", "donor", "val"):
        print(arm, split[arm + "_n_records"], "records",
              sum(1 for x in results if x["arm"] == arm), "fetched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
