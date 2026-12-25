"""Loader / windowing / split helpers for wearable-device-dataset STRESS.

TRAIN-only preflight.  Hard guard: only fit/donor/val subject IDs are ever
allowed to be read; TEST subject IDs raise before any path access.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

T = 80
FS = 4.0
SPLIT_SALT = "2026122601:wearable_stress:"

EXPECTED_SPLIT = {
    "fit": sorted("S02 S03 S07 S09 S10 S11 S13 S14 S15 S16 "
                  "f01 f02 f04 f08 f10 f11 f13 f15 f16".split()),
    "donor": sorted("S05 S12 S18 f05 f09 f17".split()),
    "val": sorted("S08 S17 f03 f07".split()),
    "TEST": sorted("S01 S04 S06 f06 f12 f18".split()),
}
TRAIN_ARMS = ("fit", "donor", "val")
TRAIN_SUBJECTS = set().union(*(set(EXPECTED_SPLIT[a]) for a in TRAIN_ARMS))
TEST_SUBJECTS = set(EXPECTED_SPLIT["TEST"])
EXCLUDED_SUBJECTS = {"f14"}

CAPS = {"fit": 150, "donor": 50, "val": 35}
SEED_BASE = {"fit": 2026122621, "donor": 2026122622, "val": 2026122623}

# Protocol segment order and tag-line pairs (0-based line indices in tags.csv).
# Convention resolved from the published top-level Wearable_Dataset.ipynb
# (V1: 12 marks / 13 lines; V2: 9 lines) and verified on fit/donor/val.
SEGMENT_SPECS = {
    "V1": {
        "order": ["Baseline", "Stroop", "First Rest", "TMCT",
                  "Second Rest", "Real Opinion", "Opposite Opinion",
                  "Subtract"],
        "pairs": {
            "Baseline": (0, 1), "Stroop": (2, 3),
            "First Rest": (3, 4), "TMCT": (4, 5),
            "Second Rest": (5, 6), "Real Opinion": (6, 7),
            "Opposite Opinion": (8, 9), "Subtract": (10, 11),
        },
        "stress": {"Stroop", "TMCT", "Real Opinion",
                   "Opposite Opinion", "Subtract"},
        "n_lines": 13,
    },
    "V2": {
        "order": ["Baseline", "TMCT", "First Rest", "Real Opinion",
                  "Opposite Opinion", "Second Rest", "Subtract"],
        "pairs": {
            "Baseline": (0, 1), "TMCT": (1, 2),
            "First Rest": (2, 3), "Real Opinion": (3, 4),
            "Opposite Opinion": (5, 6), "Second Rest": (6, 7),
            "Subtract": (7, 8),
        },
        "stress": {"TMCT", "Real Opinion", "Opposite Opinion", "Subtract"},
        "n_lines": 9,
    },
}


class TestGuardError(RuntimeError):
    pass


def subject_version(s: str) -> str:
    return "V1" if s.startswith("S") else "V2"


def subject_code(s: str) -> int:
    """S01-S18 -> 1-18; f01-f18 -> 101-118 (f14 excluded -> 114 unused)."""
    if s.startswith("S"):
        return int(s[1:])
    if s.startswith("f"):
        return 100 + int(s[1:])
    raise ValueError(s)


def split_key(s: str) -> str:
    return hashlib.sha256((SPLIT_SALT + s).encode()).hexdigest()


def deterministic_split(subjects: list[str] | None = None) -> dict[str, Any]:
    subs = list(subjects) if subjects is not None else (
        [f"S{i:02d}" for i in range(1, 19)]
        + [f"f{i:02d}" for i in range(1, 19) if i != 14]
    )
    subs = [s for s in subs if s not in EXCLUDED_SUBJECTS]
    arms: dict[str, list[str]] = {a: [] for a in ("fit", "donor", "val", "TEST")}
    ranked: dict[str, list[str]] = {}
    for ver, alloc in (
        ("V1", [("fit", 10), ("donor", 3), ("val", 2), ("TEST", 3)]),
        ("V2", [("fit", 9), ("donor", 3), ("val", 2), ("TEST", 3)]),
    ):
        ids = sorted([s for s in subs if subject_version(s) == ver],
                     key=lambda s: (split_key(s), s))
        ranked[ver] = ids
        pos = 0
        for arm, n in alloc:
            arms[arm].extend(ids[pos:pos + n])
            pos += n
    for a in arms:
        arms[a] = sorted(arms[a])
    fps = {
        a: hashlib.sha256(("\n".join(arms[a])).encode()).hexdigest()
        for a in arms
    }
    return {
        "arms": arms,
        "fingerprints": fps,
        "ranked": ranked,
        "salt": SPLIT_SALT,
        "rule": "sha256(salt+subject); sort within V1/V2; "
                "V1 fit10/donor3/val2/TEST3; V2 fit9/donor3/val2/TEST3",
    }


def expected_split() -> dict[str, Any]:
    fps = {
        a: hashlib.sha256(("\n".join(EXPECTED_SPLIT[a])).encode()).hexdigest()
        for a in EXPECTED_SPLIT
    }
    return {"arms": {a: sorted(EXPECTED_SPLIT[a]) for a in EXPECTED_SPLIT},
            "fingerprints": fps}


def guard_train_subject(s: str, allowed: set[str], mode: str = "TRAIN") -> None:
    if s in TEST_SUBJECTS or s in EXCLUDED_SUBJECTS or s not in allowed:
        raise TestGuardError(f"subject {s} is not allowed in {mode}")


def parse_time(s: str) -> datetime:
    return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S")


def load_eda(path: Path, subject: str) -> dict[str, Any]:
    """Load EDA.csv with S02 line-6195 truncation rule."""
    lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    if len(lines) < 3:
        raise ValueError("EDA file too short")
    t0 = parse_time(lines[0])
    fs = float(lines[1].split(",")[0])
    if abs(fs - FS) > 1e-12:
        raise ValueError(f"sampling rate {fs} != 4.0")
    raw_lines = lines[2:]
    info: dict[str, Any] = {
        "n_file_lines": int(len(lines)),
        "fs": fs,
        "t0": t0,
    }
    if subject == "S02":
        # keep lines 1..6194 (1-based) => indices 0..6193; drop 6195 onward
        keep_n = 6194
        if len(lines) <= keep_n:
            raise ValueError("S02 file shorter than truncation line")
        kept_lines = lines[:keep_n]
        vals_raw = [float(x) for x in raw_lines if x.strip() != ""]
        trunc_vals = np.asarray(
            [float(x) for x in kept_lines[2:] if x.strip() != ""],
            dtype=np.float64,
        )
        dropped_head = np.asarray(
            [float(x) for x in raw_lines[len(trunc_vals):len(trunc_vals) + 30]],
            dtype=np.float64,
        )
        # Verify duplication: dropped head repeats the start of the record.
        dup_match = bool(
            len(dropped_head) >= 10
            and np.allclose(dropped_head[:10], trunc_vals[:10],
                            atol=0, rtol=0)
        )
        if not dup_match:
            raise ValueError("S02 truncation did not remove duplicated signal")
        info["s02_truncation"] = {
            "rule": "keep lines 1-6194, drop line 6195 onward",
            "file_lines": int(len(lines)),
            "kept_data_rows": int(len(trunc_vals)),
            "dropped_data_rows": int(len(vals_raw) - len(trunc_vals)),
            "dropped_head_equals_record_start": dup_match,
            "line_6195_value": float(raw_lines[len(trunc_vals)]),
            "first_value": float(trunc_vals[0]),
        }
        vals = trunc_vals
    else:
        vals = np.asarray([float(x) for x in raw_lines if x.strip() != ""],
                          dtype=np.float64)
    info["n_samples"] = int(len(vals))
    info["finite_fraction"] = float(np.mean(np.isfinite(vals))) if len(vals) else 0.0
    return {"x": vals, "meta": info}


def parse_tags(path: Path, subject: str) -> dict[str, Any]:
    """Parse documented timed task boundaries and return sample segments."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    ver = subject_version(subject)
    spec = SEGMENT_SPECS[ver]
    times = [parse_time(ln) for ln in lines]
    # ascend / deduplicate exact repeats (protocol §2.3)
    if any(times[i + 1] < times[i] for i in range(len(times) - 1)):
        raise ValueError("tags not ascending")
    uniq: list[datetime] = []
    for t in times:
        if not uniq or t != uniq[-1]:
            uniq.append(t)
    if len(uniq) != len(times):
        raise ValueError("tags contain exact repeats")
    if len(lines) != spec["n_lines"]:
        raise ValueError(
            f"{subject} tag line count {len(lines)} != documented "
            f"{spec['n_lines']} for {ver}")
    out: dict[str, tuple[int, int]] = {}
    for name, (i, j) in spec["pairs"].items():
        if j >= len(times):
            raise ValueError(f"tag pair out of range for {name}")
        if times[j] <= times[i]:
            raise ValueError(f"non-positive duration for {name}")
        out[name] = (i, j)
    return {
        "subject": subject, "version": ver, "n_tag_lines": int(len(times)),
        "times": times, "pairs": out,
        "protocol_segment_order": list(spec["order"]),
        "stress_segments": sorted(spec["stress"]),
        "unused_gap_pairs": _gap_pairs(len(times), spec["pairs"]),
    }


def _gap_pairs(n_lines: int, pairs: dict[str, tuple[int, int]]) -> list[tuple[int, int]]:
    used = set()
    for a, b in pairs.values():
        used.add(a); used.add(b)
    gaps = []
    for i in range(n_lines - 1):
        if i not in used or (i + 1) not in used:
            # keep only adjacent pairs not part of a task/rest pair
            if not any((a == i and b == i + 1) for a, b in pairs.values()):
                gaps.append((i, i + 1))
    return gaps


def build_subject_windows(
    subject: str,
    data_dir: Path,
    arm: str,
) -> dict[str, Any]:
    """Load one TRAIN subject, z-score record, build non-overlapping windows."""
    guard_train_subject(subject, TRAIN_SUBJECTS, mode="LOAD")
    root = data_dir / "subjects" / subject
    eda = load_eda(root / "EDA.csv", subject)
    tags = parse_tags(root / "tags.csv", subject)
    x = eda["x"]
    meta = eda["meta"]
    result: dict[str, Any] = {
        "subject": subject,
        "arm": arm,
        "version": subject_version(subject),
        "approved": True,
        "exclusions": [],
        "windows": [],
        "eda_meta": {
            "n_samples": meta["n_samples"],
            "n_file_lines": meta["n_file_lines"],
            "fs": meta["fs"],
            "finite_fraction": meta["finite_fraction"],
            "t0": meta["t0"].strftime("%Y-%m-%d %H:%M:%S"),
        },
        "s02_truncation": meta.get("s02_truncation"),
        "n_tag_lines": tags["n_tag_lines"],
        "tag_segments": {},
    }
    if not np.isfinite(x).all():
        result["exclusions"].append("record_nonfinite")
        return result
    if len(x) == 0:
        result["exclusions"].append("record_empty")
        return result
    std_pop = float(np.std(x, ddof=0))
    if not np.isfinite(std_pop) or std_pop <= 1e-12:
        result["exclusions"].append("record_flatline")
        return result
    z = (x - float(np.mean(x))) / max(std_pop, 1e-8)
    t0 = meta["t0"]
    N = len(z)

    # Convert all pairs to sample indices, clamp, validate.
    spec = SEGMENT_SPECS[tags["version"]]
    seg_idx_order = {name: i for i, name in enumerate(spec["order"])}
    segs: dict[str, tuple[int, int]] = {}
    for name, (i, j) in tags["pairs"].items():
        ta, tb = tags["times"][i], tags["times"][j]
        if ta < t0:
            result["exclusions"].append(f"tag_before_eda_start:{name}")
            return result
        a = int(round((ta - t0).total_seconds() * FS))
        b = int(round((tb - t0).total_seconds() * FS))
        a = max(0, min(a, N)); b = max(0, min(b, N))
        if b <= a:
            result["exclusions"].append(f"degenerate_segment:{name}")
            return result
        segs[name] = (a, b)
    # Non-overlap across mapped segments (adjacent pairs in doc are non-overlap).
    ordered = sorted(segs.items(), key=lambda kv: kv[1])
    for k in range(len(ordered) - 1):
        if ordered[k][1][1] > ordered[k + 1][1][0]:
            result["exclusions"].append(
                f"segment_overlap:{ordered[k][0]}/{ordered[k + 1][0]}")
            return result
    result["tag_segments"] = {
        name: {"start": int(a), "end": int(b),
               "duration_s": float((b - a) / FS),
               "n_windows": int(max(0, (b - a) // T)),
               "label": (0 if name == "Baseline"
                         else (1 if name in spec["stress"] else None))}
        for name, (a, b) in segs.items()
    }
    n_nonfinite_windows = 0
    n_flatline_windows = 0
    for name, (a, b) in segs.items():
        if name == "Baseline":
            y = 0
        elif name in spec["stress"]:
            y = 1
        else:
            continue  # rest / excluded
        L = b - a
        nwin = L // T
        for k in range(nwin):
            w = z[a + T * k:a + T * (k + 1)]
            if not np.isfinite(w).all():
                n_nonfinite_windows += 1
                continue
            if float(np.std(w, ddof=0)) <= 1e-12:
                n_flatline_windows += 1
                continue
            result["windows"].append({
                "subject": subject,
                "arm": arm,
                "version": subject_version(subject),
                "segment": name,
                "segment_index": int(seg_idx_order[name]),
                "window_start": int(a + T * k),
                "window_index": int(k),
                "y": int(y),
                "x": w.astype(np.float64).copy(),
            })
    result["n_windows_raw"] = int(sum(
        max(0, (b - a) // T) for name, (a, b) in segs.items()
        if name == "Baseline" or name in spec["stress"]))
    result["n_nonfinite_windows_excluded"] = int(n_nonfinite_windows)
    result["n_flatline_windows_excluded"] = int(n_flatline_windows)
    result["n_windows"] = int(len(result["windows"]))
    result["n_class0"] = int(sum(1 for w in result["windows"] if w["y"] == 0))
    result["n_class1"] = int(sum(1 for w in result["windows"] if w["y"] == 1))
    return result


def sample_arm(
    records: list[dict[str, Any]],
    arm: str,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Per protocol §2.4: sort, per-class RNG without replacement, re-sort."""
    cap = CAPS[arm]
    seed_base = SEED_BASE[arm]
    chosen: list[dict[str, Any]] = []
    for c in (0, 1):
        pool = [r for r in records if int(r["y"]) == c]
        pool.sort(key=lambda r: (r["subject"], r["segment_index"],
                                 r["window_start"]))
        if not pool:
            continue
        k = min(cap, len(pool))
        rng = np.random.default_rng(seed_base + c)
        pick = rng.choice(len(pool), size=k, replace=False)
        chosen.extend(pool[int(i)] for i in pick)
    chosen.sort(key=lambda r: (r["subject"], r["segment_index"],
                               r["window_start"]))
    meta = []
    for ci, r in enumerate(chosen):
        rr = {k: v for k, v in r.items() if k != "x"}
        rr["case_index"] = ci
        meta.append(rr)
    X = np.asarray([r["x"] for r in chosen], dtype=np.float64)
    if len(X):
        X = X.reshape(-1, T, 1)
    else:
        X = np.zeros((0, T, 1), dtype=np.float64)
    return meta, X


def policy_scores(results: list[dict[str, Any]]) -> tuple[np.ndarray, list[int]]:
    scores = np.asarray([
        float(r["margin_top1_top2_before"]) if r["issued"] else -np.inf
        for r in results
    ], dtype=float)
    order = sorted(
        range(len(results)),
        key=lambda i: (-(scores[i] if np.isfinite(scores[i]) else -np.inf),
                       int(results[i]["case_index"])),
    )
    return scores, order


def evaluate_fixed_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    K = int(math.ceil(0.25 * n)) if n else 0
    scores, order = policy_scores(results)
    Q = order[:K]
    selected = [results[i] for i in Q]
    q_issued = sum(1 for r in selected if r["issued"])
    hits = sum(1 for r in selected if r["L3plus_pool"])
    coverage = q_issued / n if n else 0.0
    precision = hits / K if K else 0.0
    all_k_issued = bool(q_issued == K)
    return {
        "n": int(n),
        "K": int(K),
        "selected_case_indices": [int(results[i]["case_index"]) for i in Q],
        "selected_issued": int(q_issued),
        "selected_hits_L3plus": int(hits),
        "coverage_issued_over_n": float(coverage),
        "precision_hits_over_K": float(precision),
        "all_K_issued": all_k_issued,
        "coverage_ge_0.25": bool(coverage >= 0.25 - 1e-12),
        "criterion2_descriptive_pass_ge0.80": bool(
            all_k_issued and precision >= 0.80),
        "note": "val top-25% is descriptive only; fixed rule not tuned",
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (max(0.0, center - half), min(1.0, center + half))
