#!/usr/bin/env python3
"""Deterministic synthetic generator for the GT-BEACON bench.

Implements PROTOCOL.md section 3 (FROZEN 23 Dec 2026). No aeon, no dataset
loader, no TEST access. New files only under artifacts/gt_bench_2026_12_25/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE = 20261225
T = 96
C = 1
L_STAR = 24
START_LO, START_HI = 8, 64  # inclusive, 57 positions, 8-sample margins
SUB_OFFSETS = (0, 10, 20)
SUB_LEN = 4

FAMILIES = ("F1", "F2", "F3")
STRATUM_AMPLITUDES = {
    "F1": (0.9, 1.3, 1.8),
    "F2": (0.5, 0.8, 1.2),
    "F3": (0.9, 1.3, 1.8),
}

ROLE_FIT = 1
ROLE_DONOR = 2
ROLE_VAL = 3
ROLE_POOL = 4

N_CLASS0_FIT = 120
N_CLASS1_FIT_PER_STRATUM = 40
N_CLASS0_DONOR = 90
N_CLASS1_DONOR_PER_STRATUM = 30
N_CLASS0_VAL = 100
N_CLASS1_VAL_PER_STRATUM = 20

POOL_PER_STRATUM = 200
QUERY_TARGET_PER_STRATUM = 80
QUERY_MIN_PER_STRATUM = 50

CLASS0_STRATUM = 9


def array_sha256(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(str(arr.dtype).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def _rng(family_idx: int, role: int, k: int, i: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence([BASE, int(family_idx), int(role), int(k), int(i)])
    )


def _ar1(rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1): x_t = 0.5 x_{t-1} + eps_t, x0 ~ N(0, 4/3)."""
    x = np.empty(T, dtype=np.float64)
    x[0] = rng.normal(0.0, np.sqrt(4.0 / 3.0))
    eps = rng.normal(0.0, 1.0, size=T - 1)
    for t in range(1, T):
        x[t] = 0.5 * x[t - 1] + eps[t - 1]
    return x


def _apply_sub_bumps(x: np.ndarray, start: int, amp: float) -> None:
    for rel in SUB_OFFSETS:
        a = int(start) + rel
        x[a:a + SUB_LEN] += float(amp)


def _place_nuisance(
    rng: np.random.Generator,
    base_start: int | None,
    n_present: int,
    max_attempts: int = 2000,
) -> list[int]:
    """Uniform starts in [4, 68], >=4 gap from I*, each other and borders."""
    starts: list[int] = []
    attempts = 0
    while len(starts) < n_present and attempts < max_attempts:
        attempts += 1
        cand = int(rng.integers(4, 69))  # 4..68 inclusive
        if base_start is not None:
            if not (
                cand >= int(base_start) + L_STAR + 4
                or cand + L_STAR <= int(base_start) - 4
            ):
                continue
        ok = True
        for s in starts:
            if not (
                cand >= s + L_STAR + 4 or cand + L_STAR <= s - 4
            ):
                ok = False
                break
        if ok:
            starts.append(cand)
    return starts


def _make_window(
    family_idx: int,
    role: int,
    k: int,
    i: int,
    y: int,
    amp: float | None,
) -> tuple[np.ndarray, int | None, list[int]]:
    """Return (window [T,1], I* start or None, nuisance starts)."""
    fam = FAMILIES[family_idx]
    rng = _rng(family_idx, role, k, i)
    bg = _ar1(rng)
    x = bg.copy()
    start: int | None = None
    nuis: list[int] = []
    if int(y) == 1:
        assert amp is not None
        start = int(rng.integers(START_LO, START_HI + 1))
        if fam == "F1":
            _apply_sub_bumps(x, start, amp)
        elif fam == "F2":
            x[start:start + L_STAR] *= (1.0 + float(amp))
        else:  # F3
            _apply_sub_bumps(x, start, amp)
            n_present = int(rng.random() < 0.60) + int(rng.random() < 0.60)
            nuis = _place_nuisance(rng, start, n_present)
            for ns in nuis:
                _apply_sub_bumps(x, ns, amp)
    else:
        if fam == "F3":
            amps = STRATUM_AMPLITUDES[fam]
            a0 = float(amps[int(rng.integers(0, len(amps)))])
            n_present = int(rng.random() < 0.45) + int(rng.random() < 0.45)
            nuis = _place_nuisance(rng, None, n_present)
            for ns in nuis:
                _apply_sub_bumps(x, ns, a0)
        else:
            # F1/F2 class 0: pure background, no injected sub-bumps.
            nuis = []
    return x[:, None].astype(np.float64), start, nuis


def generate_family(family_idx: int) -> dict[str, Any]:
    """Generate the full pre-specified split set for one family."""
    fam = FAMILIES[family_idx]
    amps = STRATUM_AMPLITUDES[fam]

    fit_X, fit_y = [], []
    fit_starts, fit_nuis = [], []
    for i in range(N_CLASS0_FIT):
        x, s, nu = _make_window(family_idx, ROLE_FIT, CLASS0_STRATUM, i, 0, None)
        fit_X.append(x); fit_y.append(0); fit_starts.append(-1); fit_nuis.append(nu)
    for k in range(3):
        for i in range(N_CLASS1_FIT_PER_STRATUM):
            x, s, nu = _make_window(family_idx, ROLE_FIT, k, i, 1, amps[k])
            fit_X.append(x); fit_y.append(1); fit_starts.append(int(s)); fit_nuis.append(nu)

    don_X, don_y = [], []
    don_starts, don_nuis = [], []
    for i in range(N_CLASS0_DONOR):
        x, s, nu = _make_window(family_idx, ROLE_DONOR, CLASS0_STRATUM, i, 0, None)
        don_X.append(x); don_y.append(0); don_starts.append(-1); don_nuis.append(nu)
    for k in range(3):
        for i in range(N_CLASS1_DONOR_PER_STRATUM):
            x, s, nu = _make_window(family_idx, ROLE_DONOR, k, i, 1, amps[k])
            don_X.append(x); don_y.append(1); don_starts.append(int(s)); don_nuis.append(nu)

    val_X, val_y = [], []
    val_starts, val_nuis = [], []
    for i in range(N_CLASS0_VAL):
        x, s, nu = _make_window(family_idx, ROLE_VAL, CLASS0_STRATUM, i, 0, None)
        val_X.append(x); val_y.append(0); val_starts.append(-1); val_nuis.append(nu)
    for k in range(3):
        for i in range(N_CLASS1_VAL_PER_STRATUM):
            x, s, nu = _make_window(family_idx, ROLE_VAL, k, i, 1, amps[k])
            val_X.append(x); val_y.append(1); val_starts.append(int(s)); val_nuis.append(nu)

    pool_X, pool_y = [], []
    pool_stratum, pool_istar = [], []
    pool_amp, pool_nuis = [], []
    for k in range(3):
        for i in range(POOL_PER_STRATUM):
            x, s, nu = _make_window(family_idx, ROLE_POOL, k, i, 1, amps[k])
            pool_X.append(x); pool_y.append(1)
            pool_stratum.append(k); pool_istar.append(int(s))
            pool_amp.append(float(amps[k])); pool_nuis.append(nu)

    out: dict[str, Any] = {
        "family": fam,
        "family_idx": int(family_idx),
        "fit_X": np.stack(fit_X).astype(np.float64),
        "fit_y": np.asarray(fit_y, dtype=int),
        "fit_start": np.asarray(fit_starts, dtype=int),
        "donor_X": np.stack(don_X).astype(np.float64),
        "donor_y": np.asarray(don_y, dtype=int),
        "donor_start": np.asarray(don_starts, dtype=int),
        "val_X": np.stack(val_X).astype(np.float64),
        "val_y": np.asarray(val_y, dtype=int),
        "val_start": np.asarray(val_starts, dtype=int),
        "pool_X": np.stack(pool_X).astype(np.float64),
        "pool_y": np.asarray(pool_y, dtype=int),
        "pool_stratum": np.asarray(pool_stratum, dtype=int),
        "pool_istar": np.asarray(pool_istar, dtype=int),
    }
    # Nuisance counts for invariant checks (metadata, not arrays of data).
    out["_nuisance_counts"] = {
        "fit_class0": [len(v) for v, yy in zip(fit_nuis, fit_y) if yy == 0],
        "donor_class0": [len(v) for v, yy in zip(don_nuis, don_y) if yy == 0],
        "val_class0": [len(v) for v, yy in zip(val_nuis, val_y) if yy == 0],
        "pool_class1": [len(v) for v in pool_nuis],
    }
    check_invariants(out)
    return out


def check_invariants(d: dict[str, Any]) -> None:
    fam = d["family"]
    fit_X, fit_y = d["fit_X"], d["fit_y"]
    don_X, don_y = d["donor_X"], d["donor_y"]
    val_X, val_y = d["val_X"], d["val_y"]
    pool_X, pool_y = d["pool_X"], d["pool_y"]
    assert fit_X.shape == (240, T, C) and fit_X.dtype == np.float64
    assert don_X.shape == (180, T, C) and val_X.shape == (160, T, C)
    assert pool_X.shape == (600, T, C)
    for arr in (fit_X, don_X, val_X, pool_X):
        assert np.isfinite(arr).all()
    assert int(np.sum(fit_y == 0)) == 120 and int(np.sum(fit_y == 1)) == 120
    assert int(np.sum(don_y == 0)) == 90 and int(np.sum(don_y == 1)) == 90
    assert int(np.sum(val_y == 0)) == 100 and int(np.sum(val_y == 1)) == 60
    assert int(np.sum(pool_y == 1)) == 600
    # class-1 strata counts (fit/donor/val) via recorded starts >=0
    assert int(np.sum(d["fit_start"] >= 0)) == 120
    assert int(np.sum(d["donor_start"] >= 0)) == 90
    assert int(np.sum(d["val_start"] >= 0)) == 60
    # I* validity
    for st in (d["fit_start"], d["donor_start"], d["val_start"], d["pool_istar"]):
        pos = st[st >= 0]
        assert len(pos) > 0
        assert int(pos.min()) >= START_LO and int(pos.max()) <= START_HI
    # class-0 invariant
    nc = d["_nuisance_counts"]
    if fam in ("F1", "F2"):
        assert all(v == 0 for v in nc["fit_class0"])
        assert all(v == 0 for v in nc["donor_class0"])
        assert all(v == 0 for v in nc["val_class0"])
    else:
        assert all(v <= 2 for v in nc["fit_class0"])
        assert all(v <= 2 for v in nc["donor_class0"])
        assert all(v <= 2 for v in nc["val_class0"])
    # class-0 never carries I*
    for yy, st in ((fit_y, d["fit_start"]), (don_y, d["donor_start"]),
                   (val_y, d["val_start"])):
        assert np.all(st[yy == 0] == -1)
    # stratified pool counts
    for k in range(3):
        assert int(np.sum(d["pool_stratum"] == k)) == POOL_PER_STRATUM


def data_hashes(d: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in (
        "fit_X", "fit_y", "fit_start",
        "donor_X", "donor_y", "donor_start",
        "val_X", "val_y", "val_start",
        "pool_X", "pool_y", "pool_stratum", "pool_istar",
    ):
        out[f"{d['family']}/{key}"] = array_sha256(d[key])
    return out


def select_queries(model: Any, d: dict[str, Any]) -> dict[str, Any]:
    """Query set = first 80 predicted class-1 pool windows per stratum."""
    pool_X = d["pool_X"]
    probs = np.asarray(model.predict_proba(pool_X), dtype=float)
    pred = np.argmax(probs, axis=1)
    query_idx: list[int] = []
    query_stratum: list[int] = []
    query_slot: list[int] = []
    availability: dict[str, Any] = {}
    valid = True
    for k in range(3):
        cand = np.flatnonzero((d["pool_stratum"] == k) & (pred == 1))
        picked = cand[:QUERY_TARGET_PER_STRATUM]
        availability[f"stratum_{k}"] = {
            "n_pool": int(np.sum(d["pool_stratum"] == k)),
            "n_predicted_class1": int(len(cand)),
            "n_selected": int(len(picked)),
        }
        if len(picked) < QUERY_MIN_PER_STRATUM:
            valid = False
        for slot, pidx in enumerate(picked.tolist()):
            query_idx.append(int(pidx))
            query_stratum.append(int(k))
            query_slot.append(int(slot))
    idx = np.asarray(query_idx, dtype=int)
    strt = np.asarray(query_stratum, dtype=int)
    slot = np.asarray(query_slot, dtype=int)
    istar = d["pool_istar"][idx] if len(idx) else np.zeros(0, dtype=int)
    return {
        "query_X": pool_X[idx] if len(idx) else np.zeros((0, T, C)),
        "query_istar_start": istar.astype(int),
        "query_istar": np.stack([istar, istar + L_STAR], axis=1)
        if len(idx) else np.zeros((0, 2), dtype=int),
        "query_stratum": strt,
        "query_slot": slot,
        "query_pool_index": idx,
        "availability": availability,
        "min_per_stratum_ok": bool(valid),
    }


def generate_all(write: bool = False) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    fams: dict[int, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for f in range(3):
        d = generate_family(f)
        fams[f] = d
        hashes.update(data_hashes(d))
        if write:
            data_dir = HERE / "data"
            data_dir.mkdir(exist_ok=True)
            np.savez(
                data_dir / f"{FAMILIES[f]}.npz",
                fit_X=d["fit_X"], fit_y=d["fit_y"], fit_start=d["fit_start"],
                donor_X=d["donor_X"], donor_y=d["donor_y"], donor_start=d["donor_start"],
                val_X=d["val_X"], val_y=d["val_y"], val_start=d["val_start"],
                pool_X=d["pool_X"], pool_y=d["pool_y"],
                pool_stratum=d["pool_stratum"], pool_istar=d["pool_istar"],
            )
    return fams, hashes


def main() -> None:
    fams, hashes = generate_all(write=True)
    out = HERE / "data_sha256.json"
    out.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    print(f"generated 3 families; {len(hashes)} array hashes -> {out}")
    for f, d in fams.items():
        print(FAMILIES[f], d["fit_X"].shape, d["donor_X"].shape,
              d["val_X"].shape, d["pool_X"].shape)


if __name__ == "__main__":
    main()
