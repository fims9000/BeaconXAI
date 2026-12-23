"""Guard and preprocessing tests for the TRAIN-only MIT-BIH protocol."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    AAMI_MAP,
    CACHE_DIR,
    DS1_RECORDS,
    DS2_RECORDS,
    DS2AccessError,
    assert_no_ds2_files,
    guard_train_path,
    guard_train_record,
    sha256_json,
    split_config_hash,
)
from download_ds1 import build_file_list  # noqa: E402
from extract_ds1 import (  # noqa: E402
    extract_beats_from_arrays,
    make_splits,
    map_symbol,
    sample_capped_class,
    zscore_window,
)


@pytest.mark.parametrize("rid", DS2_RECORDS)
def test_guard_rejects_every_ds2_id(rid):
    with pytest.raises(DS2AccessError):
        guard_train_record(rid)
    with pytest.raises(DS2AccessError):
        guard_train_record(f"{rid}.dat")
    with pytest.raises(DS2AccessError):
        guard_train_path(Path("/tmp/opencode/mitdb_ds1") / f"{rid}.hea")


@pytest.mark.parametrize("rid", DS1_RECORDS)
def test_guard_accepts_every_ds1_id(rid):
    assert guard_train_record(rid) == rid
    assert guard_train_record(f"{rid}.atr") == rid


@pytest.mark.parametrize("rid", [102, 104, 107, 217, 999])
def test_guard_rejects_non_protocol_ids(rid):
    with pytest.raises(DS2AccessError):
        guard_train_record(rid)


def test_downloader_file_list_is_ds1_only():
    files = build_file_list()
    assert len(files) == 22 * 3
    ids = {int(fn[:3]) for fn in files}
    assert ids == set(DS1_RECORDS)
    assert not (ids & set(DS2_RECORDS))
    assert all(fn.endswith((".dat", ".hea", ".atr")) for fn in files)


def test_assert_no_ds2_files_detects_ds2_fixture():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "101.hea").write_text("ok")
        assert_no_ds2_files(d)
        (d / "202.hea").write_text("bad")
        with pytest.raises(DS2AccessError):
            assert_no_ds2_files(d)


def test_actual_ds1_cache_has_no_ds2_files_and_guards_hold():
    if not CACHE_DIR.exists():
        pytest.skip("DS1 cache not present")
    assert_no_ds2_files(CACHE_DIR)
    present = {p.name for p in CACHE_DIR.iterdir() if p.is_file()}
    expected = {f"{r}{s}" for r in DS1_RECORDS for s in (".dat", ".hea", ".atr")}
    assert expected.issubset(present)
    assert not any(
        fn.startswith(tuple(f"{r}." for r in DS2_RECORDS)) for fn in present
    )
    meta_path = HERE / "ds1_dataset_meta.json"
    if meta_path.is_file():
        import json

        meta = json.loads(meta_path.read_text())
        assert meta.get("protocol_mlii_by_name_preflight_passed") is True
        by_rec = {int(r["record"]): r for r in meta.get("per_record", [])}
        assert by_rec[114]["channel_used"] == 1
        assert by_rec[114]["header_sig_names"] == ["V5", "MLII"]
        assert set(by_rec) == set(DS1_RECORDS)


def test_aami_mapping_and_window_zscore():
    expected = {
        "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1,
        "V": 2, "E": 2, "F": 3,
    }
    for sym, cls in expected.items():
        assert map_symbol(sym) == cls
    for sym in ("/", "f", "Q", "?", "|", "+"):
        assert map_symbol(sym) is None
    raw = np.linspace(-3.0, 5.0, 260)
    z = zscore_window(raw)
    assert z.shape == (260,)
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std(ddof=0)) - 1.0) < 1e-12
    const = zscore_window(np.ones(260) * 7.0)
    assert np.allclose(const, 0.0)


def test_extract_beats_boundary_mapping_and_order():
    n = 1000
    signal = np.sin(np.arange(n) * 0.1)[:, None]
    peaks = np.array([10, 150, 500, 500 + 129, 500 + 130, 870, 980])
    syms = ["N", "/", "V", "F", "S", "N", "N"]
    beats = extract_beats_from_arrays(signal, peaks, syms, 101)
    # r=10 fails left boundary; r=980 fails right boundary; '/' excluded.
    kept_peaks = [b["peak_sample"] for b in beats]
    assert kept_peaks == [500, 500 + 129, 500 + 130, 870]
    assert [b["y"] for b in beats] == [2, 3, 1, 0]
    assert all(b["window"].shape == (260,) for b in beats)
    assert all(abs(float(b["window"].mean())) < 1e-12 for b in beats)
    assert all(b["record_id"] == 101 for b in beats)
    with pytest.raises(DS2AccessError):
        extract_beats_from_arrays(signal, peaks, syms, 202)


def test_sample_capped_class_deterministic_and_sorted():
    beats = [
        {"window": np.zeros(260), "y": 0, "record_id": r, "peak_sample": p}
        for r, p in [(106, 50), (101, 20), (101, 10), (106, 5), (101, 30)]
    ]
    a, ia = sample_capped_class(beats, 0, cap=3, seed_base=2026122501)
    b, ib = sample_capped_class(list(reversed(beats)), 0, cap=3, seed_base=2026122501)
    assert ia == ib
    assert [(x["record_id"], x["peak_sample"]) for x in a] == [
        (x["record_id"], x["peak_sample"]) for x in b
    ]
    ordered = sorted(a, key=lambda x: (x["record_id"], x["peak_sample"]))
    assert a == ordered
    assert len(a) == 3


def test_splits_disjoint_and_deterministic():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 100)
    rng.shuffle(y)
    s1 = make_splits(y)
    s2 = make_splits(y.copy())
    assert s1 == s2
    fit = set(s1["fit_idx"])
    donor = set(s1["donor_idx"])
    va = set(s1["va"])
    assert not (fit & donor) and not (fit & va) and not (donor & va)
    assert len(fit | donor | va) == len(y)
    assert s1["split_config_hash"] == split_config_hash()


def test_hashes_reproducible():
    assert split_config_hash() == split_config_hash()
    assert len(sha256_json({"a": 1})) == 64


def test_test_mode_guard_aborts_before_any_ds2_when_unfrozen():
    from run_mitbih_protocol import _test_mode_guards

    # Current protocol is DRAFT and no lock/burn manifest exists; this guard
    # must fail before any DS2 loader is reached.
    with pytest.raises(RuntimeError):
        _test_mode_guards()
