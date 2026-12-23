"""Guard and preprocessing tests for the TRAIN-only Apnea-ECG protocol."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from apnea_common import (  # noqa: E402
    CACHE_DIR,
    DONOR_RECORDS,
    FIT_RECORDS,
    HIDDEN_RECORDS,
    LABELLED_RECORDS,
    TEST_RECORDS,
    TRAIN_RECORDS,
    VAL_RECORDS,
    ApneaAccessError,
    assert_no_forbidden_files,
    guard_train_filename,
    guard_train_path,
    guard_train_record,
    sha256_json,
    split_config_hash,
)
from download_apnea import build_file_list  # noqa: E402
from extract_apnea import (  # noqa: E402
    decode_minute_labels,
    decimate_signal,
    preprocess_minutes,
    sample_capped_class,
    zscore_window,
)


@pytest.mark.parametrize("rid", TEST_RECORDS)
def test_guard_rejects_every_test_id(rid):
    with pytest.raises(ApneaAccessError):
        guard_train_record(rid)
    with pytest.raises(ApneaAccessError):
        guard_train_record(f"{rid}.dat")
    with pytest.raises(ApneaAccessError):
        guard_train_path(CACHE_DIR / f"{rid}.hea")


@pytest.mark.parametrize("rid", HIDDEN_RECORDS)
def test_guard_rejects_every_hidden_id(rid):
    with pytest.raises(ApneaAccessError):
        guard_train_record(rid)
    with pytest.raises(ApneaAccessError):
        guard_train_record(f"{rid}.apn")
    with pytest.raises(ApneaAccessError):
        guard_train_path(CACHE_DIR / f"{rid}.dat")


@pytest.mark.parametrize("rid", TRAIN_RECORDS)
def test_guard_accepts_every_train_id(rid):
    assert guard_train_record(rid) == rid
    assert guard_train_record(f"{rid}.apn") == rid
    assert guard_train_filename(f"{rid}.hea") == rid


@pytest.mark.parametrize("rid", ["a21", "b06", "c11", "d01", "101", "999"])
def test_guard_rejects_non_protocol_ids(rid):
    with pytest.raises((ApneaAccessError, ValueError)):
        guard_train_record(rid)


def test_downloader_file_list_is_train_only():
    files = build_file_list()
    assert len(files) == 20 * 3
    ids = {fn[:3] for fn in files}
    assert ids == set(TRAIN_RECORDS)
    assert not (ids & set(TEST_RECORDS))
    assert not (ids & set(HIDDEN_RECORDS))
    assert all(fn.endswith((".dat", ".hea", ".apn")) for fn in files)
    with pytest.raises(ApneaAccessError):
        build_file_list(TEST_RECORDS)
    with pytest.raises(ApneaAccessError):
        build_file_list(HIDDEN_RECORDS)


def test_assert_no_forbidden_files_detects_test_and_hidden_fixtures():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a01.hea").write_text("ok")
        assert_no_forbidden_files(d)
        (d / "a13.hea").write_text("bad TEST")
        with pytest.raises(ApneaAccessError):
            assert_no_forbidden_files(d)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "x01.apn").write_text("bad hidden")
        with pytest.raises(ApneaAccessError):
            assert_no_forbidden_files(d)


def test_label_split_lists_are_fixed_and_disjoint():
    assert len(LABELLED_RECORDS) == 35
    assert len(TRAIN_RECORDS) == 20
    assert len(TEST_RECORDS) == 15
    assert not (set(TRAIN_RECORDS) & set(TEST_RECORDS))
    assert set(TRAIN_RECORDS) | set(TEST_RECORDS) == set(LABELLED_RECORDS)
    assert len(HIDDEN_RECORDS) == 35
    assert not (set(HIDDEN_RECORDS) & set(LABELLED_RECORDS))
    roles = {
        "fit": set(FIT_RECORDS),
        "donor": set(DONOR_RECORDS),
        "val": set(VAL_RECORDS),
    }
    assert len(roles["fit"]) == 14
    assert len(roles["donor"]) == 3
    assert len(roles["val"]) == 3
    assert not (roles["fit"] & roles["donor"])
    assert not (roles["fit"] & roles["val"])
    assert not (roles["donor"] & roles["val"])
    assert roles["fit"] | roles["donor"] | roles["val"] == set(TRAIN_RECORDS)


def test_hashes_reproducible():
    assert split_config_hash() == split_config_hash()
    assert len(sha256_json({"a": 1})) == 64


def test_zscore_window_population_std():
    raw = np.linspace(-3.0, 5.0, 1500)
    z = zscore_window(raw)
    assert z.shape == (1500,)
    assert abs(float(z.mean())) < 1e-12
    assert abs(float(z.std(ddof=0)) - 1.0) < 1e-12
    const = zscore_window(np.ones(1500) * 7.0)
    assert np.allclose(const, 0.0)


def test_decimate_signal_length_and_constant():
    n = 6000 * 2 + 7
    raw = 3.5 * np.ones(n)
    down = decimate_signal(raw)
    assert down.shape == (int(np.ceil(n / 4)),)
    # resample_poly pads boundaries; interior of a constant stays constant.
    assert np.allclose(down[100:-100], 3.5, atol=1e-10)
    t = np.arange(6000 * 2) / 100.0
    sine = np.sin(2 * np.pi * 1.0 * t)
    down_sine = decimate_signal(sine)
    assert down_sine.shape == (3000,)
    assert abs(float(down_sine[200:700].mean())) < 1e-2


def test_decode_minute_labels_boundaries_and_other_symbols():
    n_minutes = 3
    samples = np.array([0, 6000, 12000, 18000, 3000])
    symbols = ["N", "A", "?", "A", "A"]
    labels, stats = decode_minute_labels(samples, symbols, n_minutes)
    assert labels == [0, 1, None]
    assert stats["annotations_non_minute_aligned"] == 1
    assert stats["annotations_out_of_minute_range"] == 1
    assert stats["other_symbol_counts"] == {"?": 1}


def test_preprocess_minutes_decimation_zscore_and_drops():
    # Constant 3.5 mV recording over 3 minutes: resample_poly boundary
    # transients affect windows 0 and 2, while interior minute 1 is
    # numerically constant -> zero-variance drop.
    raw = 3.5 * np.ones((6000 * 3, 1))
    minutes, stats = preprocess_minutes(raw, 3, [0, 1, 0])
    assert [m["minute"] for m in minutes] == [0, 2]
    for m in minutes:
        assert m["window"].shape == (1500,)
        assert abs(float(m["window"].mean())) < 1e-12
        assert abs(float(m["window"].std(ddof=0)) - 1.0) < 1e-12
    assert stats["dropped"] == {"zero_variance": 1}
    # Missing label drop in addition to the interior zero-variance drop.
    minutes2, stats2 = preprocess_minutes(raw, 3, [None, 1, 0])
    assert [m["minute"] for m in minutes2] == [2]
    assert stats2["dropped"] == {
        "missing_or_other_label": 1, "zero_variance": 1
    }


def test_sample_capped_class_deterministic_and_sorted():
    items = [
        {"window": np.zeros(1500), "y": y, "record_id": r, "minute": m}
        for r, m, y in [
            ("a11", 50, 0), ("a11", 10, 0), ("a12", 20, 0),
            ("a11", 30, 1), ("b03", 5, 1), ("a12", 7, 1),
        ]
    ]
    a = sample_capped_class(items, 0, cap=2, seed_base=2026122605)
    b = sample_capped_class(
        list(reversed(items)), 0, cap=2, seed_base=2026122605
    )
    assert a == b
    assert len(a) == 2
    assert all(it["y"] == 0 for it in a)
    assert [(it["record_id"], it["minute"]) for it in a] == sorted(
        (it["record_id"], it["minute"]) for it in a
    )
    full = sample_capped_class(items, 1, cap=10, seed_base=2026122605)
    assert len(full) == 3
    assert [(it["record_id"], it["minute"]) for it in full] == [
        ("a11", 30), ("a12", 7), ("b03", 5)
    ]


def test_actual_train_cache_has_no_forbidden_files():
    if not CACHE_DIR.exists():
        pytest.skip("TRAIN cache not present")
    assert_no_forbidden_files(CACHE_DIR)
    present = {p.name for p in CACHE_DIR.iterdir() if p.is_file()}
    expected = {
        f"{r}{s}" for r in TRAIN_RECORDS for s in (".dat", ".hea", ".apn")
    }
    assert expected.issubset(present)
    assert not any(
        fn.startswith(tuple(f"{r}." for r in TEST_RECORDS))
        or fn.startswith(tuple(f"{r}." for r in HIDDEN_RECORDS))
        for fn in present
    )


def test_test_mode_guard_aborts_before_any_test_when_unfrozen():
    from run_apnea_protocol import _test_mode_guards

    # Protocol is DRAFT and no authorized burn manifest exists; this guard
    # must fail before any TEST loader is reached.
    with pytest.raises(RuntimeError):
        _test_mode_guards()


def test_train_artifacts_if_present_are_train_only_and_consistent():
    meta_path = HERE / "apnea_train_dataset_meta.json"
    if not meta_path.is_file():
        pytest.skip("TRAIN extraction artifacts not present")
    meta = json.loads(meta_path.read_text())
    split = json.loads((HERE / "apnea_train_split.json").read_text())
    assert meta["status"] == "TRAIN_ONLY_EXTRACTED"
    assert meta["official_test_arrays_read"] is False
    assert list(meta["train_records"]) == list(TRAIN_RECORDS)
    assert meta["split_config_hash"] == split_config_hash()
    assert split["disjoint"] is True
    assert {r["record_id"] for r in meta["per_record"]} == set(TRAIN_RECORDS)
    for arm, cap in (("fit", 300), ("donor", 100), ("val", 100)):
        cc = split["class_counts"][arm]
        assert 0 < cc["N"] <= cap and 0 < cc["A"] <= cap
    fit = set(split["fit_idx"])
    donor = set(split["donor_idx"])
    va = set(split["val_idx"])
    assert not (fit & donor) and not (fit & va) and not (donor & va)
    assert len(fit | donor | va) == split["counts"]["n_total"]
    npz = np.load(HERE / "apnea_train_dataset.npz")
    assert npz["windows"].shape[1:] == (1500, 1)
    assert set(np.unique(npz["y"]).tolist()) == {0, 1}
    recs = set(str(v) for v in npz["record_ids"].tolist())
    assert recs.issubset(set(TRAIN_RECORDS))
    for path, key in (
        ("apnea_train_dataset.npz", "dataset_npz_sha256"),
        ("apnea_train_split.json", "split_json_sha256"),
    ):
        assert meta[key] == hashlib.sha256((HERE / path).read_bytes()).hexdigest()


def test_policy_and_preflight_artifacts_if_present():
    pol = HERE / "policy_artifact.json"
    if not pol.is_file():
        pytest.skip("policy artifact not present")
    art = json.loads(pol.read_text())
    assert art["status"] == "TRAIN_ONLY_POLICY_FIT"
    assert art["official_test_arrays_read"] is False
    assert art["mode"] in {"logistic", "fallback_rankavg"}
    assert art["n_sampled"] <= 200
    assert art["n_finite_rows"] >= 0
    sha_line = (HERE / "policy_artifact.sha256").read_text().strip()
    assert sha_line.startswith(
        hashlib.sha256(pol.read_bytes()).hexdigest()
    )
    res_path = HERE / "train_preflight_result.json"
    if res_path.is_file():
        res = json.loads(res_path.read_text())
        assert res["status"] == "preflight_completed"
        assert res["official_test_arrays_read"] is False
        assert res["donor_isolation_asserted"] is True
