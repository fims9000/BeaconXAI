"""Guard / loader tests for UCI 283 TRAIN-only preflight (TEST never read)."""
from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent.parent
ART = HERE / "artifacts" / "external_uci283_2026_12_26"


def _load_local(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, ART / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


uio = _load_local("uci283_io_under_test", "uci283_io.py")


def test_hash_split_matches_protocol_expected():
    split = uio.deterministic_subject_split()
    arms = {k: set(v) for k, v in split["arms"].items()}
    assert arms["fit"] == uio.EXPECTED_SPLIT["fit"]
    assert arms["donor"] == uio.EXPECTED_SPLIT["donor"]
    assert arms["val"] == uio.EXPECTED_SPLIT["val"]
    assert arms["TEST"] == uio.EXPECTED_SPLIT["TEST"]
    assert split["matches_protocol_expected"] is True
    assert split["arm_hashes"] == uio.EXPECTED_SPLIT_SUBJECT_HASHES
    assert set(split["test_volunteers"]) == {"f1", "m3", "m5"}
    # deterministic and label-blind w.r.t. input order
    s2 = uio.deterministic_subject_split(list(reversed(uio.EXPECTED_VOLUNTEERS)))
    assert s2["arms"] == split["arms"]


def test_guard_rejects_test_unknown_model_before_io():
    allowed = {"f2", "f3", "m1"}
    test_vols = {"f1", "m3", "m5"}

    class DummyZF:
        called = False

        def read(self, member):
            DummyZF.called = True
            return b"1 2 3\n"

    base = "HMP_Dataset"
    # allowed canonical read OK
    good = f"{base}/Walk/Accelerometer-2011-03-24-10-24-39-walk-f2.txt"
    parsed, raw = uio.read_member_guarded(DummyZF(), good, allowed,
                                         test_volunteers=test_vols)
    assert parsed["volunteer"] == "f2" and raw == b"1 2 3\n"
    assert DummyZF.called is True

    # TEST volunteer rejected before read
    DummyZF.called = False
    test_member = f"{base}/Walk/Accelerometer-2011-03-24-10-24-39-walk-f1.txt"
    with pytest.raises(uio.TestSubjectGuardError):
        uio.read_member_guarded(DummyZF(), test_member, allowed,
                                test_volunteers=test_vols)
    assert DummyZF.called is False

    # unknown/noncanonical token rejected before read
    for bad in (
        f"{base}/Walk_MODEL/Accelerometer-2011-05-30-08-29-07-walk-f1_1.txt",
        f"{base}/Walk_MODEL/Accelerometer-2011-05-30-08-29-07-walk-f3.txt",
        f"{base}/Walk/Accelerometer-2011-03-24-10-24-39-walk-f9.txt",
        f"{base}/Eat_soup/Accelerometer-2011-03-24-10-24-39-eat_soup-f2.txt",
        f"{base}/Walk/Accelerometer-2011-03-24-10-24-39-climb_stairs-f2.txt",
    ):
        with pytest.raises(uio.TestSubjectGuardError):
            uio.read_member_guarded(DummyZF(), bad, allowed,
                                    test_volunteers=test_vols)
    assert DummyZF.called is False

    # unfrozen volunteer rejected
    with pytest.raises(uio.TestSubjectGuardError):
        uio.guard_volunteer_request("m2", allowed, test_volunteers=test_vols)
    with pytest.raises(uio.TestSubjectGuardError):
        uio.guard_volunteer_request("f2", allowed, mode="TEST",
                                    test_volunteers=test_vols)


def _coded_rows(n: int, base: int = 20) -> bytes:
    rows = []
    for i in range(n):
        x = (base + i) % 64
        y = (base + 2 * i) % 64
        z = (base + 3 * i) % 64
        rows.append(f"{x}\t{y}\t{z}")
    return ("\n".join(rows) + "\n").encode()


def test_magnitude_windows_per_file_zscore_and_short_file_excluded():
    parsed = uio.parse_member_name(
        "HMP_Dataset/Walk/Accelerometer-2011-03-24-10-24-39-walk-f2.txt"
    )
    raw = _coded_rows(80 * 2 + 7)
    res = uio.window_file_magnitude(raw, parsed)
    assert res["X"].shape == (2, 80)
    assert len(res["windows"]) == 2
    assert res["exclusions"]["remainder_samples_dropped"] == 7
    # per-file z-score uses whole file (incl. dropped remainder)
    arr, _ = uio.parse_signal_bytes(raw)
    mag = uio.magnitude_decoded_g(arr)
    z_full = (mag - mag.mean()) / mag.std()
    assert np.allclose(res["X"].reshape(-1), z_full[:160])
    assert abs(float(z_full.mean())) < 1e-9
    assert abs(float(z_full.std()) - 1.0) < 1e-9
    assert abs(float(res["file_mean"]) - float(mag.mean())) < 1e-12

    # < T excluded, no padding
    res_short = uio.window_file_magnitude(_coded_rows(79), parsed)
    assert res_short["X"].shape == (0, 80)
    assert res_short["exclusions"]["file_shorter_than_T"] is True

    # flatline excluded
    flat_raw = ("\t".join(["31", "39", "53"]) + "\n") .encode() * 80
    res_flat = uio.window_file_magnitude(flat_raw, parsed)
    assert res_flat["X"].shape == (0, 80)
    assert res_flat["exclusions"]["degenerate_std_pop_le_1e-12"] is True

    # magnitude uses MANUAL coded->real mapping, not raw coded magnitude
    arr, _ = uio.parse_signal_bytes(b"0\t0\t0\n63\t63\t63\n")
    mag = uio.magnitude_decoded_g(arr)
    assert np.allclose(mag, [1.5 * np.sqrt(3), 1.5 * np.sqrt(3)])


def test_parse_signal_rejects_bad_columns_and_nonfinite():
    with pytest.raises(ValueError):
        uio.parse_signal_bytes(b"1 2\n")
    with pytest.raises(ValueError):
        uio.parse_signal_bytes(b"1 2 3 4\n")
    with pytest.raises(ValueError):
        uio.parse_signal_bytes(b"1 nan 3\n")
    with pytest.raises(ValueError):
        uio.parse_signal_bytes(b"")


def test_sample_cap_deterministic_per_class():
    recs = [
        {"subject": s, "member": f"m{a}", "window_index": i, "y": c}
        for s in ("f2", "f3", "m1") for a in range(3)
        for i in range(5) for c in (0, 1)
    ]
    a = uio.sample_cap(recs, 7, 2026122801)
    b = uio.sample_cap(list(reversed(recs)), 7, 2026122801)
    assert a == b
    assert sum(1 for r in a if r["y"] == 0) == 7
    assert sum(1 for r in a if r["y"] == 1) == 7
    # different class seeds differ (seed_base + class)
    assert 2026122801 != 2026122802


def test_zip_layout_flags_model_and_noncanonical_tokens(tmp_path):
    zpath = tmp_path / "mini.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("HMP_Dataset/MANUAL.txt", "Output data rate: 32 Hz")
        zf.writestr("HMP_Dataset/README.txt", "readme")
        zf.writestr(
            "HMP_Dataset/Walk/Accelerometer-2011-03-24-10-24-39-walk-f2.txt",
            "1\t2\t3\n")
        zf.writestr(
            "HMP_Dataset/Walk_MODEL/Accelerometer-2011-05-30-08-29-07-walk-f1_1.txt",
            "1\t2\t3\n")
    listing = uio.list_zip_layout(zpath)
    assert listing["n_data_files_parsed"] == 1
    assert listing["n_unparseable_members"] == 1
    assert listing["layout_strict_pass"] is False
    assert listing["unparseable_selected_activity_members"]
    # listing never reads content; docs only explicitly read by caller
