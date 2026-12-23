"""Guard / loader tests for the UCI 287 TRAIN-only preflight (TEST never read)."""
from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent.parent
ART = HERE / "artifacts" / "external_uci287_2026_12_26"


def _load_local(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, ART / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


uio = _load_local("uci287_io_under_test", "uci287_io.py")


def test_hash_split_matches_protocol_expected_on_1_to_15():
    stems = [str(i) for i in range(1, 16)]
    split = uio.deterministic_subject_split(stems)
    arms = {k: set(v) for k, v in split["arms"].items()}
    assert arms["fit"] == uio.EXPECTED_SPLIT["fit"]
    assert arms["donor"] == uio.EXPECTED_SPLIT["donor"]
    assert arms["val"] == uio.EXPECTED_SPLIT["val"]
    assert arms["TEST"] == uio.EXPECTED_SPLIT["TEST"]
    assert split["test_stems"] == ["11", "15", "14"]
    # deterministic and label-blind w.r.t. order
    assert uio.deterministic_subject_split(list(reversed(stems))) == split
    all_stems = set().union(*arms.values())
    assert all_stems == set(stems)
    assert sum(len(v) for v in arms.values()) == 15


def test_guard_rejects_test_and_unfrozen_before_io():
    allowed = {"1", "2", "7"}
    test_stems = {"11", "15", "14"}
    uio.guard_subject_request("1", allowed, test_stems=test_stems)
    for bad in ("11", "15", "14"):
        with pytest.raises(uio.TestSubjectGuardError):
            uio.guard_subject_request(bad, allowed, test_stems=test_stems)
    for bad in ("3", "99", "../11", "1/../11"):
        with pytest.raises(uio.TestSubjectGuardError):
            uio.guard_subject_request(bad, allowed, test_stems=test_stems)
    with pytest.raises(uio.TestSubjectGuardError):
        uio.guard_subject_request("1", allowed, mode="TEST", test_stems=test_stems)

    class DummyZF:
        called = False

        def read(self, member):
            DummyZF.called = True
            return b"x"

    member = f"{uio.ZIP_BASE_DIR}/15.csv"
    with pytest.raises(uio.TestSubjectGuardError):
        uio.read_member_guarded(DummyZF(), member, "15", allowed,
                                test_stems=test_stems)
    assert DummyZF.called is False
    member1 = f"{uio.ZIP_BASE_DIR}/1.csv"
    assert uio.read_member_guarded(DummyZF(), member1, "1", allowed,
                                   test_stems=test_stems) == b"x"
    assert DummyZF.called is True


def test_zip_listing_only_uses_stems(tmp_path):
    zpath = tmp_path / "mini.zip"
    base = uio.ZIP_BASE_DIR
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(f"{base}/README", "README")
        for s in ("1", "2", "15"):
            zf.writestr(f"{base}/{s}.csv", "0,1,2,3,3\n")
        zf.writestr("__MACOSX/._README", "junk")
    listing = uio.list_zip_stems(zpath)
    assert listing["stems"] == ["1", "2", "15"]
    assert set(listing["subject_members"]) == {"1", "2", "15"}


def _csv_rows(runs):
    rows = []
    seq = 0
    for label, n, base in runs:
        for i in range(n):
            # distinct per-channel values so std > 0
            rows.append([seq, base + (i % 7), base + 10 + (i % 5),
                         base - 5 + (i % 3), label])
            seq += 1
    out = io.StringIO()
    for r in rows:
        out.write(",".join(str(v) for v in r) + "\n")
    return out.getvalue().encode()


def test_windowing_nonoverlap_labels_zscore_and_exclusions():
    # 2 full class-0 windows + 5 remainder samples; 1 class-1 window;
    # E2 label-2 run; E1 label-0 run; degenerate constant class-0 window.
    data = _csv_rows([
        (3, 104 * 2 + 5, 100),
        (4, 104, 200),
        (2, 104, 300),
        (0, 104, 400),
    ])
    # append a constant class-3 run of exactly 104 -> degenerate window
    const_rows = "\n".join(f"{i},5,5,5,3" for i in range(104)) + "\n"
    data = data + const_rows.encode()
    res = uio.window_subject_csv(data, "1")
    assert res["X"].shape == (3, 104, 3)
    assert res["y"].tolist() == [0, 0, 1]
    assert res["records"][0]["window_index"] == 0
    assert res["records"][1]["window_index"] == 1
    # per-channel population z-score mean ~0, std ~1 for non-constant channels
    for c in range(3):
        assert abs(float(res["X"][:, :, c].mean())) < 1e-9
        assert np.allclose(res["X"][:, :, c].std(axis=1), 1.0, atol=1e-6)
    ex = res["exclusions"]
    assert ex["E2_labels_1_2_5_6_7_rows"] == 104
    assert ex["E1_label_not_in_3_4_rows"] == 104
    assert ex["E1_degenerate_windows"] == 1
    assert ex["remainder_samples_dropped"] == 5


def test_sample_cap_deterministic_per_class():
    recs = [
        {"subject": str(s), "window_index": i, "y": c}
        for s in (1, 2, 3) for i in range(10) for c in (0, 1)
    ]
    a = uio.sample_cap(recs, 7, 12345)
    b = uio.sample_cap(list(reversed(recs)), 7, 12345)
    assert a == b
    assert sum(1 for r in a if r["y"] == 0) == 7
    assert sum(1 for r in a if r["y"] == 1) == 7
    keys = [(uio.subject_sort_key(str(r["subject"])), r["window_index"]) for r in a]
    assert keys == sorted(keys)
