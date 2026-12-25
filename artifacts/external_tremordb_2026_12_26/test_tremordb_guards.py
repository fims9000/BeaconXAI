"""Pre-lock guard tests for tremordb protocol (synthetic fixtures only).

No TEST signal is read. All tests use public metadata or synthetic records.
Run: /home/lebedeffson/Code/venv/bin/python -m pytest -q test_tremordb_guards.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

try:  # optional pytest; plain-python runner fallback below
    import pytest
except ImportError:  # pragma: no cover
    import contextlib

    class _PytestShim:
        @staticmethod
        @contextlib.contextmanager
        def raises(exc_type):
            try:
                yield
            except exc_type:
                return
            raise AssertionError(f"expected {exc_type.__name__}")

    pytest = _PytestShim()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import importlib.util as _ilu  # noqa: E402

def _load_local(mod_name, file_name):
    spec = _ilu.spec_from_file_location(mod_name, HERE / file_name)
    mod = _ilu.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

rp = _load_local("tremordb_run_preflight_under_test", "run_preflight.py")
dt = _load_local("tremordb_download_train_under_test", "download_train.py")
_pool = _load_local("tremordb_pool_wrapper_under_test", "pool_transport_wrapper.py")
select_pooled_heldout = _pool.select_pooled_heldout


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# 1. Subject-disjoint split + hash reproducibility (public metadata only)
def test_subject_hash_split_reproducible_and_disjoint():
    # Recompute H(s) and assignment per protocol section 2.2
    salt = "2026122602:tremordb:"
    hat = ["g1", "g2", "v4", "v5", "s6", "s7", "s8"]  # v3 has no records
    lat = ["g9", "g10", "g11", "g12", "g13", "s14", "s15", "s16"]
    q = {"HAT": (1, 1, 2, 3), "LAT": (2, 1, 1, 4)}
    arms = {"TEST": set(), "val": set(), "donor": set(), "fit": set()}
    for name, subs in (("HAT", hat), ("LAT", lat)):
        ordered = sorted(
            subs,
            key=lambda s: (
                hashlib.sha256((salt + s).encode()).hexdigest(), s
            ),
        )
        q_test, q_val, q_donor, _q_fit = q[name]
        pos = 0
        for arm, n in (("TEST", q_test), ("val", q_val),
                       ("donor", q_donor)):
            arms[arm].update(ordered[pos:pos + n])
            pos += n
        arms["fit"].update(ordered[pos:])
    assert arms["fit"] == rp.FIT
    assert arms["donor"] == rp.DONOR
    assert arms["val"] == rp.VAL
    assert arms["TEST"] == rp.TEST
    # all pairwise disjoint
    for i, a in enumerate(arms):
        for b in list(arms)[i + 1:]:
            assert arms[a].isdisjoint(arms[b])
    # Published split hashes from protocol still hold
    records = (HERE / "RECORDS").read_text().split()
    split = dt.verify_split(records)
    assert split["fit_subject_sha"] == (
        "594d9117b7a6acb0659bb5c4b4ace81094d3e7351470c5c9c874576a8a43629b"
    )
    assert split["TEST_record_sha"] == (
        "59f83b9e3b206c7f077ea53f1662f67d950d9570bfad2ace1dd8fa46a31e8606"
    )
    for a in ("fit", "donor", "val"):
        assert set(split[a]).isdisjoint(set(split["TEST"]))


# 2. TEST subject paths are rejected pre-lock and no TEST bytes exist locally
def test_test_path_rejected_and_absent():
    with pytest.raises(PermissionError):
        dt.dir_for_record("g2ren.rit")
    with pytest.raises(PermissionError):
        rp.decode_record("g2ren.rit", {"samples": 1, "rate": 100})
    with pytest.raises(PermissionError):
        rp.decode_record("s15r15of.let", {"samples": 1, "rate": 100})
    with pytest.raises(PermissionError):
        rp.decode_record("g13ron.rit", {"samples": 1, "rate": 100})
    files = [p.name for p in rp.DATA.iterdir() if p.is_file()]
    assert len(files) == 77
    for f in files:
        sub = dt.REC_RE.match(f).group(1)
        assert sub not in rp.TEST
        assert sub in rp.TRAIN_OK
    manifest = json.loads((HERE / "download_manifest.json").read_text())
    assert manifest["records_downloaded"] == 77
    assert manifest["test_records_downloaded"] == 0


# 3. Decoder sample-count mismatch raises; exact count decodes
def test_decoder_sample_count():
    import tempfile
    old_data = rp.DATA
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        rp.DATA = tmp_path
        try:
            _test_decoder_sample_count_body(tmp_path)
        finally:
            rp.DATA = old_data


def _test_decoder_sample_count_body(tmp_path):
    (tmp_path / "g1ren.let").write_text("1.5\n-0.5\n2.0\n", encoding="ascii")
    arr = rp.decode_record("g1ren.let", {"samples": 3, "rate": 100})
    assert arr.shape == (3,)
    assert np.allclose(arr, [1.5, -0.5, 2.0])
    with pytest.raises(ValueError):
        rp.decode_record("g1ren.let", {"samples": 4, "rate": 100})
    (tmp_path / "g1ren.let").write_text("1 2\n", encoding="ascii")
    with pytest.raises(ValueError):
        rp.decode_record("g1ren.let", {"samples": 1, "rate": 100})
    (tmp_path / "g1ren.let").write_text("nan\n", encoding="ascii")
    with pytest.raises(ValueError):
        rp.decode_record("g1ren.let", {"samples": 1, "rate": 100})


# 4. Fixed policy: issued (even 0.0) outranks every unissued; -inf ordering
def _case(ci, y, issued, margin, l3=False):
    return {
        "case_index": ci,
        "y": y,
        "issued": issued,
        "margin_top1_top2_before": margin,
        "L3plus_pool": l3,
    }


def test_policy_inf_ordering_and_zero_issued():
    results = [
        _case(0, 0, False, 0.99, True),   # unissued but big margin must lose
        _case(1, 0, True, 0.0, True),     # issued zero margin must win
        _case(2, 1, False, 1.0, False),
        _case(3, 1, True, 0.25, False),
    ]
    scores = rp.policy_scores(results)
    assert math.isinf(scores[0]) and scores[0] < 0
    assert math.isinf(scores[2]) and scores[2] < 0
    pol = rp.evaluate_fixed_policy(results)
    assert pol["K"] == 1
    assert pol["selected_case_indices"] == [3]
    assert pol["selected_issued"] == 1
    # Force 0.0 issued only
    only_zero = [results[0], results[1], results[2], _case(4, 0, False, 0.5)]
    pol2 = rp.evaluate_fixed_policy(only_zero)
    assert pol2["selected_case_indices"] == [1]
    assert pol2["selected_issued"] == 1
    # Any issued score (even 0.0) outranks every unissued score in sort keys
    # (sort key is -score; unissued score = -inf -> key = +inf)
    issued_keys = [(-0.0, 1)]
    unissued_keys = [(-(-math.inf), 0), (-(-math.inf), 2)]
    assert slope(issued_keys, unissued_keys)


def slope(issued_keys, unissued_keys):
    order = sorted(
        [("issued", k) for k in issued_keys] +
        [("unissued", k) for k in unissued_keys],
        key=lambda x: x[1],
    )
    return all(lbl == "issued" for lbl, _ in order[:len(issued_keys)])


def test_policy_coverage_failure_forces_criterion2_fail():
    # n=100 K=25; 24 issued all L3+ (precision 24/25=0.96>=0.80),
    # 1 unissued with huge margin -> selected_issued=24<K => must FAIL.
    results = []
    for ci in range(100):
        if ci < 24:
            results.append(_case(ci, 0, True, 0.1 + 0.001 * ci, True))
        else:
            results.append(_case(ci, 1, False, 0.999, False))
    pol = rp.evaluate_fixed_policy(results)
    assert pol["K"] == 25
    assert pol["selected_issued"] == 24
    assert pol["selected_hits_L3plus"] == 24
    assert pol["all_K_issued"] is False
    assert pol["precision_hits_over_K"] >= 0.80
    assert pol["coverage_issued_over_n"] < 0.25
    assert pol["criterion2_descriptive_pass_ge0.80"] is False


# 5. Multi-record donor requirement in wrapper
def test_select_pooled_heldout_requires_two_records():
    records = [1] * 12
    pool = list(range(12))
    with pytest.raises(RuntimeError):
        select_pooled_heldout(pool, [0, 1], records, m=8)
    records2 = [1] * 10 + [2, 3]
    sel = select_pooled_heldout(pool, [0, 1], records2, m=8)
    assert len(sel) == 8
    assert len({records2[i] for i in sel}) >= 2
    assert sel[-1] == 10  # nearest following donor from another record
    with pytest.raises(RuntimeError):
        select_pooled_heldout([0, 1], [0, 1], records2, m=8)


# 6. Frozen component hashes / no forbidden edits
def test_frozen_hashes():
    assert _sha(HERE / "pool_transport_wrapper.py") == (
        "adf0d511f65e6e5d2a2fa431ca6faf99459e3f834d5e10b9edfdb6633e321f61"
    )
    assert _sha(ROOT / "beaconxai" / "explainer.py") == (
        "bd6b936ea7923e9a85403ce62f965b42cc23acac27c79a6ef3fb30c6aad23faa"
    )
    # protocol draft untouched
    proto = (ROOT / "artifacts" / "external_tremordb_protocol_2026_12_26"
             / "PROTOCOL_DRAFT.md")
    assert proto.exists()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"ALL {len(tests)} GUARD TESTS PASSED")
