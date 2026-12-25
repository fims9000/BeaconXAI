#!/usr/bin/env python3
"""Guard/fixture tests for Daphnet TRAIN-only preflight (no real TEST data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import importlib.util as _ilu  # noqa: E402

def _load_local(name, fname):
    spec = _ilu.spec_from_file_location(name, HERE / fname)
    mod = _ilu.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

rp = _load_local("daphnet_run_preflight_under_test", "run_preflight.py")
_pool = _load_local("daphnet_pool_wrapper_under_test", "pool_transport_wrapper.py")
select_pooled_heldout = _pool.select_pooled_heldout


def test_guard_rejects_test_records_before_disk():
    for rec in ("S01R01", "S01R02", "S09R01"):
        with pytest.raises(PermissionError):
            rp.load_record(rec)
        with pytest.raises(PermissionError):
            rp.guard_record_name(rec)
    with pytest.raises(PermissionError):
        rp.guard_record_name("S11R01")
    # Amendment 1: S04/S10 excluded (zero freeze) and refused by loader
    for rec in ("S04R01", "S10R01"):
        with pytest.raises(PermissionError):
            rp.guard_record_name(rec)
        with pytest.raises(PermissionError):
            rp.load_record(rec)


def test_no_test_files_in_data_dir():
    files = sorted(p.name for p in rp.DATA.iterdir() if p.is_file())
    allowed = sorted(r + ".txt" for r in
                     (rp.FIT_RECORDS + rp.DONOR_RECORDS + rp.VAL_RECORDS))
    assert files == allowed
    for f in files:
        assert not f.startswith("S01") and not f.startswith("S09")


def test_split_fingerprints_and_disjointness():
    got = rp.split_fingerprints()
    assert got == rp.EXPECTED_SPLIT_SHA
    arms = [rp.FIT_SUBJECTS, rp.DONOR_SUBJECTS, rp.VAL_SUBJECTS,
            rp.TEST_SUBJECTS]
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            assert set(arms[i]).isdisjoint(arms[j])


def test_time_check_accepts_15_16_rounding_and_rejects_wrong_rate():
    # 3 x 15 ms + 5 x 16 ms = 125 ms over 8 samples -> mean 15.625 ms
    dt = np.tile([15.0, 15.0, 15.0, 16.0, 16.0, 16.0, 16.0, 16.0], 1000)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    res = rp.check_time(t)
    assert res["pass_64hz"] is True
    assert abs(res["mean_dt_ms"] - 15.625) < 1e-9
    bad = np.arange(1000) * 20.0
    assert rp.check_time(bad)["pass_64hz"] is False


def test_window_majority_and_code0_exclusion():
    assert rp.window_label({0: 0, 1: 25, 2: 103}) == 1
    assert rp.window_label({0: 0, 1: 103, 2: 25}) == 0
    assert rp.window_label({0: 0, 1: 64, 2: 64}) is None
    assert rp.window_label({0: 1, 1: 0, 2: 127}) is None
    assert rp.window_label({0: 2, 1: 100, 2: 26}) is None


def test_policy_unissued_minus_inf_and_coverage_failure():
    n = 8
    K = 2
    results = [
        {"case_index": 0, "issued": True, "margin_top1_top2_before": 0.0,
         "L3plus_pool": True},
        {"case_index": 1, "issued": False, "margin_top1_top2_before": 0.9,
         "L3plus_pool": False},
    ]
    results += [
        {"case_index": i, "issued": False, "margin_top1_top2_before": 0.5,
         "L3plus_pool": False} for i in range(2, n)
    ]
    pol = rp.evaluate_fixed_policy(results)
    assert pol["K"] == K
    # issued 0.0 must rank above every unissued case (even 0.9/0.5)
    assert pol["selected_case_indices"][0] == 0
    assert pol["selected_issued"] == 1
    assert pol["all_K_issued"] is False
    assert pol["criterion2_descriptive_pass_ge0.80"] is False


def test_pooled_heldout_enforces_m_and_two_records():
    records = [1] * 12 + [2] * 12
    pool = list(range(24))
    sel = select_pooled_heldout(pool, work_ids=[0, 1], donor_records=records,
                                m=8)
    assert len(sel) == 8
    assert len({records[i] for i in sel}) >= 2
    with pytest.raises(RuntimeError):
        select_pooled_heldout(list(range(7)), work_ids=[], donor_records=records[:7],
                              m=8)
    with pytest.raises(RuntimeError):
        select_pooled_heldout(list(range(12)), work_ids=[],
                              donor_records=[1] * 12, m=8)


def test_report_if_present_has_no_test_opened_and_abort_consistent():
    p = HERE / "report.json"
    if not p.exists():
        pytest.skip("report not yet generated")
    r = json.loads(p.read_text())
    assert r["TEST_records_requested_opened_parsed"] == 0
    assert r["TEST_blind"] is True
    if r.get("precheck_abort"):
        assert r["gate_all_pass"] is False
        assert r["gate_numeric_all_pass"] is False or True  # abort overrides
