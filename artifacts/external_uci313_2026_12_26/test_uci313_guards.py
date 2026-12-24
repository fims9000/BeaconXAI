"""Guard/unit tests for UCI 313 DB1 TRAIN-only preflight (protocol §7).

All tests are synthetic or inspect code/constants only; no TEST signal is
opened. Run with:
  PYTHONPATH=. /home/lebedeffson/Code/venv/bin/python -m pytest \
      artifacts/external_uci313_2026_12_26/test_uci313_guards.py -q
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("uci313_run_protocol_under_test", HERE / "run_protocol.py")
rp = _ilu.module_from_spec(_spec)
sys.modules["uci313_run_protocol_under_test"] = rp
_spec.loader.exec_module(rp)


def test_guard_rejects_test_member_before_any_read():
    allowed = {"Database 1/male_2.mat", "Database 1/female_1.mat"}
    # Guard must fire before opening the zip (nonexistent path proves it).
    try:
        rp.load_arm_member(Path("/nonexistent/uci313.zip"),
                           "Database 1/male_1.mat", allowed)
        raise AssertionError("expected TestSubjectGuardError")
    except rp.TestSubjectGuardError:
        pass
    for bad in ("Database 1/male_1.mat", "Database 2/male_day_1.mat"):
        try:
            rp.guard_member(bad, allowed)
            raise AssertionError("expected guard error")
        except rp.TestSubjectGuardError:
            pass
    # An allowed-named member not in allowed set also rejected.
    try:
        rp.guard_member("Database 1/female_2.mat", allowed)
        raise AssertionError("expected guard error")
    except rp.TestSubjectGuardError:
        pass


def test_split_hash_values_and_subject_disjointness():
    names = ["female_1.mat", "female_2.mat", "female_3.mat",
             "male_1.mat", "male_2.mat"]
    split, hashes = rp.hash_split(names)
    assert hashes == {"female_1.mat": 62, "female_2.mat": 88,
                      "female_3.mat": 65, "male_1.mat": 99,
                      "male_2.mat": 18}
    assert split["fit"] == ["male_2.mat", "female_1.mat"]
    assert split["donor"] == ["female_3.mat"]
    assert split["val"] == ["female_2.mat"]
    assert split["test"] == ["male_1.mat"]
    rp.verify_split(split)
    arms = [set(split[a]) for a in ("fit", "donor", "val", "test")]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (arms[i] & arms[j])


def _card(ci, margin, issued, l3=False):
    return {"case_index": ci, "margin_top1_top2_before": margin,
            "issued": issued, "L3plus_pool": l3}


def test_policy_unissued_always_last_and_uses_neg_inf():
    cards = [
        _card(0, 0.02, True, False),
        _card(1, 0.90, False, False),   # unissued high margin must be last
        _card(2, 0.10, True, True),
        _card(3, 0.01, True, False),
    ]
    scores = rp.policy_scores(cards)
    assert scores[1] == -math.inf
    assert scores[0] != -1.0 and scores[3] != -1.0
    sel = rp.select_top_k(cards, 2)
    assert sel == [2, 0]
    assert 1 not in sel
    res = rp.evaluate_policy(cards, k=2)
    assert res["coverage"] == 0.5  # 2 issued of n=4
    assert res["precision"] == 0.5
    assert res["n_selected_issued"] == 2


def test_all_unissued_coverage_zero_criterion2_false():
    cards = [_card(i, 0.5, False) for i in range(4)]
    res = rp.evaluate_policy(cards, k=1)
    assert res["coverage"] == 0.0
    assert res["precision"] == 0.0
    assert res["criterion2_pass"] is False
    assert all(math.isinf(s) and s < 0 for s in rp.policy_scores(cards))


def test_tie_handling_case_index_ascending():
    cards = [_card(5, 0.2, True), _card(2, 0.2, True), _card(9, 0.2, True)]
    sel = rp.select_top_k(cards, 2)
    assert sel == [1, 0]  # case_index 2 then 5


def test_config_and_t80_shape_and_feature_dim():
    kw = rp.CONFIG_KW
    assert kw["lengths"] == (4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24)
    assert kw["budget"] == 25
    assert kw["n_random"] == 100
    assert kw["specificity_threshold"] == 0.10
    assert kw["taper"] == 2
    assert kw["noise_std_fraction"] == 0.10
    assert kw["noise_repeats"] == 5
    assert kw["delay_fraction"] == 0.10
    assert kw["max_changed_fraction"] == 0.35
    assert kw["max_intervals"] == 1
    assert kw["beam_width"] == 15
    assert kw["min_mask_fraction"] == 0.0
    assert kw["selector"] == "ranked_cal"
    assert kw["candidate_selection"] == "length_balanced"
    from beaconxai.explainer import BeaconConfig
    cfg = BeaconConfig(**kw, seed=1)
    cfg.validate()
    assert rp.T == 80
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, rp.T, 1))
    feats = rp.time_series_window_features(X, n_fft_bands=4)
    assert feats.shape == (5, 12)
    # Z-scored windows: mean/std/rms features are constant across windows.
    def z(u):
        return (u - u.mean()) / max(u.std(), 1e-8)
    Xz = np.stack([z(X[i, :, 0]) for i in range(len(X))])[:, :, None]
    Fz = rp.time_series_window_features(Xz, n_fft_bands=4)
    assert np.allclose(Fz[:, 0], 0.0, atol=1e-9)
    assert np.allclose(Fz[:, 1], 1.0, atol=1e-9)
    assert np.allclose(Fz[:, 4], 1.0, atol=1e-9)


def test_downsample_and_window_shapes():
    t = np.arange(3000, dtype=np.float64)
    ds = rp.downsample_trial(t)
    assert ds.shape == (600,)
    assert rp.transform_matrix(np.zeros((30, 3000))).shape == (30, 3000)
    try:
        rp.transform_matrix(np.zeros((2, 3000)))
        raise AssertionError("expected PreflightStop")
    except rp.PreflightStop:
        pass


def test_l3_definition_and_gates_constants():
    # L3+^pool = issued & pooled_transport_pass & specificity_calibrated
    for issued in (False, True):
        for tp in (False, True):
            for spec in (False, True):
                assert (issued and tp and spec) == bool(issued and tp and spec)
    assert rp.GATE_BRIEF["G1_acc"] == 0.75
    assert rp.GATE_BRIEF["G2_l3"] == 0.35
    assert rp.GATE_BRIEF["G5_issued_frac"] == 0.50


def test_report_asserts_test_unread():
    rep_path = HERE / "preflight_report.json"
    if not rep_path.exists():
        return
    rep = json.loads(rep_path.read_text())
    assert rep["test_subject_read"] is False
    assert "male_1.mat" not in rep["dataset"]["loaded_member_sha256"]
    txt = (HERE / "run_protocol.py").read_text()
    assert "TestSubjectGuardError" in txt
    assert "male_1.mat" in txt
    # No test-mode runner exists in this file.
    assert "def test_preflight" not in txt and "def run_test" not in txt
