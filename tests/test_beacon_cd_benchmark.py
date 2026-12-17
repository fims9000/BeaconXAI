import numpy as np
import pytest

from scripts import run_beacon_cd_benchmark as bench


def test_error_aurc_and_risk_metrics():
    errors = np.array([0, 0, 1, 1])
    risk_good = np.array([0.1, 0.2, 0.8, 0.9])
    risk_bad = -risk_good
    good = bench._error_aurc(errors, risk_good)
    bad = bench._error_aurc(errors, risk_bad)
    assert good == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4)
    assert good < bad
    out = bench._risk_metrics(
        np.array([0, 1, 1, 0]), np.array([0, 1, 0, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]), checks=2.0,
    )
    assert out["n"] == 4 and out["n_errors"] == 2
    assert out["mean_checks"] == 2.0
    assert 0.0 <= out["auprc_error"] <= 1.0
    assert 0.0 <= out["aurc_error"] <= 1.0
    none_out = bench._risk_metrics(
        np.array([0, 1]), np.array([0, 1]), np.array([0.1, 0.2])
    )
    assert none_out["n_errors"] == 0
    assert none_out["auprc_error"] is None


def test_trust_score_risk_shapes_and_ordering():
    rng = np.random.default_rng(0)
    X = np.vstack([
        rng.normal(0, 0.2, size=(20, 3)),
        rng.normal(3.0, 0.2, size=(20, 3)),
    ])
    y = np.array([0] * 20 + [1] * 20)
    Q = np.array([
        [0.0, 0.0, 0.0],
        [3.0, 3.0, 3.0],
        [1.5, 1.5, 1.5],
    ])
    pred = np.array([0, 1, 0])
    risk = bench._trust_score_risk(X, y, Q, pred, 2, k=3)
    assert risk.shape == (3,)
    assert np.isfinite(risk).all()
    assert risk[0] < risk[2]
    assert risk[1] < risk[2]


def _fake_dataset(auprc_conf, aurc_conf, auprc_glob, aurc_glob,
                  auprc_cd, aurc_cd):
    return {
        "methods": {
            "confidence": {"auprc_error": auprc_conf, "aurc_error": aurc_conf,
                           "mean_checks": 0.0},
            "entropy": {"auprc_error": auprc_conf, "aurc_error": aurc_conf,
                        "mean_checks": 0.0},
            "trust_score": {"auprc_error": auprc_conf, "aurc_error": aurc_conf,
                            "mean_checks": 0.0},
            "global_feature_selection": {
                "auprc_error": auprc_glob, "aurc_error": aurc_glob,
                "mean_checks": 3.0},
            "class_specific_feature_selection": {
                "auprc_error": auprc_glob, "aurc_error": aurc_glob,
                "mean_checks": 3.0},
            "beacon_cd_static": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                                 "mean_checks": 3.0},
            "beacon_cd_adaptive": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                                   "mean_checks": 3.0},
            "beacon_cd_static_logistic": {
                "auprc_error": auprc_cd, "aurc_error": aurc_cd,
                "mean_checks": 3.0},
            "beacon_r": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                         "mean_checks": 0.0},
            "error_classifier_logistic": {
                "auprc_error": auprc_cd, "aurc_error": aurc_cd,
                "mean_checks": 0.0},
        },
        "budget_curves": {
            "global_feature_selection": {
                "3": {"auprc_error": auprc_glob, "aurc_error": aurc_glob,
                      "mean_checks": 3.0}},
            "beacon_cd_static": {
                "3": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                      "mean_checks": 3.0}},
            "beacon_cd_adaptive": {
                "3": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                      "mean_checks": 3.0}},
            "beacon_cd_static_logistic": {
                "3": {"auprc_error": auprc_cd, "aurc_error": aurc_cd,
                      "mean_checks": 3.0}},
        },
    }


def test_macro_summary_primary_criterion():
    datasets = {
        f"d{i}": _fake_dataset(0.2, 0.4, 0.1, 0.5, 0.3, 0.3)
        for i in range(4)
    }
    met = bench._macro_summary({"datasets": datasets})
    assert met["primary_hypothesis_met"] is True
    assert met["primary_variants"]["beacon_cd_static_b3"]["wins_both_auprc_and_aurc"]
    datasets_fail = {
        f"d{i}": _fake_dataset(0.4, 0.2, 0.1, 0.5, 0.3, 0.3)
        for i in range(4)
    }
    failed = bench._macro_summary({"datasets": datasets_fail})
    assert failed["primary_hypothesis_met"] is False
    assert not failed["primary_variants"]["beacon_cd_static_b3"][
        "auprc_above_confidence"
    ]
