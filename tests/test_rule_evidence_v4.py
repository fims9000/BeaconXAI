import numpy as np
import pytest
from sklearn.datasets import make_blobs

from beaconxai.rule_evidence_v3 import HybridRuleArchitecture
from beaconxai.rule_evidence_v4 import (
    extract_multiscale_local_features,
    fit_shapelet_features,
)


def test_multiscale_local_features_shapes_and_finite():
    rng = np.random.default_rng(0)
    windows = rng.normal(size=(5, 64, 3))
    X, names = extract_multiscale_local_features(
        windows, segment_counts=(2, 4, 8), min_segment_length=8
    )
    assert X.shape[0] == 5
    assert X.shape[1] == len(names)
    assert np.isfinite(X).all()
    assert any(n.startswith("ms2_") for n in names)
    assert any(n.startswith("ms4_") for n in names)
    assert any(n.startswith("ms8_") for n in names)
    # Short windows filter out too-fine scales.
    short = rng.normal(size=(4, 20, 2))
    Xs, ns = extract_multiscale_local_features(
        short, segment_counts=(2, 4, 8), min_segment_length=8
    )
    assert Xs.shape == (4, len(ns)) and np.isfinite(Xs).all()
    assert not any(n.startswith("ms4_") for n in ns)
    with pytest.raises(ValueError):
        extract_multiscale_local_features(np.zeros((2, 10)))
    with pytest.raises(ValueError):
        extract_multiscale_local_features(
            np.zeros((2, 10, 2)), segment_counts=(0,)
        )


def test_shapelet_features_fit_on_train_only_and_finite():
    rng = np.random.default_rng(1)
    windows = rng.normal(size=(40, 36, 2))
    y = np.repeat([0, 1], 20)
    windows[y == 0, :, 0] += 2.0
    tr, va = np.arange(28), np.arange(28, 40)
    out = fit_shapelet_features(
        windows[tr], y[tr], windows[va],
        n_shapelet_samples=20, max_shapelets=5, seed=3,
    )
    assert out["train"].shape[0] == len(tr)
    assert out["val"].shape[0] == len(va)
    assert out["train"].shape[1] == out["val"].shape[1]
    assert len(out["names"]) == out["train"].shape[1]
    assert np.isfinite(out["train"]).all()
    assert np.isfinite(out["val"]).all()
    assert len(out["metadata"]) == out["train"].shape[1]
    with pytest.raises(ValueError):
        fit_shapelet_features(windows[tr], y[:5], windows[va])
    with pytest.raises(ValueError):
        fit_shapelet_features(
            windows[tr], y[tr], windows[va],
            n_shapelet_samples=0,
        )


def test_sparse_hybrid_readout_fit_and_exact_decomposition():
    X, y = make_blobs(
        n_samples=120, n_features=5, centers=3, cluster_std=0.6,
        random_state=2,
    )
    rng = np.random.default_rng(2)
    order = rng.permutation(len(y))
    tr, te = order[:90], order[90:]
    model = HybridRuleArchitecture(
        n_estimators=8, max_depth=3, min_samples_leaf=3,
        max_candidates_per_class=10, max_rules_per_class=3,
        stability_splits=2, min_stability=0.5,
        base_top_k=3, readout_C=0.5, readout_l1_ratio=0.5, seed=5,
    ).fit(X[tr], y[tr])
    assert model.decomposition_error(X[te]) < 1e-10
    assert model.predict(X[te]).shape == (len(te),)
    with pytest.raises(ValueError):
        HybridRuleArchitecture(readout_l1_ratio=1.5)
