import json

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from beaconxai.attribution import (
    gate_windows,
    segment_edges,
    segment_occlusion_attribution,
)
from beaconxai.explainer import BeaconConfig, BeaconExplainer


def _toy_model_and_windows(seed: int = 0):
    rng = np.random.default_rng(seed)
    n, t = 100, 16
    X = rng.normal(0.0, 0.5, (n, t, 1))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    X[: n // 2, 4:8, 0] = 0.0
    X[n // 2:, 4:8, 0] = 4.0
    clf = ExtraTreesClassifier(
        n_estimators=100, max_features="sqrt", random_state=0
    ).fit(X.reshape(n, -1), y)

    class Wrapper:
        classes_ = clf.classes_

        def predict_proba(self, arr):
            arr = np.asarray(arr)
            if arr.ndim == 2:
                arr = arr[None]
            return clf.predict_proba(arr.reshape(len(arr), -1))

    return Wrapper(), X, y


def test_segment_edges_and_gate_windows():
    edges = segment_edges(10, 3)
    assert edges[0] == 0 and edges[-1] == 10
    assert np.all(np.diff(edges) > 0)
    x = np.ones((10, 2))
    b = np.zeros((10, 2))
    w = gate_windows(x, b, np.array([[1.0, 0.0, 0.5]]), edges)
    assert np.allclose(w[0, edges[0]:edges[1]], 1.0)
    assert np.allclose(w[0, edges[1]:edges[2]], 0.0)
    assert np.allclose(w[0, edges[2]:edges[3]], 0.5)
    assert np.allclose(gate_windows(x, b, np.ones(3), edges), x[None])
    assert np.allclose(gate_windows(x, b, np.zeros(3), edges), b[None])


def test_segment_attribution_finds_signal_interval():
    model, X, y = _toy_model_and_windows(seed=0)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(lengths=(4,), budget=4, n_random=10, seed=1),
    )
    attr = ex.explain_segments(X[0], n_segments=4, method="occlusion")
    assert attr.predicted_class == 0
    assert attr.target_class == 0
    assert attr.n_segments == 4
    assert len(attr.signed_scores) == 4
    assert len(attr.absolute_scores) == 4
    assert attr.model_calls == 6  # original + background + 4 occlusions
    # Segments 0..3 are [0,4), [4,8), [8,12), [12,16); signal in [4,8).
    assert attr.ranking[0] == 1
    assert attr.signed_scores[1] > 0
    payload = json.loads(attr.to_json())
    assert payload["n_segments"] == 4
    assert payload["signed_scores"] == attr.signed_scores
    assert attr.ranking == sorted(
        range(4), key=lambda k: (-attr.signed_scores[k], k)
    )


def test_explain_segments_validation_and_mean_background():
    model, X, y = _toy_model_and_windows(seed=1)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(lengths=(4,), budget=4, n_random=10, seed=1),
    )
    attr = ex.explain_segments(X[0], n_segments=4, background="mean")
    assert attr.background == "train_mean"
    assert np.isfinite(attr.score_before)
    assert np.isfinite(attr.score_background)
    with pytest.raises(ValueError):
        ex.explain_segments(X[0], n_segments=0)
    with pytest.raises(ValueError):
        ex.explain_segments(X[0], target=7)
    with pytest.raises(ValueError):
        ex.explain_segments(X[0], method="other")
    with pytest.raises(ValueError):
        segment_edges(5, 0)


def test_segment_shapley_attribution_is_efficient_and_serializable():
    model, X, y = _toy_model_and_windows(seed=0)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(lengths=(4,), budget=4, n_random=10, seed=1),
    )
    attr = ex.explain_segments(
        X[0], n_segments=4, method="shapley", budget=16
    )
    assert attr.method == "beacon_interval_shapley"
    assert attr.model_calls == 16  # 2 endpoints + all 14 interior coalitions
    assert attr.ranking[0] == 1
    assert np.isclose(
        sum(attr.signed_scores),
        attr.score_before - attr.score_background,
        atol=1e-6,
    )
    payload = json.loads(attr.to_json())
    assert payload["method"] == "beacon_interval_shapley"
    assert payload["details"]["budget"] == 16
    assert sum(payload["details"]["size_allocation"].values()) == 14


def test_segment_shapley_budget_smaller_than_full_enumeration():
    model, X, y = _toy_model_and_windows(seed=4)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(lengths=(4,), budget=4, n_random=10, seed=1),
    )
    attr = ex.explain_segments(
        X[0], n_segments=6, method="shapley", budget=20, seed=7
    )
    assert attr.model_calls == 20
    assert np.isclose(
        sum(attr.signed_scores),
        attr.score_before - attr.score_background,
        atol=1e-6,
    )
    assert len(attr.signed_scores) == 6


def test_segment_occlusion_accepts_precomputed_base_window():
    model, X, y = _toy_model_and_windows(seed=2)
    probs = model.predict_proba(X[:1])
    attr = segment_occlusion_attribution(
        model.predict_proba, X[1:], X[0],
        classes=[0, 1], n_segments=2, base_window=probs[0],
    )
    assert attr.n_segments == 2
    assert attr.model_calls == 4  # two occlusions + baseline + repeated? see impl
