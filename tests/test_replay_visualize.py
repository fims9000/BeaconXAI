import json

import numpy as np
import pytest

from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer
from beaconxai.replay import replay_card
from beaconxai.visualize import plot_explanation


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    n, t = 100, 16
    X = rng.normal(0.0, 0.5, (n, t, 1))
    y = np.array([0] * 50 + [1] * 50)
    X[:50, 4:8, 0] = 0.0
    X[50:, 4:8, 0] = 4.0
    from sklearn.ensemble import ExtraTreesClassifier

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


def test_replay_card_roundtrip_and_tamper_detection(tmp_path):
    model, X, y = _toy(0)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4,), budget=6, n_random=10,
            specificity_threshold=0.2, seed=1,
        ),
    )
    card = ex.explain(X[0], target=1, source_id=0)
    p = tmp_path / "card.json"
    p.write_text(card.to_json())
    r = replay_card(p, model, X, y, X[0])
    assert r["ok"], r["mismatches"]
    # Dict input works too.
    r2 = replay_card(json.loads(card.to_json()), model, X, y, X[0])
    assert r2["ok"]
    # Tampered card must fail replay.
    bad = card.to_dict()
    bad["verification_level"] = (bad["verification_level"] + 1) % 6
    r3 = replay_card(bad, model, X, y, X[0])
    assert not r3["ok"]
    assert "verification_level" in r3["mismatches"]


def test_plot_explanation_saves_png(tmp_path):
    model, X, y = _toy(1)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4,), budget=6, n_random=10,
            specificity_threshold=0.2, seed=1,
        ),
    )
    card = ex.explain(X[0], target=1, source_id=0)
    out = tmp_path / "card.png"
    fig = plot_explanation(card, X[0], path=out)
    assert out.exists() and out.stat().st_size > 1000
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_sklearn_adapter_rejects_unfitted():
    from sklearn.linear_model import LogisticRegression

    adapter = SklearnWindowAdapter(LogisticRegression())
    with pytest.raises(RuntimeError):
        adapter.predict_proba(np.zeros((1, 4, 1)))
