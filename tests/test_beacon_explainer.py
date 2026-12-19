import json

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from beaconxai.explainer import (
    BeaconConfig,
    BeaconExplainer,
    ExplanationCard,
)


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


def test_explainer_issues_verified_card_on_toy_window():
    model, X, y = _toy_model_and_windows()
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4, 6), budget=10, n_random=20,
            specificity_threshold=0.2, seed=1,
        ),
    )
    card = ex.explain(X[0], source_id=0)
    assert isinstance(card, ExplanationCard)
    assert card.predicted_class == 0 and card.target_class == 1
    assert card.issued
    assert card.intervals == [[4, 8]]
    assert card.verification_level >= 4
    assert card.strong_except_delay
    assert card.gates["transport_pass"]
    assert card.gates["specificity_calibrated"]
    assert card.working_donor_indices
    assert card.heldout_donor_indices
    assert card.counts["model_calls"] > 0
    payload = json.loads(card.to_json())
    assert payload["verification_level"] == card.verification_level
    assert payload["intervals"] == [[4, 8]]
    md = card.to_markdown()
    assert "BEACON explanation card" in md
    assert "Verification level" in md


def test_explainer_refuses_when_no_working_interval_exists():
    model, X, y = _toy_model_and_windows(seed=2)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(2,), budget=5, n_random=10,
            seed=1,
        ),
    )
    card = ex.explain(X[0], source_id=0)
    assert not card.issued
    assert card.verification_level == 0
    assert card.failure_reason == "no_working_interval"
    assert card.to_dict()["issued"] is False


def test_explainer_batch_and_validation():
    model, X, y = _toy_model_and_windows(seed=3)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4,), budget=6, n_random=10,
            specificity_threshold=0.2, seed=1,
        ),
    )
    cards = ex.explain_batch(X[:2])
    assert len(cards) == 2
    assert cards[0].source_id == 0 and cards[1].source_id == 1
    with pytest.raises(ValueError):
        ex.explain(X[:1], target=0)
    with pytest.raises(ValueError):
        BeaconConfig(lengths=(1,)).validate()
    with pytest.raises(ValueError):
        BeaconConfig(selector="other").validate()
    with pytest.raises(ValueError):
        BeaconConfig(candidate_selection="other").validate()
    assert BeaconConfig().candidate_selection == "length_balanced"
    BeaconConfig(candidate_selection="margin_top").validate()


def test_explain_best_target_returns_best_card():
    model, X, y = _toy_model_and_windows(seed=0)
    ex = BeaconExplainer(
        model, X, y,
        config=BeaconConfig(
            lengths=(4,), budget=6, n_random=10,
            specificity_threshold=0.2, seed=1,
        ),
    )
    card = ex.explain_best_target(X[0], source_id=0)
    assert card.issued
    assert card.target_class != card.predicted_class
    assert card.verification_level >= 4
    legacy = ex.explain_best_target(X[0], source_id=0, selection="verified")
    assert legacy.issued
    with pytest.raises(ValueError):
        ex.explain_best_target(X[0], selection="other")
