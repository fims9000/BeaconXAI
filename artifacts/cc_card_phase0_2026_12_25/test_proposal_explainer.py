"""Audit tests for the artifact-local CC-CARD proposal explainer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402
from proposal_explainer import ProposalBeaconExplainer  # noqa: E402

_GATE_FIELDS = (
    "transport_pass",
    "specificity_calibrated",
    "specificity_calibrated_ranking",
    "minimal",
    "seam_pass",
    "seam_working_pass",
    "noise_stable",
    "delay_pass_unchanged",
    "strong_except_delay",
    "strong_with_delay",
    "wrong_any",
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


def _config(**kwargs):
    base = dict(
        lengths=(4, 6),
        budget=10,
        n_random=20,
        specificity_threshold=0.2,
        seed=1,
        selector="first_fit",
        candidate_selection="gate_blind_length",
        max_changed_fraction=1.0,
        max_intervals=1,
    )
    base.update(kwargs)
    return BeaconConfig(**base)


def test_proposal_validation():
    model, X, y = _toy_model_and_windows()
    with pytest.raises(ValueError):
        ProposalBeaconExplainer(model, X, y, config=_config(), proposal_intervals=None)
    with pytest.raises(ValueError):
        ProposalBeaconExplainer(model, X, y, config=_config(), proposal_intervals=())
    with pytest.raises(ValueError):
        ProposalBeaconExplainer(
            model, X, y, config=_config(), proposal_intervals=((4, 5),)
        )


def test_proposal_full_grid_matches_default_explainer():
    model, X, y = _toy_model_and_windows()
    x = X[0]
    base = BeaconExplainer(model, X, y, config=_config())
    base_card = base.explain(x, target=1, source_id=0)
    full = tuple((a, a + 4) for a in range(base.T - 4 + 1))
    alt = ProposalBeaconExplainer(
        model, X, y, config=_config(lengths=(4,)), proposal_intervals=full
    )
    alt_card = alt.explain(x, target=1, source_id=0)
    assert base_card.intervals == [[4, 8]]
    assert alt_card.intervals == base_card.intervals
    assert alt_card.issued == base_card.issued
    assert alt_card.verification_level == base_card.verification_level


def test_proposal_pool_restricted_and_gate_blind():
    model, X, y = _toy_model_and_windows()
    x = X[0]
    props = ((4, 8), (2, 6))
    ex = ProposalBeaconExplainer(
        model, X, y, config=_config(budget=5), proposal_intervals=props,
    )
    card = ex.explain(x, target=1, source_id=0)
    assert card.issued
    assert card.intervals in [[[4, 8]], [[2, 6]]]
    assert len(card.candidates) <= len(props)
    for c in card.candidates:
        assert c["intervals"] in [[[4, 8]], [[2, 6]]]

    scrambled = ProposalBeaconExplainer(
        model, X, y, config=_config(budget=5), proposal_intervals=props,
    )
    orig_audit = scrambled._audit_selected

    def scrambled_audit(x_arg, work_ids, held_ids, wrong_groups, t_arg, cands):
        res = orig_audit(
            x_arg, work_ids, held_ids, wrong_groups, t_arg, cands
        )
        for c in res["candidates"]:
            for k in _GATE_FIELDS:
                if k in c:
                    c[k] = not bool(c[k])
            c["random_flip_rate"] = 0.99
            c["random_ranking_flip_rate"] = 0.99
            c["noise_both_flip"] = 0
        return res

    scrambled._audit_selected = scrambled_audit
    card2 = scrambled.explain(x, target=1, source_id=0)
    assert card2.intervals == card.intervals
    assert card2.working_donor_indices == card.working_donor_indices
    assert card2.target_class == card.target_class


def test_proposal_out_of_bounds_filters_or_refuses():
    model, X, y = _toy_model_and_windows()
    ex = ProposalBeaconExplainer(
        model, X, y, config=_config(), proposal_intervals=((20, 40),),
    )
    card = ex.explain(X[0], target=1, source_id=0)
    assert not card.issued
    assert card.failure_reason == "no_valid_interval_lengths"
