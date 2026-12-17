import numpy as np
import pytest

from beaconxai.contrastive import Component, make_components
from beaconxai.event_binding import (
    estimate_lag, mask_in_bounds, shift_series, shifted_components,
    support_fraction,
)
from scripts.run_event_binding import alignment_lags, aggregate, evaluate_edit


def test_shift_series_zero_both_signs_and_edge_clipping():
    x = np.arange(20, dtype=float).reshape(20, 1)
    assert np.array_equal(shift_series(x, 0), x)
    pos = shift_series(x, 2).ravel()
    assert pos.tolist() == [0, 0] + list(range(18))
    neg = shift_series(x, -2).ravel()
    assert neg.tolist() == list(range(2, 20)) + [19, 19]
    assert pos.min() == 0 and neg.max() == 19
    assert pos[-1] == 17  # no circular wrap of the tail
    assert neg[0] == 2
    for bad in (2.0, True, 20, -20):
        with pytest.raises(ValueError):
            shift_series(x, bad)


def test_shifted_mask_edge_abstention_without_circular_wrap():
    components = make_components((20, 3), 10, "all_channels")
    assert mask_in_bounds(components, [0], 20)
    assert mask_in_bounds(shifted_components(components, 1), [0], 20)
    assert not mask_in_bounds(shifted_components(components, -1), [0], 20)
    assert not mask_in_bounds(shifted_components(components, 1), [9], 20)
    shifted = shifted_components(components, 1)
    assert (shifted[9].t0, shifted[9].t1) == (19, 21)
    assert shift_series(np.arange(20.0).reshape(20, 1), 1)[0, 0] == 0


def test_evaluate_edit_zero_shift_edge_and_support_cap():
    x = np.zeros((20, 3))
    donors = [np.ones((20, 3))] * 4
    ids = [5, 6, 7, 8]
    components = make_components((20, 3), 10, "all_channels")
    calls = {"examples": 0}

    def model(z):
        calls["examples"] += len(z)
        score = z.mean(axis=(1, 2))
        return np.column_stack([-score, score])

    kw = dict(model=model, target=1, actual_lag=0, method="known_lag",
              estimated=0)
    hit = evaluate_edit(x, donors, components, [0], **kw)
    assert hit["status"] == "success" and hit["calls"] == 4
    assert hit["predictions"] == [1, 1, 1, 1]
    assert calls["examples"] == 4

    edge = evaluate_edit(x, donors, components, [9], model=model, target=1,
                         actual_lag=1, method="known_lag", estimated=1)
    assert edge["status"] == "abstain" and edge["reason"] == "edge"
    assert edge["calls"] == 0 and calls["examples"] == 4

    wide = [Component(0, 0, 0, 8, 0, 3), Component(0, 1, 8, 20, 0, 3)]
    cap = evaluate_edit(x, donors, wide, [0], model=model, target=1,
                        actual_lag=0, method="unchanged")
    assert cap["status"] == "abstain" and cap["reason"] == "support_cap"
    assert cap["support_max"] == pytest.approx(.40)
    assert cap["calls"] == 0 and calls["examples"] == 4
    assert support_fraction(x, x) == 0


def test_signal_only_lag_estimate_handles_sign_and_ties():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(32, 3))
    assert estimate_lag(x, shift_series(x, 0), 8) == 0
    assert estimate_lag(x, shift_series(x, 5), 8) == 5
    assert estimate_lag(x, shift_series(x, -4), 8) == -4
    flat = np.zeros((12, 2))
    assert estimate_lag(flat, flat, 4) == 0
    with pytest.raises(ValueError):
        estimate_lag(x, x, 32)
    with pytest.raises(ValueError):
        estimate_lag(x[:5], x[:4], 2)


def test_alignment_grid_and_aggregate_accounting():
    assert alignment_lags(128) == (-32, -13, 0, 13, 32)
    records = (
        [dict(status="success", reason=None, calls=4, support_max=.2)]
        + [dict(status="failed", reason=None, calls=4, support_max=.2)]
        + [dict(status="abstain", reason="edge", calls=0, support_max=None)]
    )
    out = aggregate(records, 3)
    assert out["success"] == 1 and out["failed"] == 1
    assert out["abstained"] == 1
    assert out["abstain_reasons"]["edge"] == 1
    assert out["model_calls"] == 8
    assert out["conditional_success_rate"] == pytest.approx(.5)
    with pytest.raises(AssertionError):
        aggregate(records, 4)
