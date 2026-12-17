"""Independent exhaustive oracles for disjoint masks and size-matched priority."""
from itertools import combinations
import numpy as np
import pytest

from beaconxai import donor_robust_cf as core
from beaconxai.contrastive import make_components
from beaconxai.transfer_candidate_policy import match_size_schedule


@pytest.mark.parametrize("cap", [.01, .35, .5, 1.])
def test_masks_exhaustive(cap):
    rng = np.random.default_rng(349)
    for m in range(1, 11):
        for d in (2, 4):
            counts = rng.integers(0, 6, size=(d, m))
            n = 5 * m
            expected = {s for k in range(1, m + 1) for s in combinations(range(m), k)
                        if all(sum(row[j] for j in s) / n <= cap for row in counts)}
            actual = list(core._compact_masks(counts, n, cap))
            assert len(actual) == len(expected) and set(actual) == expected
    assert list(core._compact_masks(np.array([[7], [0]]), 20, .35)) == [(0,)]


def test_large_sparse_case():
    # 2**30 - 1 subsets, only 30 singles and 435 pairs fit.
    assert len(list(core._compact_masks(np.ones((2, 30), dtype=int), 30, .07))) == 465


@pytest.mark.parametrize("budget", [2, 8, 16, 32])
def test_exact_search_trace(monkeypatch, budget):
    rng = np.random.default_rng(712)
    x = np.zeros((40, 1))
    donors = rng.uniform(.2, 1, (2, 40, 1))
    donors[0, :4] = 0
    groups = make_components(x.shape, 8, "all_channels")
    gains = rng.normal(size=(2, 8))
    def predict(batch):
        return np.column_stack((np.zeros(len(batch)), batch.sum(axis=(1, 2)) - 4.5))
    def run():
        return core.search_sparse_robust_counterfactual(
            x, predict(x[None])[0], donors, groups, gains, predict,
            target_class=1, budget=budget, taper=0,
            candidate_priority=lambda masks, old, support, probes: old - support)
    actual = run()
    monkeypatch.setattr(core, "_disjoint_support_counts", lambda *args: None)
    assert actual == run()
    assert len(actual.probes) == actual.queries <= budget


def test_size_keeps_schedule_and_profile_ties():
    masks = [(0,), (0, 1), (2,), (1, 2), (0, 1, 2)]
    scores = [0, 1, 3, 5, 5]
    got = match_size_schedule(masks, scores)
    order = np.argsort(-got).tolist()
    assert order == [1, 4, 0, 3, 2]
    assert [len(masks[i]) for i in order] == [2, 3, 1, 2, 1]
    with pytest.raises(ValueError):
        match_size_schedule(masks, [np.nan] * len(masks))


def test_position_refit_cannot_see_profile_columns():
    from scripts.run_size_control import geometry_only
    x = np.arange(50, dtype=float).reshape(2, 25)
    y = geometry_only(x)
    np.testing.assert_array_equal(y[:, :11], x[:, :11])
    np.testing.assert_array_equal(y[:, -2:], x[:, -2:])
    assert not np.any(y[:, 11:23])
    x[:, 11:23] += 117.
    np.testing.assert_array_equal(geometry_only(x), y)
