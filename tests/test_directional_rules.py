import inspect

import numpy as np
import pytest

from beaconxai.contrastive import make_components
from beaconxai.directional_rules import (
    PRIMARY_MDE_PP,
    classification_summary,
    correction_predictions,
    cyclic_direction_map,
    direction_specific_supported,
    fit_direction_shuffled_rules,
    fit_minirocket_predictor,
    fresh_fordb_indices,
    holm_adjust,
    index_sha256,
    paired_binary_contrast,
    swap_direction,
)
from beaconxai.transition_card import evaluate_detailed
from beaconxai.transition_rules import MASKS, Rule, panel


def _fordb_like_labels():
    # Official FordB TRAIN has 1860 class-0 and 1776 class-1 rows.
    return np.r_[np.zeros(1860, dtype=int), np.ones(1776, dtype=int)]


def _hits(rows=8):
    hits = np.zeros((rows, len(MASKS)), dtype=bool)
    return hits


def test_fresh_split_is_disjoint_and_covers_official_train():
    labels = _fordb_like_labels()
    f, r, v, fresh = fresh_fordb_indices(labels)
    assert (len(f), len(r), len(v), len(fresh)) == (2545, 240, 160, 691)
    used = np.concatenate([f, r, v])
    assert len(np.unique(used)) == len(used)
    assert np.intersect1d(used, fresh).size == 0
    assert sorted(np.concatenate([used, fresh]).tolist()) == list(
        range(len(labels)))
    assert np.array_equal(fresh, np.sort(fresh))
    assert len(index_sha256(fresh)) == 64

    with pytest.raises(ValueError):
        fresh_fordb_indices(np.zeros(100, dtype=int))


def test_direction_shuffle_is_the_binary_swap_and_preserves_rules():
    assert swap_direction("2>3") == "3>2"
    assert cyclic_direction_map(["0>1"]) == {"0>1": "1>0"}
    assert cyclic_direction_map(["0>1", "1>0"]) == {
        "0>1": "1>0", "1>0": "0>1"}
    three = cyclic_direction_map(["0>1", "1>2", "2>0"])
    assert set(three) == set(three.values())
    assert all(three[three[key]] != key for key in three)

    hits = _hits()
    groups = np.repeat(np.arange(4), 2)
    pairs = ["0>1"] * 4 + ["1>0"] * 4
    hits[:4, 1] = True
    hits[4:, 2] = True
    mapping, rules = fit_direction_shuffled_rules(pairs, hits, groups)
    assert mapping == {"0>1": "1>0", "1>0": "0>1"}
    assert [item.index for item in rules["0>1"]] == [2]
    assert [item.index for item in rules["1>0"]] == [1]
    assert [item.index for item in rules["all"]] == [1, 2]

    single_hits = _hits()
    single_hits[:, 1] = True
    single_map, single_rules = fit_direction_shuffled_rules(
        ["0>1"] * 8, single_hits, groups)
    assert single_map == {"0>1": "1>0"}
    assert single_rules.get("0>1", ()) == ()
    assert [item.index for item in single_rules["1>0"]] == [1]


def test_panel_keeps_eight_distinct_masks_for_every_prefix():
    order = list(range(len(MASKS)))
    prefixes = (
        (),
        (Rule(0, 0, 0, 0, 0),),
        (Rule(0, 0, 0, 0, 0), Rule(1, 0, 0, 0, 0), Rule(2, 0, 0, 0, 0)),
    )
    for prefix in prefixes:
        queue = panel(order, prefix)
        assert len(queue) == 8 and len(set(queue)) == 8
        assert queue[:len(prefix)] == [rule.index for rule in prefix]


def test_paired_contrast_exact_test_mde_and_bootstrap():
    out = paired_binary_contrast(
        [1, 1, 0, 0], [0, 1, 0, 0], n_boot=200)
    assert out["candidate_only"] == 1 and out["control_only"] == 0
    assert out["delta_pp"] == pytest.approx(25.0)
    assert out["exact_two_sided_mcnemar_p"] == 1.0
    assert out["practical_effect_met"] is True
    assert out["statistically_significant"] is False
    assert out["supported"] is False
    assert out["bootstrap_resamples"] == 200

    six = paired_binary_contrast(
        [1] * 6 + [0] * 4, [0] * 10, n_boot=100)
    assert six["candidate_only"] == 6 and six["control_only"] == 0
    assert six["exact_two_sided_mcnemar_p"] == pytest.approx(0.03125)
    assert six["delta_pp"] == pytest.approx(60.0)
    assert six["supported"] is True

    just_below = paired_binary_contrast(
        [1, 1] + [0] * 98, [0] * 100, n_boot=50)
    assert just_below["delta_pp"] == pytest.approx(2.0)
    assert just_below["practical_effect_met"] is False
    assert just_below["mde_pp"] == PRIMARY_MDE_PP

    with pytest.raises(ValueError):
        paired_binary_contrast([1, 0], [1])
    with pytest.raises(ValueError):
        paired_binary_contrast([2, 0], [1, 0])


def test_holm_and_direction_specificity_gate():
    assert holm_adjust([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert holm_adjust([0.04, 0.01]) == pytest.approx([0.04, 0.02])
    assert holm_adjust([0.5, 0.5]) == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        holm_adjust([])

    primary = {"supported": True}
    positive = {"delta_pp": 1.0}
    negative = {"delta_pp": -1.0}
    assert direction_specific_supported(
        primary, positive, positive, [0.01, 0.01]) is True
    assert direction_specific_supported(
        {"supported": False}, positive, positive, [0.01, 0.01]) is False
    assert direction_specific_supported(
        primary, negative, positive, [0.01, 0.01]) is False
    assert direction_specific_supported(
        primary, positive, positive, [0.06, 0.01]) is False
    with pytest.raises(ValueError):
        direction_specific_supported(primary, positive, positive, [0.01])


def test_correction_requires_direct_rule_source_and_never_accepts_labels():
    rules = {"0>1": [{"index": 3}]}
    base = [0, 0, 1, 1]
    hits = [1, 1, 1, 0]
    chosen = [3, 4, 3, -1]
    pairs = ["0>1", "0>1", "0>1", "1>0"]
    direct = correction_predictions(
        base, hits, chosen, pairs, rules, require_direct_rule=True)
    assert direct["corrected"] == [1, 0, 1, 1]
    assert direct["applied"] == [True, False, False, False]

    all_hits = correction_predictions(
        base, hits, chosen, pairs, None, require_direct_rule=False)
    assert all_hits["corrected"] == [1, 1, 1, 1]
    assert all_hits["applied"] == [True, True, False, False]

    assert list(base) == [0, 0, 1, 1]
    assert list(hits) == [1, 1, 1, 0]
    with pytest.raises(TypeError):
        correction_predictions(
            base, hits, chosen, pairs, rules,
            require_direct_rule=True, true_labels=[0, 0, 0, 0])


def test_classification_summary_uses_unchanged_control_and_scores_after_fix():
    control = [0, 0, 0, 1, 1, 1]
    corrected = [1, 1, 1, 0, 0, 0]
    truth = [1, 1, 1, 0, 0, 0]
    applied = [True] * 6
    out = classification_summary(control, corrected, truth, applied)
    assert out["corrections_applied"] == 6
    assert out["control_accuracy"] == 0.0
    assert out["treatment_accuracy"] == 1.0
    assert out["delta_pp"] == pytest.approx(100.0)
    assert out["corrected_only"] == 6 and out["control_only"] == 0
    assert out["exact_two_sided_mcnemar_p"] == pytest.approx(0.03125)
    assert out["supported"] is True

    harmful = classification_summary(
        [0, 0, 0, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [True, True, True, False, False, False],
    )
    assert harmful["control_accuracy"] == 1.0
    assert harmful["treatment_accuracy"] == pytest.approx(0.5)
    assert harmful["delta_pp"] == pytest.approx(-50.0)
    assert harmful["control_only"] == 3
    assert harmful["supported"] is False
    assert list(control) == [0, 0, 0, 1, 1, 1]


def test_equal_search_budget_for_four_prefix_arms():
    x = np.zeros((20, 1))
    donor = np.ones_like(x)
    rows = [(x, "0>1", [donor, donor, donor, donor], None) for _ in range(2)]
    components = make_components(x.shape, 10, "all_channels")
    ledger = {"examples": 0}

    def model(z):
        ledger["examples"] += len(z)
        return np.column_stack((np.ones(len(z)), np.zeros(len(z))))

    queues = [[list(range(8)), list(range(8, 16))] for _ in range(4)]
    results = [evaluate_detailed(rows, q, components, model, ledger)
               for q in queues]
    assert all(item["search"] == 32 for item in results)
    assert all(item["audit"] == 0 for item in results)
    assert all(item["transfer"] == 0 for item in results)
    assert ledger["examples"] == 4 * 32


def test_minirocket_predictor_is_deterministic_and_finite():
    pytest.importorskip("aeon")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 64, 1))
    y = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    mu, sd, profiles, model, ledger = fit_minirocket_predictor(
        x, y, n_kernels=20)
    scores = model(x)
    assert scores.shape == (20, 2)
    assert np.isfinite(scores).all()
    assert set(np.unique(scores.argmax(axis=1))).issubset({0, 1})
    assert ledger["examples"] == 20
    assert ledger["n_kernels"] == 20
    assert ledger["max_dilations_per_kernel"] == 32
    assert set(profiles) == {0, 1}

    mu2, sd2, _, model2, ledger2 = fit_minirocket_predictor(
        x, y, n_kernels=20)
    np.testing.assert_allclose(mu, mu2)
    np.testing.assert_allclose(sd, sd2)
    np.testing.assert_allclose(scores, model2(x))
    assert ledger["fitted_model_sha256"] == ledger2["fitted_model_sha256"]
