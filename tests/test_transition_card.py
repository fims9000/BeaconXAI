import copy
import json
from pathlib import Path

import numpy as np
import pytest

from beaconxai.contrastive import make_components
from beaconxai.transition_card import (
    build_train_reference, check_channel_admissibility, classify_search,
    evaluate_detailed, intervals_in_samples, measure_edit,
    rule_indices_by_pair, support_for_pair_mask, train_adjacent_q99,
)
from beaconxai.transition_rules import MASKS, Rule
from scripts.run_transition_cards import (
    aggregate_admissibility, aggregate_boundaries, build_cards,
    channel_names, classified_records, compute_pair_test,
    donor_outcome_summary, published_checks, serialize_channel_summary,
    working_panel_summary,
)


def _comps(shape=(128, 9)):
    return make_components(shape, 10, "all_channels")


def _source(hint: float, shape=(128, 9)) -> np.ndarray:
    x = np.zeros(shape, dtype=float)
    x[-1, 0] = hint
    return x


def test_intervals_in_samples_and_mask_geometry():
    components = _comps()
    intervals = intervals_in_samples(components, [0, 2, 5])
    assert [v["bin"] for v in intervals] == [0, 2, 5]
    assert [v["start_sample"] for v in intervals] == [0, 25, 64]
    assert [v["end_sample_exclusive"] for v in intervals] == [12, 38, 76]
    assert [v["samples"] for v in intervals] == [12, 13, 12]
    assert [v["range"] for v in intervals] == [
        "[0,12)", "[25,38)", "[64,76)"]
    assert [v["one_based_inclusive"] for v in intervals] == [
        [1, 12], [26, 38], [65, 76]]
    with pytest.raises(ValueError):
        intervals_in_samples(components, [])
    with pytest.raises(ValueError):
        intervals_in_samples(components, [1, 1])
    with pytest.raises(ValueError):
        intervals_in_samples(components, [10])


def test_measure_edit_raw_units_direction_boundaries_and_no_mutation():
    shape = (128, 9)
    components = _comps(shape)
    source = np.zeros(shape, dtype=float)
    donor = np.full(shape, 2.0)
    source_before, donor_before = source.copy(), donor.copy()
    mu = np.arange(shape[1], dtype=float)[None, None, :] * .1
    sd = (np.arange(1, shape[1] + 1, dtype=float) * .5)[None, None, :]
    q99 = np.full(shape[1], 1.5)
    out = measure_edit(source, donor, components, [0, 2, 5], mu, sd,
                       taper=0, train_q99=q99)
    assert np.array_equal(source, source_before)
    assert np.array_equal(donor, donor_before)
    expected = 2.0 * sd.reshape(-1)
    assert np.allclose(out["mean_delta"], expected)
    assert np.allclose(out["mean_absolute_delta"], expected)
    assert np.allclose(out["magnitude"], expected)
    assert out["direction"] == ["+"] * shape[1]
    assert out["support_fraction"] == pytest.approx((12 + 13 + 12) / 128)
    boundary = out["boundary_jumps"]
    assert boundary["seams"] == [12, 25, 38, 64, 76]
    assert boundary["edited_max_jump"] == pytest.approx(9.0)
    assert boundary["source_max_jump"] == pytest.approx(0.0)
    assert boundary["max_ratio_to_train_q99"] == pytest.approx(6.0)
    assert boundary["total_channel_seams"] == 45
    assert boundary["exceeding_channel_seams"] == 40
    assert boundary["any_exceeds"] is True

    tapered = measure_edit(source, donor, components, [0, 2, 5], mu, sd,
                           taper=2, train_q99=q99)
    assert tapered["boundary_jumps"]["max_ratio_to_train_q99"] < 6.0
    assert tapered["boundary_jumps"]["seams"] == [12, 25, 38, 64, 76]
    assert np.all(np.asarray(tapered["direction"]) != "0")

    with pytest.raises(ValueError):
        measure_edit(source, donor[:, :8], components, [0], mu, sd)
    with pytest.raises(ValueError):
        measure_edit(source, donor, components, [0], mu, sd,
                     train_q99=np.zeros(shape[1]))
    with pytest.raises(ValueError):
        measure_edit(source, donor, components, [0], mu, sd, taper=True)


def test_train_adjacent_q99():
    raw = np.zeros((3, 5, 2), dtype=float)
    raw[:, :, 0] = np.arange(5.0)
    raw[:, :, 1] = np.arange(5.0) * 2
    assert np.allclose(train_adjacent_q99(raw), [1.0, 2.0])
    with pytest.raises(ValueError):
        train_adjacent_q99(raw[:1, :1, :])
    with pytest.raises(ValueError):
        train_adjacent_q99(np.zeros((2, 4, 2)))


def test_train_reference_and_channel_admissibility():
    shape = (128, 9)
    components = _comps(shape)
    mu = np.zeros((1, 1, shape[1]))
    sd = np.ones((1, 1, shape[1]))
    pos = np.full(shape, 10.0)
    rows = [
        (_source(1), "0>1", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
        (_source(1), "1>0", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
        (_source(1), "0>1", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
    ]
    hits = np.zeros((3, len(MASKS)), dtype=bool)
    hits[0, 0] = True
    hits[1, 65] = True
    hits[2, 1] = True
    reference = build_train_reference(
        rows, [0, 1, 2], hits, np.array([3, 5, 7]),
        components, mu, sd)
    ref_01 = reference["0>1"]
    assert ref_01["hit_windows"] == 2
    assert ref_01["hit_groups"] == [3, 7]
    assert ref_01["hit_masks"] == [0, 1]
    assert ref_01["donor_edits"] == 8
    assert len(ref_01["sign_patterns"]) == 1
    assert ref_01["mask_support"]["0"]["hit_windows"] == 1
    assert ref_01["mask_support"]["0"]["sorted_hit_groups"] == [3]
    assert ref_01["mask_support"]["1"]["donor_edits"] == 4
    assert reference["1>0"]["mask_support"]["65"]["hit_groups"] == 1
    known = support_for_pair_mask(reference, "0>1", 0)
    assert known["donor_edits"] == 4
    missing = support_for_pair_mask(reference, "0>1", 99)
    assert missing == dict(hit_windows=0, hit_groups=0,
                           sorted_hit_groups=[], donor_edits=0)
    assert support_for_pair_mask(reference, "9>9", 0)["hit_windows"] == 0

    mean_delta = measure_edit(
        rows[0][0], rows[0][2][0], components, MASKS[0], mu, sd)["mean_delta"]
    check = check_channel_admissibility(mean_delta, ref_01)
    assert check["admissible"] is True
    assert check["in_range"] is True
    assert check["sign_pattern_observed"] is True
    assert check["out_of_range_channels"] == []
    assert check["reasons"] == []

    out_of_range = check_channel_admissibility(
        mean_delta * 2, ref_01)
    assert out_of_range["admissible"] is False
    assert out_of_range["in_range"] is False
    assert out_of_range["sign_pattern_observed"] is True
    assert out_of_range["out_of_range_channels"] == list(range(shape[1]))
    assert out_of_range["reasons"] == ["channel_out_of_train_range"]

    unsupported = check_channel_admissibility(mean_delta, None)
    assert unsupported["admissible"] is False
    assert unsupported["out_of_range_channels"] == []
    assert unsupported["reasons"] == ["no_train_hit_support"]

    with pytest.raises(ValueError):
        build_train_reference(rows, [0, 1, 2], hits[:, :-1],
                              np.array([3, 5, 7]), components, mu, sd)
    with pytest.raises(ValueError):
        build_train_reference(rows, [0, 1, 2], hits,
                              np.array([3, 5]), components, mu, sd)


def test_channel_admissibility_requires_observed_sign_pattern():
    reference = dict(
        hit_windows=1,
        channel_ranges=[(-2.0, 2.0), (-2.0, 2.0)],
        sign_patterns={("+", "+")},
    )
    unseen = check_channel_admissibility([-1.0, -1.0], reference)
    assert unseen["in_range"] is True
    assert unseen["sign_pattern_observed"] is False
    assert unseen["admissible"] is False
    assert unseen["reasons"] == ["sign_pattern_unseen"]
    both = check_channel_admissibility([3.0, -1.0], reference)
    assert both["in_range"] is False
    assert both["sign_pattern_observed"] is False
    assert both["out_of_range_channels"] == [0]
    assert both["reasons"] == [
        "channel_out_of_train_range", "sign_pattern_unseen"]
    assert check_channel_admissibility([1.0, 2.0], reference)["admissible"]


def test_evaluate_detailed_donors_failures_fallback_and_accounting():
    shape = (128, 2)
    components = _comps(shape)
    source = np.zeros(shape, dtype=float)
    pos = np.ones(shape, dtype=float)
    neg = -np.ones(shape, dtype=float)
    ledger = {"examples": 0}

    def model(z):
        ledger["examples"] += len(z)
        return np.column_stack([np.zeros(len(z)), z.max(axis=(1, 2))])

    rows = [
        (source.copy(), "0>1", (pos, pos, pos, pos)),
        (source.copy(), "0>1", (pos, pos, pos, neg)),
        (source.copy(), "0>1", (pos, neg, pos, pos)),
        (source.copy(), "0>1", None),
    ]
    rows_before = copy.deepcopy(rows)
    queues = [
        list(range(8)),
        [1, 0, 2, 3, 4, 5, 6, 7],
        list(range(8)),
        [],
    ]
    result = evaluate_detailed(
        rows, queues, components, model, ledger,
        group_ids=np.array([10, 20, 30, 40]),
        rules={"0>1": (Rule(0, 1, 1, 1, 1),)}, pair_scope=True)
    assert result["n"] == 4
    assert result["eligible"] == 3
    assert result["issued"] == 2
    assert result["transfer"] == 1
    assert result["search"] == 48
    assert result["audit"] == 4
    assert ledger["examples"] == 52
    assert result["chosen"] == [0, 1, -1, -1]
    assert result["hit"] == [1, 0, 0, 0]

    ok, failed, empty, missing = result["records"]
    assert ok["outcome"] == "success"
    assert ok["failure_reason"] is None
    assert ok["search_type"] == "direct_rule" and ok["fallback"] is False
    assert ok["working_donor_predictions"] == [1, 1]
    assert ok["working_donor_success"] == [True, True]
    assert ok["verification_donor_predictions"] == [1, 1]
    assert ok["verification_donor_success"] == [True, True]
    assert ok["failed_verification_donors"] == []
    assert ok["working_panel_both_success_masks"] == 8
    assert ok["working_panel_donor_success_counts"] == [8, 8]

    assert failed["outcome"] == "verification_failed"
    assert failed["failure_reason"] == "verification_failed"
    assert failed["search_type"] == "fallback_after_rule_miss"
    assert failed["fallback"] is True
    assert failed["working_donor_success"] == [True, True]
    assert failed["verification_donor_predictions"] == [1, 0]
    assert failed["verification_donor_success"] == [True, False]
    assert failed["failed_verification_donors"] == [3]

    assert empty["outcome"] == "no_working_mask"
    assert empty["failure_reason"] == "no_working_mask"
    assert empty["chosen_mask"] is None
    assert empty["working_donor_predictions"] is None
    assert empty["working_panel_predictions"] == [[1, 0]] * 8
    assert empty["working_panel_donor_success_counts"] == [8, 0]
    assert empty["working_panel_both_success_masks"] == 0

    assert missing["eligible"] is False
    assert missing["outcome"] == "missing_four_donors"
    assert missing["failure_reason"] == "missing_four_donors"
    assert missing["working_panel_predictions"] is None

    # No label field exists in rows and no source/donor array was modified.
    assert all(len(row) == 3 for row in rows)
    for old, new in zip(rows_before, rows):
        assert np.array_equal(old[0], new[0])
        if old[2] is not None:
            assert all(np.array_equal(a, b) for a, b in zip(old[2], new[2]))
    assert np.array_equal(source, rows[0][0])

    ledger["examples"] = 0
    no_rule = evaluate_detailed(
        rows[:1], [list(range(8))], components, model, ledger,
        rules={}, pair_scope=True)
    assert ledger["examples"] == 18
    assert no_rule["records"][0]["search_type"] == "fallback_no_pair_rule"
    assert no_rule["records"][0]["fallback"] is True

    with pytest.raises(AssertionError):
        evaluate_detailed(
            rows[:1], [list(range(7))], components, model,
            {"examples": 0}, rules={"0>1": (Rule(0, 1, 1, 1, 1),)},
            pair_scope=True)

    def uncounted(z):
        return np.column_stack([np.zeros(len(z)), z.max(axis=(1, 2))])

    with pytest.raises(AssertionError):
        evaluate_detailed(
            rows[:1], [list(range(8))], components, uncounted,
            {"examples": 0}, rules={"0>1": (Rule(0, 1, 1, 1, 1),)},
            pair_scope=True)


def test_summary_helpers():
    names = ["a", "b"]
    summary = serialize_channel_summary(
        [np.array([1.0, -2.0]), np.array([3.0, -4.0])],
        [np.array([1.0, 2.0]), np.array([3.0, 4.0])],
        names, "verified_successes")
    assert summary["n_donor_edits"] == 2
    assert summary["mean_delta_original_units"] == {"a": 2.0, "b": -3.0}
    assert summary["direction"] == {"a": "+", "b": "-"}
    assert summary["magnitude_original_units"] == {"a": 2.0, "b": 3.0}
    assert summary["mean_absolute_delta_original_units"] == {
        "a": 2.0, "b": 3.0}
    assert summary["min_mean_delta_original_units"] == {"a": 1.0, "b": -4.0}
    assert summary["max_mean_delta_original_units"] == {"a": 3.0, "b": -2.0}

    boundaries = [
        dict(max_ratio_to_train_q99=1.0, edited_max_jump=2.0,
             source_max_jump=1.0, exceeding_channel_seams=1,
             total_channel_seams=2, any_exceeds=True),
        dict(max_ratio_to_train_q99=.5, edited_max_jump=.5,
             source_max_jump=.2, exceeding_channel_seams=0,
             total_channel_seams=2, any_exceeds=False),
    ]
    boundary = aggregate_boundaries(
        boundaries, names, np.array([1.5, 2.5]))
    assert boundary["n_donor_edits"] == 2
    assert boundary["max_edited_jump_original_units"] == 2.0
    assert boundary["max_source_jump_original_units"] == 1.0
    assert boundary["max_ratio_to_train_q99"] == 1.0
    assert boundary["exceeding_channel_seams"] == 1
    assert boundary["total_channel_seams"] == 4
    assert boundary["edits_with_any_exceed"] == 1
    assert boundary["any_exceeds"] is True
    assert boundary["train_q99_original_units"] == {"a": 1.5, "b": 2.5}

    checks = [
        dict(reasons=["sign_pattern_unseen"], out_of_range_channels=[0],
             admissible=False, in_range=True, sign_pattern_observed=False),
        dict(reasons=[], out_of_range_channels=[],
             admissible=True, in_range=True, sign_pattern_observed=True),
    ]
    admiss = aggregate_admissibility(checks, names)
    assert admiss["total_donor_edits"] == 2
    assert admiss["admissible_donor_edits"] == 1
    assert admiss["admissible_rate"] == pytest.approx(.5)
    assert admiss["in_range_donor_edits"] == 2
    assert admiss["sign_pattern_observed_donor_edits"] == 1
    assert admiss["reason_counts"] == {
        "no_train_hit_support": 0,
        "channel_out_of_train_range": 0,
        "sign_pattern_unseen": 1,
    }
    assert admiss["out_of_range_channel_counts"] == {"a": 1, "b": 0}


def test_donor_and_working_panel_summaries():
    records = [
        dict(chosen_mask=1, working_donor_success=[True, True],
             verification_donor_success=[True, False]),
        dict(chosen_mask=2, working_donor_success=[True, True],
             verification_donor_success=[False, False]),
        dict(chosen_mask=None, working_donor_success=None,
             verification_donor_success=None),
    ]
    summary = donor_outcome_summary(records)
    assert summary["evaluated_windows"] == 2
    assert summary["working_chosen"]["per_donor_success"] == {
        "0": 2, "1": 2}
    assert summary["working_chosen"]["both_success"] == 2
    assert summary["working_chosen"]["all_issued_passed_both_working"]
    assert summary["verification"]["per_donor_success"] == {
        "2": 1, "3": 0}
    assert summary["verification"]["per_donor_failure"] == {
        "2": 1, "3": 2}
    assert summary["verification"]["both_success"] == 0
    assert summary["verification"]["failed_donor_counts"] == {
        "2": 1, "3": 2}
    assert summary["verification"]["failure_patterns"] == {
        "2": 0, "3": 1, "2+3": 1}

    panel = working_panel_summary([
        dict(eligible=True, target=1,
             working_panel_predictions=[[1, 1], [1, 0]]),
        dict(eligible=True, target=1,
             working_panel_predictions=[[0, 0]] * 8),
        dict(eligible=False, target=1, working_panel_predictions=None),
    ])
    assert panel["eligible_windows"] == 2
    assert panel["total_mask_windows"] == 16
    assert panel["donor_evaluations"] == 32
    assert panel["per_donor_success"] == {"0": 2, "1": 1}
    assert panel["per_donor_failure"] == {"0": 14, "1": 15}
    assert panel["both_success_masks_total"] == 1
    assert panel["windows_with_any_both_success"] == 1
    assert panel["windows_with_no_both_success"] == 1
    assert panel["both_success_fraction_of_mask_windows"] == pytest.approx(
        1 / 16)


def test_classification_pair_test_and_published_checks():
    assert classify_search(65, "2>1", {"2>1": [65]}) == (
        "direct_rule", False)
    assert classify_search(30, "2>1", {"2>1": [65]}) == (
        "fallback_after_rule_miss", True)
    assert classify_search(55, "3>4", {"2>1": [65]}) == (
        "fallback_no_pair_rule", True)
    assert rule_indices_by_pair(None) == {}
    assert rule_indices_by_pair({"2>1": (Rule(65, 1, 1, 1, 1),)}) == {
        "2>1": [65]}

    records = classified_records(
        [dict(chosen_mask=30, pair="2>1")],
        {"2>1": [{"index": 65}]}, pair_policy=True)
    assert records[0]["search_type"] == "fallback_after_rule_miss"
    assert records[0]["fallback"] is True
    base = classified_records(
        [dict(chosen_mask=30, pair="2>1")],
        {"2>1": [{"index": 65}]}, pair_policy=False)
    assert base[0]["search_type"] is None and base[0]["fallback"] is None

    rows = [(0, "0>1", None), (0, "0>1", None), (0, "1>0", None)]
    detailed = {
        "profile": dict(hit=[1, 0, 1], chosen=[65, 30, 10]),
        "pair": dict(hit=[1, 0, 1], chosen=[65, 30, 10]),
        "global": dict(hit=[0, 1, 1], chosen=[65, 30, 10]),
    }
    pair_test = compute_pair_test(
        rows, detailed, "profile", {"0>1": [{"index": 65}]})
    assert pair_test == {
        "0>1": {"n": 2, "has_rules": True, "selected": 1, "pair": 1,
                "pooled": 1, "direct": 1},
        "1>0": {"n": 1, "has_rules": False, "selected": 1, "pair": 1,
                "pooled": 1, "direct": 0},
    }

    components = _comps()
    intervals = intervals_in_samples(components, [0, 2, 5])
    fallback_34 = [
        dict(mask=55, outcome=("success" if i < 12 else "verification_failed"),
             search_type="fallback_no_pair_rule",
             intervals_samples=[dict(start_sample=0)],
             channel_edits={}, boundary_jumps={},
             channel_combination_admissibility={})
        for i in range(13)
    ]
    cards = {
        "2>1": dict(
            masks={"65": dict(intervals_samples=intervals)},
            train_rules=[dict(intervals_samples=intervals)],
            fallback_cases=[dict(mask=m) for m in (30, 154, 160)]),
        "3>4": dict(issued=13, fallback_cases=fallback_34),
    }
    test = {
        "2>1": dict(n=20, has_rules=True, selected=1, pair=2,
                    pooled=3, direct=2),
        "3>4": dict(n=44, has_rules=False, selected=12, pair=12,
                    pooled=12, direct=0),
    }
    rules = {
        "2>1": [dict(index=65, hits=8, total=17, new_groups=4,
                     bins_zero_based=[0, 2, 5])],
        "3>4": [],
    }
    checks = published_checks(cards, test, rules, components)
    c21, c34 = checks["pair_2_1"], checks["pair_3_4"]
    assert c21["matches"] is True
    assert c21["mask65_card_present"] is True
    assert c21["mask65_intervals_match"] is True
    assert c21["train_rule_intervals_match"] is True
    assert c34["matches"] is True
    assert c34["all_fallback_cases_have_intervals"] is True
    assert c34["all_fallback_cases_have_channel_edits"] is True
    assert c34["all_fallback_cases_have_boundary_checks"] is True
    assert c34["all_fallback_cases_have_admissibility"] is True
    assert c34["all_fallback_no_pair_rule"] is True
    test["2>1"]["direct"] = 1
    assert published_checks(cards, test, rules, components)[
        "pair_2_1"]["matches"] is False


def test_channel_names():
    assert channel_names("UCI", 9) == [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z"]
    assert channel_names("FordB", 2) == ["channel_0", "channel_1"]
    with pytest.raises(ValueError):
        channel_names("UCI", 8)


def test_build_cards_separates_basis_failures_and_fallback_cases():
    shape = (128, 9)
    components = _comps(shape)
    mu = np.zeros((1, 1, shape[1]))
    sd = np.ones((1, 1, shape[1]))
    names = [f"ch{i}" for i in range(shape[1])]
    pos = np.full(shape, 10.0)
    neg = np.full(shape, -10.0)
    rows = [
        (_source(1), "2>1", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
        (_source(1), "2>1", (pos, pos, pos, neg), None, (0, 1, 2, 3)),
        (_source(1), "2>1", (neg, neg, pos, pos), None, (0, 1, 2, 3)),
        (_source(4), "3>4", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
        (_source(4), "3>4", (pos, pos, pos, neg), None, (0, 1, 2, 3)),
        (_source(4), "3>4", None, None, None),
    ]
    rows_before = copy.deepcopy(rows)
    ledger = {"examples": 0}

    def model(z):
        ledger["examples"] += len(z)
        scores = np.zeros((len(z), 5), dtype=float)
        for j, row in enumerate(z):
            hint = int(round(row[-1, 0]))
            scores[j, hint if row.max() > 5 else 0] = 1.0
        return scores

    queues = [
        [65, 0, 1, 2, 3, 4, 5, 6],
        [30, 0, 1, 2, 3, 4, 5, 6],
        list(range(8)),
        [55, 0, 1, 2, 3, 4, 5, 6],
        [171, 0, 1, 2, 3, 4, 5, 6],
        [],
    ]
    rules = {"2>1": (Rule(65, 1, 2, 1, 1),), "3>4": ()}
    detailed = {"pair": evaluate_detailed(
        rows, queues, components, model, ledger,
        group_ids=np.arange(len(rows)), rules=rules, pair_scope=True)}
    assert ledger["examples"] == 5 * 16 + 4 * 2

    train_rows = [
        (_source(1), "2>1", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
        (_source(4), "3>4", (pos, pos, pos, pos), None, (0, 1, 2, 3)),
    ]
    train_hits = np.zeros((2, len(MASKS)), dtype=bool)
    train_hits[0, 65] = True
    train_hits[1, 55] = True
    train_reference = build_train_reference(
        train_rows, [0, 1], train_hits, np.array([10, 11]),
        components, mu, sd)
    rules_records = {
        "2>1": [
            dict(index=65, hits=1, total=2, new_hits=1, new_groups=1,
                 bins_zero_based=[0, 2, 5]),
            dict(index=71, hits=0, total=2, new_hits=0, new_groups=0,
                 bins_zero_based=list(MASKS[71])),
        ],
        "3>4": [],
    }
    detailed_before = copy.deepcopy(detailed)
    cards = build_cards(
        rows, detailed, "pair", rules_records, train_reference,
        np.full(shape[1], 2.0), components, names, mu, sd)
    assert detailed == detailed_before
    for old, new in zip(rows_before, rows):
        assert np.array_equal(old[0], new[0])
        if old[2] is not None:
            assert all(np.array_equal(a, b) for a, b in zip(old[2], new[2]))

    card_21 = cards["2>1"]
    assert card_21["n_windows"] == 3
    assert card_21["eligible"] == 3
    assert card_21["issued"] == 2
    assert card_21["verified"] == 1
    assert card_21["success_fraction_all"] == pytest.approx(1 / 3)
    assert card_21["success_fraction_issued"] == pytest.approx(1 / 2)
    assert card_21["outcome_counts"] == {
        "success": 1, "missing_four_donors": 0,
        "no_working_mask": 1, "verification_failed": 1}
    assert card_21["independent_groups"] == {
        "total": 3, "issued": 2, "verified": 1,
        "groups_total": [0, 1, 2], "groups_issued": [0, 1],
        "groups_verified": [0]}
    assert card_21["has_pair_rule"] is True
    assert card_21["rule_masks"] == [65, 71]
    assert card_21["search_type_counts"] == {
        "direct_rule": 1, "fallback_after_rule_miss": 1,
        "fallback_no_pair_rule": 0}
    assert card_21["all_issued_are_fallback"] is False
    assert card_21["basis"] == "verified_successes"
    assert card_21["channel_edits"]["n_donor_edits"] == 4
    assert set(card_21["channel_edits"]["direction"].values()) == {"+"}
    assert card_21["max_changed_sample_fraction"] == pytest.approx(
        (12 + 13 + 12) / 128)
    assert card_21["boundary_jumps"]["any_exceeds"] is True
    assert card_21["channel_combination_admissibility"][
        "admissible_donor_edits"] == 4
    assert card_21["channel_combination_admissibility"][
        "total_donor_edits"] == 4
    assert card_21["working_and_verification_donors"]["working_panel"][
        "both_success_masks_total"] == 16
    assert card_21["working_and_verification_donors"]["issued_chosen"][
        "verification"]["per_donor_success"] == {"2": 2, "3": 1}

    assert len(card_21["fallback_cases"]) == 1
    fallback = card_21["fallback_cases"][0]
    assert fallback["mask"] == 30
    assert fallback["search_type"] == "fallback_after_rule_miss"
    assert fallback["outcome"] == "verification_failed"
    assert fallback["failure_reason"] == "verification_failed"
    assert fallback["failed_verification_donors"] == [3]
    assert len(fallback["intervals_samples"]) == len(MASKS[30])
    assert fallback["basis"] == "issued_no_verified"
    assert fallback["channel_edits"]["n_donor_edits"] == 4
    assert fallback["boundary_jumps"] is not None
    assert fallback["channel_combination_admissibility"][
        "total_donor_edits"] == 4

    assert sorted(card_21["masks"]) == ["30", "65", "71"]
    assert card_21["masks"]["65"]["train_rule_mask"] is True
    assert card_21["masks"]["65"]["basis"] == "verified_successes"
    assert card_21["masks"]["65"]["intervals_samples"] == intervals_in_samples(
        components, [0, 2, 5])
    assert card_21["masks"]["65"]["train_support"] == dict(
        hit_windows=1, hit_groups=1, sorted_hit_groups=[10], donor_edits=4)
    assert card_21["masks"]["71"]["train_rule_mask"] is True
    assert card_21["masks"]["71"]["basis"] == "not_issued"
    assert card_21["masks"]["71"]["channel_edits"] is None
    assert card_21["masks"]["71"]["issued"] == 0
    assert card_21["masks"]["71"]["success_fraction_issued"] is None
    assert len(card_21["train_rules"]) == 2
    assert card_21["train_rules"][0]["intervals_samples"] == (
        intervals_in_samples(components, [0, 2, 5]))
    assert card_21["train_support"]["hit_windows"] == 1

    card_34 = cards["3>4"]
    assert card_34["n_windows"] == 3
    assert card_34["eligible"] == 2
    assert card_34["issued"] == 2
    assert card_34["verified"] == 1
    assert card_34["outcome_counts"] == {
        "success": 1, "missing_four_donors": 1,
        "no_working_mask": 0, "verification_failed": 1}
    assert card_34["has_pair_rule"] is False
    assert card_34["rule_masks"] == []
    assert card_34["search_type_counts"] == {
        "direct_rule": 0, "fallback_after_rule_miss": 0,
        "fallback_no_pair_rule": 2}
    assert card_34["all_issued_are_fallback"] is True
    assert len(card_34["fallback_cases"]) == 2
    assert sorted(case["mask"] for case in card_34["fallback_cases"]) == [
        55, 171]
    assert all(case["search_type"] == "fallback_no_pair_rule"
               for case in card_34["fallback_cases"])


def test_archived_uci_extratrees_card_artifact():
    root = Path(__file__).resolve().parents[1]
    report_path = (root / "artifacts" / "transition_cards_2026_12_17"
                   / "UCI_extratrees.json")
    outcomes_path = (root / "artifacts" / "transition_cards_2026_12_17"
                     / "UCI_extratrees_outcomes.json")
    assert report_path.exists()
    assert outcomes_path.exists()
    report = json.loads(report_path.read_text())
    outcomes = json.loads(outcomes_path.read_text())
    assert report["dataset"] == "UCI"
    assert report["model"] == "extratrees"
    assert report["deployed"] == "pair"
    assert report["test_labels_used"] is False
    assert report["test_used_for_configuration"] is False
    assert report["prediction_changed"] is False
    assert report["checks"]["model_calls_reconciled"] is True
    assert all(report["checks"]["archived_report_matches"].values())
    checks_21 = report["checks"]["pair_2_1"]
    checks_34 = report["checks"]["pair_3_4"]
    assert checks_21["matches"] is True
    assert checks_21["mask65_card_present"] is True
    assert checks_21["mask65_intervals_match"] is True
    assert checks_21["train_rule_intervals_match"] is True
    assert checks_34["matches"] is True
    assert checks_34["all_fallback_cases_have_intervals"] is True
    assert checks_34["all_fallback_cases_have_channel_edits"] is True
    assert checks_34["all_fallback_cases_have_boundary_checks"] is True
    assert checks_34["all_fallback_cases_have_admissibility"] is True
    assert checks_34["all_fallback_no_pair_rule"] is True
    assert len(report["pairs"]) == 11
    assert len(outcomes["records"]) == 288
    for pair, card in report["pairs"].items():
        assert sum(card["outcome_counts"].values()) == card["n_windows"]
        assert card["working_and_verification_donors"]["issued_chosen"][
            "working_chosen"]["all_issued_passed_both_working"]
        assert card["independent_groups"]["total"] <= 9
        if card["channel_edits"] is not None:
            assert card["max_changed_sample_fraction"] <= .35 + 1e-12
    card_21 = report["pairs"]["2>1"]
    assert card_21["n_windows"] == 20
    assert card_21["verified"] == 2
    assert card_21["independent_groups"]["total"] == 6
    intervals = intervals_in_samples(
        _comps(), [0, 2, 5])
    assert card_21["masks"]["65"]["intervals_samples"] == intervals
    assert card_21["train_rules"][0]["intervals_samples"] == intervals
    assert sorted(case["mask"] for case in card_21["fallback_cases"]) == [
        30, 154, 160]
    card_34 = report["pairs"]["3>4"]
    assert card_34["n_windows"] == 44
    assert card_34["issued"] == 13
    assert card_34["verified"] == 12
    assert card_34["all_issued_are_fallback"] is True
    assert len(card_34["fallback_cases"]) == 13
    assert all(case["search_type"] == "fallback_no_pair_rule"
               for case in card_34["fallback_cases"])
