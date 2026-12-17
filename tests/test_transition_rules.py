import numpy as np
import pytest

from beaconxai.transition_rules import (
    cover, fit_rules, fit_orders, ranked, panel, one_se, guard,
    paired_people, delay, MASKS, FAMILIES, FEATURE_COLUMNS)
import scripts.run_transition_rules as rules_run
from scripts.run_transition_rules import evaluate
from beaconxai.contrastive import make_components
from beaconxai.transfer_candidate_policy import candidate_feature_matrix


def test_complementary_coverage_and_no_single_person_rule():
    x = np.zeros((8, 175), dtype=bool)
    x[:4, 1:3] = True
    x[4:7, 4] = True
    x[7, 5] = True
    g = np.arange(8) % 2
    rules = cover(x, g)
    assert [r.index for r in rules] == [1, 4]
    pairs = fit_rules(["0>1"]*4 + ["1>0"]*4, x, g)
    assert pairs["1>0"][0].index == 4
    assert panel(range(175), rules) == [1, 4, 0, 2, 3, 5, 6, 7]
    assert not cover(x, np.zeros(8))


def test_grouped_selection_and_guard():
    g = np.arange(5)
    y = {k: np.zeros(5) for k in FAMILIES}
    assert one_se(y, g)["width"] == 0
    y["position"] = np.ones(5)
    y["joint"] = np.ones(5)
    assert one_se(y, g)["width"] == 13
    assert not guard(y["joint"], y["position"], g)["enable"]
    assert guard(y["joint"], y["signal"], g)["enable"]
    with pytest.raises(ValueError):
        one_se(y, g * 0)
    assert paired_people(y["joint"], y["signal"], g)["p"] == 2/32


def test_no_circular_wrap():
    x = np.arange(20).reshape(1, 20, 1)
    assert delay(x).ravel().tolist() == [0, 0] + list(range(18))
    assert len(set(MASKS)) == 175


def test_audit_cannot_change_selection_and_no_donor_abstention():
    x = np.zeros((100, 1))
    groups = make_components(x.shape, 10, "all_channels")
    ledger = {"examples": 0}
    def model(z):
        ledger["examples"] += len(z)
        return np.column_stack((np.ones(len(z)), z.sum(axis=(1, 2))))
    def run(value):
        d = np.ones_like(x)
        rows = [(x, "0>1", [d, d, d * value, d * value], None),
                (x, "0>1", None, None)]
        return evaluate(rows, [list(range(8)), []], groups, model, ledger)
    missed, found = run(0), run(1)
    assert missed["chosen"] == found["chosen"] == [0, -1]
    assert missed["transfer"] == 0 and found["transfer"] == 1
    assert ledger["examples"] == 36 and found["search"] == 16


def test_skipping_unused_columns_preserves_all_family_mask_orders():
    rng = np.random.default_rng(19)
    components = make_components((53, 3), 10, "all_channels")
    full_rows, used_rows = [], []
    for _ in range(4):
        x = rng.normal(size=(53, 3))
        pool = rng.normal(size=(2, 53, 3))
        gains = rng.normal(size=(2, 10))
        base = np.array([0., -.1])
        args = (x, pool, components, gains, base, 1)
        full_rows.append(candidate_feature_matrix(*args, MASKS))
        used_rows.append(candidate_feature_matrix(*args, MASKS,
                                                 columns=FEATURE_COLUMNS))
    full, used = np.stack(full_rows), np.stack(used_rows)
    assert FEATURE_COLUMNS == tuple(i for i in range(25)
                                    if i not in (19, 20, 21, 22))
    np.testing.assert_array_equal(full[..., list(FEATURE_COLUMNS)],
                                  used[..., list(FEATURE_COLUMNS)])
    assert np.all(used[..., [19, 20, 21, 22]] == 0)
    hits = rng.random((4, len(MASKS))) < .25
    models_full = fit_orders(full, hits)
    models_used = fit_orders(used, hits)
    for i in range(4):
        orders_full = ranked(full[i], models_full)
        orders_used = ranked(used[i], models_used)
        assert tuple(orders_full) == tuple(orders_used)
        for key in FAMILIES:
            np.testing.assert_array_equal(orders_full[key], orders_used[key])


def test_replay_records_each_index_and_reconciles_categories(monkeypatch):
    x = np.zeros((10, 1))
    d = np.ones_like(x)
    ids = (10, 11, 12, 13)
    clean = [(x, "0>1", (d, d, d, d), None, ids) for _ in range(5)]
    shifted = [(x, "0>1", (d, d, d, d), None, ids) for _ in range(5)]
    shifted[3] = (x, "2>1", (d, d, d, d), None, ids)
    clean_result = dict(chosen=[0, 1, 2, 3, -1], hit=[1, 1, 1, 1, 0], transfer=4)
    fresh = dict(chosen=[5, 6, -1, 7, -1], hit=[1, 1, 0, 1, 0], transfer=3)
    seen = {}

    def fake_check(rows, jobs, groups, model):
        seen["jobs"] = list(jobs)
        seen["rows"] = rows
        return np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)

    monkeypatch.setattr(rules_run, "check", fake_check)
    out = rules_run.replay(clean, shifted, clean_result, fresh, None, None)
    assert out["stable_pair"] == 4
    assert out["replayable"] == 3 and out["retained"] == 1
    assert out["recovered_fresh"] == 1 and out["lost"] == 1
    assert out["pair_changed"] == 1 and out["reconciled"]
    assert out["retained"] + out["recovered_fresh"] + out["lost"] == 3
    assert out["cost"] == 12 and len(seen["jobs"]) == 12
    assert sorted({i for i, _, _ in seen["jobs"]}) == [0, 1, 2]
    outcomes = [r["outcome"] for r in out["records"]]
    assert outcomes == ["retained", "recovered_fresh", "lost",
                        "pair_changed", "not_clean_transfer"]
    changed = out["records"][3]
    assert changed["original_pair"] == "0>1" and changed["new_pair"] == "2>1"
    assert changed["replay_success"] is None and changed["fresh_success"] is True
    assert changed["donors"] == list(ids) and changed["mask_bins"] == [3]
    assert out["records"][1]["replay_success"] is False
    assert out["records"][1]["fresh_mask"] == 6
    assert out["records"][2]["fresh_mask"] is None
    assert out["records"][4]["replay_success"] is None
