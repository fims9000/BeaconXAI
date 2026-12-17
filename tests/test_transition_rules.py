import numpy as np
import pytest

from beaconxai.transition_rules import (
    cover, fit_rules, panel, one_se, guard, paired_people, delay, MASKS, FAMILIES)
from scripts.run_transition_rules import evaluate
from beaconxai.contrastive import make_components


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
