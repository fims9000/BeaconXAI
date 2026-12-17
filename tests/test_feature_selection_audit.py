import numpy as np

from beaconxai.transition_rules import FAMILIES
from scripts.run_feature_selection_audit import (
    block_frequency, fixed_family_nested_cv, selected_blocks,
    selection_records_summary, validation_group_jackknife,
)


def _dev_synthetic():
    groups = np.repeat(np.arange(3), 4)
    dev = {}
    for family in FAMILIES:
        dev[family] = {"hit": [1] * 12}
    dev["signal"]["hit"] = [1, 1, 0, 0] * 3
    dev["position"]["hit"] = [1, 0, 1, 0] * 3
    dev["joint"]["hit"] = [0, 1, 0, 1] * 3
    dev["pair"] = {"hit": [1] * 12}
    return dev, groups


def test_validation_group_jackknife_and_frequency_summary():
    dev, groups = _dev_synthetic()
    records = validation_group_jackknife(dev, groups)
    assert [r["held_group"] for r in records] == [0, 1, 2]
    assert all(len(r["means"]) == len(FAMILIES) for r in records)
    assert all(r["width"] in (0, 8, 13, 21) for r in records)
    full = {"selected": "profile", "width": 0}
    summary = selection_records_summary(records, full, "profile")
    assert sum(summary["family_frequency"].values()) == 3
    assert sum(summary["width_frequency"].values()) == 3
    assert sum(summary["deployed_frequency"].values()) == 3
    assert 0 <= summary["agreement_with_full_family"] <= 1


def test_selected_blocks_and_frequency():
    assert selected_blocks([]) == []
    assert selected_blocks([1, 2]) == ["membership"]
    assert selected_blocks([11, 19]) == ["support", "geometry_summary"]
    folds = [
        {"selected_compact": [1, 11]},
        {"selected_compact": [1, 2, 11]},
        {"selected_compact": [19]},
    ]
    freq = block_frequency(folds)
    assert freq["membership"] == 2
    assert freq["support"] == 2
    assert freq["geometry_summary"] == 1
    assert freq["size"] == 0


def test_fixed_family_cv_is_paired_over_whole_groups():
    rng = np.random.default_rng(4)
    n_windows, n_masks = 6, 175
    feats = rng.normal(size=(n_windows, n_masks, 25))
    hits = (rng.random((n_windows, n_masks)) < .15)
    row_groups = np.repeat(np.repeat(np.arange(3), 2), n_masks)
    out = fixed_family_nested_cv(feats, hits, row_groups)
    assert [f["held_group"] for f in out["folds"]] == [0, 1, 2]
    assert set(out["means"]) == set(FAMILIES)
    assert all(np.isfinite(v) for v in out["means"].values())
    assert out["computation"]["logistic_fits"] == 9
    assert out["computation"]["intercept_only_fits"] == 3
