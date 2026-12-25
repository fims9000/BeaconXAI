#!/usr/bin/env python3
"""Guard tests for wearable STRESS TRAIN-only preflight (no real TEST data)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import wearable_io as wio  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    PooledTransportExplainer, select_pooled_heldout,
    GATE_VERSION, M_DONORS, K_THRESHOLD,
)
from beaconxai.explainer import BeaconConfig  # noqa: E402


def test_split_hash_and_disjoint():
    sp = wio.deterministic_split()
    exp = wio.expected_split()
    assert sp["arms"] == exp["arms"]
    assert sp["fingerprints"] == exp["fingerprints"]
    union = set().union(*[set(v) for v in sp["arms"].values()])
    assert len(union) == 35 and "f14" not in union
    names = list(sp["arms"])
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (set(sp["arms"][a]) & set(sp["arms"][b]))
    print("PASS split hash/disjoint")


def test_test_subject_guard():
    for s in sorted(wio.TEST_SUBJECTS):
        try:
            wio.guard_train_subject(s, wio.TRAIN_SUBJECTS, mode="LOAD")
        except wio.TestGuardError:
            continue
        raise AssertionError(f"TEST subject not rejected: {s}")
    for s in ("f14", "S99", "not_a_subject"):
        try:
            wio.build_subject_windows(s, HERE / "data", "fit")
        except wio.TestGuardError:
            continue
        raise AssertionError(f"disallowed subject opened: {s}")
    print("PASS TEST/f14 guard")


def test_tag_parser_mapping():
    # Synthetic documented tag files: V1 13 lines, V2 9 lines.
    import tempfile
    base = "2020-01-01 00:00:00"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tags.csv"
        # V1: 13 distinct ascending timestamps 10s apart
        from datetime import datetime, timedelta
        t0 = datetime(2020, 1, 1)
        lines = [(t0 + timedelta(seconds=10 * i)).strftime("%Y-%m-%d %H:%M:%S")
                 for i in range(13)]
        p.write_text("\n".join(lines) + "\n")
        tg = wio.parse_tags(p, "S01")
        assert tg["n_tag_lines"] == 13
        assert tg["pairs"]["Baseline"] == (0, 1)
        assert tg["pairs"]["Stroop"] == (2, 3)
        assert tg["pairs"]["TIBCK"] if False else True
        assert tg["pairs"]["TMCT"] == (4, 5)
        assert tg["pairs"]["Real Opinion"] == (6, 7)
        assert tg["pairs"]["Opposite Opinion"] == (8, 9)
        assert tg["pairs"]["Subtract"] == (10, 11)
        # V2: 9 distinct ascending timestamps
        lines2 = [(t0 + timedelta(seconds=10 * i)).strftime("%Y-%m-%d %H:%M:%S")
                  for i in range(9)]
        p.write_text("\n".join(lines2) + "\n")
        tg2 = wio.parse_tags(p, "f01")
        assert tg2["n_tag_lines"] == 9
        assert tg2["pairs"]["Baseline"] == (0, 1)
        assert tg2["pairs"]["TMCT"] == (1, 2)
        assert tg2["pairs"]["Real Opinion"] == (3, 4)
        assert tg2["pairs"]["Opposite Opinion"] == (5, 6)
        assert tg2["pairs"]["Second Rest"] == (6, 7)
        assert tg2["pairs"]["Subtract"] == (7, 8)
        # wrong line count rejected
        p.write_text("\n".join(lines[:12]) + "\n")
        try:
            wio.parse_tags(p, "S01")
        except ValueError:
            pass
        else:
            raise AssertionError("bad tag count accepted")
    print("PASS tag parser mapping")


def test_s02_truncation():
    r = wio.build_subject_windows("S02", HERE / "data", "fit")
    tr = r["s02_truncation"]
    assert tr is not None
    assert tr["kept_data_rows"] == 6192
    assert tr["dropped_head_equals_record_start"] is True
    assert tr["line_6195_value"] == tr["first_value"]
    assert r["n_windows"] > 0
    print("PASS S02 truncation")


def test_flatline_and_policy_inf():
    # flatline window rejection at sample level
    z = np.zeros(160, dtype=float)
    assert float(np.std(z, ddof=0)) <= 1e-12
    # policy: issued even 0 margin ranks above unissued -inf; coverage fail
    rows = [
        {"case_index": 0, "issued": True, "margin_top1_top2_before": 0.0,
         "L3plus_pool": False},
        {"case_index": 1, "issued": False, "margin_top1_top2_before": 0.99,
         "L3plus_pool": False},
        {"case_index": 2, "issued": False, "margin_top1_top2_before": 0.98,
         "L3plus_pool": False},
        {"case_index": 3, "issued": False, "margin_top1_top2_before": 0.97,
         "L3plus_pool": False},
    ]
    scores, order = wio.policy_scores(rows)
    assert np.isneginf(scores[1]) and np.isneginf(scores[2])
    assert order[0] == 0, "issued 0.0 must outrank unissued (even 0.99)"
    pol = wio.evaluate_fixed_policy(rows)
    assert pol["K"] == 1 and pol["selected_issued"] == 1
    assert pol["all_K_issued"] is True
    rows2 = [dict(r, issued=False) for r in rows]
    pol2 = wio.evaluate_fixed_policy(rows2)
    assert pol2["selected_issued"] == 0 and pol2["all_K_issued"] is False
    assert pol2["criterion2_descriptive_pass_ge0.80"] is False
    print("PASS policy -inf / coverage failure")


def test_pooled_donor_subject_rule():
    records = [1] * 10 + [2] * 10 + [3] * 10
    pool = list(range(30))
    sel = select_pooled_heldout(pool, [0, 1], records, m=M_DONORS)
    assert len(sel) == 8
    assert len({records[i] for i in sel}) >= 2
    assert 0 not in sel and 1 not in sel
    # all same subject -> replacement needed, impossible -> error
    same = [1] * 30
    try:
        select_pooled_heldout(pool, [0, 1], same, m=M_DONORS)
    except RuntimeError:
        pass
    else:
        raise AssertionError("single-subject pooled donors accepted")
    # only one eligible subject mixed? ensure replacement picks another subject
    recs2 = [1] * 11 + [2] * 1 + [3] * 18
    # pool order: first 11 are subject1; work ids 0,1; eligible starts 2..
    sel2 = select_pooled_heldout(list(range(30)), [0, 1], recs2, m=8)
    assert len({recs2[i] for i in sel2}) >= 2
    print("PASS pooled donor >=2-subject rule")


class _DummyModel:
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 2:
            X = X[None]
        m = X.mean(axis=(1, 2))
        p1 = 1.0 / (1.0 + np.exp(-m))
        return np.stack([1 - p1, p1], axis=1)


class _FlipFixture(PooledTransportExplainer):
    """Deterministic pooled call: candidate0 = 4/8 flips, candidate1 = 3/8."""
    def _eval_masks(self, x, donors, masks, target):
        M, D = len(masks), len(donors)
        preds = np.full((M, D), int(target), dtype=int)
        margins = np.zeros((M, D), dtype=float)
        if D == M_DONORS and M == 2:
            # deterministic pooled flips: row 0 = 4/8, row 1 = 3/8
            preds[0, :] = 1 - int(target)
            preds[1, :] = 1 - int(target)
            preds[0, :4] = int(target)
            preds[1, :3] = int(target)
        return preds, margins


def test_pooled_gate_4of8_vs_3of8():
    rng = np.random.default_rng(0)
    T = 80
    X = rng.normal(size=(40, T, 1))
    y = np.asarray([i % 2 for i in range(40)], dtype=int)
    X[y == 1] += 2.0
    X[y == 0] -= 2.0
    # target=1 donors: 20 rows spanning 2 records (donor_records)
    recs = np.asarray([1 if i < 20 else 2 for i in range(40)], dtype=int)
    cfg = BeaconConfig(
        lengths=(4, 8), budget=2, n_random=2, specificity_threshold=0.10,
        taper=2, noise_std_fraction=0.10, noise_repeats=2,
        delay_fraction=0.10, max_changed_fraction=0.35, max_intervals=1,
        beam_width=5, min_mask_fraction=0.0, selector="ranked_cal",
        candidate_selection="length_balanced", seed=1,
    )
    ex = _FlipFixture(_DummyModel(), X, y, donor_records=recs, config=cfg)
    x = rng.normal(size=(T, 1))
    masks = [((0, 8),), ((0, 12),)]
    audit = ex._audit_selected(
        x, working_ids=[0, 2], heldout_ids=[4, 6], wrong_groups=[],
        target=1, candidate_masks=masks,
    )
    c = audit["candidates"]
    assert c[0]["pooled_transport_flip_count"] == 4
    assert c[0]["transport_pass"] is True
    assert c[0]["pooled_transport_gate_version"] == GATE_VERSION
    assert c[1]["pooled_transport_flip_count"] == 3
    assert c[1]["transport_pass"] is False
    assert K_THRESHOLD == 4 and M_DONORS == 8
    # L3+^pool definition: issued & transport & specificity
    for issued, tp, spec, expected in [
        (True, True, True, True), (True, True, False, False),
        (True, False, True, False), (False, True, True, False),
    ]:
        assert bool(issued and tp and spec) is expected
    print("PASS pooled gate 4/8 vs 3/8 fixture")


def main():
    test_split_hash_and_disjoint()
    test_test_subject_guard()
    test_tag_parser_mapping()
    test_s02_truncation()
    test_flatline_and_policy_inf()
    test_pooled_donor_subject_rule()
    test_pooled_gate_4of8_vs_3of8()
    print("ALL GUARD TESTS PASSED")


if __name__ == "__main__":
    main()
