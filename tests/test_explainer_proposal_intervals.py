"""Blocking tests for the artifact-local CC-CARD proposal wrapper.

``beaconxai/explainer.py`` stays byte-identical to git HEAD; the
proposal-restricted mask pool lives in
``artifacts/external_ptbxl_2026_12_26/proposal_explainer.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from beaconxai.explainer import BeaconConfig, BeaconExplainer

HERE = Path(__file__).resolve().parent.parent
ART = HERE / "artifacts" / "external_ptbxl_2026_12_26"

import importlib.util  # noqa: E402


def _load_local(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, ART / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


cc_card = _load_local("ptbxl_cc_card_under_test", "cc_card.py")  # noqa: E402
ProposalBeaconExplainer = _load_local(  # noqa: E402
    "ptbxl_proposal_explainer_under_test", "proposal_explainer.py"
).ProposalBeaconExplainer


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


def _config():
    return BeaconConfig(
        lengths=(4, 5, 6),
        budget=1,
        n_random=20,
        specificity_threshold=0.2,
        seed=1,
        selector="first_fit",
        candidate_selection="gate_blind_length",
        max_changed_fraction=1.0,
        max_intervals=1,
    )


def _target(ex, x):
    probs = ex._probs(x[None])[0]
    pred = int(np.argmax(probs))
    return int([c for c in np.argsort(-probs, kind="stable") if c != pred][0])


def test_proposal_validation_rejects_bad_intervals():
    model, X, y = _toy_model_and_windows()
    for bad in (None, (), ((5, 5),), ((-1, 3),), ((4, 2),), ((0, 4, 5),)):
        with pytest.raises(ValueError):
            ProposalBeaconExplainer(
                model, X, y, config=_config(), proposal_intervals=bad
            )
    # Out-of-bounds proposal is rejected at explain time, like the patch.
    ex = ProposalBeaconExplainer(
        model, X, y, config=_config(), proposal_intervals=((10, 20),)
    )
    with pytest.raises(ValueError, match="proposal interval outside"):
        ex.explain(X[0], target=_target(ex, X[0]), source_id=0)


def test_bruteforce_mask_set_equality_and_containment(monkeypatch):
    model, X, y = _toy_model_and_windows()
    proposals = ((0, 8), (8, 16))
    cfg = _config()
    ex = ProposalBeaconExplainer(
        model, X, y, config=cfg, proposal_intervals=proposals
    )
    captured = []
    orig = ex._eval_masks

    def spy(x, donors, masks, target):
        captured.append([tuple(m) for m in masks])
        return orig(x, donors, masks, target)

    monkeypatch.setattr(ex, "_eval_masks", spy)
    x = X[0]
    target = _target(ex, x)
    card = ex.explain(x, target=target, source_id=0)

    # (b) brute-force equality with the wrapper's candidate mask set
    expected = sorted({
        ((a, a + int(L)),)
        for (pa, pb) in proposals
        for L in cfg.lengths
        if 2 <= int(L) <= min(int(cfg.max_changed_fraction * ex.T),
                              int(pb) - int(pa))
        for a in range(int(pa), int(pb) - int(L) + 1)
    })
    assert captured, "explain did not evaluate masks"
    assert captured[0] == expected
    # (a) containment of issued intervals in some proposal
    assert card.issued
    for a, b in card.intervals:
        assert any(pa <= int(a) and int(b) <= pb for pa, pb in proposals)
    assert card.config["proposal_intervals"] == [[0, 8], [8, 16]]


def test_full_grid_proposal_matches_default_explainer():
    model, X, y = _toy_model_and_windows()
    x = X[0]
    base = BeaconExplainer(model, X, y, config=_config())
    target = _target(base, x)
    base_card = base.explain(x, target=target, source_id=0)
    alt = ProposalBeaconExplainer(
        model, X, y, config=_config(), proposal_intervals=((0, 16),)
    )
    alt_card = alt.explain(x, target=target, source_id=0)
    assert alt_card.issued == base_card.issued
    assert alt_card.intervals == base_card.intervals
    assert alt_card.verification_level == base_card.verification_level
    assert alt_card.gates == base_card.gates
    assert alt_card.candidates == base_card.candidates


def test_selected_interval_invariant_to_gate_and_heldout_scrambling(
    monkeypatch,
):
    model, X, y = _toy_model_and_windows()
    cfg = _config()
    x = X[0]
    base_ex = ProposalBeaconExplainer(
        model, X, y, config=cfg, proposal_intervals=((0, 8), (8, 16))
    )
    target = _target(base_ex, x)
    base_card = base_ex.explain(x, target=target, source_id=0)
    assert base_card.issued

    gate_fields = (
        "transport_pass", "specificity_calibrated",
        "specificity_calibrated_ranking", "minimal", "seam_pass",
        "seam_working_pass", "noise_stable", "delay_pass_unchanged",
        "strong_except_delay", "strong_with_delay", "wrong_any",
    )
    scr_ex = ProposalBeaconExplainer(
        model, X, y, config=cfg, proposal_intervals=((0, 8), (8, 16))
    )
    orig_audit = scr_ex._audit_selected

    def scrambled_audit(x_arg, work_ids, held_ids, wrong_groups, t_arg, cands):
        # Permute held-out donor labels (reverse order) and scramble gates.
        res = orig_audit(
            x_arg, work_ids, list(reversed(held_ids)), wrong_groups,
            t_arg, cands,
        )
        for c in res["candidates"]:
            for k in gate_fields:
                if k in c:
                    c[k] = not bool(c[k])
            c["random_flip_rate"] = 0.99
            c["random_ranking_flip_rate"] = 0.0
            c["min_target_margin_working"] = -123.0
        return res

    monkeypatch.setattr(scr_ex, "_audit_selected", scrambled_audit)
    scr_card = scr_ex.explain(x, target=target, source_id=0)
    assert scr_card.issued == base_card.issued
    assert scr_card.intervals == base_card.intervals


def test_proposal_independence_from_heldout_rows_and_permutation():
    rng = np.random.default_rng(7)
    fit_x = rng.normal(size=(40, 60, 1))
    fit_y = np.array([0] * 20 + [1] * 20)
    fit_x[fit_y == 1, 10:25, 0] += 2.0
    heldout_x = rng.normal(size=(10, 60, 1))
    heldout_y = np.array([0] * 5 + [1] * 5)
    heldout_x[heldout_y == 1, 30:45, 0] += 3.0

    base = cc_card.compute_proposals(
        fit_x, fit_y, time_len=60, lengths=(10, 20), k=2
    )
    again = cc_card.compute_proposals(
        fit_x, fit_y, time_len=60, lengths=(10, 20), k=2
    )
    assert base == again
    perm = rng.permutation(len(fit_y))
    permuted = cc_card.compute_proposals(
        fit_x[perm], fit_y[perm], time_len=60, lengths=(10, 20), k=2
    )
    assert permuted["proposals"] == base["proposals"]
    for L in base["d_map"]:
        assert np.allclose(
            permuted["d_map"][L], base["d_map"][L], rtol=1e-12, atol=1e-12
        )
    # Held-out rows are not an argument to the proposal function.
    assert len(heldout_x) == 10


def test_default_explainer_reproduces_prepatch_fixture():
    fixture_path = ART / "prepatch_card_fixture.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    model, X, y = _toy_model_and_windows()
    cfg = _config()
    ex = BeaconExplainer(model, X, y, config=cfg)
    x = X[0]
    target = _target(ex, x)
    card = ex.explain(x, target=target, source_id=0).to_dict()
    assert card == fixture
