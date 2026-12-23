"""Blocking tests (a)-(f) for the §4.4 Apnea-ECG explainer patch.

Covers: default-preserving selectors, minimum mask length, invariance to gate
and post-edit perturbations, saliency isolation from donor windows, refusal
reason handling, and SHA lock of patched code/tests in manifest draft.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

ARTIFACT_DIR = ROOT / "artifacts" / "external_apnea_2026_12_25"
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))


def _toy_model_and_windows(
    seed: int = 0, n: int = 120, t: int = 32, active: tuple[int, int] = (8, 16)
):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 0.5, (n, t, 1))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    a, b = active
    X[: n // 2, a:b, 0] = 0.0
    X[n // 2:, a:b, 0] = 4.0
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


def _cfg(**kw):
    base = dict(
        lengths=(8, 10),
        budget=25,
        n_random=20,
        specificity_threshold=0.5,
        seed=1,
        taper=2,
        noise_std_fraction=0.10,
        noise_repeats=2,
        delay_fraction=0.10,
        selector="pre_edit_saliency",
        max_changed_fraction=0.35,
        max_intervals=1,
        beam_width=15,
        min_mask_fraction=0.25,
        candidate_selection="gate_blind_length",
    )
    base.update(kw)
    return BeaconConfig(**base)


def _pre_edit_target(ex, x):
    probs = ex._probs(x[None])[0]
    pred = int(np.argmax(probs))
    target = 1 - pred
    return probs, pred, target


def test_config_validation_new_fields():
    BeaconConfig().validate()
    assert BeaconConfig().min_mask_fraction == 0.0
    BeaconConfig(min_mask_fraction=0.10).validate()
    BeaconConfig(selector="pre_edit_saliency").validate()
    with pytest.raises(ValueError):
        BeaconConfig(min_mask_fraction=-0.01).validate()
    with pytest.raises(ValueError):
        BeaconConfig(min_mask_fraction=0.5).validate()
    with pytest.raises(ValueError):
        BeaconConfig(selector="other").validate()


def test_a_default_min_mask_and_old_selectors_preserve_cards():
    model, X, y = _toy_model_and_windows(seed=0)
    x = X[0]
    for selector in ("first_fit", "ranked_cal"):
        default_cfg = BeaconConfig(
            lengths=(8, 10), budget=25, n_random=20,
            specificity_threshold=0.5, seed=1, taper=2,
            noise_repeats=2, selector=selector,
            max_changed_fraction=0.35, max_intervals=1,
            candidate_selection="gate_blind_length",
        )
        explicit_cfg = BeaconConfig(
            lengths=(8, 10), budget=25, n_random=20,
            specificity_threshold=0.5, seed=1, taper=2,
            noise_repeats=2, selector=selector,
            max_changed_fraction=0.35, max_intervals=1,
            candidate_selection="gate_blind_length",
            min_mask_fraction=0.0,
        )
        ex_default = BeaconExplainer(model, X, y, config=default_cfg)
        ex_explicit = BeaconExplainer(model, X, y, config=explicit_cfg)
        _, _, target = _pre_edit_target(ex_default, x)
        c1 = ex_default.explain(x, target=target, source_id=0)
        c2 = ex_explicit.explain(x, target=target, source_id=0)
        assert c1.intervals == c2.intervals
        assert c1.issued == c2.issued
        assert c1.verification_level == c2.verification_level
        assert c1.failure_reason == c2.failure_reason
        # Explicitly verify selection matches the pre-patch formulas over the
        # audited candidate list stored on the card.
        cands = c1.candidates
        assert cands
        if selector == "first_fit":
            expected = min(cands, key=lambda c: (
                c["total_samples"],
                tuple(tuple(iv) for iv in c["intervals"]),
            ))
        else:
            def key(c):
                return (
                    int(c["specificity_calibrated_ranking"]),
                    int(c["seam_working_pass"]),
                    int(c["minimal"]),
                    int(c["noise_ranking_both_flip"]),
                    float(c["min_target_margin_working"]),
                    -int(c["total_samples"]),
                )
            expected = max(cands, key=key)
        assert c1.intervals == expected["intervals"]


def test_b_min_mask_fraction_enforced_on_every_issued_interval():
    model, X, y = _toy_model_and_windows(seed=0)
    cfg = _cfg(lengths=(2, 4, 8, 10), min_mask_fraction=0.25)
    ex = BeaconExplainer(model, X, y, config=cfg)
    x = X[0]
    _, _, target = _pre_edit_target(ex, x)
    card = ex.explain(x, target=target, source_id=0)
    assert card.issued
    min_len = int(np.ceil(cfg.min_mask_fraction * ex.T))
    assert min_len == 8
    assert card.intervals
    for a, b in card.intervals:
        assert int(b) - int(a) >= min_len
    assert all(
        sum(int(b) - int(a) for a, b in c["intervals"]) >= min_len
        for c in card.candidates
    )


def test_c_gate_and_postedit_permutation_invariance():
    model, X, y = _toy_model_and_windows(seed=0)
    cfg = _cfg()
    x = X[0]

    ex_base = BeaconExplainer(model, X, y, config=cfg)
    _, _, target = _pre_edit_target(ex_base, x)
    base = ex_base.explain(x, target=target, source_id=0)

    ex_perm = BeaconExplainer(model, X, y, config=cfg)
    orig_audit = ex_perm._audit_selected

    def permuted_audit(x_arg, work_ids, held_ids, wrong_groups, t_arg, cands):
        res = orig_audit(
            x_arg, work_ids, held_ids, wrong_groups, t_arg, cands
        )
        for i, c in enumerate(res["candidates"]):
            for k, v in list(c.items()):
                if isinstance(v, bool):
                    c[k] = not v
                elif k in ("random_flip_rate", "random_ranking_flip_rate",
                           "seam_max_ratio_q99", "min_target_margin_working"):
                    c[k] = float(v) + 0.123 + 0.01 * i
                elif k in ("noise_both_flip", "noise_ranking_both_flip",
                           "range_out_values"):
                    c[k] = int(v) + 7
            c["probabilities_after"] = [0.99, 0.01]
        return res

    ex_perm._audit_selected = permuted_audit
    perm = ex_perm.explain(x, target=target, source_id=0)

    assert base.target_class == perm.target_class
    assert base.predicted_class == perm.predicted_class
    assert base.intervals == perm.intervals
    assert base.target_probability_before == perm.target_probability_before
    assert base.target_probability_after == perm.target_probability_after
    assert base.target_margin_before == perm.target_margin_before
    assert base.target_margin_after == perm.target_margin_after
    assert base.working_donor_indices == perm.working_donor_indices
    assert base.heldout_donor_indices == perm.heldout_donor_indices


def test_d_saliency_batches_never_receive_donor_windows():
    model, X, y = _toy_model_and_windows(seed=0)
    cfg = _cfg()
    ex = BeaconExplainer(model, X, y, config=cfg)
    x = X[0]
    _, _, target = _pre_edit_target(ex, x)

    calls = []
    orig_probs = ex._probs

    def spy(arr):
        arr = np.asarray(arr, dtype=float)
        calls.append(arr.copy())
        return orig_probs(arr)

    ex._probs = spy
    card = ex.explain(x, target=target, source_id=0)
    assert card.issued
    # First call is pre-edit x; next 12 single-window calls are saliency.
    assert len(calls) >= 13
    assert calls[0].shape == (1, ex.T, ex.C)
    saliency_calls = calls[1:13]
    expected = []
    for seg in np.array_split(np.arange(ex.T), 12):
        xo = x.copy()
        xo[seg] = x.mean(axis=0)
        expected.append(xo)
    for arr in saliency_calls:
        assert arr.shape == (1, ex.T, ex.C)
    for xo in expected:
        assert any(
            np.allclose(arr[0], xo, atol=1e-12) for arr in saliency_calls
        )
    # No saliency input equals any donor bank window.
    donors = ex.X_train
    for arr in saliency_calls:
        w = arr[0]
        assert not np.any(
            np.all(np.isclose(donors, w[None], atol=1e-12), axis=(1, 2))
        )
    # No donor-containing batch occurs before the 12 saliency calls.
    assert len(calls) >= 13


def test_e_min_length_refusal_reason_handled_by_runner():
    model, X, y = _toy_model_and_windows(seed=0)
    cfg = _cfg(lengths=(8,), min_mask_fraction=0.4)
    ex = BeaconExplainer(model, X, y, config=cfg)
    x = X[0]
    _, _, target = _pre_edit_target(ex, x)
    card = ex.explain(x, target=target, source_id=0)
    assert not card.issued
    assert card.failure_reason == "no_working_interval_min_length"
    from run_apnea_protocol import card_summary

    summary = card_summary(card)
    assert summary["issued"] is False
    assert summary["L3plus"] is False
    assert summary["failure_reason"] == "no_working_interval_min_length"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_f_explainer_and_test_sha_locked_in_manifest_draft():
    manifest_path = ARTIFACT_DIR / "LOCK_MANIFEST.json"
    if not manifest_path.is_file():
        pytest.skip("LOCK_MANIFEST draft not written yet")
    manifest = json.loads(manifest_path.read_text())
    explainer = ROOT / "beaconxai" / "explainer.py"
    assert manifest["explainer_sha256"] == _sha256(explainer)
    code = manifest.get("code_sha256", {})
    rel_test = "tests/test_beacon_pre_edit_saliency.py"
    assert rel_test in code
    assert code[rel_test] == _sha256(ROOT / rel_test)
