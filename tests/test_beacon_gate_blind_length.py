"""Audit tests for the gate-blind length candidate-selection patch."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from beaconxai.explainer import BeaconConfig, BeaconExplainer

_GATE_FIELDS = (
    "transport_pass",
    "specificity_calibrated",
    "specificity_calibrated_ranking",
    "minimal",
    "seam_pass",
    "seam_working_pass",
    "noise_stable",
    "delay_pass_unchanged",
    "strong_except_delay",
    "strong_with_delay",
    "wrong_any",
)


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


def test_gate_blind_length_config_validates():
    cfg = BeaconConfig(candidate_selection="gate_blind_length")
    cfg.validate()
    assert cfg.candidate_selection == "gate_blind_length"


def test_gate_blind_length_selection_invariant_to_gate_booleans():
    model, X, y = _toy_model_and_windows()
    cfg = _config()
    x = X[0]
    ex = BeaconExplainer(model, X, y, config=cfg)
    probs = ex._probs(x[None])[0]
    pred = int(np.argmax(probs))
    target = int([c for c in np.argsort(-probs, kind="stable") if c != pred][0])

    # Reconstruct the working-donor flip set with the exact public geometry.
    pool = ex._donor_indices(target, x)
    working_windows = [ex.X_train[i] for i in (pool[:2])]
    max_len = max(2, int(cfg.max_changed_fraction * ex.T))
    masks = [
        ((a, a + int(L)),)
        for L in cfg.lengths
        if 2 <= int(L) <= max_len
        for a in range(0, ex.T - int(L) + 1)
    ]
    p0, _ = ex._eval_masks(x, [working_windows[0]], masks, target)
    first_pass = [m for m, p in zip(masks, p0[:, 0]) if int(p) == target]
    p1, _ = ex._eval_masks(x, [working_windows[1]], first_pass, target)
    working_success = [
        m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
    ]
    assert len(working_success) >= 2
    expected = min(
        working_success,
        key=lambda m: (
            sum(int(b) - int(a) for a, b in m),
            m,
        ),
    )

    base = BeaconExplainer(model, X, y, config=_config())
    base_card = base.explain(x, target=target, source_id=0)

    seen_masks = []
    scrambled_ex = BeaconExplainer(model, X, y, config=_config())
    orig_audit = scrambled_ex._audit_selected

    def scrambled_audit(x_arg, work_ids, held_ids, wrong_groups, t_arg, cands):
        res = orig_audit(
            x_arg, work_ids, held_ids, wrong_groups, t_arg, cands
        )
        seen_masks.append(tuple(
            tuple(tuple(int(v) for v in iv) for iv in c["intervals"])
            for c in res["candidates"]
        ))
        for c in res["candidates"]:
            for k in _GATE_FIELDS:
                if k in c:
                    c[k] = not bool(c[k])
            c["random_flip_rate"] = 0.99
            c["random_ranking_flip_rate"] = 0.99
            c["noise_both_flip"] = 0
        return res

    scrambled_ex._audit_selected = scrambled_audit
    scrambled_card = scrambled_ex.explain(x, target=target, source_id=0)

    expected_list = [
        [int(a), int(b)] for a, b in expected
    ]
    assert base_card.intervals == expected_list
    assert scrambled_card.intervals == expected_list
    assert base_card.target_class == scrambled_card.target_class
    assert base_card.working_donor_indices == scrambled_card.working_donor_indices
    assert seen_masks and seen_masks[0][0] == tuple(
        tuple(int(v) for v in iv) for iv in expected
    )
