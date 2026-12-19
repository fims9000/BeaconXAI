"""Deterministic replay of serialized BEACON explanation cards."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .explainer import BeaconConfig, BeaconExplainer, ExplanationCard


def _load_card(card: Any) -> dict[str, Any]:
    if isinstance(card, ExplanationCard):
        return card.to_dict()
    if isinstance(card, dict):
        return dict(card)
    if isinstance(card, Path):
        return json.loads(card.read_text())
    if isinstance(card, str):
        s = card.strip()
        if s.startswith("{"):
            return json.loads(s)
        return json.loads(Path(card).read_text())
    raise TypeError("card must be ExplanationCard, dict, JSON string or path")


def _config_from_card(payload: dict[str, Any]) -> BeaconConfig:
    cfg = dict(payload.get("config", {}))
    if "lengths" in cfg:
        cfg["lengths"] = tuple(int(v) for v in cfg["lengths"])
    # Cards saved before candidate_selection existed used margin_top auditing.
    cfg.setdefault("candidate_selection", "margin_top")
    return BeaconConfig(**cfg)


def _close(a: Any, b: Any, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(
        b, (int, float, np.integer, np.floating)
    ):
        return abs(float(a) - float(b)) <= tol
    return a == b


def replay_card(
    card: Any,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    window: np.ndarray,
    *,
    config: BeaconConfig | None = None,
    classes: Any = None,
) -> dict[str, Any]:
    """Re-run BEACON for the card's target/config and verify reproducibility.

    Returns ``{"ok": bool, "checks": {field: {...}}, "replayed": card_dict}``.
    The same model, donor/training arrays (same order) and window must be
    supplied. Model calls and elapsed time are not part of equality checks.
    """
    expected = _load_card(card)
    cfg = config or _config_from_card(expected)
    explainer = BeaconExplainer(
        model, X_train, y_train, classes=classes, config=cfg
    )
    target = int(expected["target_class"])
    source_id = expected.get("source_id")
    actual_card = explainer.explain(
        window, target=target, source_id=source_id
    )
    actual = actual_card.to_dict()
    exact_fields = [
        "predicted_class", "target_class", "predicted_label", "target_label",
        "issued", "intervals", "working_donor_indices",
        "heldout_donor_indices", "verification_level",
        "strong_except_delay", "strong_with_delay", "failure_reason",
        "gates", "selector", "source_id",
    ]
    float_fields = [
        "probabilities_before", "probabilities_after",
        "target_probability_before", "target_probability_after",
        "target_margin_before", "target_margin_after", "working_confidence",
    ]
    checks: dict[str, Any] = {}
    ok = True
    for field in exact_fields:
        same = _close(expected.get(field), actual.get(field))
        checks[field] = {
            "ok": bool(same),
            "expected": expected.get(field),
            "actual": actual.get(field),
        }
        ok = ok and same
    for field in float_fields:
        same = _close(expected.get(field), actual.get(field), tol=1e-9)
        checks[field] = {"ok": bool(same)}
        ok = ok and same
    # Compare config fields except that replay may have been given an explicit
    # config; report mismatch only if intervals/outcome differ is still enough,
    # but include config check for transparency.
    cfg_same = _close(expected.get("config"), actual.get("config"))
    checks["config"] = {"ok": bool(cfg_same)}
    ok = ok and cfg_same
    return {
        "ok": bool(ok),
        "checks": checks,
        "mismatches": [k for k, v in checks.items() if not v["ok"]],
        "replayed": actual,
    }


__all__ = ["replay_card"]
