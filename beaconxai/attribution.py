"""Local interval attribution maps for BEACON explanations.

The attribution map replaces contiguous time segments of a window with a
background window (by default the TRAIN mean window) and measures the drop of
the predicted-class / target-class margin. It is model-agnostic, uses only
``predict_proba``, and complements executable counterfactual cards with a
SHAP/LIME-style local importance vector over time intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from itertools import combinations
from typing import Any, Callable, Sequence

import numpy as np


def segment_edges(time_length: int, n_segments: int) -> np.ndarray:
    """Return ``n_segments + 1`` edges covering ``[0, time_length]``."""
    t = int(time_length)
    k = int(n_segments)
    if t < 2:
        raise ValueError("time_length must be >= 2")
    if k < 1 or k > t:
        raise ValueError("n_segments must be in [1, time_length]")
    edges = np.linspace(0, t, k + 1)
    edges = np.rint(edges).astype(int)
    edges[0] = 0
    edges[-1] = t
    if np.any(np.diff(edges) <= 0):
        # Fall back to integer partition with nonempty consecutive segments.
        base = t // k
        rem = t % k
        edges = np.zeros(k + 1, dtype=int)
        for i in range(k):
            edges[i + 1] = edges[i] + base + (1 if i < rem else 0)
    return edges


def gate_windows(
    window: np.ndarray,
    baseline: np.ndarray,
    gates: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    """Blend segments of ``window`` with ``baseline`` by gates in ``[0, 1]``.

    Parameters
    ----------
    window, baseline:
        Arrays of shape ``[T, C]`` (or broadcastable to it).
    gates:
        Array of shape ``[M, K]`` or ``[K]``. Gate 0 selects baseline, gate 1
        selects the original window, intermediate values linearly interpolate.
    edges:
        Segment edges of length ``K + 1``.
    """
    x = np.asarray(window, dtype=float)
    b = np.asarray(baseline, dtype=float)
    if x.ndim != 2 or b.shape != x.shape:
        raise ValueError("window and baseline must have equal [T, C] shape")
    g = np.asarray(gates, dtype=float)
    if g.ndim == 1:
        g = g[None]
    t, c = x.shape
    if g.ndim != 2 or g.shape[1] != len(edges) - 1:
        raise ValueError("gates must have shape [M, K] matching edges")
    g = np.clip(g, 0.0, 1.0)
    out = np.empty((len(g), t, c), dtype=float)
    for k in range(g.shape[1]):
        a, bb = int(edges[k]), int(edges[k + 1])
        if not (0 <= a < bb <= t):
            raise ValueError("invalid segment edges")
        # [M, 1, 1] gate times [1, bb-a, c] delta.
        delta = x[a:bb] - b[a:bb]
        out[:, a:bb, :] = b[None, a:bb, :] + g[:, k, None, None] * delta[None]
    return out


def class_margin(probs: np.ndarray, target: int) -> np.ndarray:
    """One-vs-rest margin of ``target`` over all other class probabilities."""
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        p = p[None]
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("probs must be [N, n_classes] with n_classes >= 2")
    target = int(target)
    others = np.delete(p, target, axis=1)
    return p[:, target] - np.max(others, axis=1)


@dataclass
class IntervalAttribution:
    """Local segment attribution map produced by BEACON.

    ``signed_scores[k]`` is ``score(original) - score(segment k replaced by
    background)``. Positive values mark segments supporting the target /
    predicted class; larger absolute values mark more influential segments.
    """

    method: str
    predicted_class: int
    predicted_label: Any
    target_class: int
    target_label: Any
    n_segments: int
    segment_edges: list[list[int]]
    signed_scores: list[float]
    absolute_scores: list[float]
    score_before: float
    score_background: float
    background: str
    model_calls: int
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ranking(self) -> list[int]:
        """Segment indices ranked by signed support, descending."""
        return sorted(
            range(self.n_segments),
            key=lambda k: (-self.signed_scores[k], k),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "predicted_class": int(self.predicted_class),
            "predicted_label": self.predicted_label,
            "target_class": int(self.target_class),
            "target_label": self.target_label,
            "n_segments": int(self.n_segments),
            "segment_edges": self.segment_edges,
            "signed_scores": [float(v) for v in self.signed_scores],
            "absolute_scores": [float(v) for v in self.absolute_scores],
            "score_before": float(self.score_before),
            "score_background": float(self.score_background),
            "background": self.background,
            "model_calls": int(self.model_calls),
            "details": self.details,
        }

    def to_json(self, *, indent: int = 2) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def segment_occlusion_attribution(
    probs_fn: Callable[[np.ndarray], np.ndarray],
    X_background: np.ndarray,
    window: np.ndarray,
    *,
    classes: Sequence[Any],
    predicted_class: int | None = None,
    target_class: int | None = None,
    n_segments: int = 12,
    background: str = "mean",
    background_window: np.ndarray | None = None,
    base_window: np.ndarray | None = None,
) -> IntervalAttribution:
    """Compute segment-occlusion attributions in one batched model call.

    Parameters
    ----------
    probs_fn:
        Callable mapping ``[N, T, C]`` windows to ``[N, n_classes]``
        probabilities.
    X_background:
        TRAIN windows used to build the background window.
    window:
        Query window ``[T, C]``.
    classes:
        Class labels in probability-column order.
    predicted_class:
        Predicted class index. If omitted, computed from the query window.
    target_class:
        Class index whose margin is attributed. Defaults to the predicted
        class (SHAP/LIME-style attribution of the prediction).
    n_segments:
        Number of contiguous time segments.
    background:
        ``"mean"`` or ``"median"`` background over ``X_background`` unless an
        explicit ``background_window`` is supplied.
    base_window:
        Optional precomputed probability vector for ``window`` to avoid one
        extra model evaluation when the caller already has it.
    """
    x = np.asarray(window, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("window must be finite [T, C]")
    t, c = x.shape
    bg_train = np.asarray(X_background, dtype=float)
    if background_window is not None:
        bg = np.asarray(background_window, dtype=float)
        if bg.shape != (t, c) or not np.isfinite(bg).all():
            raise ValueError("background_window must be finite [T, C]")
        bg_name = "custom"
    else:
        if bg_train.ndim != 3 or bg_train.shape[1:] != (t, c):
            raise ValueError("X_background must be [N, T, C]")
        if background == "mean":
            bg = np.mean(bg_train, axis=0)
            bg_name = "train_mean"
        elif background == "median":
            bg = np.median(bg_train, axis=0)
            bg_name = "train_median"
        else:
            raise ValueError("background must be 'mean' or 'median'")
    edges = segment_edges(t, n_segments)
    k = len(edges) - 1
    masks = np.ones((k, k), dtype=float)
    for i in range(k):
        masks[i, i] = 0.0
    if base_window is None:
        gates = np.vstack([np.ones((1, k)), np.zeros((1, k)), masks])
        windows = gate_windows(x, bg, gates, edges)
        probs = np.asarray(probs_fn(windows), dtype=float)
        p_orig = probs[0:1]
        p_occluded = probs[2:]
        calls = int(len(windows))
    else:
        p_orig = np.asarray(base_window, dtype=float).reshape(1, -1)
        gates = np.vstack([np.zeros((1, k)), masks])
        windows = gate_windows(x, bg, gates, edges)
        probs = np.asarray(probs_fn(windows), dtype=float)
        p_occluded = probs[1:]
        calls = int(len(windows))
    if p_orig.shape[1] != len(classes):
        raise ValueError("probability columns do not match classes")
    pred = int(np.argmax(p_orig[0])) if predicted_class is None else int(predicted_class)
    target = pred if target_class is None else int(target_class)
    if target < 0 or target >= len(classes):
        raise ValueError("target_class index out of range")
    scores_all = class_margin(
        np.vstack([p_orig, p_occluded]), target
    )
    score_before = float(scores_all[0])
    # p_occluded does not include baseline unless it was among the gates.
    if base_window is None:
        # Baseline is at index 1 of the original stacked probs.
        score_bg = float(class_margin(probs[1], target)[0])
    else:
        # Compute baseline margin requires its probabilities; callers using
        # base_window typically do not need baseline but we evaluate it to
        # keep the attribution definition complete.
        p_bg = np.asarray(probs_fn(gate_windows(x, bg, np.zeros((1, k)), edges)), dtype=float)[0]
        calls += 1
        score_bg = float(class_margin(p_bg, target)[0])
    drops = score_before - scores_all[1:]
    return IntervalAttribution(
        method="beacon_segment_occlusion",
        predicted_class=pred,
        predicted_label=classes[pred],
        target_class=target,
        target_label=classes[target],
        n_segments=k,
        segment_edges=[
            [int(edges[i]), int(edges[i + 1])] for i in range(k)
        ],
        signed_scores=[float(v) for v in drops],
        absolute_scores=[float(abs(v)) for v in drops],
        score_before=score_before,
        score_background=score_bg,
        background=bg_name,
        model_calls=calls,
        details={"mode": "single_segment_occlusion"},
    )


def _background_window(
    X_background: np.ndarray,
    window: np.ndarray,
    background: str,
    background_window: np.ndarray | None,
) -> tuple[np.ndarray, str]:
    x = np.asarray(window, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("window must be finite [T, C]")
    t, c = x.shape
    if background_window is not None:
        bg = np.asarray(background_window, dtype=float)
        if bg.shape != (t, c) or not np.isfinite(bg).all():
            raise ValueError("background_window must be finite [T, C]")
        return bg, "custom"
    bg_train = np.asarray(X_background, dtype=float)
    if bg_train.ndim != 3 or bg_train.shape[1:] != (t, c):
        raise ValueError("X_background must be [N, T, C]")
    if not np.isfinite(bg_train).all():
        raise ValueError("X_background must be finite")
    if background == "mean":
        return np.mean(bg_train, axis=0), "train_mean"
    if background == "median":
        return np.median(bg_train, axis=0), "train_median"
    raise ValueError("background must be 'mean' or 'median'")


def _allocate_coalitions(K: int, n_interior: int) -> dict[int, int]:
    """Allocate coalition samples over subset sizes by kernel weight."""
    if K < 2:
        raise ValueError("K must be >= 2")
    sizes = list(range(1, K))
    totalw = {s: (K - 1) / (s * (K - s)) for s in sizes}
    wsum = sum(totalw.values())
    alloc = {s: 0 for s in sizes}
    for _ in range(int(n_interior)):
        candidates = [s for s in sizes if alloc[s] < comb(K, s)]
        if not candidates:
            break
        best = max(
            candidates,
            key=lambda s: (
                n_interior * totalw[s] / wsum - alloc[s],
                totalw[s],
                -s,
            ),
        )
        alloc[best] += 1
    return alloc


def segment_shapley_attribution(
    probs_fn: Callable[[np.ndarray], np.ndarray],
    X_background: np.ndarray,
    window: np.ndarray,
    *,
    classes: Sequence[Any],
    predicted_class: int | None = None,
    target_class: int | None = None,
    n_segments: int = 12,
    budget: int = 512,
    seed: int = 0,
    background: str = "mean",
    background_window: np.ndarray | None = None,
) -> IntervalAttribution:
    """Coalition-replacement Shapley interval attribution within a budget.

    For ``K = n_segments`` binary gates (1 = original segment, 0 = background
    segment), this estimates Shapley values of the target-class margin via
    weighted least squares on a stratified sample of coalitions. The budget is
    the total number of model input windows evaluated, including the empty and
    full endpoints. Coalition sizes receive samples in proportion to their
    total Shapley kernel weight; each size is sampled uniformly and weighted
    by ``total_weight_size / n_sampled_size`` so the regression targets the
    full Shapley weighted objective. The efficiency constraint
    ``sum(phi) = f(original) - f(background)`` is enforced exactly.
    """
    if n_segments < 2:
        raise ValueError("n_segments must be >= 2")
    budget = int(budget)
    if budget < 4:
        raise ValueError("budget must be >= 4")
    x = np.asarray(window, dtype=float)
    bg, bg_name = _background_window(
        X_background, x, background, background_window
    )
    t = x.shape[0]
    edges = segment_edges(t, n_segments)
    K = n_segments
    n_interior = budget - 2
    alloc = _allocate_coalitions(K, n_interior)
    totalw = {s: (K - 1) / (s * (K - s)) for s in range(1, K)}
    rng = np.random.default_rng(int(seed))
    interiors: list[np.ndarray] = []
    sizes_used: list[int] = []
    for s in range(1, K):
        n = alloc[s]
        if n <= 0:
            continue
        if n >= comb(K, s):
            for idx in combinations(range(K), s):
                z = np.zeros(K, dtype=float)
                z[list(idx)] = 1.0
                interiors.append(z)
                sizes_used.append(s)
        else:
            seen: set[tuple[int, ...]] = set()
            while len(seen) < n:
                idx = tuple(sorted(rng.choice(K, size=s, replace=False).tolist()))
                seen.add(idx)
            for idx in sorted(seen):
                z = np.zeros(K, dtype=float)
                z[list(idx)] = 1.0
                interiors.append(z)
                sizes_used.append(s)
    endpoints = np.vstack([np.zeros((1, K)), np.ones((1, K))])
    gates = np.vstack([endpoints, np.asarray(interiors, dtype=float)])
    windows = gate_windows(x, bg, gates, edges)
    probs = np.asarray(probs_fn(windows), dtype=float)
    if probs.shape[1] != len(classes):
        raise ValueError("probability columns do not match classes")
    p_orig = probs[1]
    p_bg = probs[0]
    pred = int(np.argmax(p_orig)) if predicted_class is None else int(predicted_class)
    target = pred if target_class is None else int(target_class)
    if target < 0 or target >= len(classes):
        raise ValueError("target_class index out of range")
    scores = class_margin(probs, target)
    f_bg = float(scores[0])
    f_orig = float(scores[1])
    yi = scores[2:]
    if interiors:
        Z = np.asarray(interiors, dtype=float)
        weights = np.asarray(
            [totalw[s] / alloc[s] for s in sizes_used], dtype=float
        )
        X = np.column_stack([np.ones(len(Z)), Z])
        A = X.T @ (weights[:, None] * X)
        b = X.T @ (weights * yi)
        k = K + 1
        cvec = np.zeros(k)
        cvec[1:] = 1.0
        delta = f_orig - f_bg
        M = np.zeros((k + 1, k + 1))
        M[:k, :k] = 2.0 * A
        M[:k, k] = cvec
        M[k, :k] = cvec
        rhs = np.zeros(k + 1)
        rhs[:k] = 2.0 * b
        rhs[k] = delta
        try:
            sol = np.linalg.solve(M, rhs)
            phi = sol[1:k]
        except np.linalg.LinAlgError:
            # Ridge-stabilized KKT fallback.
            M[:k, :k] += 1e-8 * np.eye(k)
            sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
            phi = sol[1:k]
        # Enforce exact efficiency after numerical solve.
        residual = delta - float(np.sum(phi))
        phi = phi + residual / K
    else:
        phi = np.full(K, (f_orig - f_bg) / K, dtype=float)
    return IntervalAttribution(
        method="beacon_interval_shapley",
        predicted_class=pred,
        predicted_label=classes[pred],
        target_class=target,
        target_label=classes[target],
        n_segments=K,
        segment_edges=[
            [int(edges[i]), int(edges[i + 1])] for i in range(K)
        ],
        signed_scores=[float(v) for v in phi],
        absolute_scores=[float(abs(v)) for v in phi],
        score_before=f_orig,
        score_background=f_bg,
        background=bg_name,
        model_calls=int(len(windows)),
        details={
            "mode": "stratified_weighted_shapley_regression",
            "budget": budget,
            "n_interior_coalitions": int(len(interiors)),
            "size_allocation": {
                str(s): int(alloc[s]) for s in sorted(alloc)
            },
            "seed": int(seed),
        },
    )


__all__ = [
    "IntervalAttribution",
    "class_margin",
    "gate_windows",
    "segment_edges",
    "segment_occlusion_attribution",
    "segment_shapley_attribution",
]
