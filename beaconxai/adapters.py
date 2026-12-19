"""Model adapters for :class:`beaconxai.BeaconExplainer`.

A window model must expose ``predict_proba([N, T, C])``. These adapters wrap
ordinary scikit-learn estimators that expect flattened windows or a custom
feature function, keeping BEACON model-agnostic.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


class SklearnWindowAdapter:
    """Wrap a scikit-learn classifier for ``[N, T, C]`` windows.

    Parameters
    ----------
    estimator:
        Scikit-learn classifier implementing ``fit`` and ``predict_proba``.
    feature_fn:
        Optional callable mapping windows ``[N, T, C]`` to a 2-D feature
        matrix. Defaults to flattening ``T * C`` samples per window.
    scale:
        If True, standardize extracted features with ``StandardScaler`` fitted
        on the same training windows.
    """

    def __init__(
        self,
        estimator: Any,
        *,
        feature_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        scale: bool = True,
    ):
        self.estimator = estimator
        self.feature_fn = feature_fn
        self.scale = bool(scale)
        self.scaler = None
        self.classes_ = None

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=float)
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3 or not np.isfinite(arr).all():
            raise ValueError("expected finite [N, T, C] windows")
        if self.feature_fn is not None:
            x = np.asarray(self.feature_fn(arr), dtype=float)
        else:
            x = arr.reshape(len(arr), -1)
        if x.ndim != 2 or len(x) != len(arr):
            raise ValueError("feature_fn must return [N, D]")
        return x

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "SklearnWindowAdapter":
        x = self._features(windows)
        if self.scale:
            from sklearn.preprocessing import StandardScaler

            self.scaler = StandardScaler().fit(x)
            x = self.scaler.transform(x)
        self.estimator.fit(x, np.asarray(y))
        self.classes_ = np.asarray(self.estimator.classes_)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("adapter must be fitted before predict_proba")
        x = self._features(windows)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return np.asarray(self.estimator.predict_proba(x), dtype=float)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(windows)
        return self.classes_[np.argmax(probs, axis=1)]


__all__ = ["SklearnWindowAdapter"]
