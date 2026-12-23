"""Model wrappers for UCI 287 T=80 tweak diagnostic (artifact-local only).

No library edits. ``RichFeatureExtraTrees`` mirrors the PTB-XL exploratory
richer-feature ET (current12 = time_series_window_features(n_fft_bands=4)
concatenated with beaconxai.models._anfis_features).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from beaconxai.concept_adapters import time_series_window_features
from beaconxai.models import _anfis_features

SEED = 20261219


class RichFeatureExtraTrees:
    """ExtraTrees on current12 + ANFIS window features (300 trees)."""

    def __init__(self, n_estimators: int = 300, seed: int = SEED,
                 n_jobs: int = -1):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=n_jobs,
        )
        self.n_calls_windows = 0
        self.n_features = None

    @staticmethod
    def _features(windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        a = time_series_window_features(arr, n_fft_bands=4)
        b = _anfis_features(arr)
        if b.ndim == 1:
            b = b[None, :]
        return np.concatenate([a, b], axis=1)

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "RichFeatureExtraTrees":
        X = self._features(windows)
        self.n_features = int(X.shape[1])
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        return np.asarray(
            self.clf.predict_proba(self._features(arr)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]
