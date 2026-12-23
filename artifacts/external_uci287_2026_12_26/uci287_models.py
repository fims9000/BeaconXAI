"""Models for the UCI 287 TRAIN-only preflight (no aeon import).

``FeatureExtraTrees`` mirrors ``scripts/build_counterfactual_card.FeatureExtraTrees``
without the aeon dataset import; ``make_model`` mirrors the pre-registered
``extra_trees_current12`` primary and ``logreg_flat`` descriptive baseline.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.concept_adapters import time_series_window_features

SEED = 20261219


class FeatureExtraTrees:
    """Black-box classifier on raw windows via the existing 36 features."""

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

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "FeatureExtraTrees":
        X = time_series_window_features(windows, n_fft_bands=4)
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        self.n_calls_windows += len(arr)
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "extra_trees_current12":
        return FeatureExtraTrees(300, SEED).fit(X, y)
    raise ValueError(name)
