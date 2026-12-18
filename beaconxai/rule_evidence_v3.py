"""Exploratory BEACON-R v3: local features and hybrid additive rule model.

The v2 exploratory study showed that Catch24 features help logistic baselines
but that binary rule indicators still lag behind.  This module adds:

* explicit local/cross-channel window features (equal-time segments, slopes,
  segment correlations, and cross-channel lag correlations for moderate
  channel counts);
* a hybrid additive architecture combining standardized base features and
  explicit threshold-rule indicators in one regularized logistic readout::

      g_c(x) = b_c + sum_j beta_{c,j} z_j(x) + sum_r w_{r,c} I_r(x),

which keeps exact additive explanations while giving the model continuous
feature magnitudes in addition to binary rule firing.

Development-only exploratory code; no dataset-specific logic or TEST access.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression

from beaconxai.rule_evidence import _rule_mask
from beaconxai.rule_evidence_v2 import EnsembleRuleArchitecture


def _safe_standardize_columns(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    safe = np.where(sd > eps, sd, 1.0)
    return np.where(sd > eps, (arr - mu) / safe, 0.0)


def _corr_matrix(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        c = x.shape[1] if x.ndim == 2 else 0
        return np.zeros((c, c), dtype=np.float64)
    z = _safe_standardize_columns(x, eps)
    return np.clip(z.T @ z / float(len(z)), -1.0, 1.0)


def extract_local_multichannel_features(
    windows: np.ndarray,
    *,
    n_segments: int = 4,
    max_channels_for_pairs: int = 12,
    pair_lags: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """Extract local segment and cross-channel features from [N, T, C] windows."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 1:
        raise ValueError("expected finite windows of shape [N, T>=2, C]")
    if not np.isfinite(arr).all():
        raise ValueError("windows must be finite")
    if n_segments < 1 or pair_lags < 0 or max_channels_for_pairs < 2:
        raise ValueError("invalid local feature parameters")
    N, T, C = arr.shape
    S = min(int(n_segments), max(1, T // 2))
    bounds = np.linspace(0, T, S + 1).astype(int)
    segments = []
    for s in range(S):
        start, stop = int(bounds[s]), int(bounds[s + 1])
        if stop - start >= 2:
            segments.append((start, stop))
    if not segments:
        segments = [(0, T)]
    S_eff = len(segments)
    pairs = []
    if C >= 2 and C <= max_channels_for_pairs:
        pairs = [(a, b) for a in range(C) for b in range(a + 1, C)]

    names: list[str] = []
    for s in range(S_eff):
        for ch in range(C):
            for stat in (
                "mean", "std", "min", "max", "q25", "q75", "slope"
            ):
                names.append(f"local_seg{s}_{stat}_ch{ch}")
        if C >= 2:
            names.extend([
                f"local_seg{s}_mean_abs_corr",
                f"local_seg{s}_max_abs_corr",
            ])
    for a, b in pairs:
        names.extend([
            f"local_pair_corr_ch{a}_ch{b}",
            f"local_pair_maxlagcorr_ch{a}_ch{b}",
        ])

    rows = []
    eps = 1e-12
    for i in range(N):
        x = arr[i]
        vals: list[float] = []
        for s, (st, en) in enumerate(segments):
            seg = x[st:en]
            for ch in range(C):
                col = seg[:, ch]
                mean = float(col.mean())
                sd = float(col.std())
                mn = float(col.min())
                mx = float(col.max())
                q25, q75 = np.quantile(col, (0.25, 0.75)).tolist()
                slope = (
                    float((col[-1] - col[0]) / max(1, len(col) - 1))
                    if len(col) > 1 else 0.0
                )
                vals.extend([mean, sd, mn, mx, float(q25),
                             float(q75), slope])
            if C >= 2:
                corr = _corr_matrix(seg, eps)
                iu = np.triu_indices(C, 1)
                abs_vals = np.abs(corr[iu])
                vals.extend([
                    float(abs_vals.mean()) if len(abs_vals) else 0.0,
                    float(abs_vals.max()) if len(abs_vals) else 0.0,
                ])
        if pairs:
            corr0 = _corr_matrix(x, eps)
            # Lagged cross-correlations; for each pair keep maximum absolute
            # cross-correlation over lags -pair_lags..pair_lags.
            best = {}
            for lag in range(-pair_lags, pair_lags + 1):
                if abs(lag) >= T - 1:
                    continue
                if lag >= 0:
                    a_part = x[: T - lag]
                    b_part = x[lag:]
                else:
                    a_part = x[-lag:]
                    b_part = x[: T + lag]
                cm = _corr_matrix(a_part, eps)
                for a, b in pairs:
                    key = (a, b)
                    val = float(abs(cm[a, b]))
                    if key not in best or val > best[key]:
                        best[key] = val
            for a, b in pairs:
                vals.extend([
                    float(corr0[a, b]),
                    float(best.get((a, b), 0.0)),
                ])
        rows.append(vals)
    out = np.asarray(rows, dtype=np.float64)
    if out.shape != (N, len(names)):
        raise AssertionError(
            f"local feature shape mismatch: {out.shape} vs {(N, len(names))}"
        )
    if not np.isfinite(out).all():
        raise AssertionError("local features must be finite")
    return out, names


class HybridRuleArchitecture:
    """Hybrid additive model: selected standardized features + rule indicators."""

    def __init__(
        self,
        *,
        n_estimators: int = 30,
        max_depth: int = 3,
        min_samples_leaf: int = 3,
        max_features: str | float | int | None = "sqrt",
        max_candidates_per_class: int = 60,
        max_rules_per_class: int = 8,
        min_precision: float = 0.5,
        min_wilson_precision: float = 0.5,
        wilson_z: float = 1.96,
        min_support_count: int = 3,
        stability_splits: int = 0,
        stability_fraction: float = 0.8,
        min_stability: float = 0.6,
        base_top_k: int = 32,
        readout_C: float = 0.5,
        readout_l1_ratio: float = 0.0,
        class_weight: str | dict[int, float] | None = "balanced",
        seed: int = 20261219,
    ) -> None:
        if base_top_k < 1:
            raise ValueError("base_top_k must be positive")
        if not np.isfinite(readout_C) or readout_C <= 0.0:
            raise ValueError("readout_C must be positive and finite")
        if not 0.0 <= float(readout_l1_ratio) <= 1.0:
            raise ValueError("readout_l1_ratio must be in [0, 1]")
        self.rule_mining_kwargs = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_candidates_per_class=max_candidates_per_class,
            max_rules_per_class=max_rules_per_class,
            min_precision=min_precision,
            min_wilson_precision=min_wilson_precision,
            wilson_z=wilson_z,
            min_support_count=min_support_count,
            stability_splits=stability_splits,
            stability_fraction=stability_fraction,
            min_stability=min_stability,
            C=0.5,
            class_weight=class_weight,
            seed=seed,
        )
        self.base_top_k = int(base_top_k)
        self.readout_C = float(readout_C)
        self.readout_l1_ratio = float(readout_l1_ratio)
        self.class_weight = class_weight
        self.seed = int(seed)
        self._fitted = False

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")

    def _selected_design_base(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_:
            raise ValueError(
                f"X must have shape [n_samples, {self.n_features_}]"
            )
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        Xs = arr[:, self.base_feature_indices_]
        return (Xs - self.base_mean_) / self.base_scale_

    def design_matrix(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        Z = self._selected_design_base(X)
        ind = self.rule_indicators(X).astype(np.float64)
        return np.concatenate([Z, ind], axis=1)

    def rule_indicators(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.rule_model_.rule_indicators(X)

    @staticmethod
    def _softmax_rows(logits: np.ndarray) -> np.ndarray:
        m = np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits - m)
        return e / np.sum(e, axis=1, keepdims=True)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> "HybridRuleArchitecture":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError("X must be finite 2-D with at least 2 rows")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(arr):
            raise ValueError("y must be 1-D with one label per row")
        if len(np.unique(labels)) < 2:
            raise ValueError("at least two classes are required")
        self.n_features_ = int(arr.shape[1])
        if feature_names is not None:
            names = [str(v) for v in feature_names]
            if len(names) != self.n_features_:
                raise ValueError("feature_names length mismatch")
            self.feature_names_ = names
        else:
            self.feature_names_ = [
                f"feature_{j}" for j in range(self.n_features_)
            ]
        self.classes_ = np.unique(labels)
        self.n_classes_ = int(len(self.classes_))
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray(
            [self.class_index_[int(v)] for v in labels], dtype=int
        )

        # Univariate F-score feature selection on TRAIN only.
        with np.errstate(divide="ignore", invalid="ignore"):
            f_vals, _ = f_classif(arr, labels)
        f_vals = np.nan_to_num(
            np.asarray(f_vals, dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        k = min(self.base_top_k, self.n_features_)
        order = np.argsort(-f_vals, kind="stable")
        self.base_feature_indices_ = np.sort(order[:k]).astype(int)
        self.base_feature_names_ = [
            self.feature_names_[int(j)] for j in self.base_feature_indices_
        ]
        Xb = arr[:, self.base_feature_indices_]
        self.base_mean_ = Xb.mean(axis=0)
        sd = Xb.std(axis=0)
        self.base_scale_ = np.where(sd < 1e-12, 1.0, sd)
        Z = (Xb - self.base_mean_) / self.base_scale_

        import warnings
        from sklearn.exceptions import ConvergenceWarning

        self.rule_model_ = EnsembleRuleArchitecture(
            **self.rule_mining_kwargs
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            self.rule_model_.fit(
                arr, labels, feature_names=self.feature_names_
            )
        indicators = self.rule_model_.rule_indicators(arr).astype(np.float64)
        design = np.concatenate([Z, indicators], axis=1)
        d_base = Z.shape[1]
        self.rule_weights_ = np.asarray(
            self.rule_model_.rule_weights_, dtype=np.float64
        )
        self.rule_classes_ = np.asarray(
            self.rule_model_.rule_classes_, dtype=int
        )
        self.rule_class_indices_ = np.asarray(
            self.rule_model_.rule_class_indices_, dtype=int
        )
        self.n_rules_ = int(self.rule_model_.n_rules_)
        self.rules_ = list(self.rule_model_.rules_)
        self.rule_bank_stats_ = self.rule_model_.rule_bank_stats_

        readout_kwargs = dict(
            C=self.readout_C,
            max_iter=5000,
            fit_intercept=True,
            class_weight=self.class_weight,
            random_state=self.seed,
        )
        if self.readout_l1_ratio > 0.0:
            readout = LogisticRegression(
                l1_ratio=self.readout_l1_ratio,
                solver="saga",
                **readout_kwargs,
            )
        else:
            readout = LogisticRegression(
                solver="lbfgs", **readout_kwargs
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            readout.fit(design, y_idx)
        if self.n_classes_ == 2:
            coef = np.asarray(readout.coef_, dtype=np.float64)
            intercept = np.asarray(readout.intercept_, dtype=np.float64)
            if coef.shape != (1, design.shape[1]) or intercept.shape != (1,):
                raise AssertionError("unexpected binary readout shape")
            weights = np.column_stack([-0.5 * coef[0], 0.5 * coef[0]])
            biases = np.array(
                [-0.5 * intercept[0], 0.5 * intercept[0]], dtype=np.float64
            )
            ref = readout.predict_proba(design)[:, 1]
            decision = design @ coef[0] + intercept[0]
            logits = np.column_stack([-0.5 * decision, 0.5 * decision])
            m = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - m)
            ours = (e / e.sum(axis=1, keepdims=True))[:, 1]
            if not np.allclose(ours, ref, atol=1e-8, rtol=1e-7):
                raise AssertionError("binary readout probability mismatch")
        else:
            weights = np.asarray(readout.coef_, dtype=np.float64).T
            biases = np.asarray(readout.intercept_, dtype=np.float64)
            if weights.shape != (design.shape[1], self.n_classes_):
                raise AssertionError("unexpected multiclass readout shape")
        self.design_weights_ = np.asarray(weights, dtype=np.float64)
        self.intercept_ = np.asarray(biases, dtype=np.float64)
        self.base_weights_ = self.design_weights_[:d_base].copy()
        self.rule_readout_weights_ = self.design_weights_[d_base:].copy()
        self._fitted = True
        return self

    def class_evidence(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.design_matrix(X) @ self.design_weights_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax_rows(self.class_evidence(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.class_evidence(X)
        return self.classes_[np.argmax(logits, axis=1)]

    def decomposition_error(self, X: np.ndarray) -> float:
        self._check_fitted()
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        Z = self._selected_design_base(arr)
        ind = self.rule_indicators(arr).astype(np.float64)
        manual = (
            Z @ self.base_weights_
            + ind @ self.rule_readout_weights_
            + self.intercept_
        )
        return float(np.max(np.abs(self.class_evidence(arr) - manual)))

    def own_class_coverage(self, X: np.ndarray) -> dict[str, Any]:
        self._check_fitted()
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        indicators = self.rule_indicators(arr)
        logits = self.class_evidence(arr)
        probs = self._softmax_rows(logits)
        pred_idx = np.argmax(logits, axis=1)
        accepted = np.zeros(len(arr), dtype=bool)
        for i in range(len(arr)):
            c = int(pred_idx[i])
            accepted[i] = bool(
                np.any(indicators[i] & (self.rule_class_indices_ == c))
            )
        return {
            "predicted_labels": self.classes_[pred_idx],
            "predicted_class_indices": pred_idx,
            "max_probability": probs.max(axis=1),
            "accepted": accepted,
            "indicators": indicators,
            "class_evidence": logits,
            "probabilities": probs,
        }

    def rule_cards(self) -> list[dict[str, Any]]:
        self._check_fitted()
        cards = self.rule_model_.rule_cards()
        for card in cards:
            rid = int(card["rule_id"])
            card["weights"] = {
                int(label): float(self.rule_readout_weights_[rid, idx])
                for idx, label in enumerate(self.classes_)
            }
        return cards

    def class_cards(self) -> dict[int, dict[str, Any]]:
        self._check_fitted()
        cards = self.rule_cards()
        grouped: dict[int, dict[str, Any]] = {}
        for idx, label in enumerate(self.classes_):
            rules = [
                c for c in cards
                if int(c["primary_class_label"]) == int(label)
            ]
            grouped[int(label)] = {
                "class_label": int(label),
                "intercept": float(self.intercept_[idx]),
                "rule_count": len(rules),
                "rules": rules,
            }
        return grouped


__all__ = [
    "extract_local_multichannel_features",
    "HybridRuleArchitecture",
]
