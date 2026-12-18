"""Exploratory BEACON-R v2: ensemble rule bank with statistical filtering.

This module is deliberately a separate experimental follow-up to
``beaconxai.rule_evidence``.  It preserves the explicit-additive-evidence
architecture (rules are conjunctions of threshold literals and class evidence
is ``g_c(x) = b_c + sum_r w_{r,c} I_r(x)``) but changes three things that the
frozen BEACON-R diagnostics identified as bottlenecks:

* a richer feature space: Catch22 features (optionally plus mean/std, i.e.
  Catch24) instead of the 12 hand-crafted window statistics;
* a multi-tree candidate bank with Wilson lower-bound precision filtering and
  optional subsample quality-stability filtering instead of one shallow tree
  per class;
* explicit applicability: ``own_class_rule_coverage`` marks objects for which
  the predicted class has at least one active own-class rule, so callers can
  abstain instead of silently relying on the intercept.

Only official TRAIN arrays are used by the exploratory runner; this module
itself is data-agnostic.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from beaconxai.rule_evidence import (
    Literal,
    Rule,
    _extract_positive_paths,
    _path_key,
    _rule_mask,
)

CATCH22_FEATURE_NAMES = [
    "DN_HistogramMode_5",
    "DN_HistogramMode_10",
    "CO_f1ecac",
    "CO_FirstMin_ac",
    "CO_HistogramAMI_even_2_5",
    "CO_trev_1_num",
    "MD_hrv_classic_pnn40",
    "SB_BinaryStats_mean_longstretch1",
    "SB_TransitionMatrix_3ac_sumdiagcov",
    "PD_PeriodicityWang_th0_01",
    "CO_Embed2_Dist_tau_d_expfit_meandiff",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi",
    "FC_LocalSimple_mean1_tauresrat",
    "DN_OutlierInclude_p_001_mdrmd",
    "DN_OutlierInclude_n_001_mdrmd",
    "SP_Summaries_welch_rect_area_5_1",
    "SB_BinaryStats_diff_longstretch0",
    "SB_MotifThree_quantile_hh",
    "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
    "SP_Summaries_welch_rect_centroid",
    "FC_LocalSimple_mean3_stderr",
]


def wilson_lower_bound(
    tp: np.ndarray | int,
    n: np.ndarray | int,
    *,
    z: float = 1.96,
) -> np.ndarray:
    """Wilson score interval lower bound for a binomial proportion."""
    tp_arr = np.asarray(tp, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    if np.any(n_arr < 0) or np.any(tp_arr < 0) or np.any(tp_arr > n_arr):
        raise ValueError("require 0 <= tp <= n")
    if not np.isfinite(z) or z <= 0.0:
        raise ValueError("z must be positive and finite")
    out = np.zeros(np.broadcast(tp_arr, n_arr).shape, dtype=np.float64)
    mask = n_arr > 0
    if np.any(mask):
        n_safe = n_arr[mask]
        p = tp_arr[mask] / n_safe
        z2 = z * z
        denom = 1.0 + z2 / n_safe
        center = p + z2 / (2.0 * n_safe)
        half = z * np.sqrt(
            p * (1.0 - p) / n_safe + z2 / (4.0 * n_safe * n_safe)
        )
        out[mask] = np.clip((center - half) / denom, 0.0, 1.0)
    if out.ndim == 0:
        return np.asarray(float(out))
    return out


def extract_catch22_features(
    windows: np.ndarray,
    *,
    include_mean_std: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract Catch22 (optionally Catch24) features per channel.

    Parameters
    ----------
    windows : array ``[N, T, C]``, finite.
    include_mean_std : if True, keep the two extra Catch24 features
        ``Mean`` and ``StandardDeviation`` (24 features per channel);
        otherwise return the 22 canonical Catch22 features per channel.

    Returns
    -------
    X : array ``[N, (22 or 24) * C]``
    feature_names : list of length ``X.shape[1]``
    """
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 1:
        raise ValueError("expected finite windows of shape [N, T>=2, C]")
    if not np.isfinite(arr).all():
        raise ValueError("windows must be finite")
    from aeon.transformations.collection.feature_based import Catch22

    n_channels = arr.shape[2]
    transformer = Catch22(
        features="all", catch24=True, outlier_norm=True,
        replace_nans=True, use_pycatch22=False, n_jobs=1,
    )
    # aeon expects [N, C, T]; our windows are [N, T, C].
    raw = transformer.fit_transform(
        np.ascontiguousarray(arr.transpose(0, 2, 1))
    )
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (arr.shape[0], 24 * n_channels):
        raise AssertionError("unexpected Catch24 output shape")
    names24 = CATCH22_FEATURE_NAMES + ["Mean", "StandardDeviation"]
    if include_mean_std:
        keep = np.arange(24)
        names = names24
    else:
        keep = np.arange(22)
        names = names24[:22]
    blocks = []
    feature_names: list[str] = []
    for ch in range(n_channels):
        block = raw[:, ch * 24:(ch + 1) * 24]
        blocks.append(block[:, keep])
        feature_names.extend(
            [f"catch22_{name}_ch{ch}" for name in names]
        )
    out = np.concatenate(blocks, axis=1)
    if not np.isfinite(out).all():
        raise AssertionError("Catch22 features must be finite after replacement")
    return out, feature_names


def _stable_subsamples(
    y: np.ndarray,
    *,
    n_splits: int,
    fraction: float,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    out = []
    for _ in range(n_splits):
        parts = []
        for c in classes:
            ids = np.flatnonzero(y == c)
            if len(ids) == 0:
                continue
            k = max(1, int(round(fraction * len(ids))))
            k = min(k, len(ids))
            parts.append(rng.choice(ids, size=k, replace=False))
        out.append(np.concatenate(parts))
    return out


class EnsembleRuleArchitecture:
    """Experimental multi-tree explicit rule architecture."""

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
        stability_splits: int = 5,
        stability_fraction: float = 0.8,
        min_stability: float = 0.6,
        C: float = 0.5,
        class_weight: str | dict[int, float] | None = "balanced",
        seed: int = 20261219,
    ) -> None:
        if n_estimators < 1 or max_candidates_per_class < 1 or max_rules_per_class < 1:
            raise ValueError("estimator/candidate/rule counts must be positive")
        if max_depth < 1 or min_samples_leaf < 1 or min_support_count < 1:
            raise ValueError("tree depth, leaf and support counts must be positive")
        if not 0.0 <= min_precision <= 1.0 or not 0.0 <= min_wilson_precision <= 1.0:
            raise ValueError("precision thresholds must be in [0, 1]")
        if not np.isfinite(wilson_z) or wilson_z <= 0.0:
            raise ValueError("wilson_z must be positive and finite")
        if stability_splits < 0:
            raise ValueError("stability_splits must be non-negative")
        if not 0.5 < stability_fraction <= 1.0:
            raise ValueError("stability_fraction must be in (0.5, 1]")
        if not 0.0 <= min_stability <= 1.0:
            raise ValueError("min_stability must be in [0, 1]")
        if not np.isfinite(C) or C <= 0.0:
            raise ValueError("C must be positive and finite")
        if not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_candidates_per_class = int(max_candidates_per_class)
        self.max_rules_per_class = int(max_rules_per_class)
        self.min_precision = float(min_precision)
        self.min_wilson_precision = float(min_wilson_precision)
        self.wilson_z = float(wilson_z)
        self.min_support_count = int(min_support_count)
        self.stability_splits = int(stability_splits)
        self.stability_fraction = float(stability_fraction)
        self.min_stability = float(min_stability)
        self.C = float(C)
        self.class_weight = class_weight
        self.seed = int(seed)
        self._fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "max_candidates_per_class": self.max_candidates_per_class,
            "max_rules_per_class": self.max_rules_per_class,
            "min_precision": self.min_precision,
            "min_wilson_precision": self.min_wilson_precision,
            "wilson_z": self.wilson_z,
            "min_support_count": self.min_support_count,
            "stability_splits": self.stability_splits,
            "stability_fraction": self.stability_fraction,
            "min_stability": self.min_stability,
            "C": self.C,
            "class_weight": self.class_weight,
            "seed": self.seed,
        }

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")

    def _transform_query(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_:
            raise ValueError(
                f"X must have shape [n_samples, {self.n_features_}]"
            )
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        return arr

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> "EnsembleRuleArchitecture":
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
            self.feature_names_ = [f"feature_{j}" for j in range(self.n_features_)]
        self.classes_ = np.unique(labels)
        self.n_classes_ = int(len(self.classes_))
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray([self.class_index_[int(v)] for v in labels], dtype=int)
        prevalence = np.asarray(
            [(y_idx == c).mean() for c in range(self.n_classes_)], dtype=float
        )

        self.train_mean_ = arr.mean(axis=0)
        scale = arr.std(axis=0)
        self.feature_scale_ = np.where(scale < 1e-12, 1.0, scale)
        self.support_low_ = np.quantile(arr, 0.01, axis=0)
        self.support_high_ = np.quantile(arr, 0.99, axis=0)

        subsamples = []
        if self.stability_splits > 0:
            subsamples = _stable_subsamples(
                labels, n_splits=self.stability_splits,
                fraction=self.stability_fraction, seed=self.seed + 17,
            )

        candidates_by_class: list[list[dict[str, Any]]] = []
        bank_stats: dict[str, Any] = {
            "raw_candidates_total": 0,
            "wilson_filtered_total": 0,
            "stability_filtered_total": 0,
            "fallback_classes": 0,
            "per_class": {},
        }
        import warnings
        from sklearn.exceptions import ConvergenceWarning

        for class_index, label in enumerate(self.classes_):
            y_bin = (y_idx == class_index).astype(int)
            forest = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                bootstrap=True,
                random_state=self.seed + 101 * class_index,
                n_jobs=1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                forest.fit(arr, y_bin)
            seen: set[tuple[tuple[int, str, float], ...]] = set()
            raw: list[dict[str, Any]] = []
            for estimator in forest.estimators_:
                for literals in _extract_positive_paths(estimator):
                    if not literals:
                        continue
                    key = _path_key(literals)
                    if key in seen:
                        continue
                    seen.add(key)
                    mask = _rule_mask(arr, literals)
                    covered = int(mask.sum())
                    tp = int((mask & (y_idx == class_index)).sum())
                    if covered < 1:
                        continue
                    support = tp / max(1, int((y_idx == class_index).sum()))
                    precision = tp / covered
                    lift = precision / max(float(prevalence[class_index]), 1e-12)
                    wilson = float(wilson_lower_bound(tp, covered, z=self.wilson_z))
                    raw.append({
                        "literals": tuple(literals),
                        "covered": covered,
                        "tp": tp,
                        "support": support,
                        "precision": precision,
                        "lift": lift,
                        "wilson_lower": wilson,
                    })
            bank_stats["raw_candidates_total"] += len(raw)
            filtered = [
                item for item in raw
                if item["tp"] >= self.min_support_count
                and item["precision"] >= self.min_precision
                and item["wilson_lower"] >= self.min_wilson_precision
            ]
            used_fallback = False
            if not filtered:
                eligible = [
                    item for item in raw
                    if item["tp"] >= self.min_support_count
                ] or raw
                if not eligible:
                    raise ValueError(
                        f"no threshold rule candidates for class {int(label)}"
                    )
                best = max(
                    eligible,
                    key=lambda item: (
                        item["wilson_lower"], item["precision"],
                        item["support"], -len(item["literals"]),
                    ),
                )
                filtered = [best]
                used_fallback = True
            filtered.sort(
                key=lambda item: (
                    -item["wilson_lower"] * item["support"],
                    -item["wilson_lower"], -item["precision"],
                    -item["support"], _path_key(item["literals"]),
                )
            )
            filtered = filtered[: self.max_candidates_per_class]
            bank_stats["wilson_filtered_total"] += len(filtered)

            # Quality stability across stratified training subsamples:
            # fraction of subsamples where the fixed rule keeps precision and
            # Wilson lower bound above the predeclared thresholds.
            for item in filtered:
                if not subsamples:
                    item["stability"] = 1.0
                else:
                    valid = 0
                    for sub_ids in subsamples:
                        sub_mask = _rule_mask(arr[sub_ids], item["literals"])
                        sub_covered = int(sub_mask.sum())
                        sub_tp = int(
                            (sub_mask & (y_idx[sub_ids] == class_index)).sum()
                        )
                        if sub_covered < 1:
                            continue
                        sub_precision = sub_tp / sub_covered
                        sub_wilson = float(
                            wilson_lower_bound(
                                sub_tp, sub_covered, z=self.wilson_z
                            )
                        )
                        if (
                            sub_precision >= self.min_precision
                            and sub_wilson >= self.min_wilson_precision
                        ):
                            valid += 1
                    item["stability"] = valid / len(subsamples)
            if self.stability_splits > 0:
                stable = [
                    item for item in filtered
                    if item["stability"] >= self.min_stability
                ]
                if not stable:
                    best = max(
                        filtered,
                        key=lambda item: (
                            item["stability"], item["wilson_lower"],
                            item["precision"], item["support"],
                        ),
                    )
                    stable = [best]
                    used_fallback = True
                filtered = stable
            bank_stats["stability_filtered_total"] += len(filtered)
            filtered.sort(
                key=lambda item: (
                    -item["stability"], -item["wilson_lower"] * item["support"],
                    -item["wilson_lower"], -item["precision"],
                    _path_key(item["literals"]),
                )
            )
            chosen = filtered[: self.max_rules_per_class]
            if used_fallback:
                bank_stats["fallback_classes"] += 1
            bank_stats["per_class"][int(label)] = {
                "raw_candidates": len(raw),
                "after_wilson": len(filtered),
                "selected": len(chosen),
                "fallback": bool(used_fallback),
            }
            candidates_by_class.append(chosen)

        raw_rules: list[dict[str, Any]] = []
        for class_index, label in enumerate(self.classes_):
            for item in candidates_by_class[class_index]:
                raw_rules.append({"label": int(label), **item})
        if not raw_rules:
            raise ValueError("no rules selected")
        raw_rules.sort(
            key=lambda item: (int(item["label"]), _path_key(item["literals"]))
        )
        rules: list[Rule] = []
        stability_vals = []
        wilson_vals = []
        for item in raw_rules:
            label = int(item["label"])
            rules.append(Rule(
                rule_id=len(rules),
                class_label=label,
                class_index=self.class_index_[label],
                literals=item["literals"],
                train_support=float(item["support"]),
                train_precision=float(item["precision"]),
                train_lift=float(item["lift"]),
            ))
            stability_vals.append(float(item["stability"]))
            wilson_vals.append(float(item["wilson_lower"]))
        self.rules_ = rules
        self.n_rules_ = len(rules)
        self.rule_conditions_ = [rule.literals for rule in rules]
        self.rule_classes_ = np.asarray([r.class_label for r in rules])
        self.rule_class_indices_ = np.asarray(
            [r.class_index for r in rules], dtype=int
        )
        self.rule_train_support_ = np.asarray(
            [r.train_support for r in rules]
        )
        self.rule_train_precision_ = np.asarray(
            [r.train_precision for r in rules]
        )
        self.rule_train_lift_ = np.asarray([r.train_lift for r in rules])
        self.rule_wilson_lower_ = np.asarray(wilson_vals)
        self.rule_stability_ = np.asarray(stability_vals)

        indicators = self._rule_indicators_unchecked(arr).astype(np.float64)
        readout = LogisticRegression(
            C=self.C,
            max_iter=5000,
            solver="lbfgs",
            fit_intercept=True,
            class_weight=self.class_weight,
            random_state=self.seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            readout.fit(indicators, y_idx)
        if self.n_classes_ == 2:
            coef = np.asarray(readout.coef_, dtype=np.float64)
            intercept = np.asarray(readout.intercept_, dtype=np.float64)
            if coef.shape != (1, self.n_rules_) or intercept.shape != (1,):
                raise AssertionError("unexpected binary readout shape")
            weights = np.column_stack([-0.5 * coef[0], 0.5 * coef[0]])
            biases = np.array(
                [-0.5 * intercept[0], 0.5 * intercept[0]], dtype=np.float64
            )
            ref = readout.predict_proba(indicators)[:, 1]
            decision = indicators @ coef[0] + intercept[0]
            logits = np.column_stack([-0.5 * decision, 0.5 * decision])
            m = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - m)
            ours = (e / e.sum(axis=1, keepdims=True))[:, 1]
            if not np.allclose(ours, ref, atol=1e-8, rtol=1e-7):
                raise AssertionError("binary readout probability mismatch")
        else:
            weights = np.asarray(readout.coef_, dtype=np.float64).T
            biases = np.asarray(readout.intercept_, dtype=np.float64)
            if weights.shape != (self.n_rules_, self.n_classes_):
                raise AssertionError("unexpected multiclass readout shape")
        self.rule_weights_ = np.asarray(weights, dtype=np.float64)
        self.intercept_ = np.asarray(biases, dtype=np.float64)
        bank_stats["per_class"] = {
            str(k): v for k, v in bank_stats["per_class"].items()
        }
        self.rule_bank_stats_ = bank_stats
        self._fitted = True
        return self

    def _rule_indicators_unchecked(self, X: np.ndarray) -> np.ndarray:
        indicators = np.zeros((len(X), self.n_rules_), dtype=bool)
        for rule in self.rules_:
            indicators[:, rule.rule_id] = _rule_mask(X, rule.literals)
        return indicators

    def rule_indicators(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._rule_indicators_unchecked(self._transform_query(X))

    @staticmethod
    def _softmax_rows(logits: np.ndarray) -> np.ndarray:
        m = np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits - m)
        return e / np.sum(e, axis=1, keepdims=True)

    def class_evidence(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = self._transform_query(X)
        indicators = self._rule_indicators_unchecked(arr).astype(np.float64)
        return indicators @ self.rule_weights_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax_rows(self.class_evidence(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.class_evidence(X)
        return self.classes_[np.argmax(logits, axis=1)]

    def own_class_coverage(self, X: np.ndarray) -> dict[str, Any]:
        """Predicted class, probability and explicit own-rule acceptance."""
        self._check_fitted()
        arr = self._transform_query(X)
        indicators = self._rule_indicators_unchecked(arr)
        logits = indicators.astype(np.float64) @ self.rule_weights_ + self.intercept_
        probs = self._softmax_rows(logits)
        pred_idx = np.argmax(logits, axis=1)
        accepted = np.zeros(len(arr), dtype=bool)
        for i in range(len(arr)):
            c = int(pred_idx[i])
            accepted[i] = bool(
                np.any(indicators[i] & (self.rule_class_indices_ == c))
            )
        # Per-true-class firing of that class's own rules on the input.
        own_class_fired = np.zeros(len(arr), dtype=bool)
        for i in range(len(arr)):
            for c in range(self.n_classes_):
                if np.any(indicators[i] & (self.rule_class_indices_ == c)):
                    own_class_fired[i] = True
        return {
            "predicted_labels": self.classes_[pred_idx],
            "predicted_class_indices": pred_idx,
            "max_probability": probs.max(axis=1),
            "accepted": accepted,
            "indicators": indicators,
            "class_evidence": logits,
            "probabilities": probs,
        }

    def class_rule_firing(self, X: np.ndarray, class_index: int) -> np.ndarray:
        self._check_fitted()
        arr = self._transform_query(X)
        indicators = self._rule_indicators_unchecked(arr)
        return np.any(
            indicators & (self.rule_class_indices_ == int(class_index)),
            axis=1,
        )

    def rule_cards(self) -> list[dict[str, Any]]:
        self._check_fitted()
        names = list(self.feature_names_)
        cards = []
        for rule in self.rules_:
            cards.append({
                "rule_id": int(rule.rule_id),
                "primary_class_label": int(rule.class_label),
                "conditions": [{
                    "feature_index": int(lit.feature),
                    "feature_name": names[lit.feature],
                    "op": lit.op,
                    "threshold": float(lit.threshold),
                } for lit in rule.literals],
                "train_support": float(rule.train_support),
                "train_precision": float(rule.train_precision),
                "train_lift": float(rule.train_lift),
                "wilson_lower": float(self.rule_wilson_lower_[rule.rule_id]),
                "stability": float(self.rule_stability_[rule.rule_id]),
                "weights": {
                    int(label): float(self.rule_weights_[rule.rule_id, idx])
                    for idx, label in enumerate(self.classes_)
                },
            })
        return cards

    def class_cards(self) -> dict[int, dict[str, Any]]:
        self._check_fitted()
        cards = self.rule_cards()
        grouped: dict[int, dict[str, Any]] = {}
        for idx, label in enumerate(self.classes_):
            rules = [
                card for card in cards
                if int(card["primary_class_label"]) == int(label)
            ]
            grouped[int(label)] = {
                "class_label": int(label),
                "intercept": float(self.intercept_[idx]),
                "rule_count": len(rules),
                "rules": rules,
            }
        return grouped


__all__ = [
    "CATCH22_FEATURE_NAMES",
    "wilson_lower_bound",
    "extract_catch22_features",
    "EnsembleRuleArchitecture",
]
