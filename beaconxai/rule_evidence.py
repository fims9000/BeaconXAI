"""BEACON-R: native per-class rule-card evidence architecture.

This module is deliberately not a latent concept or fuzzy-attention model.
Its explanation units are explicit threshold rules in the original input
feature coordinates, mined class by class on TRAIN only:

* a shallow one-vs-rest decision tree is fitted for each class;
* each positive root-to-leaf path becomes a conjunction of threshold literals
  ``feature <= threshold`` / ``feature > threshold``;
* rules are filtered by TRAIN precision and capped per class, then assigned
  fixed weights by an L2-regularized multinomial logistic readout over the
  binary rule indicators.

Therefore the class evidence is the exact additive formula::

    g_c(x) = b_c + sum_r w_{r,c} * I_r(x),

where ``I_r(x) in {0, 1}`` says whether rule ``r`` fires.  There is no learned
embedding, no concept projector, no fuzzy membership function, no softmax
attention over concepts and no prototype similarity.  Explanations are the
fired rules with their exact signed contributions, explicit class rule cards
with TRAIN support/precision/lift, and the nearest inactive rival rule together
with the literal edits needed to activate it.  Shift diagnostics are computed
from rule firing coverage, TRAIN feature-support exceedance, evidence margin
and predictive entropy without touching any external black-box model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Literal:
    feature: int
    op: str
    threshold: float


@dataclass(frozen=True)
class Rule:
    rule_id: int
    class_label: int
    class_index: int
    literals: tuple[Literal, ...]
    train_support: float
    train_precision: float
    train_lift: float


def _validate_parameters(**kwargs: Any) -> None:
    for name in ("max_depth", "min_samples_leaf", "max_rules_per_class"):
        if not isinstance(kwargs[name], (int, np.integer)) or kwargs[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(kwargs["min_precision"]) or not 0.0 <= kwargs["min_precision"] <= 1.0:
        raise ValueError("min_precision must be finite and in [0, 1]")
    if not np.isfinite(kwargs["min_class_support"]) or not 0.0 <= kwargs["min_class_support"] <= 1.0:
        raise ValueError("min_class_support must be finite and in [0, 1]")
    if not np.isfinite(kwargs["C"]) or kwargs["C"] <= 0.0:
        raise ValueError("C must be a positive finite number")
    if not isinstance(kwargs["seed"], (int, np.integer)):
        raise ValueError("seed must be an integer")


def _validate_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D [n_samples, n_features]")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must contain at least two samples and one feature")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return arr


def _validate_labels(y: np.ndarray, n_samples: int) -> np.ndarray:
    lab = np.asarray(y)
    if lab.ndim != 1 or len(lab) != n_samples:
        raise ValueError("y must be 1-D with one label per sample")
    if len(np.unique(lab)) < 2:
        raise ValueError("at least two classes are required")
    return lab


def _rule_mask(X: np.ndarray, literals: Sequence[Literal]) -> np.ndarray:
    mask = np.ones(len(X), dtype=bool)
    for lit in literals:
        column = X[:, lit.feature]
        if lit.op == "<=":
            mask &= column <= lit.threshold
        elif lit.op == ">":
            mask &= column > lit.threshold
        else:
            raise ValueError(f"unknown literal operator: {lit.op!r}")
    return mask


def _extract_positive_paths(tree: DecisionTreeClassifier) -> list[tuple[Literal, ...]]:
    """Extract all root-to-leaf paths whose leaf predicts the positive class."""
    t = tree.tree_
    paths: list[tuple[Literal, ...]] = []
    stack: list[tuple[int, tuple[Literal, ...]]] = [(0, ())]
    while stack:
        node, literals = stack.pop()
        left = int(t.children_left[node])
        right = int(t.children_right[node])
        if left == -1 and right == -1:
            value = np.asarray(t.value[node])[0]
            if int(np.argmax(value)) == 1:
                paths.append(literals)
            continue
        feature = int(t.feature[node])
        threshold = float(t.threshold[node])
        stack.append((right, literals + (Literal(feature, ">", threshold),)))
        stack.append((left, literals + (Literal(feature, "<=", threshold),)))
    return paths


def _path_key(literals: Sequence[Literal]) -> tuple[tuple[int, str, float], ...]:
    return tuple((lit.feature, lit.op, lit.threshold) for lit in literals)


class RuleEvidenceArchitecture:
    """Per-class threshold-rule classifier with exact native explanations."""

    def __init__(
        self,
        *,
        max_depth: int = 3,
        min_samples_leaf: int = 5,
        max_rules_per_class: int = 8,
        min_precision: float = 0.5,
        min_class_support: float = 0.0,
        C: float = 1.0,
        seed: int = 57,
    ):
        _validate_parameters(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_rules_per_class=max_rules_per_class,
            min_precision=min_precision,
            min_class_support=min_class_support,
            C=C,
            seed=seed,
        )
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_rules_per_class = int(max_rules_per_class)
        self.min_precision = float(min_precision)
        self.min_class_support = float(min_class_support)
        self.C = float(C)
        self.seed = int(seed)
        self._fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_rules_per_class": self.max_rules_per_class,
            "min_precision": self.min_precision,
            "min_class_support": self.min_class_support,
            "C": self.C,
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
            raise ValueError(f"X must have shape [n_samples, {self.n_features_}]")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        return arr

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> "RuleEvidenceArchitecture":
        X = _validate_matrix(X)
        y = _validate_labels(y, len(X))
        self.n_features_ = int(X.shape[1])
        if feature_names is not None:
            names = [str(name) for name in feature_names]
            if len(names) != self.n_features_:
                raise ValueError("feature_names must match the number of columns of X")
            self.feature_names_ = names
        elif not hasattr(self, "feature_names_"):
            self.feature_names_ = [f"feature_{j}" for j in range(self.n_features_)]
        self.classes_ = np.unique(y)
        self.n_classes_ = int(len(self.classes_))
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray([self.class_index_[int(v)] for v in y], dtype=int)
        prevalence = np.array([(y_idx == c).mean() for c in range(self.n_classes_)], dtype=float)

        self.train_mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.feature_scale_ = np.where(scale < 1e-12, 1.0, scale)
        self.support_low_ = np.quantile(X, 0.01, axis=0)
        self.support_high_ = np.quantile(X, 0.99, axis=0)

        # Mine explicit threshold paths per class on TRAIN only.
        raw_rules: list[tuple[int, tuple[Literal, ...], float, float, float]] = []
        for class_index, label in enumerate(self.classes_):
            y_bin = (y_idx == class_index).astype(int)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.seed,
            )
            tree.fit(X, y_bin)
            seen: set[tuple[tuple[int, str, float], ...]] = set()
            candidates = []
            for literals in _extract_positive_paths(tree):
                if not literals:
                    # A leaf with no split is a constant rule, not an
                    # interpretable conjunction of input-feature thresholds.
                    continue
                key = _path_key(literals)
                if key in seen:
                    continue
                seen.add(key)
                mask = _rule_mask(X, literals)
                n_covered = int(mask.sum())
                tp = int((mask & (y_idx == class_index)).sum())
                fp = n_covered - tp
                n_class = int((y_idx == class_index).sum())
                support = tp / n_class if n_class else 0.0
                precision = tp / n_covered if n_covered else 0.0
                lift = precision / max(prevalence[class_index], 1e-12)
                candidates.append((literals, support, precision, lift, tp, fp))
            if not candidates:
                continue
            filtered = [
                item for item in candidates
                if item[2] >= self.min_precision and item[1] >= self.min_class_support
            ]
            # If the precision filter removes every path, retain the most
            # precise positive leaf so the class still has an inspectable rule.
            if not filtered:
                best = max(candidates, key=lambda item: (item[2], item[1], -len(item[0])))
                filtered = [best]
            filtered.sort(
                key=lambda item: (
                    -item[2] * item[1],
                    -item[2],
                    -item[1],
                    _path_key(item[0]),
                )
            )
            for literals, support, precision, lift, _, _ in filtered[: self.max_rules_per_class]:
                raw_rules.append((int(label), literals, support, precision, lift))

        if not raw_rules:
            raise ValueError("no positive threshold rules were extracted")

        # Deterministic global ordering by class and path.
        raw_rules.sort(key=lambda item: (int(item[0]), _path_key(item[1])))
        rules: list[Rule] = []
        for raw in raw_rules:
            label = int(raw[0])
            rules.append(
                Rule(
                    rule_id=len(rules),
                    class_label=label,
                    class_index=self.class_index_[label],
                    literals=raw[1],
                    train_support=float(raw[2]),
                    train_precision=float(raw[3]),
                    train_lift=float(raw[4]),
                )
            )
        self.rules_ = rules
        self.n_rules_ = len(rules)
        self.rule_conditions_ = [rule.literals for rule in rules]
        self.rule_classes_ = np.asarray([rule.class_label for rule in rules])
        self.rule_class_indices_ = np.asarray([rule.class_index for rule in rules], dtype=int)
        self.rule_train_support_ = np.asarray([rule.train_support for rule in rules])
        self.rule_train_precision_ = np.asarray([rule.train_precision for rule in rules])
        self.rule_train_lift_ = np.asarray([rule.train_lift for rule in rules])

        indicators = self._rule_indicators_unchecked(X).astype(np.float64)
        readout = LogisticRegression(
            C=self.C,
            max_iter=5000,
            solver="lbfgs",
            fit_intercept=True,
            random_state=self.seed,
        )
        readout.fit(indicators, y_idx)
        if self.n_classes_ == 2:
            coef = np.asarray(readout.coef_, dtype=np.float64)
            intercept = np.asarray(readout.intercept_, dtype=np.float64)
            if coef.shape != (1, self.n_rules_) or intercept.shape != (1,):
                raise AssertionError("unexpected binary logistic readout shape")
            decision = indicators @ coef[0] + intercept[0]
            weights = np.column_stack([-0.5 * coef[0], 0.5 * coef[0]])
            biases = np.array([-0.5 * intercept[0], 0.5 * intercept[0]], dtype=np.float64)
            # Verify equivalent probabilities to sklearn's binary fit.
            ref_proba = readout.predict_proba(indicators)[:, 1]
            logits = np.column_stack([-0.5 * decision, 0.5 * decision])
            m = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - m)
            ours_proba = (e / e.sum(axis=1, keepdims=True))[:, 1]
            if not np.allclose(ours_proba, ref_proba, atol=1e-8, rtol=1e-7):
                raise AssertionError("binary rule readout probability mismatch")
        else:
            weights = np.asarray(readout.coef_, dtype=np.float64).T
            biases = np.asarray(readout.intercept_, dtype=np.float64)
            expected = (self.n_rules_, self.n_classes_)
            if weights.shape != expected or biases.shape != (self.n_classes_,):
                raise AssertionError("unexpected multiclass logistic readout shape")
        self.rule_weights_ = np.asarray(weights, dtype=np.float64)
        self.intercept_ = np.asarray(biases, dtype=np.float64)
        # Exact additive decomposition check on TRAIN.
        recovered = indicators @ self.rule_weights_ + self.intercept_
        recomputed = (self._rule_indicators_unchecked(X).astype(np.float64)
                      @ self.rule_weights_ + self.intercept_)
        if not np.allclose(recovered, recomputed, atol=1e-8, rtol=1e-7):
            raise AssertionError("rule evidence decomposition mismatch on TRAIN")
        self._fitted = True
        return self

    def _rule_indicators_unchecked(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        indicators = np.zeros((n, self.n_rules_), dtype=bool)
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

    def _feature_names(self) -> list[str]:
        return list(getattr(self, "feature_names_", [f"feature_{j}" for j in range(self.n_features_)]))

    def _conditions_dict(self, literals: Sequence[Literal]) -> list[dict[str, Any]]:
        names = self._feature_names()
        return [
            {
                "feature_index": int(lit.feature),
                "feature_name": names[lit.feature],
                "op": lit.op,
                "threshold": float(lit.threshold),
            }
            for lit in literals
        ]

    def rule_cards(self) -> list[dict[str, Any]]:
        self._check_fitted()
        cards = []
        for rule in self.rules_:
            cards.append({
                "rule_id": int(rule.rule_id),
                "primary_class_label": int(rule.class_label),
                "conditions": self._conditions_dict(rule.literals),
                "train_support": float(rule.train_support),
                "train_precision": float(rule.train_precision),
                "train_lift": float(rule.train_lift),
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
            rules = [card for card in cards if int(card["primary_class_label"]) == int(label)]
            grouped[int(label)] = {
                "class_label": int(label),
                "intercept": float(self.intercept_[idx]),
                "rule_count": len(rules),
                "rules": rules,
            }
        return grouped

    def _counterfactual_edit(
        self,
        x: np.ndarray,
        rule: Rule,
    ) -> tuple[list[dict[str, Any]], float]:
        edits: list[dict[str, Any]] = []
        total = 0.0
        names = self._feature_names()
        # A decision-tree path can touch the same feature more than once.
        # Build one consistent target per feature satisfying every literal of
        # the rule before scoring its standardized edit distance.
        grouped: dict[int, list[Literal]] = {}
        for lit in rule.literals:
            grouped.setdefault(int(lit.feature), []).append(lit)
        for feature in sorted(grouped):
            literals = grouped[feature]
            current = float(x[feature])
            if all((current <= lit.threshold) if lit.op == "<=" else (current > lit.threshold)
                   for lit in literals):
                continue
            le = [float(lit.threshold) for lit in literals if lit.op == "<="]
            gt = [float(lit.threshold) for lit in literals if lit.op == ">"]
            if le and not gt:
                target = min(le)
                op = "<="
                direction = "decrease_to_or_below"
            elif gt and not le:
                base = max(gt)
                eps = max(1e-9, 1e-9 * max(1.0, abs(base)))
                target = base + eps
                op = ">"
                direction = "increase_above"
            else:
                hi = min(le)
                lo = max(gt)
                if current > hi:
                    target = hi
                    direction = "decrease_to_or_below"
                else:
                    # current <= lo: move just above the strongest lower bound
                    # without crossing the upper bound.
                    gap = max(0.0, hi - lo)
                    eps = min(max(1e-9, 1e-9 * max(1.0, abs(lo))), 0.5 * gap) if gap > 0 else 0.0
                    target = lo + eps
                    direction = "increase_above"
                op = "<=" if target <= hi and direction == "decrease_to_or_below" else ">"
            raw_delta = target - current
            standardized = abs(raw_delta) / float(self.feature_scale_[feature])
            total += standardized
            bound = min(le) if le else max(gt)
            edits.append({
                "feature_index": int(feature),
                "feature_name": names[feature],
                "op": op,
                "threshold": float(bound),
                "current_value": current,
                "target_value": target,
                "direction": direction,
                "raw_delta": float(raw_delta),
                "standardized_abs_delta": float(standardized),
            })
        return edits, float(total)

    def explain(self, X: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        """Return exact additive rule evidence and native counterfactual rule."""
        self._check_fitted()
        if not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        X = self._transform_query(X)
        indicators = self._rule_indicators_unchecked(X)
        ind_float = indicators.astype(np.float64)
        logits = ind_float @ self.rule_weights_ + self.intercept_
        probs = self._softmax_rows(logits)
        pred_idx = np.argmax(logits, axis=1)
        n = len(X)
        low = self.support_low_
        high = self.support_high_
        scale = self.feature_scale_
        records = []
        cards = self.rule_cards()
        for i in range(n):
            yhat = int(pred_idx[i])
            fired = np.flatnonzero(indicators[i])
            own_contrib = self.rule_weights_[fired, yhat] if len(fired) else np.array([], dtype=float)
            order = np.argsort(-np.abs(own_contrib), kind="stable")[: int(top_k)]
            top_rules = []
            for position in order:
                rule_id = int(fired[position])
                card = cards[rule_id]
                top_rules.append({
                    "rule_id": rule_id,
                    "primary_class_label": int(card["primary_class_label"]),
                    "contribution": float(own_contrib[position]),
                    "train_precision": float(card["train_precision"]),
                    "train_support": float(card["train_support"]),
                    "conditions": card["conditions"],
                })
            recon = float(self.intercept_[yhat] + ind_float[i] @ self.rule_weights_[:, yhat])
            other_logits = logits[i].copy()
            other_logits[yhat] = -np.inf
            rival = int(np.argmax(other_logits))
            margin = float(logits[i, yhat] - other_logits[rival])
            # Native counterfactual: nearest inactive rule outside the predicted
            # class, ranked by minimal standardized literal edits to activate it.
            candidates = [
                rule for rule in self.rules_
                if not indicators[i, rule.rule_id] and rule.class_index != yhat
            ]
            cf_rule = None
            cf_edits: list[dict[str, Any]] = []
            cf_distance = None
            if candidates:
                scored = []
                for rule in candidates:
                    edits, distance = self._counterfactual_edit(X[i], rule)
                    gain = float(self.rule_weights_[rule.rule_id, rival]
                                 - self.rule_weights_[rule.rule_id, yhat])
                    scored.append((distance, -gain, rule.rule_id, rule, edits))
                scored.sort(key=lambda item: (item[0], item[1], item[2]))
                cf_distance, _, _, cf_rule, cf_edits = scored[0]
            support_inside = (X[i] >= low - 1e-12) & (X[i] <= high + 1e-12)
            feature_support_fraction = float(np.mean(support_inside))
            exceed = np.maximum(np.maximum(low - X[i], X[i] - high), 0.0) / scale
            support_exceedance_max = float(np.max(exceed))
            p = probs[i]
            logp = np.where(p > 0, np.log(np.maximum(p, 1e-300)), 0.0)
            entropy = float(-np.sum(p * logp))
            records.append({
                "sample_position": int(i),
                "predicted_label": int(self.classes_[yhat]),
                "predicted_class_index": yhat,
                "class_evidence": logits[i].tolist(),
                "probabilities": probs[i].tolist(),
                "class_margin": margin,
                "rival_class_label": int(self.classes_[rival]),
                "fired_rule_ids": fired.astype(int).tolist(),
                "top_rules": top_rules,
                "intercept_contribution": float(self.intercept_[yhat]),
                "exact_decomposition_error": float(abs(recon - float(logits[i, yhat]))),
                "rule_firing_fraction": float(len(fired) / self.n_rules_),
                "counterfactual_rule_available": bool(cf_rule is not None),
                "counterfactual_rule_id": None if cf_rule is None else int(cf_rule.rule_id),
                "counterfactual_primary_class_label":
                    None if cf_rule is None else int(cf_rule.class_label),
                "counterfactual_literal_edits": cf_edits,
                "counterfactual_standardized_distance": cf_distance,
                "feature_support_fraction": feature_support_fraction,
                "support_exceedance_max": support_exceedance_max,
                "evidence_entropy": entropy,
            })
        return {
            "n_samples": n,
            "predicted_labels": self.classes_[pred_idx],
            "class_evidence": logits,
            "probabilities": probs,
            "rule_indicators": indicators,
            "records": records,
        }

    def explain_one(self, x: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        self._check_fitted()
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError("explain_one expects a single vector or [1, D] array")
        return self.explain(arr, top_k=top_k)["records"][0]

    def shift_scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Model-native shift and explanation-support diagnostics.

        These scores use only the fitted rule bank, TRAIN feature support and
        the additive decision evidence; no black-box query or external model is
        involved.
        """
        self._check_fitted()
        X = self._transform_query(X)
        indicators = self._rule_indicators_unchecked(X)
        logits = indicators.astype(np.float64) @ self.rule_weights_ + self.intercept_
        probs = self._softmax_rows(logits)
        n = len(X)
        if self.n_classes_ >= 2:
            ordered = np.sort(logits, axis=1)
            margin = ordered[:, -1] - ordered[:, -2]
        else:
            margin = np.zeros(n, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(probs > 0, np.log(np.maximum(probs, 1e-300)), 0.0)
        entropy = -np.sum(probs * logp, axis=1)
        low = self.support_low_
        high = self.support_high_
        scale = self.feature_scale_
        support = (X >= low - 1e-12) & (X <= high + 1e-12)
        exceed = np.maximum(np.maximum(low - X, X - high), 0.0) / scale
        return {
            "rule_firing_fraction": indicators.mean(axis=1),
            "any_rule_fired": indicators.any(axis=1),
            "evidence_margin": margin,
            "evidence_entropy": entropy,
            "max_probability": probs.max(axis=1),
            "feature_support_fraction": support.mean(axis=1),
            "support_exceedance_max": exceed.max(axis=1),
            "support_exceedance_mean": exceed.mean(axis=1),
        }
