"""BEACON-CD: Class-Descriptive Audit with individual discriminative rules.

Experimental implementation of the BEACON-CD stages:

1. Mine explicit binary threshold-rule characteristics from the labelled
   fitting data: single-feature quantile predicates and shallow conjunction
   paths from class-vs-rest and class-pair decision trees.
2. Estimate rule firing probabilities per class with Beta smoothing,
   uncertainty and subsampling stability; select variable-size class-specific
   and class-pair rule subsets by forward bias-corrected mutual information
   with a complexity/cost penalty, so the number of characteristics is not
   fixed equal for all classes/pairs.
3. Audit an external classifier's prediction: for predicted class ``i`` and
   its strongest competitor ``j`` compute rule log-likelihood ratios
   ``L_r^{ij}(x)`` with positive support and contradicting evidence, a
   four-way audit category, error risk, and static / adaptive checking.
4. Adaptive checking greedily selects the next rule maximizing conditional
   mutual information with the error event divided by the rule cost, updating
   the pairwise posterior after every observed rule outcome.

This module is separate from the frozen BEACON-R protocol and does not alter
it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def _validate_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be 2-D [n_samples>=2, n_features>=1]")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return arr


def _validate_labels(y: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1 or len(arr) != n:
        raise ValueError("y must be 1-D with one label per sample")
    if len(np.unique(arr)) < 2:
        raise ValueError("at least two classes are required")
    return arr


def _mi_bc_codes(codes: np.ndarray, y_idx: np.ndarray, n_classes: int) -> float:
    """Bias-corrected mutual information in nats between integer codes and y."""
    codes = np.asarray(codes, dtype=int)
    y_idx = np.asarray(y_idx, dtype=int)
    n = len(y_idx)
    if n == 0:
        return 0.0
    _, inv_codes = np.unique(codes, return_inverse=True)
    n_states = int(inv_codes.max()) + 1 if len(inv_codes) else 0
    if n_states <= 1:
        return 0.0
    joint = np.zeros((n_states, n_classes), dtype=float)
    np.add.at(joint, (inv_codes, y_idx), 1.0)
    row = joint.sum(axis=1)
    col = joint.sum(axis=0)
    p = joint / n
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.sum(np.where(
            p > 0,
            p * np.log((p * n * n) / (row[:, None] * col[None, :])),
            0.0,
        ))
    states_used = int(np.count_nonzero(row > 0))
    correction = (states_used - 1.0) * (n_classes - 1.0) / (2.0 * n)
    return float(max(0.0, mi - correction))


def _binary_mi_bc_vectorized(R: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """Bias-corrected MI between all binary rule columns and a binary target."""
    R = np.asarray(R, dtype=bool)
    y_bin = np.asarray(y_bin, dtype=bool)
    n = len(y_bin)
    n1 = int(y_bin.sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return np.zeros(R.shape[1], dtype=float)
    r1 = R.sum(axis=0).astype(float)
    tp = (R & y_bin[:, None]).sum(axis=0).astype(float)
    fn = n1 - tp
    fp = r1 - tp
    tn = n0 - fp

    def term(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, (a / n) * np.log((a * n) / (b * c)), 0.0)

    mi = (
        term(tp, r1, n1) + term(fp, r1, n0)
        + term(fn, n - r1, n1) + term(tn, n - r1, n0)
    )
    rows_used = 1.0 + ((r1 > 0) & (r1 < n)).astype(float)
    correction = (rows_used - 1.0) / (2.0 * n)
    return np.maximum(0.0, mi - correction)


def _multiclass_mi_bc_vectorized(
    R: np.ndarray, y_idx: np.ndarray, n_classes: int
) -> np.ndarray:
    R = np.asarray(R, dtype=bool)
    n = len(y_idx)
    n_c = np.bincount(y_idx, minlength=n_classes).astype(float)
    k = np.zeros((R.shape[1], n_classes), dtype=float)
    for c in range(n_classes):
        mask = y_idx == c
        if mask.any():
            k[:, c] = R[mask].sum(axis=0)
    cnt = np.empty((R.shape[1], 2, n_classes), dtype=float)
    cnt[:, 1, :] = k
    cnt[:, 0, :] = n_c[None, :] - k
    row = cnt.sum(axis=2)
    col = cnt.sum(axis=1)
    p = cnt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.sum(np.where(
            p > 0,
            p * np.log((p * n * n) / (row[:, :, None] * col[:, None, :])),
            0.0,
        ), axis=(1, 2))
    r1 = row[:, 1]
    rows_used = 1.0 + ((r1 > 0) & (r1 < n)).astype(float)
    correction = (rows_used - 1.0) * (n_classes - 1.0) / (2.0 * n)
    return np.maximum(0.0, mi - correction)


def _greedy_select(
    R: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    pool: Sequence[int],
    *,
    max_features: int,
    lambda_cost: float,
    min_gain: float,
    costs: np.ndarray,
) -> tuple[list[int], list[dict[str, float]]]:
    """Forward selection maximizing I_bc(Y; R_S) - lambda * cost(S)."""
    remaining = set(int(v) for v in pool)
    selected: list[int] = []
    history: list[dict[str, float]] = []
    n = len(y_idx)
    current_codes = np.zeros(n, dtype=int)
    current_cost = 0.0
    current_obj = 0.0
    for _ in range(max_features):
        best = None
        for m in sorted(remaining):
            new_codes = (current_codes << 1) | R[:, m].astype(int)
            mi = _mi_bc_codes(new_codes, y_idx, n_classes)
            objective = mi - lambda_cost * (current_cost + float(costs[m]))
            if best is None or objective > best[0] + 1e-15:
                best = (objective, mi, m, new_codes)
        if best is None:
            break
        objective, mi, m, new_codes = best
        if objective <= current_obj + min_gain:
            break
        selected.append(int(m))
        current_codes = new_codes
        current_cost += float(costs[m])
        current_obj = objective
        remaining.remove(m)
        history.append({
            "rule_id": int(m),
            "mi_bc_nats": float(mi),
            "objective": float(objective),
            "cumulative_cost": float(current_cost),
        })
    return selected, history


def _extract_tree_rules(
    tree: DecisionTreeClassifier, feature_names: Sequence[str]
) -> list[tuple[tuple[int, str, float], ...]]:
    """Extract all non-empty root-to-leaf conjunction paths."""
    t = tree.tree_
    paths: list[tuple[tuple[int, str, float], ...]] = []
    stack: list[tuple[int, tuple[tuple[int, str, float], ...]]] = [(0, ())]
    while stack:
        node, literals = stack.pop()
        left = int(t.children_left[node])
        right = int(t.children_right[node])
        if left == -1 and right == -1:
            if literals:
                paths.append(literals)
            continue
        feat = int(t.feature[node])
        threshold = float(t.threshold[node])
        stack.append((right, literals + ((feat, ">", threshold),)))
        stack.append((left, literals + ((feat, "<=", threshold),)))
    return paths


def _rule_mask(X: np.ndarray, literals: Sequence[tuple[int, str, float]]) -> np.ndarray:
    mask = np.ones(len(X), dtype=bool)
    for feat, op, threshold in literals:
        if op == "<=":
            mask &= X[:, feat] <= threshold
        elif op == ">":
            mask &= X[:, feat] > threshold
        else:
            raise ValueError(f"unknown literal operator {op!r}")
    return mask


@dataclass(frozen=True)
class Characteristic:
    characteristic_id: int
    literals: tuple[tuple[int, str, float], ...]
    involved_features: tuple[int, ...]
    name: str
    cost: float = 1.0


class BeaconCD:
    """Class-descriptive audit using individual binary rule characteristics."""

    def __init__(
        self,
        *,
        quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
        tree_depth_pair: int = 2,
        tree_depth_class: int = 3,
        min_tree_leaf: int = 3,
        alpha: float = 1.0,
        max_pair_features: int = 5,
        max_class_features: int = 5,
        max_global_features: int = 5,
        lambda_cost: float = 0.01,
        min_gain: float = 0.0,
        min_support_count: int = 3,
        pool_size: int = 80,
        adaptive_budget: int = 3,
        adaptive_pool_size: int = 80,
        stability_splits: int = 5,
        stability_fraction: float = 0.8,
        logistic_C: float = 1.0,
        seed: int = 20261220,
    ):
        qs = tuple(float(q) for q in quantiles)
        if len(qs) == 0 or any(not 0.0 < q < 1.0 for q in qs):
            raise ValueError("quantiles must be non-empty and in (0, 1)")
        if not isinstance(tree_depth_pair, (int, np.integer)) or tree_depth_pair < 1:
            raise ValueError("tree_depth_pair must be a positive integer")
        if not isinstance(tree_depth_class, (int, np.integer)) or tree_depth_class < 1:
            raise ValueError("tree_depth_class must be a positive integer")
        if not isinstance(min_tree_leaf, (int, np.integer)) or min_tree_leaf < 1:
            raise ValueError("min_tree_leaf must be a positive integer")
        if not 0.0 < float(alpha):
            raise ValueError("alpha must be positive")
        for name in (
            "max_pair_features", "max_class_features", "max_global_features",
            "min_support_count", "pool_size", "adaptive_budget",
            "adaptive_pool_size", "stability_splits",
        ):
            value = locals()[name]
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if lambda_cost < 0.0 or min_gain < 0.0:
            raise ValueError("lambda_cost and min_gain must be non-negative")
        if not 0.5 < float(stability_fraction) <= 1.0:
            raise ValueError("stability_fraction must be in (0.5, 1]")
        if logistic_C <= 0.0:
            raise ValueError("logistic_C must be positive")

        self.quantiles = qs
        self.tree_depth_pair = int(tree_depth_pair)
        self.tree_depth_class = int(tree_depth_class)
        self.min_tree_leaf = int(min_tree_leaf)
        self.alpha = float(alpha)
        self.max_pair_features = int(max_pair_features)
        self.max_class_features = int(max_class_features)
        self.max_global_features = int(max_global_features)
        self.lambda_cost = float(lambda_cost)
        self.min_gain = float(min_gain)
        self.min_support_count = int(min_support_count)
        self.pool_size = int(pool_size)
        self.adaptive_budget = int(adaptive_budget)
        self.adaptive_pool_size = int(adaptive_pool_size)
        self.stability_splits = int(stability_splits)
        self.stability_fraction = float(stability_fraction)
        self.logistic_C = float(logistic_C)
        self.seed = int(seed)
        self._fitted = False

    def get_params(self) -> dict[str, Any]:
        return {
            "quantiles": list(self.quantiles),
            "tree_depth_pair": self.tree_depth_pair,
            "tree_depth_class": self.tree_depth_class,
            "min_tree_leaf": self.min_tree_leaf,
            "alpha": self.alpha,
            "max_pair_features": self.max_pair_features,
            "max_class_features": self.max_class_features,
            "max_global_features": self.max_global_features,
            "lambda_cost": self.lambda_cost,
            "min_gain": self.min_gain,
            "min_support_count": self.min_support_count,
            "pool_size": self.pool_size,
            "adaptive_budget": self.adaptive_budget,
            "adaptive_pool_size": self.adaptive_pool_size,
            "stability_splits": self.stability_splits,
            "stability_fraction": self.stability_fraction,
            "logistic_C": self.logistic_C,
            "seed": self.seed,
        }

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")

    def _build_library(
        self,
        X: np.ndarray,
        y_idx: np.ndarray,
        n_classes: int,
        feature_names: Sequence[str],
    ) -> list[Characteristic]:
        n_samples, n_features = X.shape
        raw_literals: list[tuple[tuple[int, str, float], ...]] = []

        # Single-feature quantile threshold rules (both directions).
        for j in range(n_features):
            col = X[:, j]
            thresholds = np.unique(np.quantile(col, self.quantiles))
            for t in thresholds:
                if not np.isfinite(t):
                    continue
                raw_literals.append(((j, ">", float(t)),))
                raw_literals.append(((j, "<=", float(t)),))

        def add_paths(paths):
            raw_literals.extend(paths)

        # Class-vs-rest conjunction paths.
        for c in range(n_classes):
            y_bin = (y_idx == c).astype(int)
            if len(np.unique(y_bin)) < 2:
                continue
            tree = DecisionTreeClassifier(
                max_depth=self.tree_depth_class,
                min_samples_leaf=self.min_tree_leaf,
                random_state=self.seed,
            )
            tree.fit(X, y_bin)
            add_paths(_extract_tree_rules(tree, feature_names))

        # Pair-specific conjunction paths (both directions / all leaves).
        for a in range(n_classes):
            for b in range(a + 1, n_classes):
                mask = (y_idx == a) | (y_idx == b)
                if mask.sum() < 2:
                    continue
                y_pair = (y_idx[mask] == a).astype(int)
                if len(np.unique(y_pair)) < 2:
                    continue
                tree = DecisionTreeClassifier(
                    max_depth=self.tree_depth_pair,
                    min_samples_leaf=self.min_tree_leaf,
                    random_state=self.seed,
                )
                tree.fit(X[mask], y_pair)
                add_paths(_extract_tree_rules(tree, feature_names))

        # Deduplicate paths canonically and keep rules with enough support.
        seen: set[tuple[tuple[int, str, float], ...]] = set()
        chars: list[Characteristic] = []
        for lits in raw_literals:
            key = tuple(sorted((int(f), str(op), float(t))
                                for f, op, t in lits))
            if key in seen:
                continue
            seen.add(key)
            mask = _rule_mask(X, key)
            pos = int(mask.sum())
            if pos < self.min_support_count or n_samples - pos < self.min_support_count:
                continue
            involved = tuple(sorted({int(f) for f, _, _ in key}))
            text_parts = []
            for f, op, t in key:
                text_parts.append(f"{feature_names[f]} {op} {t:.6g}")
            name = " AND ".join(text_parts) if text_parts else "(empty)"
            chars.append(Characteristic(
                characteristic_id=len(chars),
                literals=tuple((int(f), str(op), float(t)) for f, op, t in key),
                involved_features=involved,
                name=name,
                cost=float(max(1, len(involved))),
            ))
        if not chars:
            raise ValueError("no non-degenerate rule characteristics were built")
        return chars

    def _transform_unchecked(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.n_features_:
            raise ValueError(f"X must be 2-D with {self.n_features_} columns")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        out = np.zeros((len(arr), len(self.library_)), dtype=bool)
        for m, c in enumerate(self.library_):
            out[:, m] = _rule_mask(arr, c.literals)
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._transform_unchecked(X)

    def _characteristic_stats(
        self, R: np.ndarray, y_idx: np.ndarray, n_classes: int
    ) -> dict[str, np.ndarray]:
        n_samples, n_chars = R.shape
        n_c = np.bincount(y_idx, minlength=n_classes).astype(float)
        pos = np.zeros((n_classes, n_chars), dtype=float)
        for c in range(n_classes):
            mask = y_idx == c
            if mask.any():
                pos[c] = R[mask].sum(axis=0)
        total_pos = pos.sum(axis=0)
        p1 = (pos + self.alpha) / (n_c[:, None] + 2.0 * self.alpha)
        p_rest = (
            (total_pos[None, :] - pos + self.alpha)
            / (n_samples - n_c[:, None] + 2.0 * self.alpha)
        )
        uncertainty = np.sqrt(
            p1 * (1.0 - p1) / (n_c[:, None] + 2.0 * self.alpha + 1.0)
        )
        rng = np.random.default_rng(self.seed)
        p_reps = np.zeros((self.stability_splits, n_classes, n_chars), dtype=float)
        for b in range(self.stability_splits):
            sub_sets = []
            for c in range(n_classes):
                idx_c = np.flatnonzero(y_idx == c)
                k = max(2, int(round(self.stability_fraction * len(idx_c))))
                k = min(k, len(idx_c))
                sub_sets.append(rng.choice(idx_c, size=k, replace=False))
            sub = np.concatenate(sub_sets)
            R_sub = R[sub]
            y_sub = y_idx[sub]
            for c in range(n_classes):
                mask = y_sub == c
                nsub = int(mask.sum())
                if nsub == 0:
                    p_reps[b, c] = p1[c]
                else:
                    p_reps[b, c] = (
                        R_sub[mask].sum(axis=0) + self.alpha
                    ) / (nsub + 2.0 * self.alpha)
        stability_std = np.std(p_reps, axis=0)
        return {
            "n_c": n_c,
            "pos": pos,
            "p1": p1,
            "p_rest": p_rest,
            "uncertainty": uncertainty,
            "stability_std": stability_std,
        }

    def _select_pool_binary(
        self, R: np.ndarray, y_bin: np.ndarray
    ) -> list[int]:
        mi_scores = _binary_mi_bc_vectorized(R, y_bin)
        r1 = R.sum(axis=0)
        n = len(y_bin)
        valid = (
            (r1 >= self.min_support_count)
            & (n - r1 >= self.min_support_count)
        )
        order = [int(i) for i in np.argsort(-mi_scores, kind="stable")
                 if valid[i]]
        if not order:
            order = [int(i) for i in np.argsort(-mi_scores, kind="stable")]
        return order[: self.pool_size]

    def _select_pool_multiclass(
        self, R: np.ndarray, y_idx: np.ndarray, n_classes: int
    ) -> list[int]:
        mi_scores = _multiclass_mi_bc_vectorized(R, y_idx, n_classes)
        r1 = R.sum(axis=0)
        n = len(y_idx)
        valid = (
            (r1 >= self.min_support_count)
            & (n - r1 >= self.min_support_count)
        )
        order = [int(i) for i in np.argsort(-mi_scores, kind="stable")
                 if valid[i]]
        if not order:
            order = [int(i) for i in np.argsort(-mi_scores, kind="stable")]
        return order[: self.pool_size]

    def _fit_logistic_pair(
        self, R: np.ndarray, y_idx: np.ndarray, a: int, b: int,
        selected: Sequence[int]
    ) -> tuple[float, np.ndarray]:
        mask = (y_idx == a) | (y_idx == b)
        if not np.any(mask) or not np.any(y_idx[mask] == a) or not np.any(y_idx[mask] == b):
            return 0.0, np.zeros(len(selected), dtype=float)
        y_bin = (y_idx[mask] == a).astype(int)
        if len(selected) == 0:
            p = float(np.clip(y_bin.mean(), 1e-6, 1.0 - 1e-6))
            return float(np.log(p / (1.0 - p))), np.zeros(0, dtype=float)
        X_pair = R[mask][:, list(selected)].astype(float)
        if np.allclose(X_pair, X_pair[0]):
            p = float(np.clip(y_bin.mean(), 1e-6, 1.0 - 1e-6))
            return float(np.log(p / (1.0 - p))), np.zeros(len(selected), dtype=float)
        lr = LogisticRegression(
            C=self.logistic_C, max_iter=2000, solver="lbfgs",
            fit_intercept=True, random_state=self.seed,
        )
        lr.fit(X_pair, y_bin)
        coef = np.asarray(lr.coef_, dtype=float).reshape(-1)
        intercept = float(np.asarray(lr.intercept_, dtype=float).reshape(-1)[0])
        return intercept, coef

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> "BeaconCD":
        X = _validate_matrix(X)
        y = _validate_labels(y, len(X))
        names = (
            [str(v) for v in feature_names]
            if feature_names is not None
            else [f"feature_{j}" for j in range(X.shape[1])]
        )
        if len(names) != X.shape[1]:
            raise ValueError("feature_names must match the number of columns of X")
        self.feature_names_ = names
        self.n_features_ = int(X.shape[1])
        self.classes_ = np.unique(y)
        self.n_classes_ = int(len(self.classes_))
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray([self.class_index_[int(v)] for v in y], dtype=int)
        self.n_samples_ = int(len(y_idx))

        self.library_ = self._build_library(X, y_idx, self.n_classes_, names)
        self.n_characteristics_ = len(self.library_)
        self.char_cost_ = np.asarray(
            [c.cost for c in self.library_], dtype=float
        )
        R = self._transform_unchecked(X)
        self.stats_ = self._characteristic_stats(R, y_idx, self.n_classes_)
        self.p1_ = self.stats_["p1"]
        self.p_rest_ = self.stats_["p_rest"]
        self.uncertainty_ = self.stats_["uncertainty"]
        self.stability_std_ = self.stats_["stability_std"]
        self.n_c_ = self.stats_["n_c"].astype(int)

        self.pair_sets_: dict[tuple[int, int], list[int]] = {}
        self.pair_pools_: dict[tuple[int, int], list[int]] = {}
        self.pair_selection_history_: dict[tuple[int, int], list[dict[str, float]]] = {}
        self.pair_logistic_: dict[tuple[int, int], dict[int, tuple[float, np.ndarray]]] = {}
        self.class_sets_: dict[int, list[int]] = {}
        self.class_selection_history_: dict[int, list[dict[str, float]]] = {}
        for a in range(self.n_classes_):
            for b in range(a + 1, self.n_classes_):
                mask = (y_idx == a) | (y_idx == b)
                y_pair = (y_idx[mask] == a).astype(int)
                R_pair = R[mask]
                pool = self._select_pool_binary(R_pair, y_pair)
                selected, history = _greedy_select(
                    R_pair, y_pair, 2, pool,
                    max_features=self.max_pair_features,
                    lambda_cost=self.lambda_cost,
                    min_gain=self.min_gain,
                    costs=self.char_cost_,
                )
                if not selected and pool:
                    selected = [int(pool[0])]
                key = (a, b)
                self.pair_sets_[key] = selected
                self.pair_pools_[key] = list(dict.fromkeys(
                    list(selected) + list(pool[:self.adaptive_pool_size])
                ))
                self.pair_selection_history_[key] = history
                if selected:
                    self.pair_logistic_[key] = {
                        k: self._fit_logistic_pair(R, y_idx, a, b, selected[:k])
                        for k in range(1, len(selected) + 1)
                    }
                else:
                    self.pair_logistic_[key] = {0: (0.0, np.zeros(0, dtype=float))}
            mask = y_idx == a
            y_cls = mask.astype(int)
            pool = self._select_pool_binary(R, y_cls)
            selected, history = _greedy_select(
                R, y_cls, 2, pool,
                max_features=self.max_class_features,
                lambda_cost=self.lambda_cost,
                min_gain=self.min_gain,
                costs=self.char_cost_,
            )
            if not selected and pool:
                selected = [int(pool[0])]
            self.class_sets_[a] = selected
            self.class_selection_history_[a] = history

        global_pool = self._select_pool_multiclass(R, y_idx, self.n_classes_)
        global_selected, global_hist = _greedy_select(
            R, y_idx, self.n_classes_, global_pool,
            max_features=self.max_global_features,
            lambda_cost=self.lambda_cost,
            min_gain=self.min_gain,
            costs=self.char_cost_,
        )
        if not global_selected and global_pool:
            global_selected = [int(global_pool[0])]
        self.global_set_ = global_selected
        self.global_selection_history_ = global_hist
        self.global_pool_ = global_pool
        self._fitted = True
        return self

    def characteristic_names(self) -> list[str]:
        self._check_fitted()
        return [c.name for c in self.library_]

    def explain_characteristic(self, m: int, fires: bool) -> dict[str, Any]:
        self._check_fitted()
        c = self.library_[int(m)]
        return {
            "characteristic_id": int(m),
            "name": c.name,
            "literals": [
                {"feature_index": int(f), "feature_name": self.feature_names_[f],
                 "op": op, "threshold": float(t)}
                for f, op, t in c.literals
            ],
            "involved_features": list(c.involved_features),
            "cost": float(c.cost),
            "fires": bool(fires),
        }

    def selection_summary(self) -> dict[str, Any]:
        self._check_fitted()
        pair_sizes = [len(v) for v in self.pair_sets_.values()]
        class_sizes = [len(v) for v in self.class_sets_.values()]
        return {
            "n_characteristics": int(self.n_characteristics_),
            "n_classes": int(self.n_classes_),
            "n_pair_descriptions": len(self.pair_sets_),
            "pair_set_sizes": pair_sizes,
            "pair_set_size_min": int(min(pair_sizes)) if pair_sizes else 0,
            "pair_set_size_max": int(max(pair_sizes)) if pair_sizes else 0,
            "pair_set_size_mean": float(np.mean(pair_sizes)) if pair_sizes else 0.0,
            "class_set_sizes": class_sizes,
            "class_set_size_min": int(min(class_sizes)) if class_sizes else 0,
            "class_set_size_max": int(max(class_sizes)) if class_sizes else 0,
            "class_set_size_mean": float(np.mean(class_sizes)) if class_sizes else 0.0,
            "global_set_size": len(self.global_set_),
            "global_set": list(self.global_set_),
            "mean_rule_literals": float(np.mean([
                len(c.literals) for c in self.library_
            ])),
            "mean_uncertainty": float(self.uncertainty_.mean()),
            "mean_stability_std": float(self.stability_std_.mean()),
            "pair_sets": {
                f"{a}_{b}": list(v) for (a, b), v in self.pair_sets_.items()
            },
            "class_sets": {str(k): list(v) for k, v in self.class_sets_.items()},
            "pair_selection_history": {
                f"{a}_{b}": hist
                for (a, b), hist in self.pair_selection_history_.items()
            },
            "class_selection_history": {
                str(k): hist for k, hist in self.class_selection_history_.items()
            },
            "global_selection_history": self.global_selection_history_,
        }

    def _resolve_base_predictions(
        self,
        base_proba: np.ndarray | None,
        base_pred: np.ndarray | None,
        n_samples: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if base_proba is not None:
            proba = np.asarray(base_proba, dtype=float)
            if proba.ndim != 2 or proba.shape != (n_samples, self.n_classes_):
                raise ValueError("base_proba must be [n_samples, n_classes]")
            if not np.isfinite(proba).all():
                raise ValueError("base_proba must be finite")
            pred_idx = np.argmax(proba, axis=1).astype(int)
            competitor = np.empty(n_samples, dtype=int)
            for i in range(n_samples):
                row = proba[i].copy()
                row[pred_idx[i]] = -np.inf
                competitor[i] = int(np.argmax(row))
            return pred_idx, competitor
        if base_pred is None:
            raise ValueError("either base_proba or base_pred must be provided")
        pred_idx = np.asarray(base_pred, dtype=int).reshape(-1)
        if len(pred_idx) != n_samples:
            raise ValueError("base_pred must have length n_samples")
        priors = self.n_c_ / max(1, self.n_c_.sum())
        competitor = np.empty(n_samples, dtype=int)
        for i in range(n_samples):
            row = priors.copy()
            row[pred_idx[i]] = -np.inf
            competitor[i] = int(np.argmax(row))
        return pred_idx, competitor

    def audit(
        self,
        X: np.ndarray,
        base_proba: np.ndarray | None = None,
        base_pred: np.ndarray | None = None,
        *,
        mode: str = "static_pairwise",
        aggregation: str = "llr",
        budget: int | None = None,
        strong_threshold: float = 0.5,
        return_explanations: bool = False,
    ) -> dict[str, Any]:
        """Audit external predictions with a BEACON-CD description mode."""
        self._check_fitted()
        R = self.transform(X)
        arr_X = np.asarray(X, dtype=np.float64)
        n = len(R)
        pred_idx, competitor = self._resolve_base_predictions(
            base_proba, base_pred, n
        )
        if mode not in {
            "static_pairwise", "adaptive_pairwise", "global", "class_specific"
        }:
            raise ValueError(f"unknown audit mode: {mode!r}")
        if aggregation not in {"llr", "logistic"}:
            raise ValueError("aggregation must be 'llr' or 'logistic'")
        if aggregation == "logistic" and mode != "static_pairwise":
            raise ValueError("logistic aggregation is implemented for static_pairwise")
        if budget is not None and budget < 1:
            raise ValueError("budget must be a positive integer")
        eff_budget = int(budget) if budget is not None else None

        risks = np.zeros(n, dtype=float)
        support_pred = np.zeros(n, dtype=float)
        support_alt = np.zeros(n, dtype=float)
        checks = np.zeros(n, dtype=int)
        weighted_checks = np.zeros(n, dtype=float)
        categories = np.empty(n, dtype=object)
        explanations: list[dict[str, Any]] = []

        def _h(p: np.ndarray | float) -> np.ndarray:
            p = np.asarray(p, dtype=float)
            return np.where(
                (p > 0.0) & (p < 1.0),
                -p * np.log(np.clip(p, 1e-300, 1.0))
                - (1.0 - p) * np.log(np.clip(1.0 - p, 1e-300, 1.0)),
                0.0,
            )

        def _status(sp: float, sa: float) -> str:
            strong_p = sp > strong_threshold
            strong_a = sa > strong_threshold
            if strong_p and not strong_a:
                return "consistent"
            if strong_p and strong_a:
                return "ambiguous"
            if strong_a and not strong_p:
                return "potential_error"
            return "insufficient_knowledge"

        for i in range(n):
            pred = int(pred_idx[i])
            comp = int(competitor[i])
            row_fires = R[i]
            a, b = (pred, comp) if pred < comp else (comp, pred)

            def detail_for(mid: int, llr: float) -> dict[str, Any]:
                info = self.explain_characteristic(mid, bool(row_fires[mid]))
                info["literals"] = [
                    {
                        **lit,
                        "value": float(arr_X[i, lit["feature_index"]]),
                    }
                    for lit in info["literals"]
                ]
                info["llr_favor_predicted"] = float(llr)
                return info

            if mode in ("static_pairwise", "global"):
                chars = (
                    list(self.global_set_) if mode == "global"
                    else list(self.pair_sets_[(a, b)])
                )
                if eff_budget is not None:
                    chars = chars[:eff_budget]
                if aggregation == "logistic":
                    c0, coef = self.pair_logistic_[(a, b)][len(chars)]
                    bits = row_fires[chars].astype(float) if chars else np.zeros(0)
                    score_ab = float(c0 + np.dot(coef, bits))
                    score_pred = score_ab if pred == a else -score_ab
                    sp = float(max(score_pred, 0.0))
                    sa = float(max(-score_pred, 0.0))
                    risk = float(sa - sp)
                    llrs = [0.0] * len(chars)
                else:
                    llrs = []
                    for m in chars:
                        mid = int(m)
                        q_i = float(self.p1_[pred, mid])
                        q_j = float(self.p1_[comp, mid])
                        bit = bool(row_fires[mid])
                        llrs.append(float(
                            np.log(q_i / q_j) if bit
                            else np.log((1.0 - q_i) / (1.0 - q_j))
                        ))
                    sp = float(np.sum([max(v, 0.0) for v in llrs]))
                    sa = float(np.sum([max(-v, 0.0) for v in llrs]))
                    risk = float(sa - sp)
                if return_explanations:
                    explanations.append({
                        "predicted_index": pred,
                        "competitor_index": comp,
                        "chosen": [
                            detail_for(int(m), float(llr))
                            for m, llr in zip(chars, llrs)
                        ],
                        "support_predicted": sp,
                        "support_alternative": sa,
                        "risk": risk,
                    })
                n_checks = len(chars)
                w_checks = float(sum(self.char_cost_[int(m)] for m in chars))

            elif mode == "adaptive_pairwise":
                pool = list(self.pair_pools_[(a, b)])
                if not pool:
                    pool = list(self.pair_sets_[(a, b)])
                max_checks = (
                    eff_budget if eff_budget is not None else self.adaptive_budget
                )
                max_checks = min(max_checks, len(pool))
                p_pred = 0.5
                used: set[int] = set()
                chosen: list[int] = []
                for _ in range(max_checks):
                    available = [m for m in pool if m not in used]
                    if not available:
                        break
                    idxs = np.asarray(available, dtype=int)
                    q_i = self.p1_[pred, idxs]
                    q_j = self.p1_[comp, idxs]
                    w1 = p_pred * q_i + (1.0 - p_pred) * q_j
                    w0 = 1.0 - w1
                    with np.errstate(divide="ignore", invalid="ignore"):
                        post1 = np.where(w1 > 0.0, p_pred * q_i / w1, p_pred)
                        post0 = np.where(
                            w0 > 0.0, p_pred * (1.0 - q_i) / w0, p_pred
                        )
                    exp_h = w1 * _h(post1) + w0 * _h(post0)
                    mi = float(_h(p_pred)) - exp_h
                    score = mi / self.char_cost_[idxs]
                    best_pos = int(np.argmax(score))
                    if score[best_pos] <= 1e-12:
                        break
                    m = int(idxs[best_pos])
                    used.add(m)
                    chosen.append(m)
                    p_pred = float(
                        post1[best_pos] if bool(row_fires[m]) else post0[best_pos]
                    )
                llrs = []
                for m in chosen:
                    mid = int(m)
                    q_i = float(self.p1_[pred, mid])
                    q_j = float(self.p1_[comp, mid])
                    bit = bool(row_fires[mid])
                    llrs.append(float(
                        np.log(q_i / q_j) if bit
                        else np.log((1.0 - q_i) / (1.0 - q_j))
                    ))
                sp = float(np.sum([max(v, 0.0) for v in llrs]))
                sa = float(np.sum([max(-v, 0.0) for v in llrs]))
                risk = float(1.0 - p_pred)
                if return_explanations:
                    explanations.append({
                        "predicted_index": pred,
                        "competitor_index": comp,
                        "chosen": [
                            detail_for(int(m), float(llr))
                            for m, llr in zip(chosen, llrs)
                        ],
                        "support_predicted": sp,
                        "support_alternative": sa,
                        "risk": risk,
                    })
                n_checks = len(chosen)
                w_checks = float(sum(self.char_cost_[int(m)] for m in chosen))

            else:  # class_specific
                def class_score(c: int) -> tuple[float, list[int]]:
                    ch = list(self.class_sets_[c])
                    if eff_budget is not None:
                        ch = ch[:eff_budget]
                    vals = []
                    for m in ch:
                        mid = int(m)
                        p_c = float(self.p1_[c, mid])
                        p_r = float(self.p_rest_[c, mid])
                        bit = bool(row_fires[mid])
                        vals.append(
                            np.log(p_c / p_r) if bit
                            else np.log((1.0 - p_c) / (1.0 - p_r))
                        )
                    return (float(np.sum(vals)) if vals else 0.0), ch

                score_pred, ch_pred = class_score(pred)
                score_comp, ch_comp = class_score(comp)
                sp = float(max(score_pred, 0.0))
                sa = float(max(score_comp, 0.0))
                risk = float(sa - sp)
                union_chars = sorted(set(ch_pred) | set(ch_comp))
                n_checks = len(union_chars)
                w_checks = float(sum(self.char_cost_[m] for m in union_chars))
                if return_explanations:
                    explanations.append({
                        "predicted_index": pred,
                        "competitor_index": comp,
                        "chosen": [],
                        "class_scores": {
                            "predicted": float(score_pred),
                            "competitor": float(score_comp),
                        },
                        "support_predicted": sp,
                        "support_alternative": sa,
                        "risk": risk,
                    })

            risks[i] = risk
            support_pred[i] = sp
            support_alt[i] = sa
            checks[i] = n_checks
            weighted_checks[i] = w_checks
            categories[i] = _status(sp, sa)

        out: dict[str, Any] = {
            "risk": risks,
            "support_predicted": support_pred,
            "support_alternative": support_alt,
            "checks": checks,
            "weighted_checks": weighted_checks,
            "categories": categories,
            "predicted_index": pred_idx,
            "competitor_index": competitor,
            "mode": mode,
            "aggregation": aggregation,
            "mean_checks": float(checks.mean()) if n else 0.0,
            "mean_weighted_checks": float(weighted_checks.mean()) if n else 0.0,
        }
        if return_explanations:
            out["explanations"] = explanations
        return out
