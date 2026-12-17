"""Nested TRAIN-only feature selection with sparse group regularization.

The 21 used candidate columns are grouped by interpretation. A sparse group
lasso logistic model (group L2 + within-group L1) is fitted after train-only
standardization. Regularization strength is chosen by grouped cross-validation
over whole participants; outer folds keep the whole selection step inside
their training participants. No TEST data or TEST labels enter this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Compact columns correspond to FEATURE_COLUMNS = 0..18, 23, 24.
GROUPS = (
    ("size", (0,)),
    ("membership", tuple(range(1, 11))),
    ("support", (11, 12)),
    ("prior_gain", (13, 14, 15)),
    ("component_gain", (16, 17, 18)),
    ("geometry_summary", (19, 20)),
)
N_COMPACT = 21
DEFAULT_ALPHAS = (0.0, 0.5, 1.0)
DEFAULT_LAMBDAS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def _validate_groups(groups, n_features):
    flat = [int(i) for _, cols in groups for i in cols]
    if (sorted(flat) != list(range(n_features))
        or any(not cols for _, cols in groups)):
        raise ValueError("groups must partition all compact columns")


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("binary vector required")
    pos = int(np.sum(y == 1))
    neg = len(y) - pos
    if not pos or not neg:
        raise ValueError("both classes required")
    w = np.where(y == 1, .5 / pos, .5 / neg)
    return w / w.sum()


def _sigmoid(z):
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    ez = np.exp(z[~positive])
    out[~positive] = ez / (1.0 + ez)
    return out


def _prox_group_l1(v, tau1, tau2, groups):
    out = np.zeros_like(v, dtype=float)
    for _, cols in groups:
        idx = list(cols)
        z = v[idx].copy()
        z = np.sign(z) * np.maximum(np.abs(z) - tau1, 0.0)
        norm = float(np.linalg.norm(z))
        if norm > tau2 and norm > 0:
            out[idx] = z * (1.0 - tau2 / norm)
    return out


@dataclass(frozen=True)
class SparseGroupLogistic:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    lam: float
    alpha: float
    n_iter: int
    converged: bool

    def predict_logit(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != N_COMPACT or not np.isfinite(x).all():
            raise ValueError("expected finite [N, 21] compact features")
        z = (x - self.mean) / self.scale
        return z @ self.coef + float(self.intercept)

    def selected(self, tol: float = 1e-8) -> tuple[int, ...]:
        return tuple(int(i) for i in np.flatnonzero(np.abs(self.coef) > tol))


def fit_sparse_group_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    lam: float,
    *,
    alpha: float = .5,
    groups=GROUPS,
    max_iter: int = 10000,
    tol: float = 1e-6,
    weights: np.ndarray | None = None,
) -> SparseGroupLogistic:
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    if (X.ndim != 2 or X.shape[1] != N_COMPACT or not len(X)
        or not np.isfinite(X).all() or y.shape != (len(X),)
        or not np.isin(y, (0, 1)).all()):
        raise ValueError("compact features and binary labels required")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("nonnegative lambda required")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("positive max_iter required")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("positive tol required")
    _validate_groups(groups, X.shape[1])
    y = y.astype(float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale = np.where(scale > 0, scale, 1.0)
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any() or not w.sum():
            raise ValueError("invalid sample weights")
        w = w / w.sum()
    if len(np.unique(y)) < 2:
        # Single-class training fold: only the intercept is identified.
        # Laplace smoothing keeps the held-out log-loss finite.
        pos = float(y.sum())
        prob = (pos + .5) / (len(y) + 1.)
        intercept = float(np.log(prob / (1. - prob)))
        return SparseGroupLogistic(mean, scale, np.zeros(X.shape[1], dtype=float),
                                   intercept, float(lam), float(alpha), 0, True)
    if weights is None:
        w = balanced_weights(y)
    Z = (X - mean) / scale
    beta = np.zeros(X.shape[1], dtype=float)
    intercept = 0.0
    extrap_beta = beta.copy()
    extrap_intercept = intercept
    momentum = 1.0
    step = 1.0
    tau1_factor = lam * (1.0 - alpha)
    tau2_factor = lam * alpha

    def smooth(b, b0):
        z = Z @ b + b0
        # log(1 + exp(z)) - y*z, stable.
        loss = np.logaddexp(0.0, z) - y * z
        return float(np.dot(w, loss))

    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        residual = w * (_sigmoid(Z @ extrap_beta + extrap_intercept) - y)
        grad_b = Z.T @ residual
        grad_b0 = float(np.sum(residual))
        smooth_old = smooth(extrap_beta, extrap_intercept)
        s = step
        while True:
            cand_b = _prox_group_l1(extrap_beta - s * grad_b,
                                    s * tau1_factor, s * tau2_factor, groups)
            cand_b0 = extrap_intercept - s * grad_b0
            diff_b = cand_b - extrap_beta
            diff_b0 = cand_b0 - extrap_intercept
            quad = (float(np.dot(grad_b, diff_b)) + grad_b0 * diff_b0
                    + (float(np.dot(diff_b, diff_b)) + diff_b0 * diff_b0)
                    / (2.0 * s))
            if smooth(cand_b, cand_b0) <= smooth_old + quad + 1e-12:
                break
            s *= .5
            if s < 1e-12:
                raise RuntimeError("sparse group line search failed")
        step = min(1.0, s * 1.2)
        # Adaptive FISTA restart when momentum points away from the proximal step.
        if ((float(np.dot(extrap_beta - cand_b, cand_b - beta))
             + (extrap_intercept - cand_b0) * (cand_b0 - intercept)) > 0):
            momentum = 1.0
            next_extrap_beta = cand_b.copy()
            next_extrap_intercept = cand_b0
        else:
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum)) / 2.0
            mix = (momentum - 1.0) / next_momentum
            next_extrap_beta = cand_b + mix * (cand_b - beta)
            next_extrap_intercept = cand_b0 + mix * (cand_b0 - intercept)
            momentum = next_momentum
        change = max(float(np.max(np.abs(cand_b - beta))),
                     abs(cand_b0 - intercept))
        beta, intercept = cand_b, cand_b0
        extrap_beta, extrap_intercept = next_extrap_beta, next_extrap_intercept
        if change < tol:
            converged = True
            break
    return SparseGroupLogistic(mean, scale, beta, float(intercept),
                               float(lam), float(alpha), int(n_iter), converged)


def _fold_loss(model, X, y, w):
    z = model.predict_logit(X)
    loss = np.logaddexp(0.0, z) - y * z
    return float(np.dot(w, loss) / w.sum())


def _balanced_or_none(y):
    return balanced_weights(y) if len(np.unique(y)) == 2 else None


def _choose_lambda(X, y, group_ids, lambdas, alpha, groups, max_iter, tol):
    groups_unique = sorted(map(int, np.unique(group_ids)))
    if len(groups_unique) < 2:
        raise ValueError("at least two participant groups required")
    losses = {}
    converged_fits = 0
    total_fits = 0
    for lam in lambdas:
        fold_losses = []
        for held in groups_unique:
            train = group_ids != held
            test = group_ids == held
            w_train = _balanced_or_none(y[train])
            model = fit_sparse_group_logistic(
                X[train], y[train], lam, alpha=alpha, groups=groups,
                max_iter=max_iter, tol=tol, weights=w_train)
            converged_fits += int(model.converged)
            total_fits += 1
            w_test = np.full(int(test.sum()), 1.0 / int(test.sum()))
            fold_losses.append(_fold_loss(model, X[test], y[test], w_test))
        losses[float(lam)] = float(np.mean(fold_losses))
    best = min(lambdas, key=lambda v: (round(losses[float(v)], 12), -float(v)))
    return float(best), losses, dict(
        total_fits=total_fits, converged_fits=converged_fits,
        all_converged=bool(converged_fits == total_fits))


def nested_group_selection(
    features: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    column_names: tuple[str, ...] | None = None,
    lambdas=DEFAULT_LAMBDAS,
    alpha: float = .5,
    groups=GROUPS,
    max_iter: int = 10000,
    tol: float = 1e-6,
) -> dict:
    """Outer leave-one-participant-out nested selection inside TRAIN.

    Within every outer training set, lambda is selected by an inner grouped CV
    over the remaining participants. The final model repeats grouped CV on all
    participants. Returns feature-selection stability and computation counts.
    """
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels)
    group_ids = np.asarray(group_ids)
    if (X.ndim != 2 or X.shape[1] != N_COMPACT
        or y.shape != (len(X),) or group_ids.shape != (len(X),)
        or not np.isfinite(X).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("compact features, binary labels and groups required")
    lambdas = tuple(sorted({float(v) for v in lambdas}))
    if not lambdas or any(not np.isfinite(v) or v < 0 for v in lambdas):
        raise ValueError("invalid lambda grid")
    unique = sorted(map(int, np.unique(group_ids)))
    if len(unique) < 3:
        raise ValueError("at least three participant groups required for nested CV")
    if column_names is None:
        column_names = tuple(f"c{i}" for i in range(N_COMPACT))
    if len(column_names) != N_COMPACT:
        raise ValueError("column names must match 21 compact columns")
    folds = []
    fit_count = 0
    converged_fits = 0
    for held in unique:
        outer_train = group_ids != held
        outer_test = group_ids == held
        lam_outer, inner_losses, inner_conv = _choose_lambda(
            X[outer_train], y[outer_train], group_ids[outer_train],
            lambdas, alpha, groups, max_iter, tol)
        fit_count += inner_conv["total_fits"]
        converged_fits += inner_conv["converged_fits"]
        w_train = _balanced_or_none(y[outer_train])
        model = fit_sparse_group_logistic(
            X[outer_train], y[outer_train], lam_outer, alpha=alpha,
            groups=groups, max_iter=max_iter, tol=tol, weights=w_train)
        fit_count += 1
        converged_fits += int(model.converged)
        w_test = np.full(int(outer_test.sum()), 1.0 / int(outer_test.sum()))
        selected = model.selected()
        folds.append(dict(
            held_out_participant=int(held),
            lambda_chosen=lam_outer,
            inner_cv_losses=inner_losses,
            inner_cv_convergence=inner_conv,
            selected_compact=list(selected),
            selected_features=[column_names[i] for i in selected],
            heldout_log_loss=_fold_loss(model, X[outer_test], y[outer_test], w_test),
            converged=bool(model.converged),
        ))
    lam_full, cv_losses, full_conv = _choose_lambda(
        X, y, group_ids, lambdas, alpha, groups, max_iter, tol)
    fit_count += full_conv["total_fits"]
    converged_fits += full_conv["converged_fits"]
    w_full = _balanced_or_none(y)
    final_model = fit_sparse_group_logistic(
        X, y, lam_full, alpha=alpha, groups=groups,
        max_iter=max_iter, tol=tol, weights=w_full)
    fit_count += 1
    converged_fits += int(final_model.converged)
    final_selected = final_model.selected()
    frequency = {}
    for name in column_names:
        count = sum(name in fold["selected_features"] for fold in folds)
        if count:
            frequency[name] = count
    return dict(
        lambda_grid=list(lambdas), alpha=float(alpha), groups=groups,
        selected_final=list(final_selected),
        selected_features_final=[column_names[i] for i in final_selected],
        lambda_final=lam_full, final_cv_losses=cv_losses,
        final_cv_convergence=full_conv,
        final_model_converged=bool(final_model.converged),
        final_model_iterations=int(final_model.n_iter),
        outer_folds=folds,
        feature_frequency_in_outer_folds=frequency,
        computation=dict(
            logistic_fits=fit_count,
            converged_fits=converged_fits,
            all_fits_converged=bool(converged_fits == fit_count),
            lambda_grid_size=len(lambdas),
            participants=len(unique),
            max_iter=max_iter,
            tol=float(tol),
        ),
        model=final_model,
    )
