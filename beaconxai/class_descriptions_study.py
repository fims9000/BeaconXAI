"""Class-description study tools: representations, descriptions, transforms.

Internal-validation research iteration only.  Official TEST arrays are never
loaded by this module.  The previous BEACON-CD negative results are preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURE_KINDS_STAT = (
    "mean", "std", "min", "max", "rms", "mad", "q25", "q75",
    "fft0", "fft1", "fft2", "fft3",
)


# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------

class StatRepresentation:
    """12 generic per-channel statistical/spectral features."""

    name = "statistical"

    def __init__(self) -> None:
        self.feature_names_: list[str] = []
        self.n_features_: int = 0

    def fit(self, windows: np.ndarray, y: np.ndarray | None = None):
        arr = _validate_windows(windows)
        C = arr.shape[2]
        self.feature_names_ = [
            f"stat_{kind}_ch{ch}"
            for kind in FEATURE_KINDS_STAT
            for ch in range(C)
        ]
        self.n_features_ = len(self.feature_names_)
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        arr = _validate_windows(windows)
        mean = arr.mean(axis=1)
        std = arr.std(axis=1)
        mn = arr.min(axis=1)
        mx = arr.max(axis=1)
        rms = np.sqrt(np.mean(arr * arr, axis=1))
        mad = np.mean(np.abs(np.diff(arr, axis=1)), axis=1)
        q25 = np.quantile(arr, 0.25, axis=1)
        q75 = np.quantile(arr, 0.75, axis=1)
        spectrum = np.fft.rfft(arr, axis=1)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        nb = power.shape[1]
        bands = []
        for band in range(4):
            start = min(int(band * nb / 4), nb - 1)
            stop = min(max(int((band + 1) * nb / 4), start + 1), nb)
            bands.append(np.log1p(np.mean(power[:, start:stop, :], axis=1)))
        out = np.concatenate(
            [mean, std, mn, mx, rms, mad, q25, q75] + bands, axis=1
        )
        return np.asarray(out, dtype=np.float64)


def _corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    if len(a) < 2:
        return 0.0
    a0 = a - a.mean()
    b0 = b - b.mean()
    den = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    if den <= eps:
        return 0.0
    return float(np.clip(np.sum(a0 * b0) / den, -1.0, 1.0))


def _shifted_corr(a: np.ndarray, b: np.ndarray, lag: int,
                  eps: float = 1e-12) -> float:
    if lag >= 0:
        aa = a[: len(a) - lag] if lag else a
        bb = b[lag:]
    else:
        aa = a[-lag:]
        bb = b[: len(b) + lag]
    if len(aa) < 3:
        return 0.0
    return _corr(aa, bb, eps)


class DependencyRepresentation:
    """Inter-channel and inter-feature dependency characteristics."""

    name = "dependency"
    _LAGS = (1, 2, 3, 5)
    _XLAGS = (-3, -2, -1, 0, 1, 2, 3)

    def __init__(self) -> None:
        self.feature_names_: list[str] = []
        self.n_features_: int = 0
        self.eps = 1e-8

    def fit(self, windows: np.ndarray, y: np.ndarray | None = None):
        arr = _validate_windows(windows)
        C = arr.shape[2]
        names: list[str] = []
        for ch in range(C):
            for lag in self._LAGS:
                names.append(f"dep_acf_lag{lag}_ch{ch}")
            names.extend([
                f"dep_log_std_mean_ch{ch}",
                f"dep_log_rms_mean_ch{ch}",
                f"dep_log_iqr_std_ch{ch}",
                f"dep_log_fft_hl_ch{ch}",
            ])
        for a in range(C):
            for b in range(a + 1, C):
                names.extend([
                    f"dep_corr_ch{a}_ch{b}",
                    f"dep_diff_corr_ch{a}_ch{b}",
                    f"dep_max_lag_corr_ch{a}_ch{b}",
                    f"dep_best_lag_ch{a}_ch{b}",
                    f"dep_log_std_ratio_ch{a}_ch{b}",
                    f"dep_log_energy_ratio_ch{a}_ch{b}",
                ])
        self.feature_names_ = names
        self.n_features_ = len(names)
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        arr = _validate_windows(windows)
        N, T, C = arr.shape
        eps = self.eps
        rows = []
        for i in range(N):
            x = arr[i]
            std = x.std(axis=0)
            mean = x.mean(axis=0)
            rms = np.sqrt(np.mean(x * x, axis=0))
            q25 = np.quantile(x, 0.25, axis=0)
            q75 = np.quantile(x, 0.75, axis=0)
            spec = np.fft.rfft(x, axis=0)
            power = spec.real ** 2 + spec.imag ** 2
            nb = power.shape[0]
            bands = []
            for band in range(4):
                start = min(int(band * nb / 4), nb - 1)
                stop = min(max(int((band + 1) * nb / 4), start + 1), nb)
                bands.append(np.mean(power[start:stop, :], axis=0))
            energy = np.sum(power, axis=0)
            vals: list[float] = []
            for ch in range(C):
                for lag in self._LAGS:
                    vals.append(_corr(x[:-lag, ch], x[lag:, ch], eps)
                                if T > lag else 0.0)
                vals.extend([
                    float(np.log((std[ch] + eps) / (abs(mean[ch]) + eps))),
                    float(np.log((rms[ch] + eps) / (abs(mean[ch]) + eps))),
                    float(np.log((q75[ch] - q25[ch] + eps) / (std[ch] + eps))),
                    float(np.log((bands[2][ch] + bands[3][ch] + eps)
                                 / (bands[0][ch] + bands[1][ch] + eps))),
                ])
            for a in range(C):
                for b in range(a + 1, C):
                    c0 = _corr(x[:, a], x[:, b], eps)
                    if T > 2:
                        d0 = _corr(np.diff(x[:, a]), np.diff(x[:, b]), eps)
                    else:
                        d0 = 0.0
                    lag_corrs = [
                        _shifted_corr(x[:, a], x[:, b], lag, eps)
                        for lag in self._XLAGS
                    ]
                    idx = int(np.argmax(np.abs(lag_corrs)))
                    vals.extend([
                        c0, d0, float(lag_corrs[idx]),
                        float(self._XLAGS[idx]),
                        float(np.log((std[a] + eps) / (std[b] + eps))),
                        float(np.log((energy[a] + eps) / (energy[b] + eps))),
                    ])
            rows.append(vals)
        return np.asarray(rows, dtype=np.float64)


class TemporalFragmentRepresentation:
    """Characteristic temporal fragments and pairwise relations."""

    name = "temporal_fragment"

    def __init__(
        self,
        *,
        n_fragments: int = 8,
        fragment_length: int | None = None,
        max_candidates: int = 1000,
        seed: int = 20261220,
    ) -> None:
        if n_fragments < 1 or max_candidates < 1:
            raise ValueError("n_fragments and max_candidates must be >= 1")
        self.n_fragments = int(n_fragments)
        self.fragment_length = fragment_length
        self.max_candidates = int(max_candidates)
        self.seed = int(seed)
        self.feature_names_: list[str] = []
        self.n_features_: int = 0
        self.fragments_: np.ndarray | None = None
        self.fragment_length_: int = 0
        self.fragment_sources_: list[tuple[int, int, int]] = []

    def _normalize_candidates(self, windows: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        N, T, C = windows.shape
        L = self.fragment_length or max(6, min(24, T // 4))
        L = min(int(L), T)
        self.fragment_length_ = L
        n_positions = T - L + 1
        total = N * C * n_positions
        if total <= 0:
            raise ValueError("window too short for fragments")
        rng = np.random.default_rng(self.seed)
        take = min(self.max_candidates, total)
        flat_ids = rng.choice(total, size=take, replace=False)
        cands = []
        sources = []
        for fid in flat_ids:
            pos = int(fid % n_positions)
            tmp = fid // n_positions
            ch = int(tmp % C)
            win = int(tmp // C)
            seg = windows[win, pos:pos + L, ch]
            mu = seg.mean()
            sd = seg.std()
            if sd < 1e-12:
                continue
            z = (seg - mu) / (sd * np.sqrt(L))
            cands.append(z)
            sources.append((win, ch, pos))
        if len(cands) < 2:
            raise ValueError("not enough non-constant candidate fragments")
        return np.asarray(cands, dtype=np.float64), sources

    def fit(self, windows: np.ndarray, y: np.ndarray | None = None):
        arr = _validate_windows(windows)
        cands, sources = self._normalize_candidates(arr)
        K = min(self.n_fragments, len(cands))
        km = KMeans(
            n_clusters=K, n_init=3, max_iter=100, random_state=self.seed
        )
        labels = km.fit_predict(cands)
        fragments = []
        kept_sources = []
        for k in range(K):
            ids = np.flatnonzero(labels == k)
            if len(ids) == 0:
                continue
            sub = cands[ids]
            centroid = km.cluster_centers_[k]
            dist = np.sum((sub - centroid) ** 2, axis=1)
            pick = int(ids[int(np.argmin(dist))])
            fragments.append(cands[pick])
            kept_sources.append(sources[pick])
        self.fragments_ = np.asarray(fragments, dtype=np.float64)
        self.fragment_sources_ = kept_sources
        K = len(self.fragments_)
        self.n_fragments_ = K
        L = self.fragment_length_
        names: list[str] = []
        for k in range(K):
            names.extend([
                f"frag{k}_dist", f"frag{k}_pos", f"frag{k}_channel",
                f"frag{k}_log_std_ratio",
            ])
        for a in range(K):
            for b in range(a + 1, K):
                names.extend([
                    f"frag_rel{a}_{b}_pos_diff",
                    f"frag_rel{a}_{b}_abs_pos_diff",
                    f"frag_rel{a}_{b}_dist_diff",
                    f"frag_rel{a}_{b}_log_dist_ratio",
                    f"frag_rel{a}_{b}_order",
                ])
        self.feature_names_ = names
        self.n_features_ = len(names)
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        if self.fragments_ is None:
            raise RuntimeError("representation is not fitted")
        arr = _validate_windows(windows)
        N, T, C = arr.shape
        L = self.fragment_length_
        if L > T:
            raise ValueError("windows shorter than fitted fragments")
        frags = self.fragments_  # [K, L] unit norm
        K = len(frags)
        n_positions = T - L + 1
        eps = 1e-12
        out_rows = []
        for i in range(N):
            x = arr[i]
            best_dist = np.full(K, np.inf)
            best_pos = np.zeros(K, dtype=float)
            best_ch = np.zeros(K, dtype=float)
            best_std_ratio = np.zeros(K, dtype=float)
            for ch in range(C):
                col = x[:, ch]
                W = np.lib.stride_tricks.sliding_window_view(col, L)
                mu = W.mean(axis=1, keepdims=True)
                sd = W.std(axis=1, keepdims=True)
                safe_sd = np.where(sd < 1e-12, 1.0, sd)
                Z = (W - mu) / (safe_sd * np.sqrt(L))
                Z = np.where(sd < 1e-12, 0.0, Z)
                dots = Z @ frags.T  # [M, K]
                dist = np.sqrt(np.maximum(0.0, (2.0 - 2.0 * dots) / L))
                arg = np.argmin(dist, axis=0)
                dmin = dist[arg, np.arange(K)]
                pos_frac = arg.astype(float) / max(1, n_positions - 1) \
                    if n_positions > 1 else np.zeros(K, dtype=float)
                seg_std = sd[arg, 0]
                ch_std = float(np.std(col))
                log_ratio = np.log((seg_std + eps) / (ch_std + eps))
                take = dmin < best_dist
                best_dist[take] = dmin[take]
                best_pos[take] = pos_frac[take]
                best_ch[take] = (float(ch) / (C - 1)) if C > 1 else 0.0
                best_std_ratio[take] = log_ratio[take]
            vals: list[float] = []
            for k in range(K):
                vals.extend([
                    float(best_dist[k]), float(best_pos[k]),
                    float(best_ch[k]), float(best_std_ratio[k]),
                ])
            for a in range(K):
                for b in range(a + 1, K):
                    pd = float(best_pos[a] - best_pos[b])
                    vals.extend([
                        pd, abs(pd),
                        float(best_dist[a] - best_dist[b]),
                        float(np.log((best_dist[a] + eps)
                                     / (best_dist[b] + eps))),
                        1.0 if best_pos[a] <= best_pos[b] else -1.0,
                    ])
            out_rows.append(vals)
        return np.asarray(out_rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Class descriptions
# ---------------------------------------------------------------------------

def _mi_bc_codes(codes: np.ndarray, y_idx: np.ndarray, n_classes: int) -> float:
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

    def term(a, b, c):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, (a / n) * np.log((a * n) / (b * c)), 0.0)

    mi = term(tp, r1, n1) + term(fp, r1, n0) + term(fn, n - r1, n1) + term(tn, n - r1, n0)
    rows_used = 1.0 + ((r1 > 0) & (r1 < n)).astype(float)
    return np.maximum(0.0, mi - (rows_used - 1.0) / (2.0 * n))


@dataclass(frozen=True)
class DescriptionCharacteristic:
    characteristic_id: int
    literals: tuple[tuple[int, str, float], ...]
    name: str

    @property
    def feature_index(self) -> int:
        return int(self.literals[0][0])

    @property
    def underlying_features(self) -> tuple[int, ...]:
        return tuple(sorted({int(f) for f, _, _ in self.literals}))


class ClassDescriptionModel:
    """Compact class-specific threshold/conjunction descriptions with stability."""

    def __init__(
        self,
        *,
        quantiles: Sequence[float] = (0.25, 0.5, 0.75),
        max_features_per_class: int = 8,
        lambda_cost: float = 0.03,
        stability_weight: float = 0.05,
        min_gain: float = 0.0,
        min_support_count: int = 3,
        pool_size: int = 60,
        alpha: float = 1.0,
        stability_splits: int = 5,
        stability_fraction: float = 0.8,
        selection_stability_splits: int = 3,
        use_tree_conjunctions: bool = False,
        tree_depth: int = 2,
        min_tree_leaf: int = 3,
        complexity_penalty: str = "fixed",
        bic_multiplier: float = 1.0,
        stability_selection_splits: int = 0,
        stability_selection_threshold: float = 0.6,
        seed: int = 20261220,
    ):
        qs = tuple(float(q) for q in quantiles)
        if not qs or any(not 0.0 < q < 1.0 for q in qs):
            raise ValueError("quantiles must be in (0, 1)")
        if max_features_per_class < 1 or min_support_count < 1:
            raise ValueError("max_features_per_class and min_support_count must be >= 1")
        if lambda_cost < 0.0 or stability_weight < 0.0 or min_gain < 0.0:
            raise ValueError("penalties must be non-negative")
        if pool_size < 1 or stability_splits < 1 or selection_stability_splits < 1:
            raise ValueError("pool/stability counts must be >= 1")
        if not 0.5 < stability_fraction <= 1.0:
            raise ValueError("stability_fraction must be in (0.5, 1]")
        if alpha <= 0.0:
            raise ValueError("alpha must be positive")
        if tree_depth < 1 or min_tree_leaf < 1:
            raise ValueError("tree_depth and min_tree_leaf must be >= 1")
        if complexity_penalty not in {"fixed", "bic"}:
            raise ValueError("complexity_penalty must be 'fixed' or 'bic'")
        if bic_multiplier < 0.0:
            raise ValueError("bic_multiplier must be non-negative")
        if stability_selection_splits < 0:
            raise ValueError("stability_selection_splits must be >= 0")
        if not 0.0 <= stability_selection_threshold <= 1.0:
            raise ValueError("stability_selection_threshold must be in [0, 1]")
        self.quantiles = qs
        self.max_features_per_class = int(max_features_per_class)
        self.lambda_cost = float(lambda_cost)
        self.stability_weight = float(stability_weight)
        self.min_gain = float(min_gain)
        self.min_support_count = int(min_support_count)
        self.pool_size = int(pool_size)
        self.alpha = float(alpha)
        self.stability_splits = int(stability_splits)
        self.stability_fraction = float(stability_fraction)
        self.selection_stability_splits = int(selection_stability_splits)
        self.use_tree_conjunctions = bool(use_tree_conjunctions)
        self.tree_depth = int(tree_depth)
        self.min_tree_leaf = int(min_tree_leaf)
        self.complexity_penalty = str(complexity_penalty)
        self.bic_multiplier = float(bic_multiplier)
        self.stability_selection_splits = int(stability_selection_splits)
        self.stability_selection_threshold = float(
            stability_selection_threshold
        )
        self.seed = int(seed)
        self._fitted = False

    def _check(self) -> None:
        if not self._fitted:
            raise RuntimeError("model is not fitted")

    def _build_characteristics(
        self,
        X: np.ndarray,
        y_idx: np.ndarray,
        n_classes: int,
        feature_names: Sequence[str],
    ):
        chars: list[DescriptionCharacteristic] = []
        seen: set[tuple[tuple[int, str, float], ...]] = set()

        def add(literals: tuple[tuple[int, str, float], ...], name: str):
            key = tuple(sorted((int(f), str(op), float(t))
                               for f, op, t in literals))
            if key in seen or not key:
                return
            seen.add(key)
            chars.append(DescriptionCharacteristic(
                characteristic_id=len(chars),
                literals=tuple((int(f), str(op), float(t)) for f, op, t in key),
                name=name,
            ))

        for j in range(X.shape[1]):
            col = X[:, j]
            thresholds = np.unique(np.quantile(col, self.quantiles))
            for t in thresholds:
                if not np.isfinite(t):
                    continue
                for op in (">", "<="):
                    add(
                        ((j, op, float(t)),),
                        f"{feature_names[j]} {op} {t:.6g}",
                    )
        if self.use_tree_conjunctions:
            for c in range(n_classes):
                y_bin = (y_idx == c).astype(int)
                if len(np.unique(y_bin)) < 2:
                    continue
                tree = DecisionTreeClassifier(
                    max_depth=self.tree_depth,
                    min_samples_leaf=self.min_tree_leaf,
                    random_state=self.seed,
                )
                tree.fit(X, y_bin)
                t = tree.tree_
                stack: list[tuple[int, tuple[tuple[int, str, float], ...]]] = [(0, ())]
                while stack:
                    node, lits = stack.pop()
                    left = int(t.children_left[node])
                    right = int(t.children_right[node])
                    if left == -1 and right == -1:
                        if lits and int(np.argmax(t.value[node][0])) == 1:
                            text = " AND ".join(
                                f"{feature_names[f]} {op} {thr:.6g}"
                                for f, op, thr in sorted(lits)
                            )
                            add(lits, f"class{c}: {text}")
                        continue
                    feat = int(t.feature[node])
                    thr = float(t.threshold[node])
                    stack.append((right, lits + ((feat, ">", thr),)))
                    stack.append((left, lits + ((feat, "<=", thr),)))
        if not chars:
            raise ValueError("no candidate characteristics")
        return chars

    def _eval_characteristics(self, X: np.ndarray, chars) -> np.ndarray:
        R = np.zeros((len(X), len(chars)), dtype=bool)
        for m, ch in enumerate(chars):
            mask = np.ones(len(X), dtype=bool)
            for feat, op, threshold in ch.literals:
                if op == ">":
                    mask &= X[:, feat] > threshold
                else:
                    mask &= X[:, feat] <= threshold
            R[:, m] = mask
        return R

    def _fit_stats(self, R: np.ndarray, y_idx: np.ndarray, n_classes: int):
        n, M = R.shape
        n_c = np.bincount(y_idx, minlength=n_classes).astype(float)
        pos = np.zeros((n_classes, M), dtype=float)
        for c in range(n_classes):
            mask = y_idx == c
            if mask.any():
                pos[c] = R[mask].sum(axis=0)
        total_pos = pos.sum(axis=0)
        p1 = (pos + self.alpha) / (n_c[:, None] + 2.0 * self.alpha)
        p_rest = (
            (total_pos[None, :] - pos + self.alpha)
            / (n - n_c[:, None] + 2.0 * self.alpha)
        )
        uncertainty = np.sqrt(
            p1 * (1.0 - p1) / (n_c[:, None] + 2.0 * self.alpha + 1.0)
        )
        rng = np.random.default_rng(self.seed)
        reps = np.zeros((self.stability_splits, n_classes, M), dtype=float)
        for b in range(self.stability_splits):
            subs = []
            for c in range(n_classes):
                idx = np.flatnonzero(y_idx == c)
                k = max(2, int(round(self.stability_fraction * len(idx))))
                k = min(k, len(idx))
                subs.append(rng.choice(idx, size=k, replace=False))
            sub = np.concatenate(subs)
            R_sub = R[sub]
            y_sub = y_idx[sub]
            for c in range(n_classes):
                mask = y_sub == c
                nsub = int(mask.sum())
                if nsub == 0:
                    reps[b, c] = p1[c]
                else:
                    reps[b, c] = (
                        R_sub[mask].sum(axis=0) + self.alpha
                    ) / (nsub + 2.0 * self.alpha)
        stability = np.std(reps, axis=0)
        return {
            "n_c": n_c.astype(int),
            "p1": p1, "p_rest": p_rest,
            "uncertainty": uncertainty, "stability": stability,
        }

    def _select_for_class(
        self,
        R: np.ndarray,
        y_bin: np.ndarray,
        c: int,
        pool: Sequence[int],
        chars,
        stability: np.ndarray,
    ) -> tuple[list[int], list[dict[str, float]]]:
        selected: list[int] = []
        used_features: set[int] = set()
        codes = np.zeros(len(y_bin), dtype=int)
        current_obj = 0.0
        history: list[dict[str, float]] = []
        for step in range(self.max_features_per_class):
            best = None
            for m in sorted(pool):
                if m in selected:
                    continue
                m_features = set(chars[m].underlying_features)
                if m_features & used_features:
                    continue
                new_codes = (codes << 1) | R[:, m].astype(int)
                mi = _mi_bc_codes(new_codes, y_bin, 2)
                stabs = list(stability[c, selected]) + [float(stability[c, m])]
                stab_mean = float(np.mean(stabs))
                if self.complexity_penalty == "fixed":
                    complexity = self.lambda_cost * (len(selected) + 1)
                else:
                    n_params = sum(
                        len(chars[x].literals) + 1 for x in selected
                    ) + len(chars[m].literals) + 1
                    n_rows = max(2, len(y_bin))
                    complexity = (
                        self.bic_multiplier
                        * 0.5 * np.log(n_rows) / n_rows * n_params
                    )
                objective = (
                    mi - complexity - self.stability_weight * stab_mean
                )
                if best is None or objective > best[0] + 1e-15:
                    best = (objective, mi, m, new_codes, stab_mean, complexity)
            if best is None:
                break
            objective, mi, m, new_codes, stab_mean, complexity = best
            if objective <= current_obj + self.min_gain:
                break
            selected.append(int(m))
            used_features.update(int(f) for f in chars[m].underlying_features)
            codes = new_codes
            current_obj = objective
            history.append({
                "characteristic_id": int(m),
                "mi_bc_nats": float(mi),
                "objective": float(objective),
                "complexity_penalty": float(complexity),
                "mean_stability_std": float(stab_mean),
            })
        return selected, history

    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: Sequence[str] | None = None) -> "ClassDescriptionModel":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError("X must be 2-D with at least 2 rows")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(arr):
            raise ValueError("y must be 1-D with one label per row")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        self.feature_names_ = (
            [str(v) for v in feature_names]
            if feature_names is not None
            else [f"f{j}" for j in range(arr.shape[1])]
        )
        if len(self.feature_names_) != arr.shape[1]:
            raise ValueError("feature_names length mismatch")
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.class_index_ = {int(v): i for i, v in enumerate(self.classes_)}
        y_idx = np.asarray([self.class_index_[int(v)] for v in y], dtype=int)
        n = len(y_idx)
        self.characteristics_ = self._build_characteristics(
            arr, y_idx, self.n_classes_, self.feature_names_
        )
        M = len(self.characteristics_)
        R_all = self._eval_characteristics(arr, self.characteristics_)
        support = R_all.sum(axis=0)
        valid = (support >= self.min_support_count) & (n - support >= self.min_support_count)
        if not valid.any():
            raise ValueError("no characteristics pass support filter")
        self.valid_mask_ = valid
        self.stats_ = self._fit_stats(R_all, y_idx, self.n_classes_)
        self.p1_ = self.stats_["p1"]
        self.p_rest_ = self.stats_["p_rest"]
        self.uncertainty_ = self.stats_["uncertainty"]
        self.stability_std_ = self.stats_["stability"]

        self.class_sets_: dict[int, list[int]] = {}
        self.class_pools_: dict[int, list[int]] = {}
        self.class_histories_: dict[int, list[dict[str, float]]] = {}
        self.class_underlying_features_: dict[int, list[int]] = {}
        self.stability_inclusion_frequency_: dict[int, dict[int, float]] = {}
        precomputed_stability: dict[int, list[float]] = {
            c: [] for c in range(self.n_classes_)
        }
        rng_ss = np.random.default_rng(self.seed + 303)
        for c in range(self.n_classes_):
            y_bin = (y_idx == c).astype(int)
            scores = _binary_mi_bc_vectorized(R_all, y_bin)
            order = [int(i) for i in np.argsort(-scores, kind="stable")
                     if valid[i]]
            if not order:
                order = [int(i) for i in np.argsort(-scores, kind="stable")]
            pool = order[: self.pool_size]
            if self.stability_selection_splits > 0:
                inclusion = np.zeros(M, dtype=float)
                subsample_sets = []
                for _ in range(self.stability_selection_splits):
                    subs = []
                    for cc in range(self.n_classes_):
                        ix = np.flatnonzero(y_idx == cc)
                        k = max(2, int(round(self.stability_fraction * len(ix))))
                        k = min(k, len(ix))
                        subs.append(rng_ss.choice(ix, size=k, replace=False))
                    sub = np.concatenate(subs)
                    y_bin_sub = (y_idx[sub] == c).astype(int)
                    if len(np.unique(y_bin_sub)) < 2:
                        subsample_sets.append(set())
                        continue
                    sel_sub, _ = self._select_for_class(
                        R_all[sub], y_bin_sub, c, pool,
                        self.characteristics_, self.stability_std_,
                    )
                    inclusion[list(sel_sub)] += 1.0 if sel_sub else 0.0
                    subsample_sets.append(set(sel_sub))
                freq = inclusion / float(self.stability_selection_splits)
                stable_pool = [
                    m for m in pool
                    if freq[m] >= self.stability_selection_threshold
                ]
                if not stable_pool:
                    stable_pool = list(pool)
                self.stability_inclusion_frequency_[c] = {
                    int(m): float(freq[m]) for m in pool
                }
                selected, history = self._select_for_class(
                    R_all, y_bin, c, stable_pool, self.characteristics_,
                    self.stability_std_,
                )
                if not selected and stable_pool:
                    selected = [int(stable_pool[0])]
                a = set(selected)
                for bset in subsample_sets:
                    precomputed_stability[c].append(
                        1.0 if not (a | bset) else len(a & bset) / len(a | bset)
                    )
            else:
                selected, history = self._select_for_class(
                    R_all, y_bin, c, pool, self.characteristics_,
                    self.stability_std_,
                )
                if not selected and pool:
                    selected = [int(pool[0])]
            self.class_sets_[c] = selected
            self.class_pools_[c] = pool
            self.class_histories_[c] = history
            self.class_underlying_features_[c] = sorted({
                int(f)
                for m in selected
                for f in self.characteristics_[m].underlying_features
            })

        self.selected_union_ = sorted({
            int(m) for sel in self.class_sets_.values() for m in sel
        })
        self.used_features_ = sorted({
            int(f)
            for m in self.selected_union_
            for f in self.characteristics_[m].underlying_features
        })
        # Selection stability on repeated training subsamples.
        self.selection_stability_per_class_: dict[int, float] = {}
        if self.stability_selection_splits > 0:
            for c in range(self.n_classes_):
                vals = precomputed_stability[c]
                self.selection_stability_per_class_[c] = (
                    float(np.mean(vals)) if vals else 0.0
                )
        else:
            rng = np.random.default_rng(self.seed + 101)
            per_class_vals: dict[int, list[float]] = {
                c: [] for c in range(self.n_classes_)
            }
            for _ in range(self.selection_stability_splits):
                subs = []
                for c in range(self.n_classes_):
                    idx_c = np.flatnonzero(y_idx == c)
                    k = max(2, int(round(self.stability_fraction * len(idx_c))))
                    k = min(k, len(idx_c))
                    subs.append(rng.choice(idx_c, size=k, replace=False))
                sub = np.concatenate(subs)
                R_sub = R_all[sub]
                y_sub_idx = y_idx[sub]
                for c in range(self.n_classes_):
                    y_bin_sub = (y_sub_idx == c).astype(int)
                    if len(np.unique(y_bin_sub)) < 2:
                        continue
                    selected_sub, _ = self._select_for_class(
                        R_sub, y_bin_sub, c, self.class_pools_[c],
                        self.characteristics_, self.stability_std_,
                    )
                    a = set(self.class_sets_[c])
                    b = set(selected_sub)
                    j = 1.0 if not (a | b) else len(a & b) / len(a | b)
                    per_class_vals[c].append(float(j))
            for c, vals in per_class_vals.items():
                self.selection_stability_per_class_[c] = (
                    float(np.mean(vals)) if vals else 0.0
                )
        self.selection_stability_ = float(np.mean([
            self.selection_stability_per_class_[c]
            for c in range(self.n_classes_)
        ]))
        self._fitted = True
        return self

    def transform_description(self, X: np.ndarray) -> np.ndarray:
        self._check()
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names_):
            raise ValueError("X feature dimension mismatch")
        if not np.isfinite(arr).all():
            raise ValueError("X must be finite")
        chars = [self.characteristics_[m] for m in self.selected_union_]
        R = self._eval_characteristics(arr, chars)
        return R.astype(np.int8)

    def description_stats(self) -> dict[str, Any]:
        self._check()
        per_class_counts = [len(self.class_sets_[c]) for c in range(self.n_classes_)]
        per_class_features = [
            len(self.class_underlying_features_[c]) for c in range(self.n_classes_)
        ]
        selected_stability = []
        for c in range(self.n_classes_):
            for m in self.class_sets_[c]:
                selected_stability.append(float(self.stability_std_[c, m]))
        return {
            "n_classes": int(self.n_classes_),
            "n_candidates": int(len(self.characteristics_)),
            "n_selected_union_characteristics": int(len(self.selected_union_)),
            "n_unique_underlying_features": int(len(self.used_features_)),
            "per_class_characteristic_counts": per_class_counts,
            "per_class_underlying_feature_counts": per_class_features,
            "mean_selected_characteristics": float(np.mean(per_class_counts)),
            "min_selected_characteristics": int(min(per_class_counts)),
            "max_selected_characteristics": int(max(per_class_counts)),
            "selection_stability_jaccard": float(self.selection_stability_),
            "selection_stability_per_class": {
                str(self.classes_[c]): float(self.selection_stability_per_class_[c])
                for c in range(self.n_classes_)
            },
            "mean_selected_firing_stability_std": (
                float(np.mean(selected_stability)) if selected_stability else 0.0
            ),
            "selected_characteristic_names": [
                self.characteristics_[m].name for m in self.selected_union_
            ],
        }


# ---------------------------------------------------------------------------
# Discretisation / baseline selection helpers
# ---------------------------------------------------------------------------

def quantile_discretize(
    X_fit: np.ndarray, X_other: np.ndarray, n_bins: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    X_fit = np.asarray(X_fit, dtype=float)
    X_other = np.asarray(X_other, dtype=float)
    D = X_fit.shape[1]
    K_fit = np.zeros_like(X_fit, dtype=int)
    K_other = np.zeros_like(X_other, dtype=int)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    for j in range(D):
        edges = np.unique(np.quantile(X_fit[:, j], qs))
        K_fit[:, j] = np.digitize(X_fit[:, j], edges, right=True)
        K_other[:, j] = np.digitize(X_other[:, j], edges, right=True)
    return K_fit, K_other


def mrmr_select_features(
    X_train: np.ndarray, y: np.ndarray, k: int, n_bins: int = 5
) -> list[int]:
    X_train = np.asarray(X_train, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    c2i = {int(v): i for i, v in enumerate(classes)}
    y_idx = np.asarray([c2i[int(v)] for v in y], dtype=int)
    K, _ = quantile_discretize(X_train, X_train[:1], n_bins=n_bins)
    D = K.shape[1]
    k = max(1, min(int(k), D))
    relevance = np.asarray([
        _mi_bc_codes(K[:, j], y_idx, len(classes)) for j in range(D)
    ], dtype=float)

    def _entropy_codes(col: np.ndarray) -> float:
        _, counts = np.unique(col, return_counts=True)
        p = counts / len(col)
        return float(-np.sum(p * np.log(p)))

    H = np.asarray([_entropy_codes(K[:, j]) for j in range(D)], dtype=float)
    redundancy_matrix = np.zeros((D, D), dtype=float)
    for i in range(D):
        for j in range(i + 1, D):
            codes_pair = K[:, i] * n_bins + K[:, j]
            mi_pair = H[i] + H[j] - _entropy_codes(codes_pair)
            redundancy_matrix[i, j] = mi_pair
            redundancy_matrix[j, i] = mi_pair
    selected: list[int] = []
    for step in range(k):
        if not selected:
            best = int(np.argmax(relevance))
        else:
            best = None
            best_score = -np.inf
            for j in range(D):
                if j in selected:
                    continue
                redundancy = float(np.mean(redundancy_matrix[j, selected]))
                score = relevance[j] - redundancy
                if score > best_score:
                    best_score = score
                    best = j
            if best is None:
                break
        selected.append(int(best))
    return selected


def class_specific_select_features(
    X_train: np.ndarray, y: np.ndarray, k: int, n_bins: int = 5
) -> list[int]:
    X_train = np.asarray(X_train, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    K, _ = quantile_discretize(X_train, X_train[:1], n_bins=n_bins)
    D = K.shape[1]
    k = max(1, min(int(k), D))
    rankings: dict[int, list[int]] = {}
    for c in classes:
        y_bin = (y == c).astype(int)
        scores = np.asarray([
            _mi_bc_codes(K[:, j], y_bin, 2) for j in range(D)
        ])
        rankings[int(c)] = [int(v) for v in np.argsort(-scores, kind="stable")]
    selected: list[int] = []
    positions = {int(c): 0 for c in classes}
    class_order = [int(c) for c in classes]
    while len(selected) < k:
        progressed = False
        for c in class_order:
            if len(selected) >= k:
                break
            rank = rankings[c]
            while positions[c] < len(rank) and rank[positions[c]] in selected:
                positions[c] += 1
            if positions[c] < len(rank):
                selected.append(int(rank[positions[c]]))
                positions[c] += 1
                progressed = True
        if not progressed:
            break
    return sorted(selected)


# ---------------------------------------------------------------------------
# Robustness transforms and metrics
# ---------------------------------------------------------------------------

def apply_transform(
    windows: np.ndarray,
    kind: str,
    *,
    train_std: np.ndarray,
    seed: int = 20261220,
) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("windows must be [N,T,C]")
    N, T, C = arr.shape
    if kind == "noise":
        rng = np.random.default_rng(seed + 11)
        scale = 0.1 * np.asarray(train_std, dtype=float).reshape(1, 1, C)
        scale = np.where(scale <= 0, 0.0, scale)
        return arr + rng.normal(size=arr.shape) * scale
    if kind == "amplitude":
        return arr * 1.2
    if kind == "time_shift":
        shift = max(1, int(round(0.1 * T)))
        return np.roll(arr, shift, axis=1)
    if kind == "channel_dropout":
        if C < 2:
            raise ValueError("channel_dropout requires at least two channels")
        out = arr.copy()
        out[:, :, C // 2] = 0.0
        return out
    if kind == "dependency_change":
        if C < 2:
            raise ValueError("dependency_change requires at least two channels")
        out = arr.copy()
        root2 = np.sqrt(2.0)
        for a in range(0, C - 1, 2):
            b = a + 1
            x0 = arr[:, :, a].copy()
            x1 = arr[:, :, b].copy()
            out[:, :, a] = (x0 + x1) / root2
            out[:, :, b] = (x0 - x1) / root2
        return out
    raise ValueError(f"unknown transform {kind!r}")


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    arr = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return 0.0
    overall = arr.mean(axis=0)
    s_b = 0.0
    s_w = 0.0
    for c in np.unique(y):
        mask = y == c
        xc = arr[mask]
        if len(xc) == 0:
            continue
        mu = xc.mean(axis=0)
        s_b += len(xc) * float(np.sum((mu - overall) ** 2))
        s_w += float(np.sum((xc - mu) ** 2))
    return float(s_b / (s_w + 1e-12))


def description_jaccard(clean_desc: np.ndarray, trans_desc: np.ndarray) -> dict[str, float]:
    clean = np.asarray(clean_desc, dtype=bool)
    trans = np.asarray(trans_desc, dtype=bool)
    vals = []
    for a, b in zip(clean, trans):
        union = np.logical_or(a, b).sum()
        if union == 0:
            vals.append(1.0)
        else:
            vals.append(float(np.logical_and(a, b).sum() / union))
    firing_rate_abs_change = float(np.mean(np.abs(
        clean.mean(axis=0) - trans.mean(axis=0)
    ))) if clean.shape[1] else 0.0
    return {
        "mean_object_jaccard": float(np.mean(vals)) if vals else 1.0,
        "min_object_jaccard": float(np.min(vals)) if vals else 1.0,
        "firing_rate_abs_change": firing_rate_abs_change,
    }


def _validate_windows(windows: np.ndarray) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 1:
        raise ValueError("windows must be [N,T>=2,C]")
    if not np.isfinite(arr).all():
        raise ValueError("windows must be finite")
    return arr


__all__ = [
    "StatRepresentation", "DependencyRepresentation",
    "TemporalFragmentRepresentation", "ClassDescriptionModel",
    "quantile_discretize", "mrmr_select_features",
    "class_specific_select_features", "apply_transform",
    "classification_metrics", "fisher_ratio", "description_jaccard",
]
