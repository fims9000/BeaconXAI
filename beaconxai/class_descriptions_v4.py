"""Experimental v4 additions: multi-scale dependencies, supervised fragments,
quantile-binned class descriptions.  Development only; official TEST is not
loaded here.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.class_descriptions_study import (
    TemporalFragmentRepresentation,
    _mi_bc_codes,
    _validate_windows,
)


def _safe_standardize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    out = np.where(sd > eps, (x - mu) / np.where(sd > eps, sd, 1.0), 0.0)
    return out


def _corr_matrix(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    za = _safe_standardize(a, eps)
    zb = _safe_standardize(b, eps)
    if len(za) == 0:
        return np.zeros((a.shape[1], b.shape[1]), dtype=float)
    return np.clip(za.T @ zb / len(za), -1.0, 1.0)


class MultiScaleDependencyRepresentation:
    """Multi-scale/local dependency and channel-graph representation."""

    name = "dependency_multiscale"
    _LAGS = (1, 2, 3, 5)
    _MAX_LAG = 5

    def __init__(self, *, n_segments: int = 3, eps: float = 1e-8):
        if n_segments < 1:
            raise ValueError("n_segments must be >= 1")
        self.n_segments = int(n_segments)
        self.eps = float(eps)
        self.feature_names_: list[str] = []
        self.n_features_: int = 0

    def _segments(self, T: int) -> list[tuple[int, int]]:
        S = min(self.n_segments, max(1, T // 4))
        bounds = np.linspace(0, T, S + 1).astype(int)
        segs = []
        for s in range(S):
            start, stop = int(bounds[s]), int(bounds[s + 1])
            if stop - start >= 3:
                segs.append((start, stop))
        return segs

    def fit(self, windows: np.ndarray, y: np.ndarray | None = None):
        arr = _validate_windows(windows)
        N, T, C = arr.shape
        pairs = [(a, b) for a in range(C) for b in range(a + 1, C)]
        segs = self._segments(T)
        names: list[str] = []
        for ch in range(C):
            for lag in self._LAGS:
                names.append(f"ms_acf_lag{lag}_ch{ch}")
            names.extend([
                f"ms_log_std_mean_ch{ch}",
                f"ms_log_rms_mean_ch{ch}",
                f"ms_log_iqr_std_ch{ch}",
                f"ms_log_fft_hl_ch{ch}",
            ])
        for a, b in pairs:
            names.extend([
                f"ms_corr_ch{a}_ch{b}",
                f"ms_diff_corr_ch{a}_ch{b}",
                f"ms_max_lag_corr_ch{a}_ch{b}",
                f"ms_best_lag_ch{a}_ch{b}",
                f"ms_log_std_ratio_ch{a}_ch{b}",
                f"ms_log_energy_ratio_ch{a}_ch{b}",
                f"ms_band_profile_corr_ch{a}_ch{b}",
            ])
        for s, (st, en) in enumerate(segs):
            for a, b in pairs:
                names.extend([
                    f"ms_seg{s}_corr_ch{a}_ch{b}",
                    f"ms_seg{s}_log_std_ratio_ch{a}_ch{b}",
                    f"ms_seg{s}_log_energy_ratio_ch{a}_ch{b}",
                ])
        if C >= 2:
            for i in range(C):
                names.append(f"ms_graph_eig{i}")
            names.extend([
                "ms_graph_trace_abs_corr",
                "ms_graph_max_abs_offdiag",
                "ms_graph_mean_abs_offdiag",
                "ms_graph_spectral_gap",
            ])
        self.feature_names_ = names
        self.n_features_ = len(names)
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        arr = _validate_windows(windows)
        N, T, C = arr.shape
        if not self.feature_names_:
            raise RuntimeError("representation is not fitted")
        pairs = [(a, b) for a in range(C) for b in range(a + 1, C)]
        iu = np.triu_indices(C, 1) if C >= 2 else None
        segs = self._segments(T)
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
                # Equal-width frequency quarters for reproducibility.
                start = min(int(band * nb / 4), nb - 1)
                stop = min(max(int((band + 1) * nb / 4), start + 1), nb)
                bands.append(np.mean(power[start:stop, :], axis=0))
            band_arr = np.asarray(bands)  # [4,C]
            energy = np.sum(power, axis=0)

            self_vals: list[float] = []
            for ch in range(C):
                for lag in self._LAGS:
                    if T > lag:
                        z = _safe_standardize(x[:, ch:ch + 1])
                        ac = float(np.mean(z[:-lag] * z[lag:])) if lag else 1.0
                    else:
                        ac = 0.0
                    self_vals.append(float(np.clip(ac, -1, 1)))
                self_vals.extend([
                    float(np.log((std[ch] + eps) / (abs(mean[ch]) + eps))),
                    float(np.log((rms[ch] + eps) / (abs(mean[ch]) + eps))),
                    float(np.log((q75[ch] - q25[ch] + eps) / (std[ch] + eps))),
                    float(np.log((bands[2][ch] + bands[3][ch] + eps)
                                 / (bands[0][ch] + bands[1][ch] + eps))),
                ])
            global_corr = _corr_matrix(x, x, eps)
            if T > 2:
                dx = np.diff(x, axis=0)
                diff_corr = _corr_matrix(dx, dx, eps)
            else:
                diff_corr = np.zeros((C, C), dtype=float)
            best_abs = np.full((C, C), -np.inf, dtype=float)
            best_lag = np.zeros((C, C), dtype=float)
            for lag in range(-self._MAX_LAG, self._MAX_LAG + 1):
                if abs(lag) >= T - 2:
                    continue
                if lag >= 0:
                    ca = x[: T - lag]
                    cb = x[lag:]
                else:
                    ca = x[-lag:]
                    cb = x[: T + lag]
                cm = _corr_matrix(ca, cb, eps)
                take = np.abs(cm) > best_abs
                best_abs = np.where(take, np.abs(cm), best_abs)
                best_lag = np.where(take, float(lag), best_lag)
            best_abs = np.where(np.isfinite(best_abs), best_abs, 0.0)
            logstd_mat = np.log((std[:, None] + eps) / (np.asarray(std)[None, :] + eps))
            logenergy_mat = np.log((energy[:, None] + eps)
                                   / (np.asarray(energy)[None, :] + eps))
            # Correlation of four-band log-power profiles between channels.
            lb = np.log(band_arr + eps)  # [4,C]
            lbc = lb - lb.mean(axis=0, keepdims=True)
            lbn = lbc / np.maximum(np.sqrt(np.sum(lbc * lbc, axis=0, keepdims=True)), eps)
            band_corr = np.clip(lbn.T @ lbn / 4.0, -1.0, 1.0)
            if C >= 2:
                pair_values = []
                for mat in (
                    global_corr, diff_corr, best_abs,
                    logstd_mat, logenergy_mat, band_corr,
                ):
                    pair_values.append(mat[iu].tolist())
                # Reorder to per-pair blocks: corr,diff,maxlag,lag,logstd,logE,bandcorr
                per_pair = []
                for p in range(len(pairs)):
                    per_pair.extend([
                        pair_values[0][p],
                        pair_values[1][p],
                        pair_values[2][p],
                        float(best_lag[iu][p]),
                        pair_values[3][p],
                        pair_values[4][p],
                        pair_values[5][p],
                    ])
            else:
                per_pair = []
            seg_vals = []
            for st, en in segs:
                xs = x[st:en]
                seg_corr = _corr_matrix(xs, xs, eps)
                seg_std = xs.std(axis=0)
                seg_std_mat = np.log((seg_std[:, None] + eps)
                                     / (np.asarray(seg_std)[None, :] + eps))
                seg_energy = np.sum(xs * xs, axis=0)
                seg_energy_mat = np.log((seg_energy[:, None] + eps)
                                        / (np.asarray(seg_energy)[None, :] + eps))
                for p, (a, b) in enumerate(pairs):
                    seg_vals.extend([
                        float(seg_corr[a, b]),
                        float(seg_std_mat[a, b]),
                        float(seg_energy_mat[a, b]),
                    ])
            graph_vals: list[float] = []
            if C >= 2:
                acorr = np.abs(global_corr)
                eig = np.linalg.eigvalsh(acorr)[::-1]
                graph_vals.extend(float(v) for v in eig)
                graph_vals.extend([
                    float(np.trace(acorr) / C),
                    float(np.max(acorr[iu])) if len(acorr[iu]) else 0.0,
                    float(np.mean(acorr[iu])) if len(acorr[iu]) else 0.0,
                    float(eig[0] - eig[1]) if len(eig) > 1 else 0.0,
                ])
            rows.append(self_vals + per_pair + seg_vals + graph_vals)
        out = np.asarray(rows, dtype=np.float64)
        if out.shape[1] != self.n_features_:
            raise AssertionError(
                f"feature count mismatch: {out.shape[1]} vs {self.n_features_}"
            )
        return out


class SupervisedTemporalFragmentRepresentation(
    TemporalFragmentRepresentation
):
    """Temporal fragments selected by supervised class discriminability."""

    name = "temporal_fragment_supervised"

    def __init__(
        self,
        *,
        n_fragments: int = 8,
        fragment_length: int | None = None,
        max_candidates: int = 160,
        max_score_windows: int = 120,
        seed: int = 20261220,
    ) -> None:
        if max_candidates < 1 or max_score_windows < 2:
            raise ValueError("max_candidates and max_score_windows must be positive")
        super().__init__(
            n_fragments=n_fragments,
            fragment_length=fragment_length,
            max_candidates=max_candidates,
            seed=seed,
        )
        self.max_score_windows = int(max_score_windows)

    def fit(self, windows: np.ndarray, y: np.ndarray | None = None):
        arr = _validate_windows(windows)
        N, T, C = arr.shape
        if y is None:
            return super().fit(arr, y)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != N:
            raise ValueError("y must be 1-D with one label per window")
        cands, sources = self._normalize_candidates(arr)
        M, L = cands.shape
        K_n = self.n_fragments
        classes = np.unique(y)
        # Stratified score-window sample.
        rng = np.random.default_rng(self.seed + 31)
        per_class = max(2, self.max_score_windows // max(1, len(classes)))
        score_ids = []
        for c in classes:
            ids = np.flatnonzero(y == c)
            take = min(len(ids), per_class)
            score_ids.extend(rng.choice(ids, size=take, replace=False).tolist())
        if len(score_ids) > self.max_score_windows:
            score_ids = score_ids[: self.max_score_windows]
        score_ids = np.asarray(sorted(set(score_ids)), dtype=int)
        y_score = y[score_ids]
        # Minimum z-normalized distance of every candidate to score windows.
        dist = np.full((len(score_ids), M), np.inf, dtype=float)
        for ch in range(C):
            cand_ids = [k for k, s in enumerate(sources) if s[1] == ch]
            if not cand_ids:
                continue
            frags_ch = cands[cand_ids]
            for row, win_id in enumerate(score_ids):
                col = arr[win_id, :, ch]
                W = np.lib.stride_tricks.sliding_window_view(col, L)
                mu = W.mean(axis=1, keepdims=True)
                sd = W.std(axis=1, keepdims=True)
                safe_sd = np.where(sd < 1e-12, 1.0, sd)
                Z = (W - mu) / (safe_sd * np.sqrt(L))
                Z = np.where(sd < 1e-12, 0.0, Z)
                dots = Z @ frags_ch.T
                d = np.sqrt(np.maximum(0.0, (2.0 - 2.0 * dots) / L))
                dist[row, cand_ids] = d.min(axis=0)
        # Supervised score: MI between quantile-binned min distance and label.
        cls_idx = {int(c): i for i, c in enumerate(classes)}
        y_idx = np.asarray([cls_idx[int(v)] for v in y_score], dtype=int)
        scores = np.zeros(M, dtype=float)
        for k in range(M):
            dk = dist[:, k]
            if not np.isfinite(dk).all():
                continue
            qs = np.unique(np.quantile(dk, (0.25, 0.5, 0.75)))
            if len(qs) == 0:
                continue
            codes = np.digitize(dk, qs, right=True)
            scores[k] = _mi_bc_codes(codes, y_idx, len(classes))
        order = [int(k) for k in np.argsort(-scores, kind="stable")]
        chosen = order[:K_n]
        if not chosen:
            raise ValueError("no fragment candidates were scored")
        self.fragments_ = cands[chosen]
        self.fragment_sources_ = [sources[k] for k in chosen]
        self.fragment_length_ = L
        self.n_fragments_ = len(chosen)
        self.selection_mi_ = np.asarray([scores[k] for k in chosen])
        names = []
        for k in range(self.n_fragments_):
            names.extend([
                f"frag{k}_dist", f"frag{k}_pos", f"frag{k}_channel",
                f"frag{k}_log_std_ratio",
            ])
        for a in range(self.n_fragments_):
            for b in range(a + 1, self.n_fragments_):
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


def _quantile_edges(col: np.ndarray, n_bins: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.unique(np.quantile(col, qs))


class BinnedQuantileDescriptionModel:
    """Class descriptions as quantile-bin distributions over selected features."""

    def __init__(
        self,
        *,
        n_bins: int = 5,
        max_features_per_class: int = 10,
        bic_multiplier: float = 1.0,
        stability_weight: float = 0.05,
        pool_size: int = 80,
        alpha: float = 1.0,
        min_bin_count: int = 2,
        stability_splits: int = 5,
        stability_fraction: float = 0.8,
        selection_stability_splits: int = 3,
        seed: int = 20261220,
    ):
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if max_features_per_class < 1 or pool_size < 1 or min_bin_count < 1:
            raise ValueError("counts must be positive")
        if bic_multiplier < 0.0 or stability_weight < 0.0:
            raise ValueError("penalties must be non-negative")
        if alpha <= 0.0 or not 0.5 < stability_fraction <= 1.0:
            raise ValueError("invalid alpha or stability_fraction")
        if stability_splits < 1 or selection_stability_splits < 1:
            raise ValueError("stability counts must be >= 1")
        self.n_bins = int(n_bins)
        self.max_features_per_class = int(max_features_per_class)
        self.bic_multiplier = float(bic_multiplier)
        self.stability_weight = float(stability_weight)
        self.pool_size = int(pool_size)
        self.alpha = float(alpha)
        self.min_bin_count = int(min_bin_count)
        self.stability_splits = int(stability_splits)
        self.stability_fraction = float(stability_fraction)
        self.selection_stability_splits = int(selection_stability_splits)
        self.seed = int(seed)
        self._fitted = False

    def _transform_codes(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        out = np.zeros((len(arr), len(self.kept_features_)), dtype=int)
        for m, (j, edges) in enumerate(self.kept_features_):
            out[:, m] = np.digitize(
                arr[:, j], np.asarray(edges), right=True
            )
        return out

    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names: Sequence[str] | None = None) -> "BinnedQuantileDescriptionModel":
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
            raise ValueError("X must be finite 2-D")
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(arr):
            raise ValueError("y shape mismatch")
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
        # Keep features with all quantile bins sufficiently populated.
        kept = []
        for j in range(arr.shape[1]):
            edges = _quantile_edges(arr[:, j], self.n_bins)
            if len(edges) != self.n_bins - 1:
                continue
            codes = np.digitize(arr[:, j], edges, right=True)
            counts = np.bincount(codes, minlength=self.n_bins)
            if np.any(counts < self.min_bin_count):
                continue
            kept.append((j, tuple(float(e) for e in edges)))
        if not kept:
            raise ValueError("no valid quantile-binned features")
        self.kept_features_ = kept
        self.feature_indices_ = [int(j) for j, _ in kept]
        self.feature_names_kept_ = [self.feature_names_[j] for j in self.feature_indices_]
        codes = self._transform_codes(arr)
        M = codes.shape[1]
        B = self.n_bins
        K = self.n_classes_
        # Bin distributions and stability across stratified subsamples.
        counts = np.zeros((K, M, B), dtype=float)
        for c in range(K):
            mask = y_idx == c
            for m in range(M):
                counts[c, m] = np.bincount(
                    codes[mask, m], minlength=B
                )
        n_c = np.bincount(y_idx, minlength=K).astype(float)
        self.p_bin_ = (counts + self.alpha) / (n_c[:, None, None] + self.alpha * B)
        # Stability: mean TV distance across subsamples.
        rng = np.random.default_rng(self.seed)
        reps = np.zeros((self.stability_splits, K, M, B), dtype=float)
        for b in range(self.stability_splits):
            subs = []
            for c in range(K):
                ix = np.flatnonzero(y_idx == c)
                k = max(2, int(round(self.stability_fraction * len(ix))))
                k = min(k, len(ix))
                subs.append(rng.choice(ix, size=k, replace=False))
            sub = np.concatenate(subs)
            for c in range(K):
                mm = sub[y_idx[sub] == c]
                nc_sub = len(mm)
                if nc_sub == 0:
                    reps[b, c] = self.p_bin_[c]
                else:
                    for m in range(M):
                        cnt = np.bincount(codes[mm, m], minlength=B)
                        reps[b, c, m] = (cnt + self.alpha) / (
                            nc_sub + self.alpha * B
                        )
        self.stability_ = 0.5 * np.mean(
            np.sum(np.abs(reps - self.p_bin_[None, :, :, :]), axis=3), axis=0
        )  # [K,M]

        def select(R_codes: np.ndarray, y_bin: np.ndarray, c: int,
                   pool: Sequence[int], stability: np.ndarray,
                   sample_n: int) -> tuple[list[int], list[dict[str, Any]]]:
            selected: list[int] = []
            joint = np.zeros(len(y_bin), dtype=int)
            current_obj = 0.0
            history = []
            for _ in range(self.max_features_per_class):
                best = None
                for m in sorted(pool):
                    if m in selected:
                        continue
                    new_joint = joint * B + R_codes[:, m]
                    mi = _mi_bc_codes(new_joint, y_bin, 2)
                    p = len(selected) + 1
                    complexity = (
                        self.bic_multiplier * 0.5 * np.log(max(2, sample_n))
                        / max(2, sample_n) * (B - 1) * p
                    )
                    stabs = list(stability[c, selected]) + [float(stability[c, m])]
                    stab_mean = float(np.mean(stabs))
                    obj = mi - complexity - self.stability_weight * stab_mean
                    if best is None or obj > best[0] + 1e-15:
                        best = (obj, mi, m, new_joint, stab_mean)
                if best is None:
                    break
                obj, mi, m, new_joint, stab_mean = best
                if obj <= current_obj:
                    break
                selected.append(int(m))
                joint = new_joint
                current_obj = obj
                history.append({
                    "feature_kept_index": int(m),
                    "feature_index": int(self.feature_indices_[m]),
                    "mi_bc_nats": float(mi),
                    "objective": float(obj),
                    "mean_stability_tv": float(stab_mean),
                })
            return selected, history

        self.class_sets_: dict[int, list[int]] = {}
        self.class_pools_: dict[int, list[int]] = {}
        self.class_histories_: dict[int, list[dict[str, Any]]] = {}
        for c in range(K):
            y_bin = (y_idx == c).astype(int)
            scores = np.asarray([
                _mi_bc_codes(codes[:, m], y_bin, 2) for m in range(M)
            ], dtype=float)
            order = [int(m) for m in np.argsort(-scores, kind="stable")]
            pool = order[: self.pool_size]
            selected, hist = select(
                codes, y_bin, c, pool, self.stability_, n
            )
            if not selected and pool:
                selected = [int(pool[0])]
            self.class_sets_[c] = selected
            self.class_pools_[c] = pool
            self.class_histories_[c] = hist
        self.selected_union_ = sorted({
            int(m) for sel in self.class_sets_.values() for m in sel
        })
        self.used_features_ = sorted({
            int(self.feature_indices_[m]) for m in self.selected_union_
        })
        # Selection stability on training subsamples.
        rng2 = np.random.default_rng(self.seed + 77)
        per_class = {c: [] for c in range(K)}
        for _ in range(self.selection_stability_splits):
            subs = []
            for c in range(K):
                ix = np.flatnonzero(y_idx == c)
                k = max(2, int(round(self.stability_fraction * len(ix))))
                k = min(k, len(ix))
                subs.append(rng2.choice(ix, size=k, replace=False))
            sub = np.concatenate(subs)
            codes_sub = codes[sub]
            y_sub_idx = y_idx[sub]
            for c in range(K):
                y_bin = (y_sub_idx == c).astype(int)
                if len(np.unique(y_bin)) < 2:
                    continue
                sel_sub, _ = select(
                    codes_sub, y_bin, c, self.class_pools_[c],
                    self.stability_, len(y_bin),
                )
                a = set(self.class_sets_[c])
                b = set(sel_sub)
                per_class[c].append(
                    1.0 if not (a | b) else len(a & b) / len(a | b)
                )
        self.selection_stability_per_class_ = {
            c: float(np.mean(v)) if v else 0.0
            for c, v in per_class.items()
        }
        self.selection_stability_ = float(np.mean([
            self.selection_stability_per_class_[c] for c in range(K)
        ]))
        self._fitted = True
        return self

    def transform_onehot(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        codes = self._transform_codes(arr)
        parts = []
        for m in self.selected_union_:
            oh = np.zeros((len(arr), self.n_bins), dtype=float)
            oh[np.arange(len(arr)), codes[:, m]] = 1.0
            parts.append(oh)
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(arr), 0))

    def transform_selected_continuous(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr[:, self.used_features_]

    def description_stats(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("model is not fitted")
        per = [len(self.class_sets_[c]) for c in range(self.n_classes_)]
        return {
            "n_candidate_features": len(self.kept_features_),
            "n_selected_union_features": len(self.selected_union_),
            "per_class_feature_counts": per,
            "mean_selected_features": float(np.mean(per)),
            "min_selected_features": int(min(per)),
            "max_selected_features": int(max(per)),
            "selection_stability_jaccard": float(self.selection_stability_),
        }


__all__ = [
    "MultiScaleDependencyRepresentation",
    "SupervisedTemporalFragmentRepresentation",
    "BinnedQuantileDescriptionModel",
]
