"""CC-CARD class-contrastive interval proposal (gate-blind, fit-only).

Protocol §4.1: D(a, L) computed from fit windows only; NMS deterministic.
The proposal set is direction-free in the binary task and never sees case
signals, held-out donors, gates, or validation/test data.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

LENGTHS = (50, 100, 150, 200, 300)
K_PROPOSALS = 8


def compute_d_map(
    fit_windows: np.ndarray,
    fit_y: np.ndarray,
    *,
    lengths: Sequence[int] = LENGTHS,
    eps: float = 1e-8,
) -> dict[int, np.ndarray]:
    """Compute D(a, L) for every a and L using fit windows only.

    Returns ``{L: D_array}`` where D_array has shape ``(T - L + 1,)``.
    """
    x = np.asarray(fit_windows, dtype=np.float64)
    if x.ndim == 3:
        if x.shape[2] != 1:
            raise ValueError("expected single-channel windows [N,T,1]")
        x = x[..., 0]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("fit windows must be finite [N,T]")
    y = np.asarray(fit_y, dtype=int)
    if len(y) != len(x):
        raise ValueError("label length mismatch")
    if not (np.any(y == 0) and np.any(y == 1)):
        raise ValueError("both fit classes are required")
    n, t_len = x.shape
    cs = np.concatenate(
        [np.zeros((n, 1), dtype=np.float64), np.cumsum(x, axis=1)], axis=1
    )
    by_class = {}
    counts = {}
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        counts[c] = int(len(idx))
        by_class[c] = cs[idx]
    out: dict[int, np.ndarray] = {}
    for L in lengths:
        L = int(L)
        if L < 1 or L > t_len:
            raise ValueError(f"invalid length {L} for T={t_len}")
        n_a = t_len - L + 1
        sum_c: dict[int, np.ndarray] = {}
        var_c: dict[int, np.ndarray] = {}
        for c in (0, 1):
            sub = by_class[c]
            means = (sub[:, L:] - sub[:, :-L]) / float(L)
            n_c = float(counts[c])
            mu = means.sum(axis=0) / n_c
            sq = (means * means).sum(axis=0) / n_c
            v = np.maximum(sq - mu * mu, 0.0)
            sum_c[c] = mu
            var_c[c] = v
        d = np.abs(sum_c[1] - sum_c[0]) / np.sqrt(
            var_c[1] + var_c[0] + float(eps)
        )
        out[L] = d.reshape(n_a)
    return out


def select_proposals(
    d_map: dict[int, np.ndarray],
    *,
    time_len: int,
    k: int = K_PROPOSALS,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Deterministic NMS: sort by (-D, L, a); keep non-overlapping; stop at k."""
    candidates: list[tuple[float, int, int]] = []
    for L in sorted(d_map):
        d = np.asarray(d_map[L], dtype=np.float64)
        for a in range(len(d)):
            candidates.append((float(d[a]), int(L), int(a)))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    occupied = np.zeros(int(time_len), dtype=bool)
    proposals: list[tuple[int, int]] = []
    d_values: list[float] = []
    for d_val, L, a in candidates:
        b = a + L
        if b > time_len:
            continue
        if occupied[a:b].any():
            continue
        proposals.append((a, b))
        d_values.append(float(d_val))
        occupied[a:b] = True
        if len(proposals) >= int(k):
            break
    return proposals, d_values


def compute_proposals(
    fit_windows: np.ndarray,
    fit_y: np.ndarray,
    *,
    time_len: int = 1000,
    lengths: Sequence[int] = LENGTHS,
    k: int = K_PROPOSALS,
) -> dict:
    d_map = compute_d_map(fit_windows, fit_y, lengths=lengths)
    proposals, d_values = select_proposals(d_map, time_len=time_len, k=k)
    return {
        "lengths": [int(L) for L in lengths],
        "k": int(k),
        "proposals": [[int(a), int(b)] for a, b in proposals],
        "d_values": [float(v) for v in d_values],
        "d_map": {int(L): d_map[L].tolist() for L in sorted(d_map)},
    }
