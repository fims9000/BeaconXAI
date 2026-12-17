"""Event-binding stress checks for fixed time-series edits.

All shifts are non-circular: samples leaving one edge are dropped and the
opposite edge is padded with the boundary value (edge clipping). Shifted masks
abstain when any selected interval crosses a window boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .contrastive import Component


def shift_series(x: np.ndarray, lag: int) -> np.ndarray:
    """Shift a [T, C] series by an integer number of samples, edge-clipped.

    Positive lag moves the event to later indices (right, a delay). Negative
    lag moves it to earlier indices (left, an advance). There is no wrap.
    """
    x = np.asarray(x)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("finite nonempty [T, C] series required")
    if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool):
        raise ValueError("integer lag required")
    lag = int(lag)
    t = len(x)
    if abs(lag) >= t:
        raise ValueError("lag must be shorter than the series")
    if lag == 0:
        return x.copy()
    if lag > 0:
        return np.concatenate(
            [np.repeat(x[:1], lag, axis=0), x[:-lag]], axis=0)
    k = -lag
    return np.concatenate(
        [x[k:], np.repeat(x[-1:], k, axis=0)], axis=0)


def shifted_components(components, lag: int):
    """Return the same ordered components with all time intervals shifted."""
    if not isinstance(lag, (int, np.integer)) or isinstance(lag, bool):
        raise ValueError("integer lag required")
    lag = int(lag)
    result = []
    for c in components:
        if getattr(c, "regions", None) is not None or getattr(c, "preserve_gravity", False):
            raise ValueError("linked-component geometry is not supported by a simple time shift")
        result.append(Component(c.group, c.time_bin, c.t0 + lag, c.t1 + lag,
                                c.c0, c.c1))
    return result


def mask_in_bounds(components, selected, length: int) -> bool:
    """True iff every selected interval lies wholly inside [0, length)."""
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("selected components must be nonempty and distinct")
    for idx in selected:
        c = components[idx]
        if c.t0 < 0 or c.t1 > length or c.t0 >= c.t1:
            return False
    return True


def support_fraction(source: np.ndarray, edited: np.ndarray) -> float:
    source, edited = np.asarray(source), np.asarray(edited)
    if source.shape != edited.shape or not len(source):
        raise ValueError("same nonempty shape required")
    return float(np.mean(np.abs(edited - source) > 1e-8))


def estimate_lag(reference: np.ndarray, shifted: np.ndarray,
                 max_lag: int) -> int:
    """Signal-only lag estimate between an original and a shifted series.

    Exhaustively minimizes mean squared difference over ``[-max_lag, max_lag]``.
    Ties are resolved toward the smaller absolute lag, then the negative lag.
    No labels, class targets or model outputs are used.
    """
    reference, shifted = np.asarray(reference), np.asarray(shifted)
    if (reference.ndim != 2 or reference.shape != shifted.shape
            or not len(reference) or not np.isfinite(reference).all()
            or not np.isfinite(shifted).all()):
        raise ValueError("same-shaped finite [T, C] series required")
    if (not isinstance(max_lag, (int, np.integer)) or isinstance(max_lag, bool)
            or max_lag < 0 or max_lag >= len(reference)):
        raise ValueError("max_lag must be in [0, T)")
    max_lag = int(max_lag)
    best = None
    for lag in range(-max_lag, max_lag + 1):
        candidate = shift_series(reference, lag)
        mse = float(np.mean((candidate - shifted) ** 2))
        key = (mse, abs(lag), lag)
        if best is None or key < best[0]:
            best = (key, lag)
    return int(best[1])
