"""Generic vector adapters for the modality-agnostic concept architecture.

The core model in ``beaconxai.concept_architecture`` accepts only fixed-size
vectors.  These helpers are optional adapters; they contain no assumptions
about labels, models or explanation budgets.
"""
from __future__ import annotations

import numpy as np


def time_series_window_features(x: np.ndarray, n_fft_bands: int = 4) -> np.ndarray:
    """Summarize [N, T, C] windows into generic per-channel vector features.

    The adapter is only a convenience for sensor-window datasets.  The concept
    architecture itself is not time-series-specific and can receive tabular
    vectors, flattened images or any other fixed-dimensional representation.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 1:
        raise ValueError("expected [N, T>=2, C] sensor windows")
    if not np.isfinite(arr).all():
        raise ValueError("input windows must be finite")
    if not isinstance(n_fft_bands, (int, np.integer)) or n_fft_bands < 1:
        raise ValueError("n_fft_bands must be a positive integer")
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
    n_bins = power.shape[1]
    bands = []
    for band in range(int(n_fft_bands)):
        start = min(int(band * n_bins / int(n_fft_bands)), n_bins - 1)
        stop = min(max(int((band + 1) * n_bins / int(n_fft_bands)), start + 1),
                   n_bins)
        bands.append(np.log1p(np.mean(power[:, start:stop, :], axis=1)))
    return np.concatenate([mean, std, mn, mx, rms, mad, q25, q75] + bands, axis=1)
