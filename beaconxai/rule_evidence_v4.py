"""Exploratory BEACON-R v4: multi-scale local features and shapelet features.

This module adds feature extractors for the next exploratory iteration:

* ``extract_multiscale_local_features`` concatenates the local/cross-channel
  descriptors of v3 over several temporal scales (2/4/8 segments, filtered by
  a minimum segment length);
* ``fit_shapelet_features`` fits a supervised RandomShapeletTransform on the
  training split only and returns distance features for train and query
  windows (explicit local subsequence templates).

The hybrid additive rule architecture remains in ``rule_evidence_v3`` and now
supports an optional sparse (elastic-net) readout via ``readout_l1_ratio``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from beaconxai.rule_evidence_v3 import (
    extract_local_multichannel_features,
)


def extract_multiscale_local_features(
    windows: np.ndarray,
    *,
    segment_counts: tuple[int, ...] = (2, 4, 8),
    min_segment_length: int = 8,
    max_channels_for_pairs: int = 12,
    pair_lags: int = 3,
) -> tuple[np.ndarray, list[str]]:
    """Concatenate local features across temporal scales.

    A segment count is included only when ``T // count >= min_segment_length``.
    If none qualify, a single scale with the largest allowed count is used.
    """
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 2 or arr.shape[2] < 1:
        raise ValueError("expected finite windows of shape [N, T>=2, C]")
    if not np.isfinite(arr).all():
        raise ValueError("windows must be finite")
    if not segment_counts or any(int(s) < 1 for s in segment_counts):
        raise ValueError("segment_counts must contain positive integers")
    T = int(arr.shape[1])
    valid = [
        int(s) for s in sorted(set(int(v) for v in segment_counts))
        if T // int(s) >= int(min_segment_length)
    ]
    if not valid:
        valid = [max(1, min(max(segment_counts), max(1, T // max(2, min_segment_length))))]
    blocks = []
    names: list[str] = []
    for s in valid:
        block, block_names = extract_local_multichannel_features(
            arr,
            n_segments=s,
            max_channels_for_pairs=max_channels_for_pairs,
            pair_lags=pair_lags,
        )
        blocks.append(block)
        names.extend([f"ms{s}_{name}" for name in block_names])
    out = np.concatenate(blocks, axis=1)
    if out.shape != (len(arr), len(names)):
        raise AssertionError("multiscale local feature shape mismatch")
    if not np.isfinite(out).all():
        raise AssertionError("multiscale local features must be finite")
    return out, names


def fit_shapelet_features(
    windows_train: np.ndarray,
    y_train: np.ndarray,
    windows_val: np.ndarray,
    *,
    n_shapelet_samples: int = 300,
    max_shapelets: int = 30,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Fit RandomShapeletTransform on training windows and transform both splits.

    Input windows are expected as ``[N, T, C]``; aeon receives ``[N, C, T]``.
    The transform uses training labels only and is never fitted on validation.
    """
    Xtr = np.asarray(windows_train, dtype=np.float64)
    Xva = np.asarray(windows_val, dtype=np.float64)
    y = np.asarray(y_train)
    if Xtr.ndim != 3 or Xva.ndim != 3:
        raise ValueError("windows must be 3-D [N, T, C]")
    if Xtr.shape[1:] != Xva.shape[1:]:
        raise ValueError("train and validation window shapes differ")
    if len(y) != len(Xtr):
        raise ValueError("y_train length mismatch")
    if n_shapelet_samples < 1 or max_shapelets < 1:
        raise ValueError("shapelet sample/count parameters must be positive")
    T = int(Xtr.shape[1])
    min_len = max(3, min(10, T // 8))
    max_len = max(min_len, min(50, T // 4))
    from aeon.transformations.collection.shapelet_based import (
        RandomShapeletTransform,
    )

    transform = RandomShapeletTransform(
        n_shapelet_samples=int(n_shapelet_samples),
        max_shapelets=int(max_shapelets),
        min_shapelet_length=min_len,
        max_shapelet_length=max_len,
        remove_self_similar=True,
        n_jobs=1,
        random_state=int(seed),
    )
    Ztr = np.asarray(
        transform.fit_transform(
            np.ascontiguousarray(Xtr.transpose(0, 2, 1)), y
        ),
        dtype=np.float64,
    )
    Zva = np.asarray(
        transform.transform(
            np.ascontiguousarray(Xva.transpose(0, 2, 1))
        ),
        dtype=np.float64,
    )
    if Ztr.ndim == 1:
        Ztr = Ztr[:, None]
    if Zva.ndim == 1:
        Zva = Zva[:, None]
    if Ztr.shape[1] != Zva.shape[1]:
        raise AssertionError("shapelet train/validation feature count mismatch")
    if not np.isfinite(Ztr).all() or not np.isfinite(Zva).all():
        raise AssertionError("shapelet distances must be finite")
    shapelets = getattr(transform, "shapelets", [])
    metadata = []
    for item in shapelets:
        try:
            quality, length, position, channel, case_index, class_label = item[:6]
            metadata.append({
                "quality": float(quality),
                "length": int(length),
                "position": int(position),
                "channel": int(channel),
                "case_index": int(case_index),
                "class_label": int(class_label),
            })
        except Exception:
            metadata.append({})
    names = [f"shapelet_{k}_distance" for k in range(Ztr.shape[1])]
    return {
        "train": Ztr,
        "val": Zva,
        "names": names,
        "metadata": metadata,
        "parameters": {
            "n_shapelet_samples": int(n_shapelet_samples),
            "max_shapelets": int(max_shapelets),
            "min_shapelet_length": int(min_len),
            "max_shapelet_length": int(max_len),
            "seed": int(seed),
        },
    }


__all__ = [
    "extract_multiscale_local_features",
    "fit_shapelet_features",
]
