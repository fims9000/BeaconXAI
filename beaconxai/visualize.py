"""Visualization helpers for BEACON explanation cards."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def plot_explanation(
    card: Any,
    window: np.ndarray,
    *,
    path: str | Path | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (8.0, 4.0),
):
    """Plot a time-series window with issued counterfactual intervals shaded.

    Parameters
    ----------
    card:
        :class:`beaconxai.ExplanationCard` (or dict with same keys).
    window:
        Array ``[T]`` or ``[T, C]``.
    path:
        Optional output path (PNG/PDF/SVG). Parent directories are created.
    """
    import matplotlib

    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = card.to_dict() if hasattr(card, "to_dict") else dict(card)
    x = np.asarray(window, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("window must be [T] or [T, C]")
    t, c = x.shape
    fig, axes = plt.subplots(
        c, 1, figsize=(figsize[0], max(figsize[1], 1.8 * c)),
        sharex=True, squeeze=False,
    )
    intervals = data.get("intervals", []) if data.get("issued") else []
    for ch in range(c):
        ax = axes[ch, 0]
        ax.plot(np.arange(t), x[:, ch], color="#1f4e79", lw=1.4)
        for a, b in intervals:
            ax.axvspan(int(a), int(b), color="#e67e22", alpha=0.28)
        ax.set_ylabel(f"ch{ch}")
        ax.grid(alpha=0.2)
    level = data.get("verification_level", 0)
    if title is None:
        pred = data.get("predicted_label")
        target = data.get("target_label")
        status = (
            f"L{level}, W={data.get('working_confidence')}"
            if data.get("issued")
            else f"refused: {data.get('failure_reason')}"
        )
        title = f"BEACON: predicted {pred} -> target {target} ({status})"
    axes[0, 0].set_title(title, fontsize=10)
    axes[-1, 0].set_xlabel("time sample")
    fig.tight_layout()
    if path is not None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
    return fig


__all__ = ["plot_explanation"]
