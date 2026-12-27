"""Artifact-local subclass: pooled-transport v2 gate with reserve-panel donors.

Development architecture iteration only.

Change relative to pooled_transport_m8_k4_v2 (dev_bench_2026_12_26):
  The pooled transport gate (m=8, k=4) evaluates the SAME candidate masks on
  8 target-class held-out donors, but chosen from the FAR/RESERVE panel of the
  target donor pool -- sorted donor positions 10..17 inclusive (0-based
  positions in the distance-ordered pool returned by _donor_indices) -- instead
  of the nearest eligible positions 2..9.

  Still required:
    * disjoint from the two working donors (pool positions 0..1, or any
      explicitly passed working donor ids),
    * >= 2 distinct donor records.

  If the target-class donor pool has fewer than 18 positions (so positions
  10..17 cannot be filled), or a reserve slot collides with a working donor,
  the case raises ReservePanelDonorShortage (a donor-support refusal, recorded
  as non-issued with failure_reason=reserve_panel_donor_shortage).  No silent
  fallback to a nearer panel is performed.

All other gates, candidate construction, selector, specificity calibration,
seam/noise/delay checks, working donors (0..1) and seam/delay held-out donors
(2..3) are inherited UNCHANGED from PooledTransportExplainer / BeaconExplainer.

No edits to beaconxai/explainer.py, frozen/, or .research/.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# Resolve the baseline wrapper from the sibling dev-bench artifact (read-only).
import sys
from pathlib import Path

_DEV_BENCH = Path(__file__).resolve().parents[1] / "dev_bench_2026_12_26"
if str(_DEV_BENCH) not in sys.path:
    sys.path.insert(0, str(_DEV_BENCH))

from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION as BASE_GATE_VERSION,
    M_DONORS,
    K_THRESHOLD,
    PooledTransportExplainer,
)

GATE_VERSION = "pooled_transport_m8_k4_v2_reserve_panel_10_17"
RESERVE_PANEL_START = 10
RESERVE_PANEL_POSITIONS = tuple(range(10, 18))


class ReservePanelDonorShortage(RuntimeError):
    """Target-class donor pool cannot fill the reserved far panel (10..17)."""


def select_reserve_panel_heldout(
    pool: Sequence[int],
    work_ids: Sequence[int],
    donor_records: Sequence[int],
    m: int = M_DONORS,
    start: int = RESERVE_PANEL_START,
) -> list[int]:
    """Select m held-out target donors from pool positions start..start+m-1.

    Disjoint from working donors and from >= 2 donor records.  No fallback to
    nearer positions: a short or colliding reserve panel is a refusal.
    """
    work = {int(v) for v in work_ids}
    end = int(start) + int(m)
    positions = range(int(start), end)
    panel: list[int] = []
    for p in positions:
        if p >= len(pool):
            break
        idx = int(pool[p])
        if idx in work:
            continue
        panel.append(idx)
    if len(panel) < int(m):
        raise ReservePanelDonorShortage(
            f"only {len(panel)} eligible held-out donors (< {int(m)}) "
            f"in reserve panel positions {int(start)}..{end - 1}; "
            f"target donor pool size={len(pool)}"
        )
    if len({int(donor_records[i]) for i in panel}) < 2:
        base_rec = int(donor_records[panel[0]])
        for cand in pool[end:]:
            ci = int(cand)
            if ci not in work and int(donor_records[ci]) != base_rec:
                panel[-1] = ci
                break
    if len({int(donor_records[i]) for i in panel}) < 2:
        raise RuntimeError("pooled held-out donors from a single record")
    return panel


class ReservePanelTransportExplainer(PooledTransportExplainer):
    """Pooled m=8 k=4 transport gate on reserve panel pool[10:18]."""

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        donor_records: Sequence[int],
        classes: Sequence[Any] | None = None,
        config=None,
        transport_m: int = M_DONORS,
        transport_k: int = K_THRESHOLD,
        reserve_panel_start: int = RESERVE_PANEL_START,
    ):
        super().__init__(
            model,
            X_train,
            y_train,
            donor_records=donor_records,
            classes=classes,
            config=config,
            transport_m=transport_m,
            transport_k=transport_k,
        )
        self.reserve_panel_start = int(reserve_panel_start)

    def _audit_selected(
        self,
        x: np.ndarray,
        working_ids: list[int],
        heldout_ids: list[int],
        wrong_groups: list[list[int]],
        target: int,
        candidate_masks: list[tuple[tuple[int, int], ...]],
    ) -> dict[str, Any]:
        audit = super()._audit_selected(
            x, working_ids, heldout_ids, wrong_groups, target,
            candidate_masks,
        )
        pool = self._donor_indices(target, x)
        reserve_ids = select_reserve_panel_heldout(
            pool,
            working_ids,
            self.donor_records,
            m=self.transport_m,
            start=self.reserve_panel_start,
        )
        if not set(reserve_ids).isdisjoint({int(v) for v in working_ids}):
            raise RuntimeError("reserve panel overlaps working donors")
        if len(set(reserve_ids)) != len(reserve_ids):
            raise RuntimeError("duplicate donor in reserve panel")
        reserve_windows = [self.X_train[i] for i in reserve_ids]
        preds, _ = self._eval_masks(
            x, reserve_windows, candidate_masks, target
        )
        flips = (preds == int(target))
        counts = flips.sum(axis=1)
        n_donors = len(reserve_ids)
        candidates = audit["candidates"]
        if len(candidates) != len(candidate_masks):
            raise RuntimeError("candidate/mask length mismatch")
        # Map each donor index to its position in the sorted target donor pool
        # so the reserved panel is auditable.
        pos_by_idx = {int(idx): p for p, idx in enumerate(pool)}
        reserve_positions = [int(pos_by_idx[i]) for i in reserve_ids]
        for i, cand in enumerate(candidates):
            cnt = int(counts[i])
            tp = bool(cnt >= self.transport_k)
            cand["transport_pass"] = tp
            cand["pooled_transport_gate_version"] = GATE_VERSION
            cand["pooled_transport_flip_count"] = cnt
            cand["pooled_transport_flip_rate"] = float(cnt / n_donors)
            cand["pooled_transport_k"] = int(self.transport_k)
            cand["pooled_transport_m"] = int(n_donors)
            cand["pooled_heldout_donor_indices"] = list(reserve_ids)
            cand["pooled_heldout_donor_records"] = [
                int(self.donor_records[d]) for d in reserve_ids
            ]
            cand["pooled_heldout_panel_positions"] = list(reserve_positions)
            cand["pooled_heldout_panel"] = (
                f"reserve_{self.reserve_panel_start}_"
                f"{self.reserve_panel_start + self.transport_m - 1}"
            )
            cand["pooled_heldout_disjoint_working"] = True
            cand["strong_except_delay"] = bool(
                tp
                and cand["minimal"]
                and cand["seam_pass"]
                and cand["noise_stable"]
                and cand["specificity_calibrated"]
            )
            cand["strong_with_delay"] = bool(
                cand["strong_except_delay"]
                and cand["delay_pass_unchanged"]
            )
        audit["pooled_transport"] = {
            "gate_version": GATE_VERSION,
            "base_gate_version": BASE_GATE_VERSION,
            "panel_mode": "reserve_far_panel",
            "panel_positions": [int(p) for p in reserve_positions],
            "panel_position_spec": (
                f"pool[{self.reserve_panel_start}:"
                f"{self.reserve_panel_start + self.transport_m}]"
            ),
            "m": int(n_donors),
            "k": int(self.transport_k),
            "pooled_donor_indices": list(reserve_ids),
            "pooled_donor_records": [
                int(self.donor_records[d]) for d in reserve_ids
            ],
            "working_donor_indices": [int(v) for v in working_ids],
            "disjoint_working": bool(
                set(reserve_ids).isdisjoint({int(v) for v in working_ids})
            ),
            "n_distinct_records": int(
                len({int(self.donor_records[d]) for d in reserve_ids})
            ),
        }
        return audit
