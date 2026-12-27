"""Artifact-local wrapper: reserve-panel pooled transport gate with fallback.

Development architecture iteration only (arch2).

Relative to reserve_panel_wrapper.py (arch1, no fallback):
  * Primary mechanism unchanged: pooled transport gate (m=8, k=4) evaluates
    candidate masks on 8 target-class held-out donors from the FAR/RESERVE
    panel, sorted target-donor pool positions 10..17 (0-based positions in
    the distance-ordered pool returned by _donor_indices).
  * Deterministic fallback (pre-specified): if the far panel cannot supply
    m=8 eligible donors (fewer than 8 eligible positions in pool[10:18], or
    fewer than 2 distinct donor records after the existing replacement rule),
    the case uses the ORIGINAL nearest eligible target-donor rule
    (select_pooled_heldout: first 8 eligible donors from the pool skipping
    working donors -> effectively original pool[2:10] when working donors are
    pool[0:2], with the existing distinct-record replacement).  No adaptive
    m/k; if the nearest rule still has <8 eligible donors (or <2 records),
    the base pooled_donor_shortage refusal is preserved.
  * No other change: candidate masks, selector, specificity calibration,
    seam/noise/delay gates, working donors, seam/delay held-out donors and
    card construction are inherited UNCHANGED from BeaconExplainer /
    PooledTransportExplainer.

The fallback case is relabelled with the new gate version and audited as
panel_mode="nearest_fallback"; it is NOT a reserve-panel pass.  When the
nearest rule runs first inside PooledTransportExplainer._audit_selected and
succeeds, those already-computed donor flips are reused for the fallback, so
the fallback outcome is exactly the baseline pooled-v2 outcome.

No edits to beaconxai/explainer.py, frozen/, or .research/.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_DEV_BENCH = Path(__file__).resolve().parents[1] / "dev_bench_2026_12_26"
_ARCH1 = Path(__file__).resolve().parents[1] / "dev_bench_arch_2026_12_26"
for _p in (str(_DEV_BENCH), str(_ARCH1)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION as BASE_GATE_VERSION,
    M_DONORS,
    K_THRESHOLD,
    PooledTransportExplainer,
    select_pooled_heldout,
)
from reserve_panel_wrapper import (  # noqa: E402
    GATE_VERSION as RESERVE_ONLY_GATE_VERSION,
    RESERVE_PANEL_START,
    RESERVE_PANEL_POSITIONS,
    ReservePanelDonorShortage,
)

GATE_VERSION = (
    "pooled_transport_m8_k4_v2_reserve_panel_10_17_fallback_nearest8"
)


def select_reserve_panel_heldout(
    pool: Sequence[int],
    work_ids: Sequence[int],
    donor_records: Sequence[int],
    m: int = M_DONORS,
    start: int = RESERVE_PANEL_START,
) -> list[int]:
    """Select m held-out target donors from pool positions start..start+m-1.

    Raises ReservePanelDonorShortage if fewer than m eligible donors can be
    filled OR if the panel cannot reach >=2 distinct donor records (after the
    same replacement rule as the baseline nearest rule).
    """
    work = {int(v) for v in work_ids}
    end = int(start) + int(m)
    panel: list[int] = []
    for p in range(int(start), end):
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
        raise ReservePanelDonorShortage(
            "reserve pooled held-out donors come from a single donor record"
        )
    return panel


class ReserveFallbackTransportExplainer(PooledTransportExplainer):
    """Pooled m=8 k=4 transport gate: far reserve panel, nearest-8 fallback."""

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

    def _write_candidate_fields(
        self,
        audit: dict[str, Any],
        *,
        counts: Sequence[int],
        donor_ids: Sequence[int],
        positions: Sequence[int],
        panel_mode: str,
        fallback_used: bool,
        fallback_reason: str | None,
        target: int,
        target_pool_size: int,
        working_ids: Sequence[int],
        working_positions: Sequence[int],
        expected_nearest_positions: Sequence[int],
    ) -> None:
        candidates = audit["candidates"]
        if len(candidates) != len(counts):
            raise RuntimeError("candidate/mask length mismatch")
        n_donors = len(donor_ids)
        if n_donors != int(self.transport_m):
            raise RuntimeError(
                f"pooled held-out panel size {n_donors} != {self.transport_m}"
            )
        for i, cand in enumerate(candidates):
            cnt = int(counts[i])
            tp = bool(cnt >= self.transport_k)
            cand["transport_pass"] = tp
            cand["pooled_transport_gate_version"] = GATE_VERSION
            cand["pooled_transport_flip_count"] = cnt
            cand["pooled_transport_flip_rate"] = float(cnt / n_donors)
            cand["pooled_transport_k"] = int(self.transport_k)
            cand["pooled_transport_m"] = int(n_donors)
            cand["pooled_heldout_donor_indices"] = [int(v) for v in donor_ids]
            cand["pooled_heldout_donor_records"] = [
                int(self.donor_records[d]) for d in donor_ids
            ]
            cand["pooled_heldout_panel_positions"] = [
                int(p) for p in positions
            ]
            cand["pooled_heldout_panel"] = panel_mode
            cand["pooled_heldout_panel_mode"] = panel_mode
            cand["pooled_heldout_fallback"] = bool(fallback_used)
            cand["pooled_heldout_fallback_reason"] = fallback_reason
            cand["pooled_heldout_expected_nearest_panel_positions"] = [
                int(p) for p in expected_nearest_positions
            ]
            cand["pooled_heldout_target_pool_size"] = int(target_pool_size)
            cand["pooled_heldout_working_positions"] = [
                int(p) for p in working_positions
            ]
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
            "reserve_only_gate_version": RESERVE_ONLY_GATE_VERSION,
            "panel_mode": panel_mode,
            "fallback_used": bool(fallback_used),
            "fallback_reason": fallback_reason,
            "panel_positions": [int(p) for p in positions],
            "panel_position_spec": (
                f"pool[{self.reserve_panel_start}:"
                f"{self.reserve_panel_start + self.transport_m}]"
                if not fallback_used else
                "nearest eligible target donors (original pool[2:10] rule)"
            ),
            "expected_nearest_panel_positions": [
                int(p) for p in expected_nearest_positions
            ],
            "target_pool_size": int(target_pool_size),
            "working_donor_positions": [int(p) for p in working_positions],
            "m": int(n_donors),
            "k": int(self.transport_k),
            "pooled_donor_indices": [int(v) for v in donor_ids],
            "pooled_donor_records": [
                int(self.donor_records[d]) for d in donor_ids
            ],
            "working_donor_indices": [int(v) for v in working_ids],
            "disjoint_working": True,
            "n_distinct_records": int(
                len({int(self.donor_records[d]) for d in donor_ids})
            ),
        }

    def _audit_selected(
        self,
        x: np.ndarray,
        working_ids: list[int],
        heldout_ids: list[int],
        wrong_groups: list[list[int]],
        target: int,
        candidate_masks: list[tuple[tuple[int, int], ...]],
    ) -> dict[str, Any]:
        # Base call runs the ORIGINAL nearest-8 rule first and stores its
        # donor flips in audit["candidates"]; it raises the base
        # pooled_donor_shortage RuntimeError if <8 eligible donors exist,
        # which also implies the reserve panel cannot be filled.
        audit = super()._audit_selected(
            x, working_ids, heldout_ids, wrong_groups, target,
            candidate_masks,
        )
        pool = self._donor_indices(target, x)
        pos_by_idx = {int(idx): p for p, idx in enumerate(pool)}
        work = {int(v) for v in working_ids}
        missing = [w for w in work if w not in pos_by_idx]
        if missing:
            raise RuntimeError(
                f"working donors not in target donor pool: {missing}"
            )
        working_positions = sorted(int(pos_by_idx[w]) for w in work)

        # The nearest rule that the base call evaluated (and that the
        # fallback must reproduce exactly).
        nearest_ids = select_pooled_heldout(
            pool, working_ids, self.donor_records, m=self.transport_m
        )
        nearest_positions = sorted(
            int(pos_by_idx[int(i)]) for i in nearest_ids
        )
        eligible_positions = [
            p for p, idx in enumerate(pool) if int(idx) not in work
        ]
        if nearest_positions != sorted(eligible_positions[: self.transport_m]):
            raise RuntimeError("nearest-8 expected positions mismatch")

        # The candidate list from the base call refers to nearest_ids
        # (assert, then reuse its flip counts on the fallback path).
        candidates = audit["candidates"]
        base_ids = None
        if candidates:
            base_ids = [
                int(v) for v in candidates[0]["pooled_heldout_donor_indices"]
            ]
            if base_ids != [int(v) for v in nearest_ids]:
                raise RuntimeError(
                    "base nearest-panel donor ids differ from recomputed "
                    "nearest-8 rule"
                )

        try:
            reserve_ids = select_reserve_panel_heldout(
                pool,
                working_ids,
                self.donor_records,
                m=self.transport_m,
                start=self.reserve_panel_start,
            )
        except ReservePanelDonorShortage as exc:
            # Deterministic fallback to the ORIGINAL nearest-8 rule.  The
            # base call already evaluated these exact donors.
            nearest_counts = [
                int(c["pooled_transport_flip_count"]) for c in candidates
            ]
            self._write_candidate_fields(
                audit,
                counts=nearest_counts,
                donor_ids=nearest_ids,
                positions=nearest_positions,
                panel_mode="nearest_fallback",
                fallback_used=True,
                fallback_reason=str(exc),
                target=target,
                target_pool_size=len(pool),
                working_ids=working_ids,
                working_positions=working_positions,
                expected_nearest_positions=nearest_positions,
            )
            return audit

        if len(set(reserve_ids)) != len(reserve_ids):
            raise RuntimeError("duplicate donor in reserve panel")
        if not set(reserve_ids).isdisjoint(work):
            raise RuntimeError("reserve panel overlaps working donors")
        reserve_windows = [self.X_train[i] for i in reserve_ids]
        preds, _ = self._eval_masks(
            x, reserve_windows, candidate_masks, target
        )
        flips = (preds == int(target))
        counts = flips.sum(axis=1)
        reserve_positions = sorted(
            int(pos_by_idx[int(i)]) for i in reserve_ids
        )
        self._write_candidate_fields(
            audit,
            counts=counts,
            donor_ids=reserve_ids,
            positions=reserve_positions,
            panel_mode="reserve_10_17",
            fallback_used=False,
            fallback_reason=None,
            target=target,
            target_pool_size=len(pool),
            working_ids=working_ids,
            working_positions=working_positions,
            expected_nearest_positions=nearest_positions,
        )
        return audit
