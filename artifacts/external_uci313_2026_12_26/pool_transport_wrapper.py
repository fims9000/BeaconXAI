"""Artifact-local wrapper: NEW gate version pooled transport m=8, k=4.

Disclosed as a NEW gate version (not the frozen v1 2/2 gate). Changes ONLY the
transport gate: candidates are evaluated on m=8 held-out target-class donors
(nearest to the query in the same donor pool used by BeaconExplainer, disjoint
from the two base working donors, from >=2 distinct donor records); transport
passes iff at least k=4 of 8 donors flip to the target class.

All other behavior is inherited unchanged from beaconxai.explainer:
- candidate pool and ranked_cal selection (selector does not use transport),
- specificity calibration, minimality, seam, noise and delay gates,
- seam/delay donor windows remain the base held-out donors pool[2:4].

No edits to beaconxai/explainer.py. Exact wrapper used by the recommendation:
wave = BeaconConfig(...beat-diag config...)
ex = PooledTransportExplainer(model, donor_X, donor_y,
                              donor_records=donor_ecg_ids, config=cfg)
card = ex.explain(x, target=1 - pred, source_id=ci)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.explainer import BeaconExplainer, _splice_intervals

GATE_VERSION = "pooled_transport_m8_k4_v2"
M_DONORS = 8
K_THRESHOLD = 4


def select_pooled_heldout(
    pool: Sequence[int],
    work_ids: Sequence[int],
    donor_records: Sequence[int],
    m: int = M_DONORS,
) -> list[int]:
    """First m target-class donor indices disjoint from working donors.

    If the selected m are all from one donor record (ecg_id), the last slot is
    replaced by the nearest following eligible donor from another record.
    """
    work = {int(v) for v in work_ids}
    eligible = [int(i) for i in pool if int(i) not in work]
    if len(eligible) < m:
        raise RuntimeError(
            f"only {len(eligible)} eligible held-out donors (< {m})"
        )
    sel = eligible[:m]
    if len({int(donor_records[i]) for i in sel}) < 2:
        base_rec = int(donor_records[sel[0]])
        for cand in eligible[m:]:
            if int(donor_records[cand]) != base_rec:
                sel[-1] = int(cand)
                break
    if len({int(donor_records[i]) for i in sel}) < 2:
        raise RuntimeError("pooled held-out donors from a single record")
    return sel


class PooledTransportExplainer(BeaconExplainer):
    """BeaconExplainer with pooled m=8 k=4 held-out transport gate."""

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
    ):
        super().__init__(
            model, X_train, y_train, classes=classes, config=config
        )
        recs = np.asarray(donor_records, dtype=int)
        if recs.ndim != 1 or len(recs) != len(self.X_train):
            raise ValueError("donor_records must align with X_train rows")
        self.donor_records = recs
        self.transport_m = int(transport_m)
        self.transport_k = int(transport_k)
        if not (1 <= self.transport_k <= self.transport_m):
            raise ValueError("transport_k must be in [1, transport_m]")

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
        pooled_ids = select_pooled_heldout(
            pool, working_ids, self.donor_records, m=self.transport_m
        )
        pooled_windows = [self.X_train[i] for i in pooled_ids]
        preds, _ = self._eval_masks(
            x, pooled_windows, candidate_masks, target
        )
        # preds shape [M, m], values in class indices.
        flips = (preds == int(target))
        counts = flips.sum(axis=1)
        n_donors = len(pooled_ids)
        candidates = audit["candidates"]
        if len(candidates) != len(candidate_masks):
            raise RuntimeError("candidate/mask length mismatch")
        for i, cand in enumerate(candidates):
            cnt = int(counts[i])
            tp = bool(cnt >= self.transport_k)
            cand["transport_pass"] = tp
            cand["pooled_transport_gate_version"] = GATE_VERSION
            cand["pooled_transport_flip_count"] = cnt
            cand["pooled_transport_flip_rate"] = float(cnt / n_donors)
            cand["pooled_transport_k"] = int(self.transport_k)
            cand["pooled_transport_m"] = int(n_donors)
            cand["pooled_heldout_donor_indices"] = list(pooled_ids)
            cand["pooled_heldout_donor_records"] = [
                int(self.donor_records[d]) for d in pooled_ids
            ]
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
            "m": int(n_donors),
            "k": int(self.transport_k),
            "pooled_donor_indices": list(pooled_ids),
            "pooled_donor_records": [
                int(self.donor_records[d]) for d in pooled_ids
            ],
        }
        return audit
