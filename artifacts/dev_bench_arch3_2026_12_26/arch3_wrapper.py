"""Artifact-local architecture variants A and B for the TRAIN/val dev bench.

No edits to beaconxai/explainer.py.  Subclasses the artifact-local baseline
`PooledTransportExplainer` (dev_bench_2026_12_26) and reimplements `explain`
with two pre-registered switches (see protocol.md):

* Variant A: working panel `pool[:6]`, working-success iff >=3/6 flips.
  Working panel is the working donor set for the other gates; seam/delay
  held-out donors move to `pool[6:8]`; pooled transport stays m=8,k=4 on the
  first 8 eligible donors disjoint from the working panel (`pool[6:14]`).
* Variant B: greedy NMS by time-index Jaccard <= 0.5, ordered by descending
  min working margin, applied after working-success/margins and before
  `length_balanced` ordering, top-25 budget and audit/`ranked_cal`.

With the defaults (panel=2, vote=2, nms=None) the copied `explain` is intended
to reproduce the baseline case outcomes exactly; verified in baseline_check.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_DEV_BENCH = Path(__file__).resolve().parents[1] / "dev_bench_2026_12_26"
if str(_DEV_BENCH) not in sys.path:
    sys.path.insert(0, str(_DEV_BENCH))

from beaconxai.explainer import (  # noqa: E402
    ExplanationCard,
    _splice_intervals,
)
from pool_transport_wrapper import PooledTransportExplainer  # noqa: E402


def mask_jaccard(
    m1: Sequence[tuple[int, int]], m2: Sequence[tuple[int, int]]
) -> float:
    """Jaccard overlap of two interval masks as sets of time indices."""
    inter = 0
    len1 = sum(int(b) - int(a) for a, b in m1)
    len2 = sum(int(b) - int(a) for a, b in m2)
    for a1, b1 in m1:
        for a2, b2 in m2:
            lo = max(int(a1), int(a2))
            hi = min(int(b1), int(b2))
            if hi > lo:
                inter += hi - lo
    union = len1 + len2 - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


class Arch3Explainer(PooledTransportExplainer):
    """Baseline pooled-transport explainer with switches for variants A/B."""

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        donor_records: Sequence[int],
        classes: Sequence[Any] | None = None,
        config=None,
        transport_m: int = 8,
        transport_k: int = 4,
        working_panel_size: int = 2,
        working_vote_threshold: int = 2,
        nms_jaccard: float | None = None,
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
        self.working_panel_size = int(working_panel_size)
        self.working_vote_threshold = int(working_vote_threshold)
        if not (1 <= self.working_vote_threshold <= self.working_panel_size):
            raise ValueError("working_vote_threshold must be in [1, panel]")
        if self.working_panel_size < 2:
            raise ValueError("working_panel_size must be >= 2")
        self.nms_jaccard = (
            None if nms_jaccard is None else float(nms_jaccard)
        )
        if self.nms_jaccard is not None and not (
            0.0 <= self.nms_jaccard < 1.0
        ):
            raise ValueError("nms_jaccard must be in [0, 1)")

    def _panel_voting_enabled(self) -> bool:
        return not (
            self.working_panel_size == 2
            and self.working_vote_threshold == 2
        )

    def explain(
        self,
        window: np.ndarray,
        *,
        target: int | None = None,
        source_id: int | None = None,
        working_donors: Sequence[int] | None = None,
        heldout_donors: Sequence[int] | None = None,
        wrong_groups: Sequence[Sequence[int]] | None = None,
    ) -> ExplanationCard:
        """Explain one time-series window [T, C] with a BEACON card."""
        x = np.asarray(window, dtype=float)
        if x.ndim != 2 or x.shape != (self.T, self.C):
            raise ValueError(f"window must have shape ({self.T}, {self.C})")
        if not np.isfinite(x).all():
            raise ValueError("window must be finite")
        probs = self._probs(x[None])[0]
        pred = int(np.argmax(probs))
        order = [
            int(c) for c in np.argsort(-probs, kind="stable")
            if int(c) != pred
        ]
        if target is None:
            if not order:
                raise ValueError("no alternative target class available")
            target = order[0]
        target = int(target)
        if target == pred:
            raise ValueError("target must differ from predicted class")
        calls0 = self.model_calls
        saliency = None
        if self.config.selector == "pre_edit_saliency":
            saliency = np.zeros(self.T, dtype=float)
            for seg in np.array_split(np.arange(self.T), 12):
                xo = x.copy()
                xo[seg] = x.mean(axis=0)
                p_occ = self._probs(xo[None])[0]
                saliency[seg] = float(probs[pred] - p_occ[pred])
        mask_empty = tuple()

        def refusal_card(reason: str) -> ExplanationCard:
            margin_before = (
                float(probs[target] - np.max(
                    np.delete(probs, target)
                )) if len(probs) > 1 else None
            )
            return ExplanationCard(
                predicted_class=pred,
                target_class=target,
                predicted_label=self.classes[pred],
                target_label=self.classes[target],
                issued=False,
                intervals=[],
                working_donor_indices=[],
                heldout_donor_indices=[],
                probabilities_before=probs.tolist(),
                probabilities_after=None,
                target_probability_before=float(probs[target]),
                target_probability_after=None,
                target_margin_before=margin_before,
                target_margin_after=None,
                verification_level=0,
                strong_except_delay=False,
                strong_with_delay=False,
                working_confidence=None,
                failure_reason=reason,
                gates={},
                specificity={},
                audit={},
                counts={
                    "model_calls": int(self.model_calls - calls0),
                },
                config=self._config_dict(),
                selector=self.config.selector,
                source_id=source_id,
                candidates=[],
            )

        wpn = self.working_panel_size
        pool = self._donor_indices(target, x)
        # [arch3] working/held-out donor positions follow the working panel.
        if working_donors is None or heldout_donors is None:
            work_ids = (
                [int(v) for v in working_donors]
                if working_donors is not None else pool[:wpn]
            )
            held_ids = (
                [int(v) for v in heldout_donors]
                if heldout_donors is not None else pool[wpn:wpn + 2]
            )
        else:
            work_ids = [int(v) for v in working_donors]
            held_ids = [int(v) for v in heldout_donors]
        if len(work_ids) < wpn:
            reason = (
                "insufficient_target_donors" if wpn == 2
                else "insufficient_working_panel"
            )
            return refusal_card(reason)
        if len(held_ids) < 2:
            return refusal_card("insufficient_target_donors")
        if wrong_groups is None:
            wrong_groups = self._wrong_groups(pred, target, x)
        else:
            wrong_groups = [list(map(int, g)) for g in wrong_groups]
        working_windows = [self.X_train[i] for i in work_ids]
        heldout_windows = [self.X_train[i] for i in held_ids]
        # [arch3] Variant A early donor-support check: same exception the
        # inherited pooled wrapper would raise at audit time, but before the
        # expensive working search.
        if self._panel_voting_enabled():
            work_set = set(work_ids)
            n_eligible = sum(1 for i in pool if int(i) not in work_set)
            if n_eligible < self.transport_m:
                raise RuntimeError(
                    f"only {n_eligible} eligible held-out donors "
                    f"(< {self.transport_m})"
                )
        max_len = max(2, int(self.config.max_changed_fraction * self.T))
        masks = [
            ((a, a + int(L)),)
            for L in self.config.lengths
            if 2 <= int(L) <= max_len
            for a in range(0, self.T - int(L) + 1)
        ]
        if not masks:
            return refusal_card("no_valid_interval_lengths")
        # Working-donor search.
        if self._panel_voting_enabled():
            wp, _ = self._eval_masks(x, working_windows, masks, target)
            vote_counts = np.sum(wp == target, axis=1)
            working_success = [
                m for m, c in zip(masks, vote_counts)
                if int(c) >= self.working_vote_threshold
            ]
            if not working_success:
                return refusal_card("no_working_interval")
        else:
            p0, _ = self._eval_masks(
                x, [working_windows[0]], masks, target
            )
            first_pass = [
                m for m, p in zip(masks, p0[:, 0])
                if int(p) == target
            ]
            if not first_pass:
                return refusal_card("no_working_interval")
            p1, _ = self._eval_masks(
                x, [working_windows[1]], first_pass, target
            )
            working_success = [
                m for m, p in zip(first_pass, p1[:, 0])
                if int(p) == target
            ]
            if not working_success:
                return refusal_card("no_working_interval")
        _, margins = self._eval_masks(
            x, working_windows, working_success, target
        )
        min_margin = np.min(margins, axis=1)
        # Optional beam expansion to two disjoint intervals.
        max_len_frac = self.config.max_changed_fraction
        if self.config.max_intervals >= 2 and working_success:
            beam_order = np.argsort(-min_margin, kind="stable")
            beam = [
                working_success[i]
                for i in beam_order[: self.config.beam_width]
            ]
            pairs = []
            seen_masks = set(working_success)
            total_cap = int(max_len_frac * self.T)
            for i in range(len(beam)):
                for j in range(i + 1, len(beam)):
                    m1, m2 = beam[i], beam[j]
                    a1, b1 = m1[0]
                    a2, b2 = m2[0]
                    if b1 <= a2:
                        merged = ((a1, b1), (a2, b2))
                    elif b2 <= a1:
                        merged = ((a2, b2), (a1, b1))
                    else:
                        continue
                    if sum(b - a for a, b in merged) > total_cap:
                        continue
                    if merged in seen_masks:
                        continue
                    seen_masks.add(merged)
                    pairs.append(merged)
            if pairs:
                if self._panel_voting_enabled():
                    qp, _ = self._eval_masks(
                        x, working_windows, pairs, target
                    )
                    qc = np.sum(qp == target, axis=1)
                    pair_success = [
                        m for m, c in zip(pairs, qc)
                        if int(c) >= self.working_vote_threshold
                    ]
                else:
                    q0, _ = self._eval_masks(
                        x, [working_windows[0]], pairs, target
                    )
                    pfirst = [
                        m for m, p in zip(pairs, q0[:, 0])
                        if int(p) == target
                    ]
                    pair_success = []
                    if pfirst:
                        q1, _ = self._eval_masks(
                            x, [working_windows[1]], pfirst, target
                        )
                        pair_success = [
                            m for m, p in zip(pfirst, q1[:, 0])
                            if int(p) == target
                        ]
                if pair_success:
                    _, pair_margins = self._eval_masks(
                        x, working_windows, pair_success, target
                    )
                    working_success = working_success + pair_success
                    min_margin = np.concatenate([
                        min_margin,
                        np.min(pair_margins, axis=1),
                    ])
        min_len = int(np.ceil(self.config.min_mask_fraction * self.T))
        if min_len > 0:
            keep = [
                i for i, m in enumerate(working_success)
                if sum(int(b) - int(a) for a, b in m) >= min_len
            ]
            working_success = [working_success[i] for i in keep]
            min_margin = min_margin[keep]
            if not working_success:
                return refusal_card("no_working_interval_min_length")
        # [arch3] Variant B: greedy NMS-margin de-redundification before
        # length_balanced/ranked_cal selection (same budget/pool).
        n_pre_nms = len(working_success)
        n_post_nms = n_pre_nms
        if self.nms_jaccard is not None and working_success:
            nms_order = sorted(
                range(len(working_success)),
                key=lambda i: (
                    -float(min_margin[i]), working_success[i]
                ),
            )
            kept_idx: list[int] = []
            for i in nms_order:
                mi = working_success[i]
                if all(
                    mask_jaccard(mi, working_success[j])
                    <= self.nms_jaccard
                    for j in kept_idx
                ):
                    kept_idx.append(i)
            working_success = [working_success[i] for i in kept_idx]
            min_margin = min_margin[np.asarray(kept_idx, dtype=int)]
            n_post_nms = len(working_success)
        if self.config.candidate_selection == "length_balanced":
            groups: dict[tuple[int, ...], list[int]] = {}
            for i, mask in enumerate(working_success):
                sig = tuple(sorted(int(b - a) for a, b in mask))
                groups.setdefault(sig, []).append(i)
            ordered_groups = [
                sorted(
                    groups[sig],
                    key=lambda i: (-float(min_margin[i]), int(i)),
                )
                for sig in sorted(groups)
            ]
            pointers = [0] * len(ordered_groups)
            order_idx_list: list[int] = []
            total = sum(len(g) for g in ordered_groups)
            while len(order_idx_list) < total:
                progressed = False
                for gi, group in enumerate(ordered_groups):
                    if pointers[gi] < len(group):
                        order_idx_list.append(group[pointers[gi]])
                        pointers[gi] += 1
                        progressed = True
                if not progressed:
                    break
            order_idx = np.asarray(order_idx_list, dtype=int)
        elif self.config.candidate_selection == "gate_blind_length":
            order_idx = np.asarray(sorted(
                range(len(working_success)),
                key=lambda i: (
                    sum(int(b) - int(a) for a, b in working_success[i]),
                    working_success[i],
                ),
            ), dtype=int)
        else:
            order_idx = np.argsort(-min_margin, kind="stable")
        chosen_idx = order_idx[: self.config.budget]
        chosen_masks = [working_success[i] for i in chosen_idx]
        chosen_margin_map = {
            working_success[i]: float(min_margin[i])
            for i in chosen_idx
        }
        audit = self._audit_selected(
            x, work_ids, held_ids, wrong_groups, target, chosen_masks
        )
        candidates = audit["candidates"]
        if not candidates:
            return refusal_card("no_audited_candidates")
        for c, mask in zip(candidates, chosen_masks):
            c["min_target_margin_working"] = chosen_margin_map[mask]
        selected = self._select_candidate(candidates, saliency=saliency)
        intervals = selected["intervals"]
        mask_tuple = tuple(
            (int(a), int(b)) for a, b in intervals
        )
        # Level and failure reason.
        gates = {
            "transport_pass": selected["transport_pass"],
            "specificity_calibrated": selected["specificity_calibrated"],
            "minimal": selected["minimal"],
            "seam_pass": selected["seam_pass"],
            "noise_stable": selected["noise_stable"],
            "delay_pass_unchanged": selected["delay_pass_unchanged"],
        }
        level = 1
        failure = "working_only"
        if selected["transport_pass"]:
            level = 2
        else:
            failure = "transport_failed"
        if (
            selected["transport_pass"]
            and selected["specificity_calibrated"]
        ):
            level = 3
            if not selected["minimal"]:
                failure = "not_minimal"
            elif not selected["seam_pass"]:
                failure = "seam_failed"
            elif not selected["noise_stable"]:
                failure = "noise_failed"
            else:
                failure = "delay_failed"
        elif selected["transport_pass"]:
            failure = "non_specific"
        if (
            selected["transport_pass"]
            and selected["specificity_calibrated"]
            and selected["minimal"]
            and selected["seam_pass"]
            and selected["noise_stable"]
        ):
            level = 4
            failure = "delay_failed"
        if level == 4 and selected["delay_pass_unchanged"]:
            level = 5
            failure = "full_verified"
        working_confidence = (
            float(selected["specificity_calibrated_ranking"])
            + float(selected["seam_working_pass"])
            + float(selected["minimal"])
            + min(float(selected["noise_ranking_both_flip"]) / 4.0, 1.0)
        ) / 4.0
        # Probability after on first working donor.
        edit0 = _splice_intervals(
            x, working_windows[0], mask_tuple, self.config.taper
        )
        probs_after = self._probs(edit0[None])[0]
        margin_before = float(
            probs[target] - np.max(np.delete(probs, target))
        )
        margin_after = float(
            probs_after[target] - np.max(np.delete(probs_after, target))
        )
        specificity = {
            "random_flip_rate_interval": selected["random_flip_rate"],
            "random_ranking_flip_rate_interval": selected[
                "random_ranking_flip_rate"
            ],
            "n_random": self.config.n_random,
            "threshold": self.config.specificity_threshold,
            "wrong_class_any": selected["wrong_any"],
            "passed": selected["specificity_calibrated"],
        }
        audit_summary = {
            "min_target_margin_working": selected[
                "min_target_margin_working"
            ],
            "seam_max_ratio_q99": selected["seam_max_ratio_q99"],
            "range_out_values": selected["range_out_values"],
            "noise_both_flip": selected["noise_both_flip"],
            "delay_pass_equivariant": selected["delay_pass_equivariant"],
        }
        counts = {
            "n_candidate_masks": int(len(masks)),
            "n_working_candidates": int(len(working_success)),
            "n_audited_candidates": int(len(candidates)),
            "model_calls": int(self.model_calls - calls0),
        }
        if self.nms_jaccard is not None:
            counts["n_working_candidates_pre_nms"] = int(n_pre_nms)
            counts["n_working_candidates_post_nms"] = int(n_post_nms)
        if self._panel_voting_enabled():
            counts["working_panel_size"] = int(wpn)
            counts["working_vote_threshold"] = int(
                self.working_vote_threshold
            )
        return ExplanationCard(
            predicted_class=pred,
            target_class=target,
            predicted_label=self.classes[pred],
            target_label=self.classes[target],
            issued=True,
            intervals=intervals,
            working_donor_indices=work_ids,
            heldout_donor_indices=held_ids,
            probabilities_before=probs.tolist(),
            probabilities_after=probs_after.tolist(),
            target_probability_before=float(probs[target]),
            target_probability_after=float(probs_after[target]),
            target_margin_before=margin_before,
            target_margin_after=margin_after,
            verification_level=level,
            strong_except_delay=bool(level >= 4),
            strong_with_delay=bool(level >= 5),
            working_confidence=working_confidence,
            failure_reason=failure,
            gates=gates,
            specificity=specificity,
            audit=audit_summary,
            counts=counts,
            config=self._config_dict(),
            selector=self.config.selector,
            source_id=source_id,
            candidates=candidates,
        )
