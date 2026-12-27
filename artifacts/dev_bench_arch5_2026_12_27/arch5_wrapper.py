"""Artifact-local arch5 explainer: arch4 logic unchanged plus WVS vote capture.

Subclasses the artifact-local `Arch4Explainer` (dev_bench_arch4_2026_12_26)
and reimplements `explain` identically except for recording working-panel
vote statistics that arch4 already computes during candidate evaluation:

* `vote_by_mask[mask]` from the existing working-panel `_eval_masks` call
  (`wp` -> `vote_counts`, pair `qc`; fallback branch requires both of 2
  working donors, votes=2).
* per audited candidate `working_votes`.
* per card counts fields: `vote_sel`, `vote_pool_mean`, `vote_pool_max`,
  `n_vote_ge4`, `vote_sel_frac`, `vote_pool_mean_frac`,
  `working_panel_votes_n`, `working_vote_threshold_eff`, `wvs_available`,
  `wvs_after_working_search`, `vote_search_max`.

No selector/issuance/gate/order/RNG/model-call change; no extra model calls.
With arch4 defaults this reproduces arch4 case outcomes exactly.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from pathlib import Path
from typing import Any, Sequence

import numpy as np

_DEV_BENCH = Path(__file__).resolve().parents[1] / "dev_bench_2026_12_26"
_ARCH4 = Path(__file__).resolve().parents[1] / "dev_bench_arch4_2026_12_26"
for _p in (_DEV_BENCH, _ARCH4):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beaconxai.explainer import (  # noqa: E402
    ExplanationCard,
    _splice_intervals,
)
from arch4_wrapper import Arch4Explainer, mask_jaccard  # noqa: E402


class Arch5Explainer(Arch4Explainer):
    """Arch4 explainer unchanged; records pre-gate working-panel votes."""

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
        working_panel_size: int = 6,
        working_vote_threshold: int = 3,
        nms_jaccard: float | None = None,
        fallback_enabled: bool = True,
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
        self.fallback_enabled = bool(fallback_enabled)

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
        pool = self._donor_indices(target, x)
        n_pool = len(pool)
        n_distinct_pool = len({
            int(self.donor_records[i]) for i in pool
        })
        support_needed = self.working_panel_size + self.transport_m
        insufficient_support = bool(
            n_pool < support_needed or n_distinct_pool < 2
        )
        fallback_used = bool(
            self.fallback_enabled
            and self._panel_voting_enabled()
            and insufficient_support
        )
        wpn = 2 if fallback_used else self.working_panel_size
        vote_threshold = 2 if fallback_used else self.working_vote_threshold
        voting = bool(wpn > 2 or vote_threshold != 2)
        # [arch5] WVS: record working-panel vote statistics already computed
        # by the unchanged arch4 search/audit; no extra model calls.
        wvs: dict[str, Any] = {
            "vote_sel": None,
            "vote_pool_mean": None,
            "vote_pool_max": None,
            "n_vote_ge4": None,
            "vote_sel_frac": None,
            "vote_pool_mean_frac": None,
            "working_panel_votes_n": int(wpn),
            "working_vote_threshold_eff": int(vote_threshold),
            "wvs_available": False,
            "wvs_after_working_search": False,
            "vote_search_max": None,
            "wvs_n_audited_candidates": 0,
        }
        vote_by_mask: dict[tuple[tuple[int, int], ...], int] = {}
        fallback_counts = {
            "fallback_to_baseline": bool(fallback_used),
            "fallback_reason": (
                "insufficient_donor_support" if fallback_used else None
            ),
            "insufficient_donor_support": bool(insufficient_support),
            "pool_eligible_donors": int(n_pool),
            "pool_distinct_donor_records": int(n_distinct_pool),
            "support_needed_donors": int(support_needed),
        }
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
                    **fallback_counts,
                    **wvs,
                },
                config=self._config_dict(),
                selector=self.config.selector,
                source_id=source_id,
                candidates=[],
            )

        # [arch4] working/held-out donor positions follow effective panel.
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
        # expensive working search.  [arch4] skipped when fallback uses the
        # exact baseline path/order.
        if voting:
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
        if voting:
            wp, _ = self._eval_masks(x, working_windows, masks, target)
            vote_counts = np.sum(wp == target, axis=1)
            for m, c in zip(masks, vote_counts):
                vote_by_mask[m] = int(c)
            wvs["wvs_after_working_search"] = True
            wvs["vote_search_max"] = (
                int(vote_counts.max()) if len(vote_counts) else None
            )
            working_success = [
                m for m, c in zip(masks, vote_counts)
                if int(c) >= vote_threshold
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
            wvs["wvs_after_working_search"] = True
            if first_pass:
                p0_flip = np.asarray(
                    [1 if int(p) == target else 0 for p in p0[:, 0]],
                    dtype=int,
                )
                wvs["vote_search_max"] = int(p0_flip.max()) if len(
                    p0_flip
                ) else None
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
            for m in working_success:
                vote_by_mask[m] = 2
            wvs["vote_search_max"] = 2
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
                if voting:
                    qp, _ = self._eval_masks(
                        x, working_windows, pairs, target
                    )
                    qc = np.sum(qp == target, axis=1)
                    for m, c in zip(pairs, qc):
                        vote_by_mask[m] = int(c)
                    pair_success = [
                        m for m, c in zip(pairs, qc)
                        if int(c) >= vote_threshold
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
                    for m in pair_success:
                        vote_by_mask[m] = 2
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
            if mask not in vote_by_mask:
                raise RuntimeError(
                    f"WVS vote_by_mask missing chosen mask {mask}"
                )
            c["working_votes"] = int(vote_by_mask[mask])
        selected = self._select_candidate(candidates, saliency=saliency)
        intervals = selected["intervals"]
        mask_tuple = tuple(
            (int(a), int(b)) for a, b in intervals
        )
        # [arch5] WVS statistics from the already-computed vote map/pool.
        if mask_tuple not in vote_by_mask:
            raise RuntimeError(
                f"WVS vote_by_mask missing selected mask {mask_tuple}"
            )
        vote_sel = int(selected["working_votes"])
        if vote_sel != int(vote_by_mask[mask_tuple]):
            raise RuntimeError("WVS selected vote mismatch")
        if vote_sel < int(vote_threshold):
            raise RuntimeError(
                f"WVS selected vote {vote_sel} < threshold {vote_threshold}"
            )
        audited_votes = [int(c["working_votes"]) for c in candidates]
        vote_pool_mean = (
            float(np.mean(audited_votes)) if audited_votes else None
        )
        wvs.update({
            "vote_sel": vote_sel,
            "vote_pool_mean": vote_pool_mean,
            "vote_pool_max": (
                int(np.max(audited_votes)) if audited_votes else None
            ),
            "n_vote_ge4": int(sum(1 for v in audited_votes if v >= 4)),
            "vote_sel_frac": float(vote_sel) / float(wpn),
            "vote_pool_mean_frac": (
                float(vote_pool_mean) / float(wpn)
                if vote_pool_mean is not None else None
            ),
            "wvs_available": True,
            "wvs_n_audited_candidates": int(len(audited_votes)),
        })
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
        counts.update(fallback_counts)
        if voting or fallback_used:
            counts["working_panel_size"] = int(wpn)
            counts["working_vote_threshold"] = int(vote_threshold)
        counts.update(wvs)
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
