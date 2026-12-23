"""Standalone CC-CARD proposal-restricted BeaconExplainer (PTB-XL artifact-local).

Keeps ``beaconxai/explainer.py`` unchanged so frozen protocol manifests keep
their locked SHA-256. Implements protocol §4.2/§4.3 mask rule: every candidate
single interval ``(a, a+L)`` with ``L`` in ``config.lengths`` contained in some
proposal ``[pa, pb)`` is enumerated; all other logic is copied verbatim from
the frozen explainer (git HEAD beaconxai/explainer.py) and delegates to the
inherited helper methods. This reproduces the earlier patched behaviour
bit-for-bit without touching the library file.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.explainer import (  # noqa: E402
    BeaconExplainer,
    ExplanationCard,
    _splice_intervals,
)


class ProposalBeaconExplainer(BeaconExplainer):
    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        classes: Sequence[Any] | None = None,
        config: Any | None = None,
        proposal_intervals: Sequence[Sequence[int]] | None = None,
    ):
        super().__init__(model, X_train, y_train, classes=classes, config=config)
        if proposal_intervals is None:
            raise ValueError("proposal_intervals is required")
        intervals: list[tuple[int, int]] = []
        for iv in proposal_intervals:
            if len(iv) != 2:
                raise ValueError("proposal_intervals entries must be (a, b)")
            a, b = int(iv[0]), int(iv[1])
            if a < 0 or b <= a:
                raise ValueError("proposal_intervals require 0 <= a < b")
            intervals.append((a, b))
        if not intervals:
            raise ValueError("proposal_intervals must be non-empty")
        self.proposal_intervals = tuple(intervals)

    def _config_dict(self) -> dict[str, Any]:
        d = super()._config_dict()
        d["proposal_intervals"] = [
            [int(a), int(b)] for a, b in self.proposal_intervals
        ]
        return d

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
        """Explain one time-series window ``[T, C]`` with a BEACON card."""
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
            others = np.delete(probs, pred)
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

        if working_donors is None or heldout_donors is None:
            pool = self._donor_indices(target, x)
            work_ids = (
                [int(v) for v in working_donors]
                if working_donors is not None else pool[:2]
            )
            held_ids = (
                [int(v) for v in heldout_donors]
                if heldout_donors is not None else pool[2:4]
            )
        else:
            work_ids = [int(v) for v in working_donors]
            held_ids = [int(v) for v in heldout_donors]
        if len(work_ids) < 2 or len(held_ids) < 2:
            return refusal_card("insufficient_target_donors")
        if wrong_groups is None:
            wrong_groups = self._wrong_groups(pred, target, x)
        else:
            wrong_groups = [list(map(int, g)) for g in wrong_groups]
        working_windows = [self.X_train[i] for i in work_ids]
        heldout_windows = [self.X_train[i] for i in held_ids]
        max_len = max(2, int(self.config.max_changed_fraction * self.T))
        for pa, pb in self.proposal_intervals:
            if not (0 <= int(pa) < int(pb) <= self.T):
                raise ValueError("proposal interval outside [0, T]")
        masks = sorted({
            ((a, a + int(L)),)
            for (pa, pb) in self.proposal_intervals
            for L in self.config.lengths
            if 2 <= int(L) <= min(max_len, int(pb) - int(pa))
            for a in range(int(pa), int(pb) - int(L) + 1)
        })
        if not masks:
            return refusal_card("no_valid_interval_lengths")
        # Working-donor search.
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
                q0, _ = self._eval_masks(
                    x, [working_windows[0]], pairs, target
                )
                pfirst = [
                    m for m, p in zip(pairs, q0[:, 0])
                    if int(p) == target
                ]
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
        if selected["transport_pass"] and selected["specificity_calibrated"]:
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
            counts={
                "n_candidate_masks": int(len(masks)),
                "n_working_candidates": int(len(working_success)),
                "n_audited_candidates": int(len(candidates)),
                "model_calls": int(self.model_calls - calls0),
            },
            config=self._config_dict(),
            selector=self.config.selector,
            source_id=source_id,
            candidates=candidates,
        )
