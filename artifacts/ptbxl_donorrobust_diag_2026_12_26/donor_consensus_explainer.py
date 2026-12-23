"""Artifact-local donor-consensus wrapper for BEACON (PTB-XL diagnostic only).

Does NOT modify ``beaconxai/explainer.py``. It mirrors the frozen standard
BeaconExplainer (selector=ranked_cal, candidate_selection=length_balanced)
logic for mask enumeration / working search / gate auditing, but replaces ONLY
the candidate-mask choice with a gate-blind donor-consensus rule:

* Candidate pool: single-interval masks that flip BOTH standard working
  donors (target-class donor pool indices 0 and 1), exactly as the standard
  ``working_success`` set.  No extra filtering by held-out or gate outcomes.
* Fixed consensus subset W (target-class donors only, disjoint from the
  standard held-out transport donors pool[2:4]):
      W = [pool[0], pool[1]] + pool[4:4 + (K - 2)]
  with K = ``consensus_k`` (default 8), truncated if fewer donors exist.
* Score(mask) = number of donors in W for which the spliced window is
  predicted as target class (pure working-donor flip count; no margins, gate
  outcomes, random controls, noise, seam, delay or other post-edit stats).
* Selection: maximal Score(mask); ties broken by geometry only:
  shorter total mask length, then lexicographic interval tuple.
* The selected mask alone is then passed through the unchanged
  ``_audit_selected`` machinery (held-out transport on pool[2:4], calibrated
  specificity, seam/range, noise, delay, level/failure mapping), so issued
  and gate semantics match the standard explainer exactly.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.explainer import (  # noqa: E402
    BeaconExplainer,
    ExplanationCard,
    _splice_intervals,
)


class DonorConsensusExplainer(BeaconExplainer):
    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        classes: Sequence[Any] | None = None,
        config: Any | None = None,
        consensus_k: int = 8,
        consensus_policy: str = "flip_count_then_geometry",
    ):
        super().__init__(model, X_train, y_train, classes=classes, config=config)
        if consensus_k < 3:
            raise ValueError("consensus_k must be >= 3")
        if consensus_policy != "flip_count_then_geometry":
            raise ValueError("unsupported consensus_policy")
        self.consensus_k = int(consensus_k)
        self.consensus_policy = consensus_policy

    def _config_dict(self) -> dict[str, Any]:
        d = super()._config_dict()
        d.update({
            "wrapper": "DonorConsensusExplainer",
            "consensus_k": int(self.consensus_k),
            "consensus_policy": self.consensus_policy,
            "consensus_donor_rule": (
                "W=[pool[0],pool[1]]+pool[4:K+2]; heldout=pool[2:4]; "
                "score=count(pred==target on W); tie=shortest total length "
                "then lexicographic intervals; gate-blind"
            ),
        })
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

        pool = self._donor_indices(target, x)
        if working_donors is None or heldout_donors is None:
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
        # Fixed consensus subset disjoint from held-out transport donors.
        reserve = set(held_ids)
        consensus_ids = list(work_ids)
        need = max(0, self.consensus_k - len(consensus_ids))
        for idx in pool[4:]:
            if idx in consensus_ids or idx in reserve:
                continue
            consensus_ids.append(int(idx))
            if len(consensus_ids) >= self.consensus_k:
                break
        if wrong_groups is None:
            wrong_groups = self._wrong_groups(pred, target, x)
        else:
            wrong_groups = [list(map(int, g)) for g in wrong_groups]
        working_windows = [self.X_train[i] for i in work_ids]
        heldout_windows = [self.X_train[i] for i in held_ids]
        consensus_windows = [self.X_train[i] for i in consensus_ids]
        max_len = max(2, int(self.config.max_changed_fraction * self.T))
        masks = [
            ((a, a + int(L)),)
            for L in self.config.lengths
            if 2 <= int(L) <= max_len
            for a in range(0, self.T - int(L) + 1)
        ]
        if not masks:
            return refusal_card("no_valid_interval_lengths")
        # Working-donor search (identical to frozen standard explainer).
        p0, _ = self._eval_masks(x, [working_windows[0]], masks, target)
        first_pass = [
            m for m, p in zip(masks, p0[:, 0]) if int(p) == target
        ]
        if not first_pass:
            return refusal_card("no_working_interval")
        p1, _ = self._eval_masks(
            x, [working_windows[1]], first_pass, target
        )
        working_success = [
            m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
        ]
        if not working_success:
            return refusal_card("no_working_interval")
        _, margins = self._eval_masks(
            x, working_windows, working_success, target
        )
        min_margin = np.min(margins, axis=1)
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
        # Donor-consensus scoring on fixed W (gate-blind, working flips only).
        # Chunked to bound peak memory for large K * many working masks.
        consensus_score = np.zeros(len(working_success), dtype=int)
        chunk = 256
        for lo in range(0, len(working_success), chunk):
            hi = min(lo + chunk, len(working_success))
            cpred, _ = self._eval_masks(
                x, consensus_windows, working_success[lo:hi], target
            )
            consensus_score[lo:hi] = (cpred == target).sum(axis=1)
        best_i = min(
            range(len(working_success)),
            key=lambda i: (
                -int(consensus_score[i]),
                sum(int(b) - int(a) for a, b in working_success[i]),
                working_success[i],
            ),
        )
        chosen_mask = working_success[best_i]
        chosen_score = int(consensus_score[best_i])
        chosen_masks = [chosen_mask]
        audit = self._audit_selected(
            x, work_ids, held_ids, wrong_groups, target, chosen_masks
        )
        candidates = audit["candidates"]
        if not candidates:
            return refusal_card("no_audited_candidates")
        selected = candidates[0]
        selected["min_target_margin_working"] = float(min_margin[best_i])
        selected["donor_consensus_score"] = int(chosen_score)
        selected["donor_consensus_n"] = int(len(consensus_ids))
        selected["donor_consensus_rate"] = float(
            chosen_score / len(consensus_ids)
        )
        intervals = selected["intervals"]
        mask_tuple = tuple((int(a), int(b)) for a, b in intervals)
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
            "donor_consensus_score": int(chosen_score),
            "donor_consensus_n": int(len(consensus_ids)),
            "donor_consensus_rate": float(
                chosen_score / len(consensus_ids)
            ),
            "donor_consensus_indices": list(consensus_ids),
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
