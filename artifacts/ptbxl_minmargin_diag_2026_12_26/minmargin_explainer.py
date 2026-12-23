"""Artifact-local minimum-working-margin wrapper for BEACON (PTB-XL diag only).

Does NOT modify ``beaconxai/explainer.py``.  Mirrors the frozen standard
BeaconExplainer enumeration/audit logic, but replaces ONLY the candidate-mask
selection with a gate-blind rule:

* Mask band 5-20% of T (T=1000 -> lengths 50..200, grid supplied by config;
  single intervals only, max_intervals=1).
* Consensus working-donor set W: the smallest nearest-first prefix of the
  target-class donor pool (excluding the held-out transport donors pool[2:4])
  with at least ``min_donors`` (>=4) donors and at least ``min_records`` (>=2)
  distinct source records / patient_ids.
* Candidate pool: single-interval masks flipping the first two donors of W.
* Score(mask) computed across ALL donors in W, gate-blind (no held-out donors,
  no random-specificity controls, no noise/seam/delay gates):
    - ``min_margin``: minimum target-class margin (p_target - max_other) over W
    - ``mean_minus_std``: mean target-class margin minus its std over W
* Selection: maximal score; geometry tie-break = shorter total mask length,
  then lexicographic interval tuple.
* The single selected mask is then passed through the unchanged
  ``_audit_selected`` machinery with the standard work_ids=pool[:2],
  held_ids=pool[2:4], so issued/gate semantics match stock config A.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.explainer import (  # noqa: E402
    BeaconExplainer,
    ExplanationCard,
    _splice_intervals,
)


class MinMarginExplainer(BeaconExplainer):
    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        classes: Sequence[Any] | None = None,
        config: Any | None = None,
        donor_patient_ids: Sequence[int] | None = None,
        min_donors: int = 4,
        min_records: int = 2,
        ranking_policy: str = "min_margin",
    ):
        super().__init__(model, X_train, y_train, classes=classes, config=config)
        if min_donors < 2:
            raise ValueError("min_donors must be >= 2")
        if min_records < 1:
            raise ValueError("min_records must be >= 1")
        if ranking_policy not in {"min_margin", "mean_minus_std"}:
            raise ValueError("unsupported ranking_policy")
        if donor_patient_ids is None:
            # Each donor entry is a distinct record; leave patient grouping
            # unconstrained beyond distinct donor indices.
            self.donor_patient_ids = np.arange(len(X_train), dtype=int)
            self._patient_ids_are_proxy = True
        else:
            arr = np.asarray(donor_patient_ids)
            if len(arr) != len(X_train):
                raise ValueError("donor_patient_ids length mismatch")
            self.donor_patient_ids = arr
            self._patient_ids_are_proxy = False
        self.min_donors = int(min_donors)
        self.min_records = int(min_records)
        self.ranking_policy = ranking_policy

    def _config_dict(self) -> dict[str, Any]:
        d = super()._config_dict()
        d.update({
            "wrapper": "MinMarginExplainer",
            "min_donors": int(self.min_donors),
            "min_records": int(self.min_records),
            "ranking_policy": self.ranking_policy,
            "donor_patient_ids_are_proxy": bool(self._patient_ids_are_proxy),
            "selection_rule": (
                "gate-blind; W=nearest target donors excluding pool[2:4] with "
                ">=min_donors and >=min_records distinct patient_ids; "
                "score=max min target margin over W (or mean-std); "
                "geometry tie-break shorter then lexicographic; "
                "held-out/gate outcomes not used in selection"
            ),
        })
        return d

    def _build_consensus_set(
        self, pool: list[int], held_ids: list[int]
    ) -> list[int] | None:
        held = {int(v) for v in held_ids}
        W: list[int] = []
        patients: set[Any] = set()
        for idx in pool:
            idx = int(idx)
            if idx in held:
                continue
            W.append(idx)
            patients.add(int(self.donor_patient_ids[idx]))
            if (
                len(W) >= self.min_donors
                and len(patients) >= self.min_records
            ):
                break
        if len(W) < self.min_donors or len(patients) < self.min_records:
            return None
        return W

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
        if wrong_groups is None:
            wrong_groups = self._wrong_groups(pred, target, x)
        else:
            wrong_groups = [list(map(int, g)) for g in wrong_groups]

        consensus_ids = self._build_consensus_set(pool, held_ids)
        if consensus_ids is None:
            return refusal_card("insufficient_consensus_donors")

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

        # Working-donor search on consensus set W (same two-stage semantics as
        # stock explainer, but over W[0], W[1]).
        p0, _ = self._eval_masks(
            x, [consensus_windows[0]], masks, target
        )
        first_pass = [
            m for m, p in zip(masks, p0[:, 0]) if int(p) == target
        ]
        if not first_pass:
            return refusal_card("no_working_interval")
        p1, _ = self._eval_masks(
            x, [consensus_windows[1]], first_pass, target
        )
        working_success = [
            m for m, p in zip(first_pass, p1[:, 0]) if int(p) == target
        ]
        if not working_success:
            return refusal_card("no_working_interval")

        min_len = int(np.ceil(self.config.min_mask_fraction * self.T))
        if min_len > 0:
            working_success = [
                m for m in working_success
                if sum(int(b) - int(a) for a, b in m) >= min_len
            ]
            if not working_success:
                return refusal_card("no_working_interval_min_length")

        # Gate-blind scoring across ALL working donors in W, chunked.
        n_cand = len(working_success)
        min_margin = np.zeros(n_cand, dtype=float)
        mean_margin = np.zeros(n_cand, dtype=float)
        std_margin = np.zeros(n_cand, dtype=float)
        flip_count = np.zeros(n_cand, dtype=int)
        chunk = 256
        for lo in range(0, n_cand, chunk):
            hi = min(lo + chunk, n_cand)
            cpred, cmargins = self._eval_masks(
                x, consensus_windows, working_success[lo:hi], target
            )
            min_margin[lo:hi] = np.min(cmargins, axis=1)
            mean_margin[lo:hi] = np.mean(cmargins, axis=1)
            std_margin[lo:hi] = np.std(cmargins, axis=1)
            flip_count[lo:hi] = (cpred == target).sum(axis=1)

        if self.ranking_policy == "min_margin":
            score = min_margin
        elif self.ranking_policy == "mean_minus_std":
            score = mean_margin - std_margin
        else:  # pragma: no cover - validated in __init__
            raise ValueError("unsupported ranking_policy")

        best_i = min(
            range(n_cand),
            key=lambda i: (
                -float(score[i]),
                sum(int(b) - int(a) for a, b in working_success[i]),
                working_success[i],
            ),
        )
        chosen_mask = working_success[best_i]
        chosen_score = float(score[best_i])
        chosen_min_margin = float(min_margin[best_i])
        chosen_flip_count = int(flip_count[best_i])
        chosen_masks = [chosen_mask]

        audit = self._audit_selected(
            x, work_ids, held_ids, wrong_groups, target, chosen_masks
        )
        candidates = audit["candidates"]
        if not candidates:
            return refusal_card("no_audited_candidates")
        selected = candidates[0]
        selected["min_target_margin_working"] = chosen_min_margin
        selected["selection_score"] = chosen_score
        selected["selection_policy"] = self.ranking_policy
        selected["consensus_flip_count"] = chosen_flip_count
        selected["consensus_n"] = int(len(consensus_ids))
        selected["consensus_rate"] = float(
            chosen_flip_count / len(consensus_ids)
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
            "min_target_margin_working": chosen_min_margin,
            "seam_max_ratio_q99": selected["seam_max_ratio_q99"],
            "range_out_values": selected["range_out_values"],
            "noise_both_flip": selected["noise_both_flip"],
            "delay_pass_equivariant": selected["delay_pass_equivariant"],
            "selection_score": chosen_score,
            "selection_policy": self.ranking_policy,
            "consensus_flip_count": chosen_flip_count,
            "consensus_n": int(len(consensus_ids)),
            "consensus_rate": float(
                chosen_flip_count / len(consensus_ids)
            ),
            "consensus_indices": list(consensus_ids),
            "consensus_patient_ids": [
                int(self.donor_patient_ids[i]) for i in consensus_ids
            ],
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
