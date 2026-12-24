"""Artifact-local standalone candidate-selection wrappers for PTB-XL beat diag.

No edits to beaconxai/explainer.py. The wrappers subclass BeaconExplainer,
reuse its donor search, splice, and verification-gate audit, and change ONLY
the mask-selection rule (selection before audit; gates are not used/post-edit):

A) ``consensus_A``:
   Among all working-success masks (masks that flip both base working donors),
   select the mask that flips the largest number of fixed target-class working
   consensus donors (>=4 donors from >=2 distinct donor records, disjoint from
   the held-out donors). Tie: shorter mask, then lexicographic interval.
   Ranking uses model calls only; no verification gates or post-edit terms.

B) ``consensus_specificity_B``:
   Same fixed consensus donors/candidate pool as A, but score each candidate as

       score = consensus_flip_count - 8.0 * random_proxy_flip_rate

   where ``random_proxy_flip_rate`` is estimated with 20 random same-length
   intervals on the query window (independent per-case/per-length RNG seed
   offset 50000; own interval excluded), splicing the two base working donors
   and counting intervals where both flip to target. The RNG seed offset is
   deliberately disjoint from the verification gate seeds (1000/7000/20000),
   so this is a gate-blind model-only specificity proxy. Tie: shorter mask,
   then lexicographic interval.

After selecting one mask, the unmodified parent ``_audit_selected`` computes
all verification gates for that mask (same definitions as baseline).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from beaconxai.explainer import (
    BeaconConfig,
    BeaconExplainer,
    ExplanationCard,
    _splice_intervals,
)

SELECTION_MODES = ("consensus_A", "consensus_specificity_B")


def _mask_len(mask: tuple[tuple[int, int], ...]) -> int:
    return int(sum(int(b) - int(a) for a, b in mask))


def _canon(mask: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((int(a), int(b)) for a, b in mask))


class ConsensusExplainer(BeaconExplainer):
    """BeaconExplainer with artifact-local consensus mask selection."""

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        donor_records: Sequence[int],
        selection_mode: str,
        classes: Sequence[Any] | None = None,
        config: BeaconConfig | None = None,
        random_penalty_weight: float = 8.0,
        random_n_proxy: int = 20,
    ):
        super().__init__(
            model, X_train, y_train, classes=classes, config=config
        )
        if selection_mode not in SELECTION_MODES:
            raise ValueError(f"unknown selection_mode {selection_mode!r}")
        recs = np.asarray(donor_records, dtype=int)
        if recs.ndim != 1 or len(recs) != len(self.X_train):
            raise ValueError("donor_records must align with X_train rows")
        self.donor_records = recs
        self.selection_mode = str(selection_mode)
        self.random_penalty_weight = float(random_penalty_weight)
        self.random_n_proxy = int(random_n_proxy)

    def _fixed_consensus_ids(
        self, pool: list[int], held_ids: list[int]
    ) -> tuple[list[int], list[int]]:
        """First >=4 target donors, disjoint from held-out, >=2 records."""
        held = {int(v) for v in held_ids}
        ids: list[int] = []
        records: list[int] = []
        for idx in pool:
            p = int(idx)
            if p in held:
                continue
            if len(ids) < 4 or len(set(records)) < 2:
                ids.append(p)
                records.append(int(self.donor_records[p]))
            else:
                break
        return ids, records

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
                    "selection_mode": self.selection_mode,
                },
                config=self._config_dict(),
                selector=self.selection_mode,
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
        working_windows = [self.X_train[i] for i in work_ids]
        heldout_windows = [self.X_train[i] for i in held_ids]
        max_len = max(2, int(self.config.max_changed_fraction * self.T))
        masks = [
            ((a, a + int(L)),)
            for L in self.config.lengths
            if 2 <= int(L) <= max_len
            for a in range(0, self.T - int(L) + 1)
        ]
        if not masks:
            return refusal_card("no_valid_interval_lengths")
        # Working-donor search (identical to parent explain()).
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
        min_len = int(np.ceil(self.config.min_mask_fraction * self.T))
        if min_len > 0:
            keep = [
                i for i, m in enumerate(working_success)
                if _mask_len(m) >= min_len
            ]
            working_success = [working_success[i] for i in keep]
            min_margin = min_margin[keep]
            if not working_success:
                return refusal_card("no_working_interval_min_length")

        # Fixed target-class working consensus donors.
        cons_ids, cons_records = self._fixed_consensus_ids(pool, held_ids)
        if len(cons_ids) < 2:
            return refusal_card("insufficient_consensus_donors")
        cons_windows = [self.X_train[i] for i in cons_ids]
        cp, _ = self._eval_masks(
            x, cons_windows, working_success, target
        )
        cons_counts = np.sum(cp == target, axis=1).astype(int)

        proxy_rates: dict[tuple[tuple[int, int], ...], float] = {}
        if self.selection_mode == "consensus_specificity_B":
            lengths = sorted({
                _mask_len(m) for m in working_success
            })
            flip_by_start: dict[int, dict[int, bool]] = {}
            for L in lengths:
                n_pos = int(self.T - L + 1)
                rng = np.random.default_rng(
                    int(self.config.seed) + 50000 + int(L)
                )
                k = min(self.random_n_proxy + 1, max(1, n_pos))
                starts = rng.choice(
                    max(1, n_pos), size=k, replace=False
                )
                starts = [int(s) for s in starts]
                rm = [((s, s + int(L)),) for s in starts]
                rp, _ = self._eval_masks(
                    x, working_windows, rm, target
                )
                flips = np.all(rp == target, axis=1)
                flip_by_start[L] = {
                    s: bool(flips[i]) for i, s in enumerate(starts)
                }
                order_starts = starts
                for m in working_success:
                    if _mask_len(m) != L or len(m) != 1:
                        continue
                    a = int(m[0][0])
                    ctrls = [
                        flip_by_start[L][s] for s in order_starts
                        if s != a
                    ][: self.random_n_proxy]
                    if not ctrls:
                        proxy_rates[m] = 1.0
                    else:
                        proxy_rates[m] = float(
                            sum(bool(v) for v in ctrls) / len(ctrls)
                        )

        def select_key(i: int) -> tuple[Any, ...]:
            m = working_success[i]
            c = int(cons_counts[i])
            if self.selection_mode == "consensus_A":
                score = float(c)
            else:
                score = float(c) - self.random_penalty_weight * float(
                    proxy_rates.get(m, 1.0)
                )
            return (-score, _mask_len(m), _canon(m))

        best_idx = min(range(len(working_success)), key=select_key)
        selected_mask = working_success[best_idx]

        # One selected mask audited with unmodified parent gate definitions.
        audit = self._audit_selected(
            x, work_ids, held_ids, wrong_groups, target, [selected_mask]
        )
        candidates = audit["candidates"]
        if not candidates:
            return refusal_card("no_audited_candidates")
        selected = candidates[0]
        selected["min_target_margin_working"] = float(
            min_margin[best_idx]
        )
        selected["consensus_flip_count"] = int(cons_counts[best_idx])
        selected["consensus_n_donors"] = int(len(cons_ids))
        selected["consensus_donor_indices"] = [int(v) for v in cons_ids]
        selected["consensus_records"] = [int(v) for v in cons_records]
        selected["consensus_n_records"] = int(len(set(cons_records)))
        selected["selection_score"] = float(
            cons_counts[best_idx]
            if self.selection_mode == "consensus_A"
            else (
                cons_counts[best_idx]
                - self.random_penalty_weight * proxy_rates[selected_mask]
            )
        )
        if self.selection_mode == "consensus_specificity_B":
            selected["random_proxy_flip_rate"] = float(
                proxy_rates[selected_mask]
            )
            selected["random_proxy_penalty_weight"] = float(
                self.random_penalty_weight
            )
            selected["random_proxy_n"] = int(self.random_n_proxy)

        intervals = selected["intervals"]
        mask_tuple = tuple((int(a), int(b)) for a, b in intervals)
        # Parent refund/level logic (identical to beaconxai.explainer).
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
        }
        counts = {
            "n_candidate_masks": int(len(masks)),
            "n_working_candidates": int(len(working_success)),
            "n_audited_candidates": int(len(candidates)),
            "model_calls": int(self.model_calls - calls0),
            "selection_mode": self.selection_mode,
            "consensus_flip_count": int(cons_counts[best_idx]),
            "consensus_n_donors": int(len(cons_ids)),
            "consensus_n_records": int(len(set(cons_records))),
            "n_donor_candidates": int(len(pool)),
        }
        if self.selection_mode == "consensus_specificity_B":
            counts["random_proxy_flip_rate"] = float(
                proxy_rates[selected_mask]
            )
            counts["random_proxy_penalty_weight"] = float(
                self.random_penalty_weight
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
            selector=self.selection_mode,
            source_id=source_id,
            candidates=candidates,
        )
