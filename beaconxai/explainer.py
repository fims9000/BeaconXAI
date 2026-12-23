"""Model-agnostic BEACON counterfactual explainer for time-series windows.

The explainer searches sample-level contiguous interval counterfactuals using
real TRAIN donor fragments, then verifies the selected interval with held-out
donors, wrong-class donors, calibrated random-interval specificity, seam/range,
noise and delay checks. It returns graded, serializable explanation cards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .transition_card import train_adjacent_q99


@dataclass
class BeaconConfig:
    """Configuration for the counterfactual interval explainer."""

    lengths: tuple[int, ...] = (5, 7, 9, 12, 16, 20, 24)
    budget: int = 25
    n_random: int = 100
    specificity_threshold: float = 0.10
    seed: int = 20261219
    taper: int = 2
    noise_std_fraction: float = 0.10
    noise_repeats: int = 5
    delay_fraction: float = 0.10
    selector: str = "ranked_cal"
    max_changed_fraction: float = 0.35
    max_intervals: int = 1
    beam_width: int = 15
    min_mask_fraction: float = 0.0
    candidate_selection: str = "length_balanced"

    def validate(self) -> None:
        if not self.lengths or any(int(v) < 2 for v in self.lengths):
            raise ValueError("lengths must contain integers >= 2")
        if self.budget < 1:
            raise ValueError("budget must be >= 1")
        if self.n_random < 1:
            raise ValueError("n_random must be >= 1")
        if not (0.0 <= self.specificity_threshold <= 1.0):
            raise ValueError("specificity_threshold must be in [0, 1]")
        if self.selector not in {
            "ranked_cal", "first_fit", "pre_edit_saliency"
        }:
            raise ValueError(
                "selector must be 'ranked_cal', 'first_fit' or "
                "'pre_edit_saliency'"
            )
        if self.candidate_selection not in {
            "length_balanced", "margin_top", "gate_blind_length"
        }:
            raise ValueError(
                "candidate_selection must be 'length_balanced', "
                "'margin_top' or 'gate_blind_length'"
            )
        if not (0.0 < self.max_changed_fraction <= 1.0):
            raise ValueError("max_changed_fraction must be in (0, 1]")
        if self.max_intervals < 1:
            raise ValueError("max_intervals must be >= 1")
        if self.beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        if not (0.0 <= self.min_mask_fraction < 0.5):
            raise ValueError("min_mask_fraction must be in [0, 0.5)")


@dataclass
class ExplanationCard:
    """Executable, serializable result of explaining one time-series window."""

    predicted_class: int
    target_class: int
    predicted_label: Any
    target_label: Any
    issued: bool
    intervals: list[list[int]]
    working_donor_indices: list[int]
    heldout_donor_indices: list[int]
    probabilities_before: list[float]
    probabilities_after: list[float] | None
    target_probability_before: float | None
    target_probability_after: float | None
    target_margin_before: float | None
    target_margin_after: float | None
    verification_level: int
    strong_except_delay: bool
    strong_with_delay: bool
    working_confidence: float | None
    failure_reason: str
    gates: dict[str, Any]
    specificity: dict[str, Any]
    audit: dict[str, Any]
    counts: dict[str, Any]
    config: dict[str, Any]
    selector: str
    source_id: int | None = None
    # Additional metadata useful for reports / replay.
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_strong(self) -> bool:
        return bool(self.strong_except_delay)

    @property
    def is_delay_strong(self) -> bool:
        return bool(self.strong_with_delay)

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": int(self.predicted_class),
            "target_class": int(self.target_class),
            "predicted_label": self.predicted_label,
            "target_label": self.target_label,
            "issued": bool(self.issued),
            "intervals": self.intervals,
            "working_donor_indices": self.working_donor_indices,
            "heldout_donor_indices": self.heldout_donor_indices,
            "probabilities_before": self.probabilities_before,
            "probabilities_after": self.probabilities_after,
            "target_probability_before": self.target_probability_before,
            "target_probability_after": self.target_probability_after,
            "target_margin_before": self.target_margin_before,
            "target_margin_after": self.target_margin_after,
            "verification_level": int(self.verification_level),
            "strong_except_delay": bool(self.strong_except_delay),
            "strong_with_delay": bool(self.strong_with_delay),
            "working_confidence": self.working_confidence,
            "failure_reason": self.failure_reason,
            "gates": self.gates,
            "specificity": self.specificity,
            "audit": self.audit,
            "counts": self.counts,
            "config": self.config,
            "selector": self.selector,
            "source_id": self.source_id,
            "candidates": self.candidates,
        }

    def to_json(self, *, indent: int = 2) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_markdown(self) -> str:
        lines = [
            "# BEACON explanation card",
            "",
            f"- Predicted: **{self.predicted_label}** -> target **{self.target_label}**",
            f"- Issued: **{self.issued}**",
            f"- Verification level: **L{self.verification_level} / 5**",
            f"- Strong (except delay): **{self.strong_except_delay}**",
            f"- Strong with delay: **{self.strong_with_delay}**",
            f"- Failure reason: `{self.failure_reason}`",
            f"- Working confidence W: `{self.working_confidence}`",
            f"- Working donors: `{self.working_donor_indices}`",
            f"- Held-out donors: `{self.heldout_donor_indices}`",
            f"- Model calls: `{self.counts.get('model_calls')}`",
            "",
            "## Intervention",
        ]
        if self.intervals:
            for a, b in self.intervals:
                lines.append(f"- replace samples `[{a}, {b})` (length {b - a})")
        else:
            lines.append("- no interval issued")
        lines.extend([
            "",
            "## Probabilities",
            f"- before: `{self.probabilities_before}`",
            f"- target probability: `{self.target_probability_before}` -> "
            f"`{self.target_probability_after}`",
            "",
            "## Gates",
        ])
        for k, v in self.gates.items():
            lines.append(f"- {k}: `{v}`")
        lines.append("")
        lines.append("## Specificity")
        for k, v in self.specificity.items():
            lines.append(f"- {k}: `{v}`")
        return "\n".join(lines) + "\n"


def _splice_intervals(
    x: np.ndarray,
    donor: np.ndarray,
    intervals: Sequence[tuple[int, int]],
    taper: int = 2,
) -> np.ndarray:
    out = np.asarray(x, dtype=float).copy()
    donor_arr = np.asarray(donor, dtype=float)
    if out.ndim != 2 or donor_arr.shape != out.shape:
        raise ValueError("x and donor must be same-shaped [T, C] windows")
    for a, b in intervals:
        n = int(b) - int(a)
        if not (0 <= a < b <= len(out)):
            raise ValueError("invalid interval")
        w = np.ones(n, dtype=float)
        edge = min(int(taper), n // 2)
        if edge > 0:
            w[:edge] = np.linspace(0, 1, edge + 2)[1:-1]
            w[-edge:] = np.linspace(1, 0, edge + 2)[1:-1]
        out[int(a):int(b)] = (
            out[int(a):int(b)] * (1 - w[:, None])
            + donor_arr[int(a):int(b)] * w[:, None]
        )
    return out


def _shift_edge(arr: np.ndarray, shift: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if shift == 0:
        return arr.copy()
    out = np.empty_like(arr)
    if shift > 0:
        out[:shift] = arr[0]
        out[shift:] = arr[:-shift]
    else:
        s = -shift
        out[-s:] = arr[-1]
        out[:-s] = arr[s:]
    return out


def _random_interval_mask(
    intervals: Sequence[tuple[int, int]],
    time_len: int,
    rng: np.random.Generator,
    n_attempts: int,
) -> list[tuple[tuple[int, int], ...]]:
    """Random non-overlapping intervals preserving the candidate's lengths."""
    lengths = [int(b - a) for a, b in intervals]
    out: list[tuple[tuple[int, int], ...]] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    attempts = 0
    max_attempts = max(500, int(n_attempts) * 10)
    while len(out) < n_attempts and attempts < max_attempts:
        attempts += 1
        starts = [
            int(rng.integers(0, time_len - length + 1))
            for length in lengths
        ]
        cand = tuple(sorted(
            (s, s + length)
            for s, length in zip(starts, lengths)
        ))
        if any(
            cand[i][1] > cand[i + 1][0]
            for i in range(len(cand) - 1)
        ):
            continue
        if cand == tuple(sorted(intervals)) or cand in seen:
            continue
        seen.add(cand)
        out.append(cand)
    return out


class BeaconExplainer:
    """SHAP/LIME-style API for verified counterfactual time-series cards.

    Parameters
    ----------
    model:
        Object with ``predict_proba(X)`` (``X`` shape ``[N, T, C]``) or a
        callable returning class probabilities. It should predict using raw
        windows; feature extraction can be wrapped inside the model object.
    X_train, y_train:
        Official TRAIN windows and labels used to construct donor banks and
        calibration statistics. Never pass evaluation/test labels.
    classes:
        Optional class ordering matching columns of ``predict_proba``.
    config:
        Optional :class:`BeaconConfig`.
    """

    def __init__(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        classes: Sequence[Any] | None = None,
        config: BeaconConfig | None = None,
    ):
        self.config = config or BeaconConfig()
        self.config.validate()
        self._model = model
        if hasattr(model, "predict_proba"):
            self._proba = model.predict_proba
        elif callable(model):
            self._proba = model
        else:
            raise TypeError("model must have predict_proba or be callable")
        X = np.asarray(X_train, dtype=float)
        if X.ndim != 3 or len(X) < 2 or not np.isfinite(X).all():
            raise ValueError("X_train must be finite [N,T,C] with N>=2")
        self.X_train = X
        self.y_raw = np.asarray(y_train)
        if len(self.y_raw) != len(X):
            raise ValueError("y_train length mismatch")
        if classes is None:
            if hasattr(model, "classes_"):
                classes = list(np.asarray(model.classes_).tolist())
            else:
                classes = sorted(set(self.y_raw.tolist()))
        self.classes = list(classes)
        self.class_to_index = {
            self._key(c): i for i, c in enumerate(self.classes)
        }
        try:
            self.y_idx = np.asarray([
                self.class_to_index[self._key(v)] for v in self.y_raw
            ], dtype=int)
        except KeyError as exc:
            raise ValueError(
                "y_train contains labels not present in classes"
            ) from exc
        self.n_classes = len(self.classes)
        self.T, self.C = int(X.shape[1]), int(X.shape[2])
        self.model_calls = 0
        self.train_prob = self._probs(self.X_train)
        self.train_pred = np.argmax(self.train_prob, axis=1)
        self.train_std = self.X_train.std(axis=(0, 1))
        self.train_min = self.X_train.min(axis=(0, 1))
        self.train_max = self.X_train.max(axis=(0, 1))
        q99 = train_adjacent_q99(self.X_train)
        self.q99 = np.maximum(q99, 1e-12)

    @staticmethod
    def _key(v: Any) -> Any:
        return v.item() if isinstance(v, np.generic) else v

    def _probs(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=float)
        if arr.ndim == 2:
            arr = arr[None]
        self.model_calls += len(arr)
        probs = np.asarray(self._proba(arr), dtype=float)
        if probs.ndim != 2 or len(probs) != len(arr):
            raise ValueError("predict_proba must return [N, n_classes]")
        if probs.shape[1] != self.n_classes:
            raise ValueError(
                "predict_proba column count does not match classes"
            )
        return probs

    def _donor_indices(self, target: int, x: np.ndarray) -> list[int]:
        ids = np.flatnonzero(self.y_idx == target)
        if len(ids) == 0:
            return []
        correct = ids[self.train_pred[ids] == target]
        pool = correct if len(correct) >= 4 else ids
        dist = np.mean((self.X_train[pool] - x[None]) ** 2, axis=(1, 2))
        order = np.argsort(dist, kind="stable")
        return [int(pool[i]) for i in order]

    def _wrong_groups(
        self, pred: int, target: int, x: np.ndarray
    ) -> list[list[int]]:
        groups = []
        for c in range(self.n_classes):
            if c in {pred, target}:
                continue
            ids = self._donor_indices(c, x)
            if len(ids) >= 2:
                groups.append([ids[0], ids[1]])
        return groups

    def _eval_masks(
        self,
        x: np.ndarray,
        donors: list[np.ndarray],
        masks: list[tuple[tuple[int, int], ...]],
        target: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        M, D = len(masks), len(donors)
        if M == 0 or D == 0:
            return np.zeros((M, D), dtype=int), np.zeros((M, D), dtype=float)
        edits = [
            _splice_intervals(x, donor, mask, self.config.taper)
            for mask in masks
            for donor in donors
        ]
        probs = self._probs(np.stack(edits))
        pred = np.argmax(probs, axis=1).reshape(M, D)
        other = probs.copy()
        other[:, target] = -np.inf
        margins = (
            probs[:, target] - other.max(axis=1)
        ).reshape(M, D)
        return pred, margins

    def _seam_range(
        self,
        edits: list[np.ndarray],
        intervals: Sequence[tuple[int, int]],
        *,
        use_indices: list[int] | None = None,
    ) -> tuple[bool, float, int]:
        seams = sorted({
            int(a) for a, _ in intervals if 1 < int(a) < self.T
        } | {
            int(b) for _, b in intervals if 1 < int(b) < self.T
        })
        chosen = edits if use_indices is None else [
            edits[i] for i in use_indices
        ]
        exceeds = False
        max_ratio = 0.0
        if seams:
            sa = np.asarray(seams, dtype=int)
            for edit in chosen:
                jumps = np.abs(edit[sa] - edit[sa - 1])
                ratios = jumps / self.q99[None, :]
                max_ratio = max(max_ratio, float(ratios.max()))
                if bool(np.any(jumps > self.q99[None, :])):
                    exceeds = True
        sel_time = np.zeros(self.T, dtype=bool)
        for a, b in intervals:
            sel_time[int(a):int(b)] = True
        vals = np.concatenate([e[sel_time] for e in chosen], axis=0)
        range_out = int(np.sum(
            (vals < self.train_min[None, :])
            | (vals > self.train_max[None, :])
        ))
        return (not exceeds and range_out == 0), max_ratio, range_out

    @staticmethod
    def _interval_components(
        intervals: Sequence[tuple[int, int]], channels: int
    ):
        from types import SimpleNamespace

        return [
            SimpleNamespace(t0=int(a), t1=int(b), c0=0, c1=channels)
            for a, b in intervals
        ]

    def _audit_selected(
        self,
        x: np.ndarray,
        working_ids: list[int],
        heldout_ids: list[int],
        wrong_groups: list[list[int]],
        target: int,
        candidate_masks: list[tuple[tuple[int, int], ...]],
    ) -> dict[str, Any]:
        cfg = self.config
        working_windows = [self.X_train[i] for i in working_ids]
        heldout_windows = [self.X_train[i] for i in heldout_ids]
        n_cand = len(candidate_masks)
        # Random same-geometry interval controls: final and ranking seeds.
        final_lists = []
        rank_lists = []
        for mask in candidate_masks:
            rng_f = np.random.default_rng(
                cfg.seed + 1000 + len(mask)
            )
            rng_r = np.random.default_rng(
                cfg.seed + 7000 + len(mask)
            )
            final_lists.append(_random_interval_mask(
                mask, self.T, rng_f, cfg.n_random
            ))
            rank_lists.append(_random_interval_mask(
                mask, self.T, rng_r, cfg.n_random
            ))

        def control_rates(lists):
            unique = sorted({
                mask for controls in lists for mask in controls
            })
            if not unique:
                return np.ones(n_cand, dtype=float)
            preds, _ = self._eval_masks(
                x, working_windows, unique, target
            )
            flips = np.all(preds == target, axis=1)
            flip_map = {
                mask: bool(flips[i])
                for i, mask in enumerate(unique)
            }
            rates = []
            for controls in lists:
                if not controls:
                    rates.append(1.0)
                    continue
                count = sum(
                    1 for mask in controls if flip_map.get(mask, False)
                )
                rates.append(count / len(controls))
            return np.asarray(rates, dtype=float)

        final_rates = control_rates(final_lists)
        rank_rates = control_rates(rank_lists)
        # Held-out transport.
        hp, _ = self._eval_masks(
            x, heldout_windows, candidate_masks, target
        )
        transport = np.all(hp == target, axis=1)
        # Working margins.
        _, margins = self._eval_masks(
            x, working_windows, candidate_masks, target
        )
        min_margins = np.min(margins, axis=1)
        # Wrong-class controls.
        wrong_any = np.zeros(n_cand, dtype=bool)
        if wrong_groups:
            flat = [self.X_train[i] for grp in wrong_groups for i in grp]
            wp, _ = self._eval_masks(x, flat, candidate_masks, target)
            for gi in range(len(wrong_groups)):
                cols = [2 * gi, 2 * gi + 1]
                wrong_any |= np.all(wp[:, cols] == target, axis=1)
        # Seam and range.
        edits = [
            [
                _splice_intervals(x, d, mask, cfg.taper)
                for d in (working_windows + heldout_windows)
            ]
            for mask in candidate_masks
        ]
        seam_pass = np.zeros(n_cand, dtype=bool)
        seam_work = np.zeros(n_cand, dtype=bool)
        seam_ratio = np.zeros(n_cand, dtype=float)
        range_out = np.zeros(n_cand, dtype=int)
        for i, mask in enumerate(candidate_masks):
            ok, ratio, rout = self._seam_range(edits[i], mask)
            seam_pass[i] = ok
            seam_ratio[i] = ratio
            range_out[i] = rout
            okw, _, _ = self._seam_range(
                edits[i], mask, use_indices=[0, 1]
            )
            seam_work[i] = okw
        # Minimality for multi-interval masks.
        minimal = np.ones(n_cand, dtype=bool)
        for i, mask in enumerate(candidate_masks):
            if len(mask) <= 1:
                continue
            reduced = []
            for pos in range(len(mask)):
                red = mask[:pos] + mask[pos + 1:]
                reduced.append(red)
            dp, _ = self._eval_masks(
                x, working_windows, reduced, target
            )
            if np.any(np.all(dp == target, axis=1)):
                minimal[i] = False
        # Noise stability on working donors.
        noise_count = np.zeros(n_cand, dtype=int)
        for s in range(cfg.noise_repeats):
            rr = np.random.default_rng(cfg.seed + 20000 + s)
            xn = x + rr.normal(size=x.shape) * (
                cfg.noise_std_fraction * self.train_std[None, :]
            )
            npred, _ = self._eval_masks(
                xn, working_windows, candidate_masks, target
            )
            noise_count += np.all(npred == target, axis=1).astype(int)
        noise_stable = noise_count >= max(1, cfg.noise_repeats - 1)
        # Delay unchanged and equivariant.
        shift = max(1, int(round(cfg.delay_fraction * self.T)))
        x_shift = _shift_edge(x, shift)
        w_shift = [_shift_edge(d, shift) for d in working_windows]
        dp, _ = self._eval_masks(
            x_shift, w_shift, candidate_masks, target
        )
        delay_unchanged = np.all(dp == target, axis=1)
        eq_edits = []
        for i in range(n_cand):
            for j in range(2):
                eq_edits.append(_shift_edge(edits[i][j], shift))
        eq_probs = self._probs(np.stack(eq_edits))
        eq_pred = np.argmax(eq_probs, axis=1).reshape(n_cand, 2)
        delay_equiv = np.all(eq_pred == target, axis=1)
        # Build candidate records and select.
        candidates = []
        for i, mask in enumerate(candidate_masks):
            spec_cal = (
                (not bool(wrong_any[i]))
                and float(final_rates[i]) <= cfg.specificity_threshold
            )
            spec_rank_cal = (
                (not bool(wrong_any[i]))
                and float(rank_rates[i]) <= cfg.specificity_threshold
            )
            strong_ex = bool(
                transport[i] and minimal[i] and seam_pass[i]
                and noise_stable[i] and spec_cal
            )
            candidates.append({
                "intervals": [[int(a), int(b)] for a, b in mask],
                "total_samples": int(sum(b - a for a, b in mask)),
                "n_intervals": int(len(mask)),
                "min_target_margin_working": float(min_margins[i]),
                "transport_pass": bool(transport[i]),
                "wrong_any": bool(wrong_any[i]),
                "specificity_calibrated": bool(spec_cal),
                "specificity_calibrated_ranking": bool(spec_rank_cal),
                "random_flip_rate": float(final_rates[i]),
                "random_ranking_flip_rate": float(rank_rates[i]),
                "minimal": bool(minimal[i]),
                "seam_pass": bool(seam_pass[i]),
                "seam_working_pass": bool(seam_work[i]),
                "seam_max_ratio_q99": float(seam_ratio[i]),
                "range_out_values": int(range_out[i]),
                "noise_both_flip": int(noise_count[i]),
                "noise_ranking_both_flip": int(noise_count[i]),
                "noise_stable": bool(noise_stable[i]),
                "delay_pass_unchanged": bool(delay_unchanged[i]),
                "delay_pass_equivariant": bool(delay_equiv[i]),
                "strong_except_delay": strong_ex,
                "strong_with_delay": bool(
                    strong_ex and delay_unchanged[i]
                ),
            })
        return {
            "candidates": candidates,
            "working_windows": working_windows,
        }

    def _select_candidate(
        self,
        candidates: list[dict[str, Any]],
        saliency: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if self.config.selector == "first_fit":
            return min(candidates, key=lambda c: (
                c["total_samples"],
                tuple(tuple(iv) for iv in c["intervals"]),
            ))
        if self.config.selector == "pre_edit_saliency":
            min_total = min(c["total_samples"] for c in candidates)
            pool = [c for c in candidates if c["total_samples"] == min_total]

            def _key(c):
                score = float(np.mean([
                    saliency[int(a):int(b)].mean()
                    for a, b in c["intervals"]
                ]))
                return (
                    -score,
                    tuple((int(a), int(b)) for a, b in c["intervals"]),
                )

            return min(pool, key=_key)

        def key(c):
            return (
                int(c["specificity_calibrated_ranking"]),
                int(c["seam_working_pass"]),
                int(c["minimal"]),
                int(c["noise_ranking_both_flip"]),
                float(c["min_target_margin_working"]),
                -int(c["total_samples"]),
            )

        return max(candidates, key=key)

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
        masks = [
            ((a, a + int(L)),)
            for L in self.config.lengths
            if 2 <= int(L) <= max_len
            for a in range(0, self.T - int(L) + 1)
        ]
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

    def explain_segments(
        self,
        window: np.ndarray,
        *,
        n_segments: int = 12,
        target: int | None = None,
        background: str = "mean",
        background_window: np.ndarray | None = None,
        method: str = "shapley",
        budget: int = 512,
        seed: int | None = None,
    ):
        """Return a local segment importance map (BEACON attribution).

        Two model-agnostic modes are supported on the same segment-gate
        representation ``g in [0,1]^K`` (1 = original segment, 0 = background
        segment):

        - ``"shapley"`` (default): coalition-replacement Shapley values of
          the target-class margin estimated by stratified weighted regression
          with at most ``budget`` model input windows (default 512).
        - ``"occlusion"``: cheap single-segment replacement drops
          (``n_segments + 2`` windows in one batch).
        """
        x = np.asarray(window, dtype=float)
        if x.ndim != 2 or x.shape != (self.T, self.C):
            raise ValueError(f"window must have shape ({self.T}, {self.C})")
        if target is not None:
            target = int(target)
            if target < 0 or target >= self.n_classes:
                raise ValueError("target_class index out of range")
        from .attribution import (
            segment_occlusion_attribution,
            segment_shapley_attribution,
        )

        if method == "occlusion":
            return segment_occlusion_attribution(
                self._probs,
                self.X_train,
                x,
                classes=self.classes,
                target_class=target,
                n_segments=int(n_segments),
                background=background,
                background_window=background_window,
            )
        if method == "shapley":
            return segment_shapley_attribution(
                self._probs,
                self.X_train,
                x,
                classes=self.classes,
                target_class=target,
                n_segments=int(n_segments),
                budget=int(budget),
                seed=int(self.config.seed if seed is None else seed),
                background=background,
                background_window=background_window,
            )
        raise ValueError("method must be 'shapley' or 'occlusion'")

    def explain_best_target(
        self,
        window: np.ndarray,
        *,
        source_id: int | None = None,
        selection: str = "working",
    ) -> ExplanationCard:
        """Try every alternative target class and return the best card.

        Parameters
        ----------
        selection:
            - ``"working"`` (default, leak-free): rank target cards using only
              working-donor evidence observable before held-out verification:
              ``issued``, working confidence ``W``, target probability after
              the working-donor splice, target probability before, then target
              class index. Held-out transport/seam/final gates are NOT used to
              choose the target; they remain verification outcomes.
            - ``"verified"`` (legacy): rank by final ``verification_level``
              (which includes held-out transport and other verification gates),
              then W, target probability after, target class. This was used in
              the archived all-target benchmarks and can select a target using
              held-out verification information; use only for reproducing
              those historical policies, not for unbiased transport estimates.
        """
        x = np.asarray(window, dtype=float)
        if x.ndim != 2 or x.shape != (self.T, self.C):
            raise ValueError(f"window must have shape ({self.T}, {self.C})")
        if selection not in {"working", "verified"}:
            raise ValueError("selection must be 'working' or 'verified'")
        probs = self._probs(x[None])[0]
        pred = int(np.argmax(probs))
        order = [
            int(c) for c in np.argsort(-probs, kind="stable")
            if int(c) != pred
        ]
        if not order:
            raise ValueError("no alternative target class available")
        cards = [
            self.explain(x, target=t, source_id=source_id)
            for t in order
        ]

        if selection == "working":
            def key(card: ExplanationCard):
                return (
                    int(bool(card.issued)),
                    float(card.working_confidence)
                    if card.issued and card.working_confidence is not None
                    else -1.0,
                    float(card.target_probability_after)
                    if card.issued and card.target_probability_after is not None
                    else -1e9,
                    float(card.target_probability_before)
                    if card.target_probability_before is not None else -1e9,
                    -int(card.target_class),
                )
        else:
            def key(card: ExplanationCard):
                return (
                    int(card.verification_level),
                    float(card.working_confidence)
                    if card.working_confidence is not None else -1.0,
                    float(card.target_probability_after)
                    if card.target_probability_after is not None else -1e9,
                    -int(card.target_class),
                )

        return max(cards, key=key)

    def explain_batch(
        self,
        windows: np.ndarray,
        *,
        targets: Sequence[int | None] | None = None,
    ) -> list[ExplanationCard]:
        arr = np.asarray(windows, dtype=float)
        if arr.ndim == 2:
            return [self.explain(arr, target=(
                targets[0] if targets is not None else None
            ))]
        if arr.ndim != 3:
            raise ValueError("windows must be [T,C] or [N,T,C]")
        if targets is None:
            targets = [None] * len(arr)
        if len(targets) != len(arr):
            raise ValueError("targets length mismatch")
        return [
            self.explain(
                arr[i], target=targets[i], source_id=i
            )
            for i in range(len(arr))
        ]

    def _config_dict(self) -> dict[str, Any]:
        c = self.config
        return {
            "lengths": list(c.lengths),
            "budget": int(c.budget),
            "n_random": int(c.n_random),
            "specificity_threshold": float(c.specificity_threshold),
            "seed": int(c.seed),
            "taper": int(c.taper),
            "noise_std_fraction": float(c.noise_std_fraction),
            "noise_repeats": int(c.noise_repeats),
            "delay_fraction": float(c.delay_fraction),
            "selector": c.selector,
            "max_changed_fraction": float(c.max_changed_fraction),
            "max_intervals": int(c.max_intervals),
            "beam_width": int(c.beam_width),
            "candidate_selection": str(c.candidate_selection),
        }


__all__ = [
    "BeaconConfig",
    "BeaconExplainer",
    "ExplanationCard",
]
