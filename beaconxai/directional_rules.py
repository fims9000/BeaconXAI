"""Helpers for the frozen FordB directional-rule benefit experiment.

Protocol: artifacts/directional_rules_protocol_2026-12-17.md.
The main experiment does not use fresh-sample labels. The separate correction
experiment receives labels only for scoring after predictions are fixed.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .cf_donor_robustness import exact_two_sided_mcnemar
from .contrastive import fit_class_profiles
from .datasets import apply_standardizer, fit_channel_standardizer
from .transition_rules import fit_rules


MINIROCKET_KERNELS = 1000
MINIROCKET_MAX_DILATIONS = 32
MINIROCKET_SEED = 57
PRIMARY_MDE_PP = 3.0
BOOTSTRAP_SEED = 20261217


def _hash_array(digest, name: str, value) -> None:
    arr = np.ascontiguousarray(value)
    digest.update(name.encode("utf8"))
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(np.asarray(arr.shape, dtype="<i8").tobytes())
    digest.update(arr.tobytes())


def minirocket_model_sha256(clf, classes) -> str:
    """Stable hash of fitted MiniRocket/Ridge numeric parameters."""
    digest = hashlib.sha256()
    _hash_array(digest, "classes", np.asarray(classes, dtype=np.int64))
    for name, step in clf.pipeline_.steps:
        digest.update(name.encode("utf8"))
        for attr in sorted(step.__dict__):
            value = getattr(step, attr)
            if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                _hash_array(digest, attr, value)
        parameters = getattr(step, "parameters", None)
        if isinstance(parameters, tuple):
            for i, value in enumerate(parameters):
                if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
                    _hash_array(digest, f"parameter_{i}", value)
    return digest.hexdigest()


def fit_minirocket_predictor(train_raw, train_y, *,
                             n_kernels: int = MINIROCKET_KERNELS,
                             max_dilations_per_kernel: int =
                             MINIROCKET_MAX_DILATIONS,
                             seed: int = MINIROCKET_SEED,
                             n_jobs: int = 1):
    """Fit a fixed MiniRocket classifier on one TRAIN split.

    Inputs are standardized with a TRAIN-only channel standardizer. The model
    accepts the same standardized [N,T,C] arrays as the existing pipeline and
    returns log-scores, so no splices need to leave standardized space.
    """
    from aeon.classification.convolution_based import MiniRocketClassifier

    raw = np.asarray(train_raw, dtype=float)
    labels = np.asarray(train_y)
    if (raw.ndim != 3 or labels.ndim != 1 or len(raw) != len(labels)
            or not len(raw) or not np.isfinite(raw).all()):
        raise ValueError("finite [N,T,C] TRAIN arrays and [N] labels required")
    classes = np.unique(labels)
    if (not np.issubdtype(labels.dtype, np.integer)
            or not np.array_equal(classes, np.arange(len(classes)))):
        raise ValueError("integer labels 0..K-1 required")
    mu, sigma = fit_channel_standardizer(raw)
    train = apply_standardizer(raw, mu, sigma)
    clf = MiniRocketClassifier(
        n_kernels=n_kernels,
        max_dilations_per_kernel=max_dilations_per_kernel,
        random_state=seed, n_jobs=n_jobs)
    clf.fit(train.transpose(0, 2, 1), labels)
    fitted_classes = np.asarray(clf.classes_, dtype=int)
    if not np.array_equal(fitted_classes, classes):
        raise ValueError("classifier class ordering changed")

    def log_scores(x):
        arr = np.asarray(x, dtype=float)
        if (arr.ndim != 3 or arr.shape[1:] != train.shape[1:]
                or not np.isfinite(arr).all()):
            raise ValueError("model expects finite standardized [N,T,C]")
        decision = np.asarray(
            clf.pipeline_.decision_function(arr.transpose(0, 2, 1)),
            dtype=float)
        if decision.ndim == 1:
            if len(fitted_classes) != 2:
                raise ValueError("binary decision function for multiclass model")
            logits = np.column_stack([-decision, decision])
        elif decision.shape == (len(arr), len(fitted_classes)):
            logits = decision
        else:
            raise ValueError("invalid MiniRocket decision-function shape")
        maximum = logits.max(axis=1, keepdims=True)
        log_prob = logits - maximum - np.log(
            np.exp(logits - maximum).sum(axis=1, keepdims=True))
        out = np.full((len(arr), int(fitted_classes.max()) + 1), -np.inf)
        out[:, fitted_classes] = log_prob
        return out

    ledger = dict(
        examples=0,
        batches=0,
        classifier="MiniRocketClassifier",
        n_kernels=int(n_kernels),
        max_dilations_per_kernel=int(max_dilations_per_kernel),
        random_state=int(seed),
        n_jobs=int(n_jobs),
        fitted_model_sha256=minirocket_model_sha256(clf, fitted_classes),
        training_standardizer_sha256=hashlib.sha256(
            np.ascontiguousarray(mu).tobytes()
            + np.ascontiguousarray(sigma).tobytes()).hexdigest(),
        model_fingerprint_covers_learned_numeric_tensors=True,
    )

    def model(xs):
        arr = np.asarray(xs)
        if arr.ndim != 3 or arr.shape[1:] != train.shape[1:]:
            raise ValueError("model expects [batch,time,channels]")
        ledger["examples"] += len(arr)
        ledger["batches"] += 1
        return log_scores(arr)

    profiles = fit_class_profiles(train, labels)
    return mu, sigma, profiles, model, ledger


def fresh_fordb_indices(y):
    """Return the frozen FordB development splits and the unused 691 rows.

    This reproduces the deterministic split used by the parent transition
    scripts. The fresh rows are the complement of all rows those scripts
    actually used (fit, 240 rule rows, 160 validation rows).
    """
    from scripts.run_ucr_active_transfer import stratified_threeway

    labels = np.asarray(y)
    f_all, r_all, v_all = stratified_threeway(
        labels, 2, expected_train_size=len(labels))
    rng = np.random.default_rng(1217)
    r = rng.permutation(r_all)[:240]
    v = rng.permutation(v_all)[:160]
    used = np.concatenate([f_all, r, v])
    fresh = np.setdiff1d(np.arange(len(labels)), used)
    if (len(f_all), len(r), len(v), len(fresh)) != (2545, 240, 160, 691):
        raise ValueError("unexpected FordB development/fresh split sizes")
    if len(np.unique(used)) != len(used) or np.intersect1d(used, fresh).size:
        raise ValueError("FordB split overlap")
    if sorted(np.concatenate([used, fresh]).tolist()) != list(range(len(labels))):
        raise ValueError("FordB split does not cover official TRAIN")
    return f_all, r, v, fresh


def index_sha256(indices) -> str:
    return hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def swap_direction(pair: str) -> str:
    a, b = str(pair).split(">")
    return f"{b}>{a}"


def cyclic_direction_map(pairs: Sequence[str]) -> dict[str, str]:
    """Shuffle observed directions cyclically; binary is A→B ↔ B→A.

    A single observed binary direction is mapped to its swapped counterpart,
    so the shuffled control learns no rules keyed by the actual direction and
    falls back to the base panel rather than inventing opposite evidence.
    """
    observed = sorted(set(map(str, pairs)))
    if not observed:
        raise ValueError("at least one direction required")
    if len(observed) == 1 and len(observed[0].split(">")) == 2:
        return {observed[0]: swap_direction(observed[0])}
    if len(observed) < 2:
        raise ValueError("at least two directions required for cyclically shuffled control")
    return {pair: observed[(i + 1) % len(observed)]
            for i, pair in enumerate(observed)}


def fit_direction_shuffled_rules(pairs, hits, groups):
    """Fit coverage rules after a cyclic direction-label permutation.

    Returns ``(mapping, rules)``. A row with actual pair ``p`` uses
    ``rules.get(p, ())`` as its shuffled prefix: when two directions exist,
    those are exactly the rules learned from the opposite direction.
    """
    mapping = cyclic_direction_map(pairs)
    shuffled = [mapping[str(pair)] for pair in pairs]
    return mapping, fit_rules(shuffled, hits, groups)


def paired_binary_contrast(candidate, control, *,
                           n_boot: int = 10000,
                           seed: int = BOOTSTRAP_SEED,
                           mde_pp: float = PRIMARY_MDE_PP) -> dict:
    """Paired binary difference, exact McNemar test and row bootstrap CI."""
    candidate = np.asarray(candidate, dtype=int)
    control = np.asarray(control, dtype=int)
    if (candidate.ndim != 1 or candidate.shape != control.shape
            or not len(candidate) or not np.isin(candidate, (0, 1)).all()
            or not np.isin(control, (0, 1)).all()):
        raise ValueError("equal nonempty binary paired arrays required")
    diff = candidate - control
    candidate_only = int(np.sum(diff == 1))
    control_only = int(np.sum(diff == -1))
    p_value = float(exact_two_sided_mcnemar(candidate_only, control_only))
    means = np.empty(n_boot, dtype=float)
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, 1000):
        stop = min(start + 1000, n_boot)
        take = rng.integers(0, len(diff), size=(stop - start, len(diff)))
        means[start:stop] = diff[take].mean(axis=1)
    ci = np.percentile(means * 100.0, [2.5, 97.5])
    delta_pp = float(100.0 * diff.mean())
    return dict(
        n=int(len(diff)),
        candidate_positive=int(candidate.sum()),
        control_positive=int(control.sum()),
        candidate_only=candidate_only,
        control_only=control_only,
        both=int(np.sum((candidate == 1) & (control == 1))),
        neither=int(np.sum((candidate == 0) & (control == 0))),
        delta_pp=delta_pp,
        exact_two_sided_mcnemar_p=p_value,
        bootstrap_ci95_pp=[float(ci[0]), float(ci[1])],
        bootstrap_resamples=int(n_boot),
        bootstrap_seed=int(seed),
        mde_pp=float(mde_pp),
        practical_effect_met=bool(delta_pp >= float(mde_pp)),
        statistically_significant=bool(p_value < 0.05),
        supported=bool(delta_pp >= float(mde_pp) and p_value < 0.05),
    )


def holm_adjust(pvalues) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all():
        raise ValueError("finite nonempty p-value vector required")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def direction_specific_supported(primary, pair_vs_global,
                                 pair_vs_shuffled, adjusted) -> bool:
    """Direction-specific claim requires the primary plus both controls."""
    adjusted = np.asarray(adjusted, dtype=float)
    if adjusted.shape != (2,) or not np.isfinite(adjusted).all():
        raise ValueError("two Holm-adjusted p-values required")
    return bool(
        primary["supported"]
        and pair_vs_global["delta_pp"] > 0
        and pair_vs_shuffled["delta_pp"] > 0
        and adjusted[0] < 0.05 and adjusted[1] < 0.05)


def rule_index_map(rules: Mapping | None) -> dict[str, set[int]]:
    if rules is None:
        return {}
    out = {}
    for pair, items in rules.items():
        out[str(pair)] = {
            int(item["index"] if isinstance(item, dict) else
                getattr(item, "index", item))
            for item in items
        }
    return out


def correction_predictions(base_predictions, pair_hits, chosen_masks,
                           pairs, rules, *, require_direct_rule: bool) -> dict:
    """Flip A→B only on frozen four-donor successes; no labels are accepted."""
    base = np.asarray(base_predictions, dtype=int)
    hits = np.asarray(pair_hits, dtype=int)
    chosen = np.asarray(chosen_masks, dtype=int)
    pairs = list(map(str, pairs))
    if (base.ndim != 1 or hits.shape != base.shape
            or chosen.shape != base.shape or len(pairs) != len(base)):
        raise ValueError("paired correction inputs must align")
    rule_map = rule_index_map(rules)
    corrected = base.copy()
    applied = np.zeros(len(base), dtype=bool)
    for i, pair in enumerate(pairs):
        if not hits[i] or chosen[i] < 0:
            continue
        if require_direct_rule and int(chosen[i]) not in rule_map.get(pair, set()):
            continue
        source_text, target_text = pair.split(">")
        if base[i] != int(source_text):
            continue
        corrected[i] = int(target_text)
        applied[i] = True
    return dict(corrected=corrected.tolist(), applied=applied.tolist())


def classification_summary(base_predictions, corrected_predictions, true_labels,
                           applied) -> dict:
    """Accuracy comparison; true labels are used only for scoring."""
    base = np.asarray(base_predictions, dtype=int)
    corrected = np.asarray(corrected_predictions, dtype=int)
    truth = np.asarray(true_labels, dtype=int)
    applied = np.asarray(applied, dtype=bool)
    if (base.ndim != 1 or corrected.shape != base.shape
            or truth.shape != base.shape or applied.shape != base.shape
            or not len(base)):
        raise ValueError("aligned prediction and label arrays required")
    base_correct = (base == truth).astype(int)
    corrected_correct = (corrected == truth).astype(int)
    contrast = paired_binary_contrast(corrected_correct, base_correct)
    return dict(
        n=int(len(base)),
        corrections_applied=int(applied.sum()),
        control_accuracy=float(np.mean(base_correct)),
        treatment_accuracy=float(np.mean(corrected_correct)),
        control_balanced_accuracy=float(balanced_accuracy_score(truth, base)),
        treatment_balanced_accuracy=float(
            balanced_accuracy_score(truth, corrected)),
        delta_pp=contrast["delta_pp"],
        corrected_only=contrast["candidate_only"],
        control_only=contrast["control_only"],
        both_correct=contrast["both"],
        neither_correct=contrast["neither"],
        exact_two_sided_mcnemar_p=contrast["exact_two_sided_mcnemar_p"],
        bootstrap_ci95_pp=contrast["bootstrap_ci95_pp"],
        mde_pp=contrast["mde_pp"],
        practical_effect_met=contrast["practical_effect_met"],
        statistically_significant=contrast["statistically_significant"],
        supported=contrast["supported"],
    )
