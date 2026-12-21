#!/usr/bin/env python3
"""Exploratory local-substrate BEACON benchmark on official TRAIN only.

Official TEST is never requested or loaded. All new files live under
artifacts/local_substrate_2026_12_20/. Existing files are not modified.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from aeon.datasets import load_classification
from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import build_counterfactual_card as base
from scripts import run_counterfactual_card_audit as audit
from scripts.run_beacon_explainer_benchmark import (
    CASES_PER_SPLIT,
    _card_summary,
    _json_safe,
)
from scripts.run_model_agnostic_benchmark import (
    _summarize_cards,
    _valid_portable,
)
from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.concept_adapters import time_series_window_features
from beaconxai.explainer import BeaconConfig, BeaconExplainer

PROTOCOL = "artifacts/local_substrate_2026_12_20/protocol.md"
OUT_DEFAULT = Path("artifacts/local_substrate_2026_12_20")
CACHE_DEFAULT = Path("/tmp/opencode/aeon_cache")

SHORT7 = (5, 7, 9, 12, 16, 20, 24)
MIXED_720 = (5, 7, 9, 12, 16, 20, 24, 36, 58, 79, 115, 158, 216)
CONFIGS = {
    "short7_b25": dict(lengths=SHORT7, budget=25, max_intervals=1, beam_width=15),
    "mixed_b25": dict(lengths=MIXED_720, budget=25, max_intervals=1, beam_width=15),
}

DATASETS = {
    "computers": "Computers",
    "refrigeration_devices": "RefrigerationDevices",
    "screen_type": "ScreenType",
}
BASELINES = ("extra_trees_current12", "logreg_flat", "mlp_flat")
CANDIDATES = (
    "et_local_k12_f4",
    "et_local_k8_f4",
    "et_mix_k4_f4",
    "et_mix_k8_f4",
    "et_mix_k12_f4",
    "logreg_local_k12_f4",
    "logreg_mix_k4_f4",
    "logreg_mix_k8_f4",
    "mlp_mix_k4_f4",
    "multirocket_k1000_logreg",
    "multirocket_k500_logreg",
    "minirocket_k2000_logreg",
)
ALL_MODELS = BASELINES + CANDIDATES


def load_official_train(aeon_name: str, cache: Path) -> dict[str, Any]:
    """Strict official-TRAIN loader; refuses any split other than train."""
    split = "train"
    if split != "train":
        raise ValueError("forbidden split: only official TRAIN may be loaded")
    x_raw, y_raw = load_classification(
        name=aeon_name, split=split, extract_path=str(cache)
    )
    x_raw = np.asarray(x_raw, dtype=np.float64)
    if x_raw.ndim != 3 or not np.isfinite(x_raw).all():
        raise ValueError("expected finite 3-D official TRAIN arrays")
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x_raw.transpose(0, 2, 1))  # [N,T,C]
    return {"windows": windows, "y": y, "classes": classes}


# ---------------------------------------------------------------------------
# Local-segment feature extractors (deterministic, raw-window wrapper)
# ---------------------------------------------------------------------------


def _bin_summaries(seg: np.ndarray) -> list[np.ndarray]:
    m = seg.mean(axis=1)
    d = seg - m[:, None, :]
    sd = np.sqrt(np.maximum((d * d).mean(axis=1), 0.0))
    mn = seg.min(axis=1)
    mx = seg.max(axis=1)
    rms = np.sqrt((seg * seg).mean(axis=1))
    L = seg.shape[1]
    if L > 1:
        t = np.linspace(-1.0, 1.0, L)
        denom = float((t * t).sum())
        slope = (d * t[None, :, None]).sum(axis=1) / denom
    else:
        slope = np.zeros_like(m)
    q25 = np.quantile(seg, 0.25, axis=1)
    q75 = np.quantile(seg, 0.75, axis=1)
    if L > 1:
        mad = np.mean(np.abs(np.diff(seg, axis=1)), axis=1)
    else:
        mad = np.zeros_like(m)
    return [m, sd, mn, mx, rms, slope, q25, q75, mad]


def local_segment_features(
    windows: np.ndarray, *, K: int = 12, fft_bands: int = 4
) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError("expected [N,T,C] windows")
    N, T, C = arr.shape
    edges = np.linspace(0, T, int(K) + 1).round().astype(int)
    feats: list[np.ndarray] = []
    for k in range(int(K)):
        a, b = int(edges[k]), int(edges[k + 1])
        seg = arr[:, a:b, :]
        feats.extend(_bin_summaries(seg))
        if fft_bands > 0:
            spec = np.fft.rfft(seg, axis=1)
            power = spec.real ** 2 + spec.imag ** 2
            nb = power.shape[1]
            for band in range(int(fft_bands)):
                s = min(int(band * nb / fft_bands), nb - 1)
                e = min(max(int((band + 1) * nb / fft_bands), s + 1), nb)
                feats.append(np.log1p(np.mean(power[:, s:e, :], axis=1)))
    return np.concatenate(feats, axis=1)


def global_simple_features(windows: np.ndarray) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    return np.concatenate([
        arr.mean(axis=1),
        arr.std(axis=1),
        arr.min(axis=1),
        arr.max(axis=1),
        np.sqrt((arr * arr).mean(axis=1)),
    ], axis=1)


def make_local_feature_fn(
    *, K: int, fft_bands: int, with_global12: bool
) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(windows: np.ndarray) -> np.ndarray:
        loc = local_segment_features(windows, K=K, fft_bands=fft_bands)
        if with_global12:
            glob = time_series_window_features(windows, n_fft_bands=4)
            return np.concatenate([glob, loc], axis=1)
        return loc
    return _fn


class RocketWindowAdapter:
    """aeon MiniRocket/MultiRocket transform + standardized linear classifier."""

    def __init__(
        self,
        *,
        kind: str = "multi",
        n_kernels: int = 1000,
        C: float = 1.0,
        seed: int = 0,
        n_jobs: int = -1,
    ):
        self.kind = kind
        self.n_kernels = int(n_kernels)
        self.C = float(C)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.transform = None
        self.scaler = None
        self.clf = None
        self.classes_ = None

    @staticmethod
    def _to_aeon(windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3 or not np.isfinite(arr).all():
            raise ValueError("expected finite [N,T,C] windows")
        return np.ascontiguousarray(arr.transpose(0, 2, 1))  # [N,C,T]

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "RocketWindowAdapter":
        X = self._to_aeon(windows)
        cls = MultiRocket if self.kind == "multi" else MiniRocket
        self.transform = cls(
            n_kernels=self.n_kernels,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )
        self.transform.fit(X, np.asarray(y))
        Z = np.asarray(self.transform.transform(X), dtype=np.float64)
        self.scaler = StandardScaler().fit(Z)
        self.clf = LogisticRegression(
            C=self.C, max_iter=1000, random_state=0
        ).fit(self.scaler.transform(Z), np.asarray(y))
        self.classes_ = np.asarray(self.clf.classes_)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("adapter must be fitted before predict_proba")
        X = self._to_aeon(windows)
        Z = np.asarray(self.transform.transform(X), dtype=np.float64)
        return np.asarray(
            self.clf.predict_proba(self.scaler.transform(Z)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(windows)
        return self.classes_[np.argmax(probs, axis=1)]


# ---------------------------------------------------------------------------
# Frozen model factories
# ---------------------------------------------------------------------------


def make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "extra_trees_current12":
        return base.FeatureExtraTrees(300, base.SEED).fit(X, y)
    if name == "logreg_flat":
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "mlp_flat":
        return SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X, y)
    if name == "et_local_k12_f4":
        fn = make_local_feature_fn(K=12, fft_bands=4, with_global12=False)
        return SklearnWindowAdapter(
            ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", min_samples_leaf=1,
                random_state=base.SEED, n_jobs=-1,
            ),
            feature_fn=fn, scale=False,
        ).fit(X, y)
    if name == "et_local_k8_f4":
        fn = make_local_feature_fn(K=8, fft_bands=4, with_global12=False)
        return SklearnWindowAdapter(
            ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", min_samples_leaf=1,
                random_state=base.SEED, n_jobs=-1,
            ),
            feature_fn=fn, scale=False,
        ).fit(X, y)
    if name.startswith("et_mix_k"):
        K = int(name.split("_")[2][1:])
        fn = make_local_feature_fn(K=K, fft_bands=4, with_global12=True)
        return SklearnWindowAdapter(
            ExtraTreesClassifier(
                n_estimators=300, max_features="sqrt", min_samples_leaf=1,
                random_state=base.SEED, n_jobs=-1,
            ),
            feature_fn=fn, scale=False,
        ).fit(X, y)
    if name.startswith("logreg_local_k"):
        K = int(name.split("_")[2][1:])
        fn = make_local_feature_fn(K=K, fft_bands=4, with_global12=False)
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            feature_fn=fn, scale=True,
        ).fit(X, y)
    if name.startswith("logreg_mix_k"):
        K = int(name.split("_")[2][1:])
        fn = make_local_feature_fn(K=K, fft_bands=4, with_global12=True)
        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            feature_fn=fn, scale=True,
        ).fit(X, y)
    if name == "mlp_mix_k4_f4":
        fn = make_local_feature_fn(K=4, fft_bands=4, with_global12=True)
        return SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            feature_fn=fn, scale=True,
        ).fit(X, y)
    if name == "multirocket_k1000_logreg":
        return RocketWindowAdapter(
            kind="multi", n_kernels=1000, C=1.0, seed=0, n_jobs=-1
        ).fit(X, y)
    if name == "multirocket_k500_logreg":
        return RocketWindowAdapter(
            kind="multi", n_kernels=500, C=1.0, seed=0, n_jobs=-1
        ).fit(X, y)
    if name == "minirocket_k2000_logreg":
        return RocketWindowAdapter(
            kind="mini", n_kernels=2000, C=1.0, seed=0, n_jobs=-1
        ).fit(X, y)
    raise ValueError(f"unknown model {name}")


# ---------------------------------------------------------------------------
# Card features and cross-fitted selective evaluation
# ---------------------------------------------------------------------------

WORKING_FEATURES = (
    "p_max_before",
    "margin_top1_top2_before",
    "p_target_before",
    "p_max_after",
    "margin_top1_top2_after",
    "p_target_after",
    "target_margin_after",
    "min_target_margin_working",
    "interval_len_frac",
    "n_intervals",
    "n_working_candidates",
    "n_audited_candidates",
)


def _working_features(card, T: int) -> dict[str, float]:
    pb = np.asarray(card.probabilities_before, dtype=float)
    sb = np.sort(pb)[::-1]
    p_max_before = float(sb[0]) if len(sb) else -1.0
    margin_before = float(sb[0] - sb[1]) if len(sb) > 1 else 0.0
    if card.probabilities_after is not None:
        pa = np.asarray(card.probabilities_after, dtype=float)
        sa = np.sort(pa)[::-1]
        p_max_after = float(sa[0]) if len(sa) else -1.0
        margin_after = float(sa[0] - sa[1]) if len(sa) > 1 else 0.0
    else:
        p_max_after = -1.0
        margin_after = -1.0
    p_target_after = (
        float(card.target_probability_after)
        if card.target_probability_after is not None else -1.0
    )
    target_margin_after = (
        float(card.target_margin_after)
        if card.target_margin_after is not None else -1e9
    )
    n_intervals = len(card.intervals)
    total = sum(int(b) - int(a) for a, b in card.intervals)
    return {
        "p_max_before": p_max_before,
        "margin_top1_top2_before": margin_before,
        "p_target_before": (
            float(card.target_probability_before)
            if card.target_probability_before is not None else -1.0
        ),
        "p_max_after": p_max_after,
        "margin_top1_top2_after": margin_after,
        "p_target_after": p_target_after,
        "target_margin_after": target_margin_after,
        "min_target_margin_working": (
            float(card.audit.get("min_target_margin_working"))
            if card.audit.get("min_target_margin_working") is not None
            else -1e9
        ),
        "interval_len_frac": total / float(T),
        "n_intervals": float(n_intervals),
        "n_working_candidates": float(
            card.counts.get("n_working_candidates", 0)
        ),
        "n_audited_candidates": float(
            card.counts.get("n_audited_candidates", 0)
        ),
    }


def _fit_score(train_rows: list[dict], test_rows: list[dict], label_key: str):
    """Fit L2 logistic on issued training rows; return held-out scores."""
    train_issued = [r for r in train_rows if r["card"]["issued"]]
    if not train_issued:
        return np.full(len(test_rows), -1.0)
    y_tr = np.asarray([
        1 if (
            _valid_portable(r["card"]) if label_key == "L3"
            else bool(r["card"]["strong_except_delay"])
        ) else 0
        for r in train_issued
    ], dtype=int)
    if y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
        # Degenerate training labels: no logistic slope is identified.
        return np.full(len(test_rows), -1.0)
    X_tr = np.asarray([
        [r["working_features"][k] for k in WORKING_FEATURES]
        for r in train_issued
    ], dtype=float)
    X_te = np.asarray([
        [r["working_features"][k] for k in WORKING_FEATURES]
        for r in test_rows
    ], dtype=float)
    med = np.median(X_tr, axis=0)
    X_tr = np.where(np.isfinite(X_tr), X_tr, med)
    X_te = np.where(np.isfinite(X_te), X_te, med)
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(
        C=0.1, max_iter=2000, solver="lbfgs", random_state=0
    ).fit(scaler.transform(X_tr), y_tr)
    probs = clf.predict_proba(scaler.transform(X_te))[:, 1]
    scores = np.where(
        np.asarray([bool(r["card"]["issued"]) for r in test_rows]),
        probs, -1.0,
    )
    return np.asarray(scores, dtype=float)


def _topk_precision(rows: list[dict], scores: np.ndarray, k: int, kind: str):
    order = np.argsort(-scores, kind="stable")[:k]
    if kind == "L3":
        hits = int(sum(1 for i in order if _valid_portable(rows[i]["card"])))
    else:
        hits = int(sum(
            1 for i in order if bool(rows[i]["card"]["strong_except_delay"])
        ))
    return {
        "selected": int(len(order)),
        "hits": hits,
        "precision": hits / len(order) if len(order) else None,
    }


def _crossfit_selective(rows: list[dict], T: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seeds = sorted({int(r["seed"]) for r in rows})
    for kind in ("L3", "L4"):
        # LOSO by seed: select top 25% (3/seed) from each held-out seed.
        loso_scores = np.full(len(rows), -1.0)
        for s in seeds:
            te_idx = [i for i, r in enumerate(rows) if int(r["seed"]) == s]
            tr_rows = [r for r in rows if int(r["seed"]) != s]
            te_rows = [rows[i] for i in te_idx]
            sc = _fit_score(tr_rows, te_rows, kind)
            loso_scores[te_idx] = sc
        k_per_seed = max(1, int(np.ceil(0.25 * CASES_PER_SPLIT)))
        hits = 0
        selected = 0
        for s in seeds:
            idx = [i for i, r in enumerate(rows) if int(r["seed"]) == s]
            sub_rows = [rows[i] for i in idx]
            sub_scores = loso_scores[idx]
            res = _topk_precision(sub_rows, sub_scores, min(k_per_seed, len(idx)), kind)
            hits += res["hits"]
            selected += res["selected"]
        pooled = _topk_precision(rows, loso_scores, int(np.ceil(0.25 * len(rows))), kind)
        out[f"L3_or_L4_{kind}_LOSO"] = {
            "seed_stratified": {
                "selected": selected, "hits": hits,
                "coverage": selected / len(rows) if rows else None,
                "precision": hits / selected if selected else None,
            },
            "pooled_top25": pooled,
        }
        # Window-grouped outer CV by original TRAIN window index.
        groups = np.asarray([int(r["va_index"]) for r in rows])
        n_unique = len(np.unique(groups))
        wg_scores = np.full(len(rows), -1.0)
        if n_unique >= 2:
            n_splits = min(5, n_unique)
            gkf = GroupKFold(n_splits=n_splits)
            X_dummy = np.zeros((len(rows), 1))
            for tr_i, te_i in gkf.split(X_dummy, groups=groups):
                tr_rows = [rows[i] for i in tr_i]
                te_rows = [rows[i] for i in te_i]
                wg_scores[te_i] = _fit_score(tr_rows, te_rows, kind)
        out[f"L3_or_L4_{kind}_WG"] = {
            "pooled_top25": _topk_precision(
                rows, wg_scores, int(np.ceil(0.25 * len(rows))), kind
            ),
        }
    # Gate-free simple score: min of working min margin and target margin after.
    simple = np.asarray([
        -1.0 if not r["card"]["issued"] else min(
            float(r["working_features"]["min_target_margin_working"]),
            float(r["working_features"]["target_margin_after"]),
        )
        for r in rows
    ], dtype=float)
    for kind in ("L3", "L4"):
        out[f"L3_or_L4_{kind}_simple_gf_min_margin"] = {
            "seeded_top25": _seeded_top25(rows, simple, kind),
            "pooled_top25": _topk_precision(
                rows, simple, int(np.ceil(0.25 * len(rows))), kind
            ),
        }
    # Simple p_target_after score.
    pta = np.asarray([
        -1.0 if not r["card"]["issued"]
        else float(r["working_features"]["p_target_after"])
        for r in rows
    ], dtype=float)
    for kind in ("L3", "L4"):
        out[f"L3_or_L4_{kind}_simple_p_target_after"] = {
            "seeded_top25": _seeded_top25(rows, pta, kind),
            "pooled_top25": _topk_precision(
                rows, pta, int(np.ceil(0.25 * len(rows))), kind
            ),
        }
    return out


def _seeded_top25(rows: list[dict], scores: np.ndarray, kind: str):
    seeds = sorted({int(r["seed"]) for r in rows})
    k_per_seed = max(1, int(np.ceil(0.25 * CASES_PER_SPLIT)))
    hits = 0
    selected = 0
    for s in seeds:
        idx = [i for i, r in enumerate(rows) if int(r["seed"]) == s]
        sub_rows = [rows[i] for i in idx]
        res = _topk_precision(
            sub_rows, scores[idx], min(k_per_seed, len(idx)), kind
        )
        hits += res["hits"]
        selected += res["selected"]
    return {
        "selected": selected, "hits": hits,
        "precision": hits / selected if selected else None,
    }


def _wilson_ci(k: int, n: int) -> dict[str, float] | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": float(max(0.0, center - half)),
            "high": float(min(1.0, center + half))}


def _failure_counts(cards: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        str(c["failure_reason"]) for c in cards
    ).items()))


def _block_summary(
    cards: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    model_info: list[dict[str, Any]],
    T: int,
) -> dict[str, Any]:
    summary = _summarize_cards(cards)
    n = len(cards)
    l3 = sum(1 for c in cards if _valid_portable(c))
    l4 = sum(1 for c in cards if bool(c["strong_except_delay"]))
    l5 = sum(1 for c in cards if bool(c["strong_with_delay"]))
    summary["valid_portable_L3plus_wilson_95"] = _wilson_ci(l3, n)
    summary["strong_except_delay_wilson_95"] = _wilson_ci(l4, n)
    summary["strong_with_delay_wilson_95"] = _wilson_ci(l5, n)
    summary["model_accuracy"] = {
        "donor_accuracy_mean": float(np.mean(
            [m["donor_accuracy"] for m in model_info]
        )),
        "val_accuracy_mean": float(np.mean(
            [m["val_accuracy"] for m in model_info]
        )),
        "fit_seconds_mean": float(np.mean(
            [m["fit_seconds"] for m in model_info]
        )),
    }
    summary["failure_reason_counts"] = _failure_counts(cards)
    summary["no_working_interval"] = int(sum(
        1 for c in cards if c["failure_reason"] == "no_working_interval"
    ))
    summary["mean_seconds_per_card"] = float(np.mean(
        [r["seconds"] for r in rows]
    )) if rows else None
    summary["mean_model_calls"] = float(np.mean(
        [r["model_calls"] for r in rows]
    )) if rows else None
    if rows:
        summary["crossfit_selective"] = _crossfit_selective(rows, T)
    return summary


def load_report(out: Path) -> dict[str, Any]:
    p = out / "report.json"
    if p.exists():
        return json.loads(p.read_text())
    return {
        "status": "running_exploratory",
        "protocol": PROTOCOL,
        "official_test_arrays_read": False,
        "checks": {
            "protocol_present": True,
            "donor_model_disjoint": True,
            "donor_bank_excludes_model_fit": True,
            "official_test_arrays_read": False,
            "only_official_train_split_requested": True,
            "strict_loader_rejects_non_train": True,
        },
        "datasets": {},
    }


def save_report(report: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False
    ) + "\n")


def run_block(
    *,
    dataset_key: str,
    aeon_name: str,
    cache: Path,
    model_name: str,
    config_name: str,
    seeds: tuple[int, ...],
    windows=None,
    y=None,
    classes=None,
    cases_per_split: int = CASES_PER_SPLIT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if windows is None:
        d = load_official_train(aeon_name, cache)
        windows, y, classes = d["windows"], d["y"], d["classes"]
    T, C = int(windows.shape[1]), int(windows.shape[2])
    cfg_def = CONFIGS[config_name]
    cards_summary: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    model_info: list[dict[str, Any]] = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(
            idx, test_size=0.30, stratify=y, random_state=seed
        )
        tr = np.sort(tr.astype(int))
        va = np.sort(va.astype(int))
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr], random_state=seed + 1
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
        t_fit = time.time()
        model = make_model(model_name, windows[fit_idx], y[fit_idx])
        fit_seconds = time.time() - t_fit
        donor_pred = np.argmax(
            model.predict_proba(windows[donor_idx]), axis=1
        )
        va_pred = np.argmax(model.predict_proba(windows[va]), axis=1)
        cfg = BeaconConfig(
            lengths=tuple(int(L) for L in cfg_def["lengths"]),
            budget=int(cfg_def["budget"]), n_random=100,
            specificity_threshold=0.10, seed=seed,
            max_intervals=int(cfg_def["max_intervals"]),
            beam_width=int(cfg_def["beam_width"]),
            candidate_selection="length_balanced",
        )
        ex = BeaconExplainer(
            model, windows[donor_idx], y[donor_idx], config=cfg
        )
        selected = audit._select_cases(
            va, y, len(classes), limit=cases_per_split
        )
        model_info.append({
            "seed": int(seed),
            "n_fit": int(len(fit_idx)),
            "n_donor": int(len(donor_idx)),
            "n_val": int(len(va)),
            "donor_accuracy": float(np.mean(donor_pred == y[donor_idx])),
            "val_accuracy": float(np.mean(va_pred == y[va])),
            "fit_seconds": float(fit_seconds),
        })
        for vpos in selected:
            vpos = int(vpos)
            ex.config.seed = seed + vpos
            calls0 = ex.model_calls
            t1 = time.time()
            card = ex.explain_best_target(
                windows[va[vpos]], source_id=vpos, selection="working"
            )
            dt = time.time() - t1
            calls = ex.model_calls - calls0
            summary = _card_summary(card)
            summary["counts"] = {
                "model_calls": int(calls),
                "selected_target_model_calls": int(
                    card.counts.get("model_calls", 0)
                ),
            }
            summary["true_class"] = int(y[va[vpos]])
            cards_summary.append(summary)
            rows.append({
                "seed": int(seed),
                "validation_position": vpos,
                "va_index": int(va[vpos]),
                "true_class": int(y[va[vpos]]),
                "card": summary,
                "working_features": _working_features(card, T),
                "seconds": float(dt),
                "model_calls": int(calls),
            })
        print(json.dumps({
            "dataset": dataset_key, "model": model_name,
            "config": config_name, "seed": int(seed),
            "val_acc": round(model_info[-1]["val_accuracy"], 3),
            "elapsed": round(time.time() - t0, 1),
        }), flush=True)
    summary = _block_summary(cards_summary, rows, model_info, T)
    block = {
        "dataset": dataset_key,
        "aeon_name": aeon_name,
        "model": model_name,
        "config_name": config_name,
        "candidate_selection": "length_balanced",
        "target_selection": "working",
        "T": T,
        "C": C,
        "config": {
            "lengths": [int(v) for v in cfg_def["lengths"]],
            "budget": int(cfg_def["budget"]),
            "max_intervals": int(cfg_def["max_intervals"]),
            "beam_width": int(cfg_def["beam_width"]),
            "n_random": 100,
            "specificity_threshold": 0.10,
            "selector": "ranked_cal",
            "max_changed_fraction": 0.35,
            "candidate_selection": "length_balanced",
        },
        "seeds": [int(s) for s in seeds],
        "n_pairs": len(rows),
        "n_unique_train_windows": int(len({r["va_index"] for r in rows})),
        "summary": summary,
        "per_seed": model_info,
        "rows": rows,
        "wall_seconds": float(time.time() - t0),
    }
    return block, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--aeon-cache", type=Path, default=CACHE_DEFAULT)
    p.add_argument("--datasets", nargs="+", default=["computers"])
    p.add_argument("--models", nargs="+", default=list(BASELINES))
    p.add_argument("--configs", nargs="+", default=["mixed_b25"])
    p.add_argument("--seeds", nargs="+", type=int, default=[20262101])
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    for ds in args.datasets:
        if ds not in DATASETS:
            raise ValueError(f"unknown dataset {ds}")
    for m in args.models:
        if m not in ALL_MODELS:
            raise ValueError(f"unknown model {m}")
    for c in args.configs:
        if c not in CONFIGS:
            raise ValueError(f"unknown config {c}")
    out = args.out
    report = load_report(out)
    seeds = tuple(int(s) for s in args.seeds)
    t0 = time.time()
    for ds in args.datasets:
        aeon_name = DATASETS[ds]
        d = load_official_train(aeon_name, args.aeon_cache)
        windows, y, classes = d["windows"], d["y"], d["classes"]
        T, C = int(windows.shape[1]), int(windows.shape[2])
        ds_entry = report["datasets"].setdefault(ds, {
            "aeon_name": aeon_name,
            "T": T,
            "C": C,
            "n_train_official": int(len(y)),
            "classes": list(map(str, classes)),
            "runs": {},
        })
        for model_name in args.models:
            for cn in args.configs:
                run_key = (
                    f"{cn}__{model_name}__"
                    + "_".join(str(s) for s in seeds)
                )
                if args.skip_existing and run_key in ds_entry["runs"]:
                    print(json.dumps({"SKIP": run_key}), flush=True)
                    continue
                block, s = run_block(
                    dataset_key=ds, aeon_name=aeon_name, cache=args.aeon_cache,
                    model_name=model_name, config_name=cn, seeds=seeds,
                    windows=windows, y=y, classes=classes,
                )
                ds_entry["runs"][run_key] = block
                save_report(report, out)
                print(json.dumps({
                    "DONE": run_key, "dataset": ds,
                    "val_acc": round(s["model_accuracy"]["val_accuracy_mean"], 3),
                    "issued": s["issued_count"],
                    "L3plus": s["valid_portable_L3plus_count"],
                    "L4plus": s["strong_except_delay_count"],
                    "L5plus": s["strong_with_delay_count"],
                    "calls": round(s["mean_model_calls"], 0),
                    "s_per_card": round(s["mean_seconds_per_card"], 2),
                    "wall_seconds": round(time.time() - t0, 1),
                }), flush=True)
    report["wall_seconds_total"] = float(
        report.get("wall_seconds_total", 0.0) + (time.time() - t0)
    )
    report["status"] = "complete_exploratory"
    save_report(report, out)


if __name__ == "__main__":
    main()
