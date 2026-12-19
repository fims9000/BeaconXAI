#!/usr/bin/env python3
"""Command-line interface for BEACON explanation cards.

Examples
--------
Explain an ElectricDevices TRAIN validation window with a flattened MLP::

    python scripts/beacon_explain.py explain --aeon-name ElectricDevices \
        --model mlp_flat --split-seed 20261219 --validation-position 0 \
        --out-dir /tmp/beacon_card

Replay the saved card and verify PASS/FAIL::

    python scripts/beacon_explain.py replay --card /tmp/beacon_card/card.json \
        --aeon-name ElectricDevices --model mlp_flat --split-seed 20261219 \
        --validation-position 0

Only official aeon TRAIN splits are ever requested (or user-supplied NPZ
arrays). Official TEST is never loaded by this CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beaconxai.adapters import SklearnWindowAdapter
from beaconxai.explainer import BeaconConfig, BeaconExplainer
from beaconxai.replay import replay_card
from beaconxai.visualize import plot_explanation

DEFAULT_LENGTHS = (5, 7, 9, 12, 16, 20, 24)
MODEL_CHOICES = ("extra_trees_current12", "logreg_flat", "mlp_flat")


def _make_model(name: str, X: np.ndarray, y: np.ndarray):
    if name == "extra_trees_current12":
        from scripts import build_counterfactual_card as base

        return base.FeatureExtraTrees(300, base.SEED).fit(X, y)
    if name == "logreg_flat":
        from sklearn.linear_model import LogisticRegression

        return SklearnWindowAdapter(
            LogisticRegression(C=1.0, max_iter=500, random_state=0),
            scale=True,
        ).fit(X, y)
    if name == "mlp_flat":
        from sklearn.neural_network import MLPClassifier

        return SklearnWindowAdapter(
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=80,
                early_stopping=True, random_state=0,
            ),
            scale=True,
        ).fit(X, y)
    raise ValueError(f"unknown model {name}")


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    z = np.load(path, allow_pickle=False)
    keys = set(z.files)
    X_key = next((k for k in ("X", "windows", "train_X") if k in keys), None)
    y_key = next((k for k in ("y", "labels", "train_y") if k in keys), None)
    if X_key is None or y_key is None:
        raise ValueError(
            "NPZ must contain X/windows/train_X and y/labels/train_y"
        )
    X = np.asarray(z[X_key], dtype=float)
    if X.ndim == 2:
        X = X[:, :, None]
    if X.ndim != 3 or not np.isfinite(X).all():
        raise ValueError("expected finite [N,T,C] windows in NPZ")
    raw_y = np.asarray(z[y_key])
    labels = sorted(set(raw_y.tolist()))
    mapping = {label: i for i, label in enumerate(labels)}
    y = np.asarray([mapping[v] for v in raw_y.tolist()], dtype=int)
    window = None
    if "window" in keys:
        window = np.asarray(z["window"], dtype=float)
    return X, y, window


def _load_aeon_train(aeon_name: str, cache: Path):
    from aeon.datasets import load_classification

    x_raw, y_raw = load_classification(
        name=aeon_name, split="train", extract_path=str(cache)
    )
    X = np.asarray(x_raw, dtype=float).transpose(0, 2, 1)
    labels = sorted(map(str, y_raw.tolist()))
    mapping = {label: i for i, label in enumerate(labels)}
    y = np.asarray([mapping[str(v)] for v in y_raw.tolist()], dtype=int)
    return X, y


def _prepare(args):
    from sklearn.model_selection import train_test_split

    seed = int(args.split_seed)
    if args.train_npz is not None:
        X, y, npz_window = _load_npz(Path(args.train_npz))
        if args.window_npy is not None:
            window = np.load(args.window_npy).astype(float)
            source_id = -1
            pool_idx = np.arange(len(y))
        elif npz_window is not None:
            window = npz_window
            source_id = -1
            pool_idx = np.arange(len(y))
        else:
            wi = int(args.window_index)
            if not (0 <= wi < len(X)):
                raise ValueError("window_index out of range")
            window = X[wi]
            source_id = wi
            pool_idx = np.delete(np.arange(len(y)), wi)
        y_pool = y[pool_idx]
        if args.no_donor_isolated:
            fit_idx = donor_idx = pool_idx
        else:
            fit_idx, donor_idx = train_test_split(
                pool_idx, test_size=0.30, stratify=y_pool, random_state=seed + 1
            )
        return (
            X[np.sort(fit_idx)], y[np.sort(fit_idx)],
            X[np.sort(donor_idx)], y[np.sort(donor_idx)],
            window, source_id,
        )
    X, y = _load_aeon_train(args.aeon_name, Path(args.aeon_cache))
    idx = np.arange(len(y))
    tr, va = train_test_split(
        idx, test_size=0.30, stratify=y, random_state=seed
    )
    tr = np.sort(tr.astype(int))
    va = np.sort(va.astype(int))
    if args.no_donor_isolated:
        fit_idx = donor_idx = tr
    else:
        fit_idx, donor_idx = train_test_split(
            tr, test_size=0.30, stratify=y[tr], random_state=seed + 1
        )
        fit_idx = np.sort(fit_idx.astype(int))
        donor_idx = np.sort(donor_idx.astype(int))
    if args.window_npy is not None:
        window = np.load(args.window_npy).astype(float)
        source_id = -1
    else:
        pos = int(args.validation_position)
        if not (0 <= pos < len(va)):
            raise ValueError("validation_position out of range")
        window = X[va[pos]]
        source_id = pos
    return (
        X[fit_idx], y[fit_idx], X[donor_idx], y[donor_idx],
        np.asarray(window, dtype=float), source_id,
    )


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--aeon-name", default="ElectricDevices")
    p.add_argument(
        "--aeon-cache", type=Path, default=Path("/tmp/opencode/aeon_cache")
    )
    p.add_argument("--train-npz", type=Path, default=None)
    p.add_argument("--window-npy", type=Path, default=None)
    p.add_argument("--window-index", type=int, default=0)
    p.add_argument("--model", choices=MODEL_CHOICES, default="mlp_flat")
    p.add_argument("--split-seed", type=int, default=20261219)
    p.add_argument("--validation-position", type=int, default=0)
    p.add_argument("--no-donor-isolated", action="store_true")


def _explain(args) -> int:
    X_fit, y_fit, X_donor, y_donor, window, source_id = _prepare(args)
    model = _make_model(args.model, X_fit, y_fit)
    seed = int(args.split_seed) + max(0, int(source_id))
    cfg = BeaconConfig(
        lengths=tuple(args.lengths), budget=int(args.budget),
        n_random=int(args.n_random),
        specificity_threshold=float(args.specificity_threshold),
        seed=seed, max_intervals=int(args.max_intervals),
        candidate_selection=args.candidate_selection,
    )
    ex = BeaconExplainer(model, X_donor, y_donor, config=cfg)
    if args.all_target:
        card = ex.explain_best_target(
            window, source_id=source_id,
            selection=args.target_selection,
        )
    else:
        target = None if args.target is None else int(args.target)
        card = ex.explain(window, target=target, source_id=source_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "card.json").write_text(card.to_json() + "\n")
    (out_dir / "card.md").write_text(card.to_markdown())
    plot_explanation(card, window, path=out_dir / "card.png")
    files = {
        "card_json": str(out_dir / "card.json"),
        "card_markdown": str(out_dir / "card.md"),
        "card_png": str(out_dir / "card.png"),
    }
    if args.attribution:
        attr_target = (
            card.target_class if args.attribution_target == "target"
            else None
        )
        attr = ex.explain_segments(
            window, n_segments=int(args.n_segments),
            target=attr_target, method="shapley",
            budget=int(args.attribution_budget),
            seed=seed,
        )
        (out_dir / "attribution.json").write_text(attr.to_json() + "\n")
        files["attribution_json"] = str(out_dir / "attribution.json")
    print(json.dumps({
        "ok": True,
        "source_id": source_id,
        "model": args.model,
        "n_fit_windows": int(len(X_fit)),
        "n_donor_windows": int(len(X_donor)),
        "predicted_class": card.predicted_class,
        "target_class": card.target_class,
        "issued": card.issued,
        "verification_level": card.verification_level,
        "strong_except_delay": card.strong_except_delay,
        "strong_with_delay": card.strong_with_delay,
        "working_confidence": card.working_confidence,
        "failure_reason": card.failure_reason,
        "intervals": card.intervals,
        "files": files,
    }, ensure_ascii=False, indent=2))
    return 0


def _replay(args) -> int:
    X_fit, y_fit, X_donor, y_donor, window, source_id = _prepare(args)
    model = _make_model(args.model, X_fit, y_fit)
    result = replay_card(
        Path(args.card), model, X_donor, y_donor, window
    )
    summary = {
        "ok": result["ok"],
        "mismatches": result["mismatches"],
        "source_id": source_id,
        "model": args.model,
    }
    if args.out_json is not None:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)
    pe = sub.add_parser("explain", help="explain one window and save files")
    _add_common(pe)
    pe.add_argument("--all-target", action="store_true")
    pe.add_argument(
        "--target-selection", choices=("working", "verified"),
        default="working",
        help=(
            "working (default): leak-free target choice from working-only "
            "evidence; verified: legacy ranking by verification_level "
            "(includes held-out transport; historical/exploratory only)"
        ),
    )
    pe.add_argument("--target", type=int, default=None)
    pe.add_argument("--lengths", nargs="+", type=int,
                    default=list(DEFAULT_LENGTHS))
    pe.add_argument("--budget", type=int, default=25)
    pe.add_argument("--n-random", type=int, default=100)
    pe.add_argument("--specificity-threshold", type=float, default=0.10)
    pe.add_argument("--max-intervals", type=int, default=1)
    pe.add_argument(
        "--candidate-selection", choices=("length_balanced", "margin_top"),
        default="length_balanced",
        help="working-only pre-audit candidate selection policy",
    )
    pe.add_argument("--out-dir", type=Path, default=Path("beacon_out"))
    pe.add_argument("--attribution", action="store_true")
    pe.add_argument("--attribution-target", choices=("predicted", "target"),
                    default="predicted")
    pe.add_argument("--attribution-budget", type=int, default=512)
    pe.add_argument("--n-segments", type=int, default=12)
    pe.set_defaults(func=_explain)
    pr = sub.add_parser("replay", help="replay and verify a saved card")
    _add_common(pr)
    pr.add_argument("--card", type=Path, required=True)
    pr.add_argument("--out-json", type=Path, default=None)
    pr.set_defaults(func=_replay)
    args = p.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
