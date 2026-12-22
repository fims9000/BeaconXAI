#!/usr/bin/env python3
"""Generic TRAIN-only 120-card development runner (5 seeds x balanced cases).

Strict guard rejects any split != "train". Uses frozen donor-isolated splits,
model factories, feature extraction and config lengths from
artifacts/next_clean_candidate_2026_12_19/run_dev.py.
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import aeon.datasets as aeon_datasets
_ORIG = aeon_datasets.load_classification


def _guard(orig):
    def g(*args, **kwargs):
        split = kwargs.get("split", None)
        if split is None and len(args) >= 2:
            split = args[1]
        if split != "train":
            raise ValueError(
                f"forbidden split {split!r}: only official TRAIN may be loaded"
            )
        return orig(*args, **kwargs)
    return g


aeon_datasets.load_classification = _guard(_ORIG)

spec = importlib.util.spec_from_file_location(
    "fresh3_ndev", ROOT / "artifacts/next_clean_candidate_2026_12_19/run_dev.py"
)
ndev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ndev
spec.loader.exec_module(ndev)
from beaconxai.explainer import BeaconConfig, BeaconExplainer  # noqa: E402

SEEDS = (20262101, 20262102, 20262103, 20262104, 20262105)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aeon", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--model", default="logreg_flat")
    p.add_argument("--config", default="mixed_b25")
    p.add_argument("--cases-per-class", type=int, default=12)
    p.add_argument("--seed-start", type=int, default=20262101)
    p.add_argument("--protocol", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--cache", default="/tmp/opencode/aeon_cache")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    outdir = Path(a.outdir) if Path(a.outdir).is_absolute() else ROOT / a.outdir
    (outdir / "features").mkdir(parents=True, exist_ok=True)
    # guard self-test
    try:
        aeon_datasets.load_classification(name=a.aeon, split="test", extract_path=a.cache)
    except ValueError as e:
        print(json.dumps({"guard_rejection": str(e)}), flush=True)
    else:
        raise AssertionError("guard failed")
    x, y_raw = aeon_datasets.load_classification(
        name=a.aeon, split="train", extract_path=a.cache
    )
    x = np.asarray(x, dtype=float)
    T = int(x.shape[2])
    classes = sorted(map(str, np.unique(y_raw).tolist()))
    mp = {l: i for i, l in enumerate(classes)}
    y = np.asarray([mp[str(v)] for v in y_raw], dtype=int)
    windows = np.ascontiguousarray(x.transpose(0, 2, 1))
    lengths = tuple(ndev.config_lengths(T, a.config))
    seeds = tuple(int(a.seed_start) + i for i in range(5))
    print(json.dumps({
        "PREFLIGHT": a.aeon, "T": T, "C": int(windows.shape[2]),
        "n_train": int(len(y)), "classes": classes,
        "lengths": list(lengths),
        "class_counts_train": {str(c): int((y == c).sum()) for c in range(len(classes))},
    }), flush=True)
    all_rows = []
    model_info = []
    for seed in seeds:
        idx = np.arange(len(y))
        tr, va = train_test_split(idx, test_size=0.30, stratify=y, random_state=int(seed))
        tr = np.sort(tr.astype(int)); va = np.sort(va.astype(int))
        fit, don = train_test_split(tr, test_size=0.30, stratify=y[tr], random_state=int(seed) + 1)
        fit = np.sort(fit.astype(int)); don = np.sort(don.astype(int))
        model = ndev.make_model(a.model, windows[fit], y[fit])
        donor_acc = float(np.mean(np.argmax(model.predict_proba(windows[don]), axis=1) == y[don]))
        val_acc = float(np.mean(np.argmax(model.predict_proba(windows[va]), axis=1) == y[va]))
        cfg = BeaconConfig(
            lengths=lengths, budget=25, n_random=100, specificity_threshold=0.10,
            seed=int(seed), selector="ranked_cal", max_intervals=1, beam_width=15,
            max_changed_fraction=0.35, taper=2, noise_std_fraction=0.10,
            noise_repeats=5, delay_fraction=0.10, candidate_selection="length_balanced",
        )
        ex = BeaconExplainer(model, windows[don], y[don], config=cfg)
        selected = []
        for c in range(len(classes)):
            positions = [int(q) for q in range(len(va)) if int(y[va[q]]) == c]
            selected.extend(positions[: min(a.cases_per_class, len(positions))])
        selected = sorted(selected)
        model_info.append({
            "seed": int(seed), "n_fit": int(len(fit)), "n_donor": int(len(don)),
            "n_val": int(len(va)), "val_accuracy": val_acc, "donor_accuracy": donor_acc,
            "validation_positions": [int(v) for v in selected],
        })
        print(json.dumps({
            "seed": int(seed), "val_acc": round(val_acc, 3),
            "donor_acc": round(donor_acc, 3), "n_cases": len(selected),
        }), flush=True)
        for vpos in selected:
            xv = windows[va[vpos]]
            ex.config.seed = int(seed) + int(vpos)
            calls0 = ex.model_calls
            t0 = time.time()
            card = ex.explain_best_target(xv, source_id=int(vpos), selection="working")
            dt = time.time() - t0
            calls = int(ex.model_calls - calls0)
            bank_dist = np.mean((ex.X_train - xv[None]) ** 2, axis=(1, 2))
            feat = ndev.extract_independent_features(
                card, ex=ex, x=xv, bank_dist=bank_dist, donor_accuracy=donor_acc
            )
            labels = ndev._labels(card)
            all_rows.append({
                "block_key": f"{a.key}__{a.model}__{a.config}__length_balanced",
                "dataset": a.key, "aeon_name": a.aeon, "model": a.model,
                "config_name": a.config, "candidate_selection": "length_balanced",
                "target_selection": "working", "seed": int(seed),
                "validation_position": int(vpos), "va_index": int(va[vpos]),
                "source_id": int(vpos), "true_class": int(y[va[vpos]]),
                "predicted_class": int(card.predicted_class),
                "target_class": int(card.target_class),
                "seconds": float(dt), "model_calls": int(calls),
                "features": feat, "labels": labels,
                "baseline_W": float(card.working_confidence) if card.issued and card.working_confidence is not None else -1.0,
                "gates": dict(card.gates or {}), "working_gate_diagnostics": {},
                "target_probability_before": ndev._f(card.target_probability_before),
                "target_probability_after": ndev._f(card.target_probability_after),
                "counts": {
                    "model_calls": int(calls),
                    "n_candidate_masks": card.counts.get("n_candidate_masks"),
                    "n_working_candidates": card.counts.get("n_working_candidates"),
                    "n_audited_candidates": card.counts.get("n_audited_candidates"),
                },
            })
    out = {
        "protocol": a.protocol, "official_test_arrays_read": False,
        "loader_rejects_non_train": True,
        "block_key": f"{a.key}__{a.model}__{a.config}__length_balanced",
        "dataset": a.key, "aeon_name": a.aeon, "model": a.model,
        "config_name": a.config, "candidate_selection": "length_balanced",
        "target_selection": "working",
        "config": {
            "lengths": list(lengths), "budget": 25, "n_random": 100,
            "specificity_threshold": 0.10, "selector": "ranked_cal",
            "max_intervals": 1, "beam_width": 15, "max_changed_fraction": 0.35,
            "taper": 2, "noise_std_fraction": 0.10, "noise_repeats": 5,
            "delay_fraction": 0.10, "candidate_selection": "length_balanced",
        },
        "seeds": list(seeds), "n_pairs": len(all_rows), "T": T,
        "C": int(windows.shape[2]), "n_train_official": int(len(y)),
        "classes": classes,
        "class_counts_train": {str(c): int((y == c).sum()) for c in range(len(classes))},
        "cases_per_class": int(a.cases_per_class),
        "model_info": model_info, "rows": all_rows, "wall_seconds": None,
    }
    tag = f"_{a.tag}" if a.tag else ""
    pth = outdir / "features" / f"{a.key}__{a.model}__{a.config}__length_balanced_120{tag}.json"
    pth.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({
        "wrote": str(pth), "n_rows": len(all_rows),
        "L3": sum(r["labels"]["L3"] for r in all_rows),
        "L4": sum(r["labels"]["L4"] for r in all_rows),
        "L5": sum(r["labels"]["L5"] for r in all_rows),
        "issued": sum(r["labels"]["issued"] for r in all_rows),
    }), flush=True)


if __name__ == "__main__":
    main()
