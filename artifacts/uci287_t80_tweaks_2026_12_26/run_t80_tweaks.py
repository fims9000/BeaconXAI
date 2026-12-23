"""TRAIN/val-only T=80 tweak diagnostic for UCI 287 (two pre-specified variants).

Reuses the frozen guarded loader (``uci287_io``), model wrapper
(``uci287_models``), and the T-parameterized windowing/aggregation helpers of
``artifacts/uci287_window_diag_2026_12_26/run_window_diag.py`` (read-only
import). Same split fit {1,2,4,8,10,12}, donor {3,5,6,9}, val {7,13}; TEST
{11,14,15} is never opened/read (guard enforced inside ``_prepare_subjects``).

Variants (max 2, pre-specified):
  A) T=80, ET current12, max_changed_fraction=0.65,
     lengths=(4,5,6,7,9,12,13,16,20,24,30,40,52), budget 40,
     ranked_cal/length_balanced.
  B) Same as A but model = ExtraTrees on current12 + ANFIS features.

Writes only inside artifacts/uci287_t80_tweaks_2026_12_26/.
No aeon. No explainer.py edits. No edits to frozen artifacts/.research. No commit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_uci287_2026_12_26"
WD = ROOT / "artifacts" / "uci287_window_diag_2026_12_26"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WD))

import uci287_io as uio  # noqa: E402
from uci287_models import make_model, SEED as MODEL_SEED  # noqa: E402
from tweaks_model import RichFeatureExtraTrees  # noqa: E402
import run_window_diag as wd  # noqa: E402

warnings.filterwarnings("ignore")

ZIP_PATH = Path("/tmp/opencode/uci287/uci287.zip")
OUT_DIR = HERE
CAPS = wd.CAPS
CAP_SEED_BASE = wd.CAP_SEED_BASE
CASE_SEED = wd.CASE_SEED
LENGTHS_A = (4, 5, 6, 7, 9, 12, 13, 16, 20, 24, 30, 40, 52)
BASE_KW = dict(wd.FROZEN_KW)

VARIANTS: dict[str, dict[str, Any]] = {
    "A_T80_frac065_max52_et12": dict(
        model="extra_trees_current12",
        max_changed_fraction=0.65,
        lengths=LENGTHS_A,
        label=(
            "A: T=80, ET current12, frac 0.65, lengths<=52 "
            "(13 lengths), budget 40, ranked_cal/length_balanced"
        ),
    ),
    "B_T80_frac065_max52_rich_et": dict(
        model="rich_et_current12_plus_anfis",
        max_changed_fraction=0.65,
        lengths=LENGTHS_A,
        label=(
            "B: T=80, ET current12+ANFIS, frac 0.65, lengths<=52 "
            "(13 lengths), budget 40, ranked_cal/length_balanced"
        ),
    ),
}
T_LEN = 80
ARM_SETS = {
    "fit": {"12", "4", "1", "10", "8", "2"},
    "donor": {"3", "9", "6", "5"},
    "val": {"7", "13"},
}


def _json_safe(obj: Any) -> Any:
    return wd._json_safe(obj)


def run_variant(
    name: str,
    spec: dict[str, Any],
    prepared: dict[str, dict[str, Any]],
    workers: int,
) -> dict[str, Any]:
    cfg = dict(BASE_KW)
    cfg["max_changed_fraction"] = float(spec["max_changed_fraction"])
    cfg["lengths"] = tuple(int(v) for v in spec["lengths"])
    max_len = max(2, int(float(cfg["max_changed_fraction"]) * T_LEN))
    if max(cfg["lengths"]) > max_len:
        raise ValueError(
            f"{name}: lengths max {max(cfg['lengths'])} > max_len {max_len}"
        )
    cfg_obj = wd.BeaconConfig(**cfg)
    cfg_obj.validate()

    fit_X = prepared["fit"]["X"]
    fit_y = prepared["fit"]["y"]
    donor_X = prepared["donor"]["X"]
    donor_y = prepared["donor"]["y"]
    val_X = prepared["val"]["X"]
    val_y = prepared["val"]["y"]
    val_recs = prepared["val"]["records"]
    if fit_X.shape[1] != T_LEN or val_X.shape[1] != T_LEN:
        raise RuntimeError("arm shape mismatch vs T=80")
    if any(int(r["case_index"]) != i for i, r in enumerate(val_recs)):
        raise RuntimeError("val case_index not aligned")

    t_m0 = time.time()
    if spec["model"] == "extra_trees_current12":
        model = make_model("extra_trees_current12", fit_X, fit_y)
        feature_fn = "time_series_window_features(n_fft_bands=4)"
        n_features = None
    elif spec["model"] == "rich_et_current12_plus_anfis":
        model = RichFeatureExtraTrees(300, MODEL_SEED).fit(fit_X, fit_y)
        feature_fn = (
            "time_series_window_features(n_fft_bands=4) + "
            "_anfis_features (concatenated)"
        )
        n_features = int(model.n_features)
    else:
        raise ValueError(spec["model"])
    fit_seconds = time.time() - t_m0
    val_pred = np.argmax(model.predict_proba(val_X), axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    per_class = {
        str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)
    }
    donor_pred = np.argmax(model.predict_proba(donor_X), axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    train_meta = {
        "model": spec["model"],
        "n_estimators": 300,
        "model_seed": 20261219,
        "feature_fn": feature_fn,
        "n_features": n_features,
        "fit_seconds": round(fit_seconds, 3),
        "val_accuracy": val_acc,
        "val_per_class_accuracy": per_class,
        "donor_bank_accuracy": donor_acc,
        "fit_shape": list(fit_X.shape),
        "donor_shape": list(donor_X.shape),
        "val_shape": list(val_X.shape),
        "arm_stats": prepared["arm_stats"],
    }
    print(
        f"[{name}] model={spec['model']} d={n_features} "
        f"val_acc={val_acc:.4f} donor_acc={donor_acc:.4f} "
        f"fit_s={fit_seconds:.2f}",
        flush=True,
    )

    payload_path = OUT_DIR / f"payload_{name}.pkl"
    import pickle
    with open(payload_path, "wb") as fh:
        pickle.dump({
            "model": model,
            "donor_X": donor_X,
            "donor_y": donor_y,
            "val_X": val_X,
            "val_y": val_y,
            "recs": val_recs,
        }, fh, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        t0 = time.time()
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(
            max_workers=max(1, int(workers)),
            initializer=wd._init_worker,
            initargs=(str(payload_path), cfg),
        ) as pool:
            futs = {
                pool.submit(wd._run_case, i): i
                for i in range(len(val_recs))
            }
            rows_by_i: dict[int, dict[str, Any]] = {}
            done = 0
            for fut in cf.as_completed(futs):
                res = fut.result()
                rows_by_i[int(res["case_index"])] = res
                done += 1
                if done % 50 == 0 or done == len(val_recs):
                    print(
                        f"[{name}] {done}/{len(val_recs)} "
                        f"elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
        rows = [rows_by_i[i] for i in range(len(val_recs))]
        elapsed = time.time() - t0
    finally:
        try:
            payload_path.unlink()
        except FileNotFoundError:
            pass

    agg = wd._aggregate(rows, val_y, cfg, T_LEN, elapsed, workers)
    agg["label"] = str(spec["label"])
    agg["train"] = _json_safe(train_meta)
    m = agg["metrics"]
    print(
        f"[{name}] elapsed={elapsed:.2f}s "
        f"issued={m['issued_count']}/{m['n_cases']} "
        f"L3+={m['L3plus_count']} L4+={m['L4plus_count']} "
        f"L5+={m['L5plus_count']} "
        f"transport={m['transport_among_issued_count']}/"
        f"{m['issued_count']} spec={m['specificity_among_issued_count']}/"
        f"{m['issued_count']} gate={agg['stage_gate']['all_pass']}",
        flush=True,
    )
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(ZIP_PATH))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS.keys()),
        help="comma-separated variants",
    )
    args = ap.parse_args()
    out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [s.strip() for s in args.variants.split(",") if s.strip()]
    for n in names:
        if n not in VARIANTS:
            raise ValueError(f"unknown variant {n}")

    t_all = time.time()
    results: dict[str, Any] = {
        "meta": {
            "scope": (
                "TRAIN/val-only T=80 tweak diagnostic (2 pre-specified "
                "variants); TEST unread"
            ),
            "zip_path": str(args.zip),
            "case_seed": CASE_SEED,
            "target_rule": "1 - pred",
            "t_len": T_LEN,
            "caps_per_class": CAPS,
            "cap_seed_base": CAP_SEED_BASE,
            "test_subjects": sorted(
                wd.TEST_SUBJECTS, key=uio.subject_sort_key
            ),
            "test_subjects_read": [],
            "reference_T80_A_from_window_diag": {
                "dir": "artifacts/uci287_window_diag_2026_12_26/results.json",
                "val_accuracy": 0.795,
                "issued": "134/200 (0.670)",
                "L3plus_rate": 0.280,
                "L4plus_count": 29,
                "L5plus_count": 5,
                "transport_among_issued": 0.507,
                "specificity_among_issued": 0.903,
            },
            "variant_specs": _json_safe({n: VARIANTS[n] for n in names}),
        },
        "variants": {},
    }

    t0 = time.time()
    subject_results, subj_info = wd._prepare_subjects(Path(args.zip), T_LEN)
    load_seconds = time.time() - t0
    print(
        f"[load] T={T_LEN} loaded/windowed in {load_seconds:.2f}s",
        flush=True,
    )
    if subj_info["test_subjects_read"]:
        raise RuntimeError("TEST subject read!")
    if set(subj_info["loaded_subjects"]) & wd.TEST_SUBJECTS:
        raise RuntimeError("TEST subject in loaded list")

    pos_maps = {
        s: wd._record_positions(res) for s, res in subject_results.items()
    }
    prepared: dict[str, dict[str, Any]] = {}
    arm_stats: dict[str, Any] = {}
    for role in ("fit", "donor", "val"):
        pool: list[dict[str, Any]] = []
        for stem in sorted(ARM_SETS[role], key=uio.subject_sort_key):
            for r in subject_results[stem]["records"]:
                rr = dict(r)
                rr["arm"] = role
                pool.append(rr)
        chosen = uio.sample_cap(pool, CAPS[role], CAP_SEED_BASE[role])
        for ci, r in enumerate(chosen):
            r["case_index"] = ci
        X, y = wd._assemble_arm(subject_results, pos_maps, chosen, T_LEN)
        prepared[role] = {"X": X, "y": y, "records": chosen}
        arm_stats[role] = {
            "n_records": int(len(chosen)),
            "n_class0_standing": int(np.sum(y == 0)),
            "n_class1_walking": int(np.sum(y == 1)),
            "pool_windows_class0": int(
                sum(1 for r in pool if int(r["y"]) == 0)
            ),
            "pool_windows_class1": int(
                sum(1 for r in pool if int(r["y"]) == 1)
            ),
            "cap_per_class": int(CAPS[role]),
            "cap_seed_base": int(CAP_SEED_BASE[role]),
            "subjects": sorted(
                {str(r["subject"]) for r in chosen},
                key=uio.subject_sort_key,
            ),
            "pool_windows": int(len(pool)),
        }
        print(
            f"[arm {role}] n={len(chosen)} y0={arm_stats[role]['n_class0_standing']} "
            f"y1={arm_stats[role]['n_class1_walking']} "
            f"pool={arm_stats[role]['pool_windows']}",
            flush=True,
        )
    prepared["arm_stats"] = arm_stats

    for name in names:
        agg = run_variant(name, VARIANTS[name], prepared, args.workers)
        agg["data"] = _json_safe(subj_info)
        agg["load_window_seconds"] = round(load_seconds, 3)
        results["variants"][name] = agg
        (out_dir / "results.json").write_text(
            json.dumps(_json_safe(results), indent=2), encoding="utf-8"
        )

    results["total_elapsed_seconds"] = round(time.time() - t_all, 3)
    (out_dir / "results.json").write_text(
        json.dumps(_json_safe(results), indent=2), encoding="utf-8"
    )
    print(
        f"[done] total={time.time() - t_all:.2f}s -> "
        f"{out_dir / 'results.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
