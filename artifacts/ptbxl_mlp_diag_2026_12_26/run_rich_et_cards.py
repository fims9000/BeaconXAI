"""Exploratory fold-9 config-A cards for the best richer-feature ExtraTrees.

Secondary/optional check (the primary mlp_flat adapter failed at 0.555 and had
cards skipped). Variant `current12_plus_anfis` had the highest fold-9 val
accuracy (0.765) among the quick richer-feature ET checks. Standard
BeaconExplainer config A on all 200 fold-9 val cases. Writes only into
artifacts/ptbxl_mlp_diag_2026_12_26/.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from run_preflight import load_prepared_arrays  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.models import _anfis_features  # noqa: E402
import run_mlp_diag as mdiag  # noqa: E402

SEED = 20261219
KIND = "current12_plus_anfis"


class RichFeatureExtraTrees:
    def __init__(self, n_estimators: int = 300, seed: int = SEED,
                 kind: str = KIND, n_jobs: int = -1):
        self.kind = kind
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=n_jobs,
        )

    def _features(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        a = time_series_window_features(arr, n_fft_bands=4)
        b = _anfis_features(arr)
        return np.concatenate([a, b], axis=1)

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "RichFeatureExtraTrees":
        self.clf.fit(self._features(windows), y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.clf.predict_proba(self._features(windows)), dtype=np.float64
        )

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def main() -> None:
    warnings.filterwarnings("ignore")
    t_start = time.time()
    frozen_arms = json.loads((EXT / "frozen_arms.json").read_text())
    manifest = json.loads((EXT / "download_manifest.json").read_text())
    allowed = {int(x["ecg_id"]) for a in ("fit", "donor", "val")
               for x in frozen_arms["arms"][a]}
    for arm in ("fit", "donor", "val"):
        for r in frozen_arms["arms"][arm]:
            pio.guard_signal_request(r, allowed)
    prepared = load_prepared_arrays(CACHE, frozen_arms, manifest)
    fit_X, fit_y = prepared["fit"]["X"], prepared["fit"]["y"]
    donor_X, donor_y = prepared["donor"]["X"], prepared["donor"]["y"]
    val_X, val_y = prepared["val"]["X"], prepared["val"]["y"]
    val_recs = prepared["val"]["records"]
    for pos, r in enumerate(val_recs):
        if int(r["case_index"]) != pos or int(r["strat_fold"]) != 9:
            raise pio.Fold10GuardError("val alignment/fold guard failed")

    t0 = time.time()
    model = RichFeatureExtraTrees(300, SEED, KIND, n_jobs=-1).fit(fit_X, fit_y)
    fit_s = time.time() - t0
    vp = model.predict_proba(val_X)
    val_pred = np.argmax(vp, axis=1)
    val_acc = float(np.mean(val_pred == val_y))
    per_class = {str(c): float(np.mean(val_pred[val_y == c] == c)) for c in (0, 1)}
    dp = model.predict_proba(donor_X)
    donor_pred = np.argmax(dp, axis=1)
    donor_acc = float(np.mean(donor_pred == donor_y))
    print(f"[rich_et_cards] fit={fit_s:.1f}s val_acc={val_acc:.4f} "
          f"donor_acc={donor_acc:.4f}", flush=True)
    model.clf.n_jobs = 1

    mdiag._STATE.clear()
    mdiag._STATE.update({
        "model": model,
        "donor_X": donor_X,
        "donor_y": donor_y,
        "val_X": val_X,
        "recs": val_recs,
    })
    n_cases = len(val_recs)
    results_by_index: dict[int, dict] = {}
    t0 = time.time()
    ctx = mp.get_context("fork")
    with cf.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        futs = {pool.submit(mdiag._run_case, i): i for i in range(n_cases)}
        done = 0
        for fut in cf.as_completed(futs, timeout=None):
            res = fut.result()
            results_by_index[res["case_index"]] = res
            done += 1
            if done % 10 == 0 or done == n_cases:
                print(f"[rich_et_cards] {done}/{n_cases} "
                      f"elapsed={time.time()-t0:.1f}s", flush=True)
    wall = round(time.time() - t0, 2)
    results = [results_by_index[i] for i in sorted(results_by_index)]
    metrics = mdiag._summarize(results, n_cases)
    report: dict[str, Any] = {
        "status": (
            "EXPLORATORY fold-9 diagnostic (secondary richer-feature ET; "
            "variant chosen by fold-9 val accuracy); NOT confirmatory; "
            "fold 10 untouched (folds 1-9 only)"
        ),
        "generated_at_unix": time.time(),
        "model": {
            "name": f"extra_trees_{KIND}",
            "definition": (
                "ExtraTreesClassifier(n_estimators=300, max_features='sqrt', "
                "min_samples_leaf=1, random_state=20261219) on "
                "time_series_window_features(n_fft_bands=4) + _anfis_features"
            ),
            "kind": KIND,
            "val_accuracy": val_acc,
            "val_per_class_accuracy": per_class,
            "val_confusion_rows_true_cols_pred": [
                [int(np.sum((val_y == a) & (val_pred == b))) for b in (0, 1)]
                for a in (0, 1)
            ],
            "donor_accuracy": donor_acc,
            "fit_seconds": round(fit_s, 2),
        },
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v)
               for k, v in mdiag.CONFIG_A.items()},
            "seed": f"{mdiag.CASE_SEED}+ci",
            "explainer": "beaconxai.explainer.BeaconExplainer",
            "target": "1-pred",
        },
        "metrics": metrics,
        "wall_seconds": wall,
        "total_seconds": round(time.time() - t_start, 2),
        "fold10_read": False,
    }
    (HERE / "report_rich_et_cards.json").write_text(
        json.dumps(mdiag._json_safe(report), indent=2), encoding="utf-8"
    )
    with gzip.open(HERE / "cases_rich_et_cards.json.gz", "wt",
                   encoding="utf-8") as fh:
        json.dump(mdiag._json_safe({
            "note": "EXPLORATORY fold-9 only; fold 10 untouched",
            "config": "standard_ranked_cal",
            "model": f"extra_trees_{KIND}",
            "cases": results,
        }), fh)
    summary = {
        "model": f"extra_trees_{KIND}",
        "val_accuracy": val_acc,
        "donor_accuracy": donor_acc,
        "issued": metrics["issued_count"],
        "issued_frac": metrics["issued_fraction"],
        "L3plus": metrics["L3plus_count"],
        "L3plus_rate": metrics["L3plus_rate"],
        "L4plus": metrics["L4plus_count"],
        "L5plus": metrics["L5plus_count"],
        "transport_issued": metrics["transport_among_issued_rate"],
        "specificity_issued": metrics["specificity_among_issued_rate"],
        "accuracy": metrics["accuracy"],
        "failure_reasons": metrics["failure_reason_counts"],
        "wall_s": wall,
    }
    print(json.dumps(mdiag._json_safe(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
