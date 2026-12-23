"""Optional quick ExtraTrees check on richer window features (fold 9, EXPLORATORY).

Same frozen fit/donor/val arms. No cards. Writes only into
artifacts/ptbxl_mlp_diag_2026_12_26/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXT = ROOT / "artifacts" / "external_ptbxl_2026_12_26"
CACHE = Path("/tmp/opencode/ptbxl")

sys.path.insert(0, str(EXT))
sys.path.insert(0, str(ROOT))

import ptbxl_io as pio  # noqa: E402
from run_preflight import load_prepared_arrays  # noqa: E402
from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.models import _anfis_features  # noqa: E402

SEED = 20261219


def feats(kind: str, X: np.ndarray) -> np.ndarray:
    if kind == "current12":
        return time_series_window_features(X, n_fft_bands=4)
    if kind == "fft16":
        return time_series_window_features(X, n_fft_bands=16)
    if kind == "fft32":
        return time_series_window_features(X, n_fft_bands=32)
    if kind == "anfis":
        return _anfis_features(X)
    if kind == "current12_plus_anfis":
        return np.concatenate(
            [time_series_window_features(X, n_fft_bands=4), _anfis_features(X)],
            axis=1,
        )
    raise ValueError(kind)


def main() -> None:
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

    out = {
        "status": "EXPLORATORY fold-9 diagnostic; fold 10 untouched",
        "classifier": (
            "ExtraTreesClassifier(n_estimators=300, max_features='sqrt', "
            "min_samples_leaf=1, random_state=20261219)"
        ),
        "variants": {},
    }
    for kind in ("current12", "fft16", "fft32", "anfis", "current12_plus_anfis"):
        t0 = time.time()
        Xf = feats(kind, fit_X)
        Xd = feats(kind, donor_X)
        Xv = feats(kind, val_X)
        clf = ExtraTreesClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=1,
            random_state=SEED, n_jobs=-1,
        ).fit(Xf, fit_y)
        vp = np.argmax(clf.predict_proba(Xv), axis=1)
        dp = np.argmax(clf.predict_proba(Xd), axis=1)
        val_acc = float(np.mean(vp == val_y))
        donor_acc = float(np.mean(dp == donor_y))
        per_class = {
            str(c): float(np.mean(vp[val_y == c] == c)) for c in (0, 1)
        }
        out["variants"][kind] = {
            "n_features": int(Xf.shape[1]),
            "val_accuracy": val_acc,
            "val_per_class_accuracy": per_class,
            "donor_accuracy": donor_acc,
            "seconds": round(time.time() - t0, 2),
        }
        print(f"[rich_et] {kind}: d={Xf.shape[1]} val_acc={val_acc:.4f} "
              f"donor_acc={donor_acc:.4f} {time.time()-t0:.1f}s", flush=True)
    (HERE / "report_rich_et.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
