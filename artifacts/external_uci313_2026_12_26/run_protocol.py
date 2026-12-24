#!/usr/bin/env python3
"""TRAIN-only preflight for UCI 313 sEMG DB1 pooled-transport v2 protocol.

Implements artifacts/external_uci313_protocol_2026_12_26/PROTOCOL_DRAFT.md
preflight (steps 1-9 in the coordinator brief).

HARD RULE: TEST subject `male_1.mat` is never opened/parsed before the
protocol lock + human sign-off + one-shot burn. This runner only imports the
loader; any attempt to read a TEST or Database 2 member raises
TestSubjectGuardError. There is NO test mode in this file.

Writes only inside artifacts/external_uci313_2026_12_26/ and cache
/tmp/opencode/uci313/. No aeon, no frozen/.research edits, no commit.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from beaconxai.concept_adapters import time_series_window_features  # noqa: E402
from beaconxai.explainer import BeaconConfig  # noqa: E402
from pool_transport_wrapper import (  # noqa: E402
    GATE_VERSION,
    PooledTransportExplainer,
)

ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/313/"
    "semg+for+basic+hand+movements.zip"
)
EXPECTED_ZIP_SHA256 = (
    "b45bcb1a9c7e7300ce6937579726437432b37f582ed8081cd5b6a82bc6db3ff1"
)
CACHE = Path("/tmp/opencode/uci313")
ZIP_PATH = CACHE / "uci313.zip"
METADATA_URL = "https://archive.ics.uci.edu/api/dataset?id=313"
EXPECTED_DOI = "10.24432/C5TK53"

SPLIT_SALT = "2026122701"
EXPECTED_SPLIT = {
    "fit": ["male_2.mat", "female_1.mat"],
    "donor": ["female_3.mat"],
    "val": ["female_2.mat"],
    "test": ["male_1.mat"],
}
TEST_MEMBERS = {"Database 1/male_1.mat"}
DB1_DIR = "Database 1/"
GRIPS = (("tip", 0, "tip_ch1"), ("hook", 1, "hook_ch1"))
T = 80
FS_RAW = 500
DOWN = 5
N_WINDOWS = 7
SHAPE_RAW = (30, 3000)

CAPS = {"fit": 300, "donor": 150, "val": 60, "test": 30}
SEEDS = {
    "fit": 2026122702,
    "donor": 2026122703,
    "val": 2026122704,
    "test": 2026122705,
}
CASE_SEED_BASE = 2026122706
PERM_SEED = 2026122708
RANDOM_POLICY_SEED = 2026122707
BOOTSTRAP_SEED = 2026122710
MODEL_SEED = 20261219

# Frozen standard T=80 card config (protocol F4).
CONFIG_KW = dict(
    lengths=(4, 5, 6, 7, 9, 12, 13, 16, 18, 20, 24),
    budget=25,
    n_random=100,
    specificity_threshold=0.10,
    taper=2,
    noise_std_fraction=0.10,
    noise_repeats=5,
    delay_fraction=0.10,
    max_changed_fraction=0.35,
    max_intervals=1,
    beam_width=15,
    min_mask_fraction=0.0,
    selector="ranked_cal",
    candidate_selection="length_balanced",
)

# Coordinator-requested no-burn gate thresholds (brief) and protocol-draft
# thresholds (PROTOCOL_DRAFT.md §4). Both are reported; the draft thresholds
# are the stricter ones for G3/G4.
GATE_BRIEF = {"G1_acc": 0.75, "G2_l3": 0.35, "G3_transport": 0.50,
              "G4_spec": 0.85, "G5_issued_frac": 0.50, "G5_issued_min": 20}
GATE_PROTOCOL = {"G1_acc": 0.75, "G2_l3": 0.35, "G3_transport": 0.65,
                 "G4_spec": 0.80, "G5_issued_frac": 0.50, "G5_issued_min": 20}


class TestSubjectGuardError(RuntimeError):
    """Raised on any attempted pre-lock access to TEST / DB2 members."""


class PreflightStop(RuntimeError):
    """Blocking preflight check failure (STOP, TEST unread, no re-split)."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Download / central-directory listing / guarded loader
# --------------------------------------------------------------------------
def ensure_zip(cache: Path = CACHE) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    zp = cache / "uci313.zip"
    if not zp.exists() or zp.stat().st_size == 0:
        with urllib.request.urlopen(ZIP_URL, timeout=120) as resp:
            data = resp.read()
        if not data:
            raise PreflightStop("empty zip download")
        tmp = zp.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(zp)
    return zp


def verify_zip_sha(zip_path: Path, expected: str = EXPECTED_ZIP_SHA256) -> str:
    sha = _sha256_file(zip_path)
    if sha != expected:
        raise PreflightStop(
            f"zip SHA mismatch: {sha} != expected {expected} "
            "(no silent URL switch; record blocker)"
        )
    return sha


def list_zip_member_names(zip_path: Path) -> list[str]:
    """Central-directory names only; no member content is read."""
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(zf.namelist())


def guard_member(name: str, allowed: set[str]) -> None:
    if name in TEST_MEMBERS or name.startswith("Database 2/"):
        raise TestSubjectGuardError(
            f"pre-lock access to TEST/DB2 member forbidden: {name}"
        )
    if name not in allowed:
        raise TestSubjectGuardError(f"member not in allowed arms: {name}")


def read_member_bytes(zip_path: Path, name: str, allowed: set[str]) -> bytes:
    """Read one allowed fit/donor/val member; guard before any read."""
    guard_member(name, allowed)
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(name)


def load_arm_member(zip_path: Path, name: str, allowed: set[str]) -> dict:
    data = read_member_bytes(zip_path, name, allowed)
    return loadmat(io.BytesIO(data))


def _db1_basename(name: str) -> str:
    return name.split("/")[-1]


def hash_split(db1_basenames: list[str]) -> dict[str, list[str]]:
    """Fixed label-blind hash split on the actual DB1 basenames."""
    scored = []
    for nm in sorted(db1_basenames):
        h = int(
            hashlib.sha256(f"{SPLIT_SALT}:{nm}".encode()).hexdigest()[:8],
            16,
        ) % 100
        scored.append((h, nm))
    scored.sort(key=lambda t: (t[0], t[1]))
    if len(scored) != 5:
        raise PreflightStop(f"expected 5 DB1 files, got {len(scored)}")
    split = {
        "fit": [scored[0][1], scored[1][1]],
        "donor": [scored[2][1]],
        "val": [scored[3][1]],
        "test": [scored[4][1]],
    }
    return split, {nm: h for h, nm in scored}


def verify_split(split: dict[str, list[str]]) -> None:
    for arm in ("fit", "donor", "val", "test"):
        if sorted(split[arm]) != sorted(EXPECTED_SPLIT[arm]):
            raise PreflightStop(
                f"hash split differs from protocol table in arm {arm}: "
                f"{split[arm]} vs {EXPECTED_SPLIT[arm]}"
            )
    arms = [set(split[a]) for a in ("fit", "donor", "val", "test")]
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            if arms[i] & arms[j]:
                raise PreflightStop("split arms not subject-disjoint")


# --------------------------------------------------------------------------
# Window construction
# --------------------------------------------------------------------------
def downsample_trial(x: np.ndarray) -> np.ndarray:
    return np.asarray(resample_poly(x, up=1, down=DOWN), dtype=np.float64)


def transform_matrix(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape == SHAPE_RAW:
        return arr
    if arr.shape == (SHAPE_RAW[1], SHAPE_RAW[0]):
        return arr.T
    raise PreflightStop(f"unexpected matrix shape {arr.shape}")
    return arr


def zscore_window(u: np.ndarray) -> np.ndarray:
    mean = float(np.mean(u))
    std = float(np.std(u))  # population std
    return (u - mean) / max(std, 1e-8)


def subject_windows(mat: dict, basename: str) -> tuple[list[dict], dict]:
    """Build all non-overlapping T=80 windows from Tip/Hook ch1 matrices."""
    rows: list[dict] = []
    exclusions = {"nonfinite": 0, "flatline": 0}
    for grip, gidx, key in GRIPS:
        if key not in mat:
            raise PreflightStop(f"{basename}: missing matrix key {key}")
        arr = transform_matrix(mat[key])
        if not np.isfinite(arr).all():
            raise PreflightStop(f"{basename}/{key}: non-finite raw matrix")
        for trial in range(arr.shape[0]):
            ds = downsample_trial(arr[trial])
            if ds.shape != (600,):
                raise PreflightStop(
                    f"{basename}/{key}/trial{trial}: downsample shape "
                    f"{ds.shape} != (600,)"
                )
            for w in range(N_WINDOWS):
                u = ds[T * w:T * w + T]
                if u.shape != (T,):
                    raise PreflightStop("bad window shape")
                if not np.isfinite(u).all():
                    exclusions["nonfinite"] += 1
                    continue
                if float(np.std(u)) <= 1e-12:
                    exclusions["flatline"] += 1
                    continue
                z = zscore_window(u)
                rows.append({
                    "subject": basename,
                    "grip": grip,
                    "grip_index": gidx,
                    "trial_index": int(trial),
                    "window_index": int(w),
                    "y": int(gidx),
                    "x": z,
                })
    return rows, exclusions


def sample_arm(rows: list[dict], arm: str):
    """Per-class sorted sampling without replacement, then reorder by key."""
    cap = CAPS[arm]
    seed = SEEDS[arm]
    selected: list[dict] = []
    per_class_counts = {}
    for cls in (0, 1):
        cand = [r for r in rows if r["y"] == cls]
        cand.sort(key=lambda r: (
            r["subject"], r["grip"], r["trial_index"], r["window_index"]
        ))
        k = min(cap, len(cand))
        per_class_counts[cls] = {"available": len(cand), "sampled": k}
        if len(cand) == 0:
            continue
        rng = np.random.default_rng(seed + cls)
        idx = rng.choice(len(cand), size=k, replace=False)
        chosen = [cand[int(i)] for i in idx]
        chosen.sort(key=lambda r: (
            r["subject"], r["grip"], r["trial_index"], r["window_index"]
        ))
        selected.extend(chosen)
    for ci, r in enumerate(selected):
        r["case_index"] = ci
    X = np.stack([r["x"] for r in selected]).astype(np.float64)[:, :, None]
    y = np.asarray([r["y"] for r in selected], dtype=int)
    meta = [{k: v for k, v in r.items() if k != "x"} for r in selected]
    return meta, X, y, per_class_counts


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class FeatureExtraTrees:
    """extra_trees_current12: ET(300, seed=20261219) on 12 window features."""

    def __init__(self, n_estimators: int = 300, seed: int = MODEL_SEED):
        self.clf = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=-1,
        )
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, windows: np.ndarray, y: np.ndarray) -> "FeatureExtraTrees":
        X = time_series_window_features(windows, n_fft_bands=4)
        if X.shape[1] != 12:
            raise RuntimeError(f"expected 12 features, got {X.shape[1]}")
        self.clf.fit(X, y)
        self.classes_ = np.asarray(self.clf.classes_, dtype=int)
        return self

    def predict_proba(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None]
        X = time_series_window_features(arr, n_fft_bands=4)
        return np.asarray(self.clf.predict_proba(X), dtype=np.float64)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(windows), axis=1)]


def make_logreg_flat():
    return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")


# --------------------------------------------------------------------------
# Policy scoring (FIXED, gate-blind margin, unissued=-inf)
# --------------------------------------------------------------------------
def policy_scores(cards: list[dict]) -> list[float]:
    scores = []
    for c in cards:
        scores.append(float(c["margin_top1_top2_before"])
                      if c["issued"] else -math.inf)
    return scores


def select_top_k(cards: list[dict], k: int) -> list[int]:
    """Rank by pre-registered score desc, ties by case_index asc."""
    scores = policy_scores(cards)
    order = sorted(
        range(len(cards)),
        key=lambda i: (-scores[i], int(cards[i]["case_index"])),
    )
    return order[:k]


def evaluate_policy(cards: list[dict], k: int | None = None) -> dict[str, Any]:
    n = len(cards)
    if k is None:
        k = int(math.ceil(0.25 * n))
    sel = select_top_k(cards, k)
    n_issued_sel = sum(1 for i in sel if cards[i]["issued"])
    n_l3_sel = sum(1 for i in sel if cards[i]["L3plus_pool"])
    coverage = n_issued_sel / n if n else 0.0
    precision = n_l3_sel / k if k else 0.0
    return {
        "k": int(k),
        "selected_indices": [int(cards[i]["case_index"]) for i in sel],
        "n_selected_issued": int(n_issued_sel),
        "n_selected_L3plus_pool": int(n_l3_sel),
        "coverage": float(coverage),
        "precision": float(precision),
        "criterion2_pass": bool(coverage >= 0.25 and precision >= 0.80),
    }


def random_topk_control(cards: list[dict], k: int, n_draws: int = 10000,
                        seed: int = RANDOM_POLICY_SEED) -> dict[str, Any]:
    n = len(cards)
    l3 = np.asarray([1 if c["L3plus_pool"] else 0 for c in cards], dtype=int)
    rng = np.random.default_rng(seed)
    prec = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        sel = rng.choice(n, size=k, replace=False)
        prec[i] = l3[sel].mean() if k else 0.0
    return {
        "n_draws": n_draws,
        "mean_precision": float(prec.mean()),
        "p95_precision": float(np.quantile(prec, 0.95)),
        "max_precision": float(prec.max()),
    }


# --------------------------------------------------------------------------
# Cards on val
# --------------------------------------------------------------------------
def run_cards(model, donor_X, donor_y, donor_records, cases_X, cases_meta):
    donor_probs = model.predict_proba(donor_X)
    donor_pred = np.argmax(donor_probs, axis=1)
    results: list[dict[str, Any]] = []
    t0 = time.time()
    for ci, rec in enumerate(cases_meta):
        x = cases_X[ci]
        probs = model.predict_proba(x[None])[0]
        pred = int(np.argmax(probs))
        target = 1 - pred
        ps = np.sort(np.asarray(probs, dtype=float))[::-1]
        margin = float(ps[0] - (ps[1] if len(ps) > 1 else 0.0))
        cfg = BeaconConfig(**CONFIG_KW, seed=int(CASE_SEED_BASE + ci))
        ex = PooledTransportExplainer(
            model, donor_X, donor_y,
            donor_records=donor_records, config=cfg,
        )
        card = ex.explain(x, target=target, source_id=ci)
        cd = card.to_dict()
        gates = cd.get("gates") or {}
        sel_iv = [list(map(int, iv)) for iv in (cd.get("intervals") or [])]
        cand = next(
            (c for c in (cd.get("candidates") or [])
             if [list(map(int, iv)) for iv in (c.get("intervals") or [])]
             == sel_iv),
            None,
        )
        issued = bool(cd.get("issued"))
        if issued and cand is None:
            raise RuntimeError(
                f"case {ci}: issued card without selected candidate"
            )
        cand = cand or {}
        tp = bool(cand.get("transport_pass", False))
        spec = bool(gates.get("specificity_calibrated", False))
        l3 = bool(issued and tp and spec)
        l4 = bool(issued and cand.get("strong_except_delay", False))
        l5 = bool(issued and cand.get("strong_with_delay", False))
        pooled_recs = cand.get("pooled_heldout_donor_records") or []
        results.append({
            "case_index": int(ci),
            "subject": rec["subject"],
            "grip": rec["grip"],
            "trial_index": int(rec["trial_index"]),
            "trial_id": f"{rec['subject']}:{rec['grip']}:{rec['trial_index']}",
            "window_index": int(rec["window_index"]),
            "y": int(rec["y"]),
            "pred": pred,
            "target": target,
            "issued": issued,
            "L3plus_pool": l3,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "minimal": bool(cand.get("minimal", False)),
            "seam_pass": bool(cand.get("seam_pass", False)),
            "noise_stable": bool(cand.get("noise_stable", False)),
            "delay_pass_unchanged": bool(gates.get("delay_pass_unchanged", False)),
            "flip_count": cand.get("pooled_transport_flip_count"),
            "flip_rate": cand.get("pooled_transport_flip_rate"),
            "pooled_m": cand.get("pooled_transport_m"),
            "pooled_k": cand.get("pooled_transport_k"),
            "pooled_records": pooled_recs,
            "n_distinct_pooled_records": int(len(set(pooled_recs))),
            "interval_len": int(sum(int(b) - int(a) for a, b in sel_iv)),
            "intervals": sel_iv,
            "margin_top1_top2_before": margin,
            "probabilities_before": [float(v) for v in probs],
            "failure_reason": str(cd.get("failure_reason")),
            "verification_level": int(cd.get("verification_level", 0)),
            "gates": gates,
        })
    return results, round(time.time() - t0, 2), donor_pred, donor_probs


# --------------------------------------------------------------------------
# Preflight main
# --------------------------------------------------------------------------
def train_preflight() -> dict[str, Any]:
    t_start = time.time()
    zip_path = ensure_zip()
    zip_sha = verify_zip_sha(zip_path)
    names = list_zip_member_names(zip_path)
    db1_members = [n for n in names if n.startswith(DB1_DIR) and n.endswith(".mat")]
    db1_basenames = sorted(_db1_basename(n) for n in db1_members)
    if len(db1_basenames) != 5:
        raise PreflightStop(f"expected 5 DB1 .mat members, got {db1_basenames}")
    if any(_db1_basename(n) != "male_1.mat" for n in TEST_MEMBERS):
        raise PreflightStop("TEST_MEMBERS constant mismatch")
    if "Database 1/male_1.mat" not in names:
        raise PreflightStop("expected TEST member male_1.mat not present")
    split, split_hashes = hash_split(db1_basenames)
    verify_split(split)

    allowed_names = {
        f"{DB1_DIR}{nm}"
        for arm in ("fit", "donor", "val")
        for nm in split[arm]
    }
    # Defensive: TEST must not be inside allowed set.
    if allowed_names & TEST_MEMBERS:
        raise PreflightStop("TEST member in allowed preflight set")

    arms: dict[str, Any] = {}
    exclusions_total: dict[str, Any] = {}
    loaded_member_sha: dict[str, str] = {}
    for arm in ("fit", "donor", "val"):
        rows_all: list[dict] = []
        exclusions_total[arm] = {}
        for nm in split[arm]:
            member = f"{DB1_DIR}{nm}"
            raw_bytes = read_member_bytes(zip_path, member, allowed_names)
            loaded_member_sha[nm] = hashlib.sha256(raw_bytes).hexdigest()
            mat = loadmat(io.BytesIO(raw_bytes))
            rows, excl = subject_windows(mat, nm)
            rows_all.extend(rows)
            exclusions_total[arm][nm] = {
                "exclusions": excl,
                "n_windows": len(rows),
            }
        meta, X, y, per_class = sample_arm(rows_all, arm)
        if X.shape[1:] != (T, 1):
            raise PreflightStop(f"{arm}: bad X shape {X.shape}")
        for cls in (0, 1):
            if per_class[cls]["available"] < 5:
                raise PreflightStop(
                    f"{arm}: class {cls} available < 5 "
                    f"({per_class[cls]['available']})"
                )
            if per_class[cls]["sampled"] < 5:
                raise PreflightStop(f"{arm}: class {cls} sampled < 5")
        arms[arm] = {
            "meta": meta, "X": X, "y": y,
            "per_class": per_class,
            "subjects": sorted(split[arm]),
        }

    # Subject disjointness of sampled rows.
    subjects = {arm: set(m["subject"] for m in arms[arm]["meta"])
                for arm in ("fit", "donor", "val")}
    for a, b in (("fit", "donor"), ("fit", "val"), ("donor", "val")):
        if subjects[a] & subjects[b]:
            raise PreflightStop(f"sampled subject overlap {a}/{b}")

    fit_X, fit_y = arms["fit"]["X"], arms["fit"]["y"]
    donor_X, donor_y = arms["donor"]["X"], arms["donor"]["y"]
    donor_meta = arms["donor"]["meta"]
    donor_records = np.asarray(
        [int(m["grip_index"]) * 30 + int(m["trial_index"]) for m in donor_meta],
        dtype=int,
    )
    val_X, val_y = arms["val"]["X"], arms["val"]["y"]
    val_meta = arms["val"]["meta"]

    # Model fit on fit arm only.
    model = FeatureExtraTrees(n_estimators=300, seed=20261219)
    model.fit(fit_X, fit_y)
    val_probs = model.predict_proba(val_X)
    val_pred = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_pred == val_y))

    # logreg_flat descriptive val baseline.
    lr = make_logreg_flat()
    lr.fit(fit_X.reshape(len(fit_X), -1), fit_y)
    lr_val_acc = float(np.mean(
        lr.predict(val_X.reshape(len(val_X), -1)) == val_y
    ))

    # label-permutation leakage control.
    rng_perm = np.random.default_rng(PERM_SEED)
    perm_y = rng_perm.permutation(fit_y)
    perm_model = FeatureExtraTrees(n_estimators=300, seed=20261219)
    perm_model.fit(fit_X, perm_y)
    perm_val_acc = float(np.mean(
        perm_model.predict(val_X) == val_y
    ))

    # Donor bank diagnostics (val-only reporting; donor never fit).
    donor_probs = model.predict_proba(donor_X)
    donor_pred = np.argmax(donor_probs, axis=1)
    donor_bank_acc = float(np.mean(donor_pred == donor_y))
    donor_pool_check = {}
    for cls in (0, 1):
        ids = np.flatnonzero(donor_y == cls)
        correct = ids[donor_pred[ids] == cls]
        recs = donor_records[correct]
        donor_pool_check[int(cls)] = {
            "n_class": int(len(ids)),
            "n_correct": int(len(correct)),
            "n_distinct_trials_correct": int(len(set(recs.tolist()))),
        }
        if len(correct) < 4 or len(set(recs.tolist())) < 2:
            raise PreflightStop(
                f"donor pool insufficient for class {cls}: "
                f"{donor_pool_check[int(cls)]} (protocol stop; m=4/k=2 "
                "downgrade was not authorized silently)"
            )

    # Cards on val.
    cards, card_seconds, _, _ = run_cards(
        model, donor_X, donor_y, donor_records, val_X, val_meta
    )

    n = len(cards)
    issued = sum(1 for c in cards if c["issued"])
    l3 = sum(1 for c in cards if c["L3plus_pool"])
    l4 = sum(1 for c in cards if c["L4plus_pool"])
    l5 = sum(1 for c in cards if c["L5plus_pool"])
    tp = sum(1 for c in cards if c["transport_pass"])
    spec = sum(1 for c in cards if c["specificity_calibrated"])
    transport_issued = (
        sum(1 for c in cards if c["issued"] and c["transport_pass"]) / issued
        if issued else 0.0
    )
    spec_issued = (
        sum(1 for c in cards if c["issued"] and c["specificity_calibrated"])
        / issued if issued else 0.0
    )
    issued_frac = issued / n if n else 0.0
    l3_rate = l3 / n if n else 0.0

    policy_val = evaluate_policy(cards)
    random_ctrl = random_topk_control(cards, policy_val["k"])

    # Failure reason counts.
    fail_counts: dict[str, int] = {}
    for c in cards:
        fr = c["failure_reason"]
        fail_counts[fr] = fail_counts.get(fr, 0) + 1

    # Donor-bank trial spread risk check (issued cards only).
    issued_cards = [c for c in cards if c["issued"]]
    distinct_pooled = [c["n_distinct_pooled_records"] for c in issued_cards]
    le2_pooled = sum(1 for d in distinct_pooled if d <= 2)
    pooled_m_vals = sorted(set(int(c["pooled_m"]) for c in issued_cards
                               if c["pooled_m"] is not None))
    per_class = {}
    for g in ("tip", "hook"):
        gc = [c for c in cards if c["grip"] == g]
        per_class[g] = {
            "n": len(gc),
            "acc": float(np.mean([c["pred"] == c["y"] for c in gc])) if gc else None,
            "issued": sum(1 for c in gc if c["issued"]),
            "L3plus_pool": sum(1 for c in gc if c["L3plus_pool"]),
            "transport_pass": sum(1 for c in gc if c["transport_pass"]),
            "specificity_calibrated": sum(1 for c in gc if c["specificity_calibrated"]),
        }
    n_pred_hook = sum(1 for c in cards if c["pred"] == 1)

    g1 = val_acc >= GATE_BRIEF["G1_acc"]
    g2 = l3_rate >= GATE_BRIEF["G2_l3"]
    g3_brief = transport_issued >= GATE_BRIEF["G3_transport"]
    g4_brief = spec_issued >= GATE_BRIEF["G4_spec"]
    g5 = issued >= GATE_BRIEF["G5_issued_min"] and \
        issued_frac >= GATE_BRIEF["G5_issued_frac"]
    gate_brief_pass = bool(g1 and g2 and g3_brief and g4_brief and g5)
    g3_proto = transport_issued >= GATE_PROTOCOL["G3_transport"]
    g4_proto = spec_issued >= GATE_PROTOCOL["G4_spec"]
    gate_proto_pass = bool(g1 and g2 and g3_proto and g4_proto and g5)

    report = {
        "status": (
            "TRAIN_PREFLIGHT_GATE_PASS_BRIEF_AND_PROTOCOL"
            if gate_brief_pass and gate_proto_pass else
            "TRAIN_PREFLIGHT_GATE_PASS_BRIEF_ONLY"
            if gate_brief_pass else "TRAIN_PREFLIGHT_GATE_FAIL"
        ),
        "protocol_draft": "artifacts/external_uci313_protocol_2026_12_26/PROTOCOL_DRAFT.md",
        "test_subject_read": False,
        "test_subject_member": "Database 1/male_1.mat",
        "dataset": {
            "uci_id": 313, "doi": EXPECTED_DOI,
            "zip_url": ZIP_URL, "zip_sha256": zip_sha,
            "zip_bytes": ZIP_PATH.stat().st_size,
            "zip_members_listed": names,
            "db1_basenames": db1_basenames,
            "loaded_member_sha256": loaded_member_sha,
            "license": "CC BY 4.0 (UCI dataset page checked 2026-12-24)",
        },
        "split": split,
        "split_hashes": split_hashes,
        "arms": {
            arm: {
                "subjects": arms[arm]["subjects"],
                "n": int(len(arms[arm]["y"])),
                "per_class": arms[arm]["per_class"],
                "exclusions": exclusions_total[arm],
            }
            for arm in ("fit", "donor", "val")
        },
        "config": {
            "T": T, "C": 1, "fs_raw": FS_RAW, "downsample": DOWN,
            "fs": FS_RAW // DOWN, "windows_per_trial": N_WINDOWS,
            "grips": {"0": "Tip (tip_ch1)", "1": "Hook (hook_ch1)"},
            "zscore": "per-window mean0/pop-std, std floor 1e-8",
            "caps": CAPS, "seeds": SEEDS,
            "case_seed_base": CASE_SEED_BASE,
            "perm_seed": PERM_SEED,
            "random_policy_seed": RANDOM_POLICY_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "model": "FeatureExtraTrees(n_estimators=300, seed=20261219) "
                     "on time_series_window_features(x, n_fft_bands=4)",
            "logreg_flat": "StandardScaler+LogisticRegression(C=1.0) on "
                           "flattened 80-dim window",
            "BeaconConfig": {k: list(v) if isinstance(v, tuple) else v
                             for k, v in CONFIG_KW.items()},
            "gate_wrapper": {
                "gate_version": GATE_VERSION, "m": 8, "k": 4,
                "wrapper_sha256": _sha256_file(
                    HERE / "pool_transport_wrapper.py"),
            },
            "policy": "fixed margin_top1_top2_before if issued else -inf; "
                      "descending; ties case_index asc; K=ceil(0.25n)",
        },
        "model_val": {
            "val_acc": val_acc,
            "logreg_flat_val_acc": lr_val_acc,
            "label_permutation_val_acc": perm_val_acc,
            "donor_bank_acc": donor_bank_acc,
            "donor_pool_check": donor_pool_check,
            "donor_records_distinct": int(len(set(donor_records.tolist()))),
            "donor_records_total": int(len(donor_records)),
        },
        "val_cards": {
            "n": n,
            "issued": issued,
            "issued_frac": issued_frac,
            "L3plus_pool": l3,
            "L3plus_pool_rate": l3_rate,
            "L4plus_pool": l4,
            "L5plus_pool": l5,
            "transport_pass": tp,
            "specificity_calibrated": spec,
            "transport_among_issued": transport_issued,
            "spec_among_issued": spec_issued,
            "failure_reasons": fail_counts,
            "per_class": per_class,
            "n_pred_hook_of_n": int(n_pred_hook),
            "pooled_m_values": pooled_m_vals,
            "pooled_records_distinct_min_issued": int(min(distinct_pooled)) if distinct_pooled else 0,
            "pooled_records_distinct_max_issued": int(max(distinct_pooled)) if distinct_pooled else 0,
            "pooled_issued_cards_with_le2_distinct_records": int(le2_pooled),
            "pooled_k": 4,
            "pooled_issued_mean_distinct_records": (
                float(np.mean(distinct_pooled)) if distinct_pooled else None
            ),
            "seconds": card_seconds,
        },
        "val_policy_diagnostic": {
            "result": policy_val,
            "random_top25_control": random_ctrl,
            "note": "val-only diagnostic; not a gate; must not change rule",
        },
        "gate_brief": {
            "thresholds": GATE_BRIEF,
            "G1_val_acc": bool(g1), "G2_l3plus_pool": bool(g2),
            "G3_transport": bool(g3_brief), "G4_spec": bool(g4_brief),
            "G5_issued": bool(g5),
            "PASS": gate_brief_pass,
        },
        "gate_protocol_draft": {
            "thresholds": GATE_PROTOCOL,
            "G1_val_acc": bool(g1), "G2_l3plus_pool": bool(g2),
            "G3_transport": bool(g3_proto), "G4_spec": bool(g4_proto),
            "G5_issued": bool(g5),
            "PASS": gate_proto_pass,
            "note": "PROTOCOL_DRAFT.md §4 lists G3>=0.65 and G4>=0.80; "
                    "coordinator brief lists G3>=0.50 and G4>=0.85",
        },
        "seconds": round(time.time() - t_start, 2),
        "test_unread_assert": True,
    }
    _write_json(HERE / "preflight_report.json", report)

    cards_path = HERE / "val_cards.json"
    _write_json(cards_path, cards)
    report["val_cards_sha256"] = _sha256_file(cards_path)
    _write_json(HERE / "preflight_report.json", report)
    return report


def main() -> int:
    rep = train_preflight()
    vc = rep["val_cards"]
    print(
        f"[preflight] status={rep['status']} val_acc={rep['model_val']['val_acc']:.4f} "
        f"issued={vc['issued']}/{vc['n']} L3+pool={vc['L3plus_pool']}/{vc['n']} "
        f"transport_issued={vc['transport_among_issued']:.4f} "
        f"spec_issued={vc['spec_among_issued']:.4f} "
        f"gate_brief={rep['gate_brief']['PASS']} "
        f"gate_protocol={rep['gate_protocol_draft']['PASS']} "
        f"seconds={rep['seconds']}",
        flush=True,
    )
    print(
        f"[preflight] val_policy precision="
        f"{rep['val_policy_diagnostic']['result']['precision']:.4f} "
        f"coverage={rep['val_policy_diagnostic']['result']['coverage']:.4f} "
        f"random_mean={rep['val_policy_diagnostic']['random_top25_control']['mean_precision']:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
