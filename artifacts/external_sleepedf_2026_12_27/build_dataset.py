#!/usr/bin/env python3
"""Sleep-EDF TRAIN-only preflight: guarded cache verify -> epoch extraction -> sampling.

Reads ONLY fit/donor/val from /tmp/opencode/sleepedf_subset_2026_12_27.
Writes arrays and stats inside artifacts/external_sleepedf_2026_12_27/.
No TEST access, no commit.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sleepedf_io as sio  # noqa: E402

CACHE = Path("/tmp/opencode/sleepedf_subset_2026_12_27")


def main() -> None:
    t0 = time.time()
    rows, guard = sio.load_selected_records()
    allowed = sio.allowed_rows(rows, guard)
    verified = sio.verify_cache(CACHE, HERE)
    print("cache verified", verified, flush=True)
    out = {"guard_evidence": {k: v for k, v in guard.items()
                              if not k.startswith("_")},
           "verify_cache": verified, "arms": {}}
    data_dir = HERE / "dataset"
    data_dir.mkdir(exist_ok=True)
    for arm in ("fit", "donor", "val"):
        ta = time.time()
        meta, X, stats = sio.build_arm_pool(arm, allowed, CACHE, guard)
        print(f"{arm}: extracted epochs={len(meta)} "
              f"by_class={stats['windows_available_by_class']} "
              f"({time.time()-ta:.1f}s)", flush=True)
        smeta, sX, sstats = sio.sample_arm(arm, meta, X)
        print(f"{arm}: sampled={len(smeta)} "
              f"by_class={sstats['sampled_by_class']} "
              f"({time.time()-ta:.1f}s)", flush=True)
        y = np.asarray([int(m["y"]) for m in smeta], dtype=np.int64)
        # store metadata without non-JSON Decimal
        meta_clean = [{k: (str(v) if k == "onset_decimal" else v)
                       for k, v in m.items()} for m in smeta]
        np.savez_compressed(data_dir / f"{arm}.npz", X=sX, y=y)
        with open(data_dir / f"{arm}_meta.json", "w") as fh:
            json.dump(meta_clean, fh, default=str)
        out["arms"][arm] = {"extract_stats": stats, "sample_stats": sstats,
                            "n_sampled": len(smeta),
                            "y_counts": {
                                "0": int((y == 0).sum()),
                                "1": int((y == 1).sum())},
                            "seconds": round(time.time() - ta, 1)}
        with open(HERE / "dataset_build_stats.json", "w") as fh:
            json.dump(out, fh, indent=2, default=str)
    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
