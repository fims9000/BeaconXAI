"""Offline tests of the exact official-archive fallback (no corpus claims)."""
import io
import sys
import types
import zipfile

import numpy as np
import pytest

from scripts import benchmark_cached_candidate_ranking as bench
from scripts.preprocess_ucr_active_transfer import prepare_ucr_transfer


@pytest.fixture
def archive_fixture(tmp_path,monkeypatch):
    x=np.arange(613*235,dtype=np.float32).reshape(613,1,235)
    y=(np.arange(613)%2+1).astype(str)
    xt=-np.arange(370*235,dtype=np.float32).reshape(370,1,235)
    yt=(np.arange(370)%2+1).astype(str)
    arrays={"train":(x,y),"test":(xt,yt)}
    expected=prepare_ucr_transfer("Strawberry",x,y,xt,yt,tmp_path/"reference.npz",
                                  specs=bench.SPECS)["data_sha256"]
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,"w") as zf:
        zf.writestr("nested/Strawberry_TRAIN.ts","train")
        zf.writestr("nested/Strawberry_TEST.ts","test")
        zf.writestr("../unwanted.txt","not extracted")
    mod=types.ModuleType("aeon.datasets")
    mod.load_from_ts_file=lambda p: arrays["train" if p.endswith("_TRAIN.ts") else "test"]
    mod.load_classification=lambda name,split: arrays[split]
    aeon=types.ModuleType("aeon")
    aeon.datasets=mod
    monkeypatch.setitem(sys.modules,"aeon",aeon)
    monkeypatch.setitem(sys.modules,"aeon.datasets",mod)
    monkeypatch.setattr(bench,"urlopen",lambda *a,**kw:io.BytesIO(raw.getvalue()))
    return expected,mod


def test_official_zip_uses_exact_splits_and_hash(tmp_path,archive_fixture):
    expected,mod=archive_fixture
    def forbidden(*args,**kwargs):
        raise AssertionError("no fallback needed")
    mod.load_classification=forbidden
    path=tmp_path/"result.npz"
    meta=bench.prepare_strawberry_for_parity(path,expected_sha256=expected)
    assert meta["download_source"]=="official_tsc_zip"
    assert meta["data_sha256"]==expected
    assert path.read_bytes()==(tmp_path/"reference.npz").read_bytes()
    assert not (tmp_path/"unwanted.txt").exists()


def test_fallback_to_aeon_on_unavailable_zip(tmp_path,monkeypatch,archive_fixture):
    expected,_=archive_fixture
    def unavailable(*a,**kw):
        raise OSError("offline test")
    monkeypatch.setattr(bench,"urlopen",unavailable)
    path=tmp_path/"result.npz"
    meta=bench.prepare_strawberry_for_parity(path,expected_sha256=expected)
    assert meta["download_source"]=="aeon_zenodo"
    assert path.read_bytes()==(tmp_path/"reference.npz").read_bytes()


def test_reject_wrong_hash_and_preserve_existing_archive(tmp_path,archive_fixture):
    path=tmp_path/"result.npz"
    path.write_bytes(b"existing file")
    with pytest.raises(RuntimeError,match="NPZ hash differs"):
        bench.prepare_strawberry_for_parity(path,expected_sha256="0"*64)
    assert path.read_bytes()==b"existing file"
