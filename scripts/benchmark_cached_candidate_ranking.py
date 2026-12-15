#!/usr/bin/env python3
"""Measure exact cached feature/search parity, never tune a scientific policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import zipfile
from urllib.request import Request, urlopen
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer,load_npz_dataset
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transfer_candidate_policy import candidate_feature_matrix,candidate_features,fit_candidate_transfer_prior
from scripts.preprocess_ucr_active_transfer import prepare_ucr_transfer
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_ucr_active_transfer import (
    BANK_SEED,BANK_SIZE,BINS,SEED,TREES,evaluate_one,
    measure_training_candidates,pick_donors,stratified_threeway,
)
from scripts.run_ucr_transfer_prune import SPECS

MASKS=tuple(m for k in (1,2,3) for m in combinations(range(10),k))
PAIRS=(("learned_static","ordinary"),("learned_static","transfer"),("learned_online","ordinary"))
# Official archive maintainers' dataset page links directly to this ZIP.
# https://www.timeseriesclassification.com/description.php?Dataset=Strawberry
STRAWBERRY_ZIP="https://www.timeseriesclassification.com/aeon-toolkit/Strawberry.zip"
# NPZ produced by the previous successful official aeon 1.5.0 run:
# https://github.com/fims9000/BeaconXAI/actions/runs/49635316311
STRAWBERRY_EXPECTED_NPZ_SHA256="d438cebd15f72ee92cddf2a6d8e405782e9b0a973d1d3df217d010c2d5b3e35c"


def prepare_strawberry_for_parity(out, *, expected_sha256=None):
    """Use the archive maintainers' ZIP, with aeon/Zenodo as a fallback.

    Parse only the two exact split members, never extract arbitrary ZIP paths.
    Both paths use the same pinned aeon parser and existing NPZ preparation.
    When requested, require the previous CI archive hash; never replace the
    corpus with synthetic data or silently continue after a hash mismatch.
    """
    from aeon.datasets import load_classification, load_from_ts_file
    import io

    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    failures=[]
    for source in ("official_tsc_zip","aeon_zenodo"):
        try:
            if source=="official_tsc_zip":
                request=Request(STRAWBERRY_ZIP,headers={"User-Agent":"BeaconXAI-reproduction/1.0"})
                with urlopen(request,timeout=60) as response:
                    archive=response.read(32*1024*1024+1)
                if len(archive)>32*1024*1024:
                    raise ValueError("unexpected archive size")
                with zipfile.ZipFile(io.BytesIO(archive)) as zf, tempfile.TemporaryDirectory() as tmp:
                    parsed=[]
                    for split in ("TRAIN","TEST"):
                        basename=f"Strawberry_{split}.ts"
                        matches=[info for info in zf.infolist()
                                 if Path(info.filename).name==basename and not info.is_dir()]
                        if len(matches)!=1 or matches[0].file_size>32*1024*1024:
                            raise ValueError(f"expected exactly one bounded {basename}")
                        dst=Path(tmp)/basename
                        dst.write_bytes(zf.read(matches[0]))
                        parsed.append(load_from_ts_file(str(dst)))
                (x,y),(xt,yt)=parsed
            else:
                x,y=load_classification("Strawberry",split="train")
                xt,yt=load_classification("Strawberry",split="test")
            # Never destroy a valid pre-existing local archive on failure.
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                candidate=Path(tmp)/"candidate.npz"
                meta=prepare_ucr_transfer("Strawberry",x,y,xt,yt,candidate,specs=SPECS)
                if expected_sha256 and meta["data_sha256"]!=expected_sha256:
                    raise ValueError(f"NPZ hash differs from pinned archive: {meta['data_sha256']}")
                candidate.replace(out)
            return {**meta,"download_source":source,"expected_npz_sha256":expected_sha256}
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
            failures.append(f"{source}: {type(exc).__name__}: {exc}")
            print(failures[-1],flush=True)
    raise RuntimeError("No matching official Strawberry download: "+"; ".join(failures))


def microbenchmark():
    rng=np.random.default_rng(20261215)
    rows=[]
    for T,C in ((152,1),(235,1),(500,1),(128,9),(500,9)):
        x=rng.normal(size=(T,C))
        pool=rng.normal(size=(2,T,C))
        pool[:,::5,:]=x[::5,:]
        args=(x,pool,make_components(x.shape,10,"all_channels"),
              rng.normal(size=(2,10)),np.array([0.,-.1]),1)
        def ref():
            return np.stack([candidate_features(*args,m)[0] for m in MASKS])
        def fast():
            return candidate_feature_matrix(*args,MASKS)
        np.testing.assert_array_equal(ref(),fast())
        timings={"reference":[],"cached":[]}
        for rep in range(25):
            for name,fn in ((("reference",ref),("cached",fast)) if rep%2==0 else
                            (("cached",fast),("reference",ref))):
                start=time.perf_counter()
                fn()
                timings[name].append(time.perf_counter()-start)
        a,b=(float(np.median(timings[n])) for n in ("reference","cached"))
        rows.append({"T":T,"C":C,"masks":len(MASKS),
                     "reference_median_ms":a*1000,"cached_median_ms":b*1000,
                     "speedup":a/b,"reference_support_splices":350,
                     "cached_support_splices":20})
    return rows


def real_parity(npz_path):
    dataset="Strawberry"
    ntr,nte,T,k=SPECS[dataset]
    raw,ytrain,raw_test,ytest=load_npz_dataset(npz_path)
    if raw.shape!=(ntr,T,1) or raw_test.shape!=(nte,T,1):
        raise ValueError("unexpected archive geometry")
    f,r,c=stratified_threeway(ytrain,k,expected_train_size=ntr)
    mu,sd,profiles,model,ledger=fit_predictor(raw[f],ytrain[f],"extratrees",SEED,TREES)
    train,rank=(apply_standardizer(raw[ix],mu,sd) for ix in (f,r))
    groups=make_components((T,1),BINS,"all_channels")
    bank=fit_real_donor_bank(train,ytrain[f],groups,max_donors=BANK_SIZE,seed=BANK_SEED)
    screened={lab:np.argmax(model(bank.donors[lab]),axis=1) for lab in sorted(bank.donors)}
    train_orig=model(rank)
    X,y,report=measure_training_candidates(
        rank,train_orig,bank,screened,groups,profiles,model,ledger,name="rank_fit")
    prior=fit_candidate_transfer_prior(X,y)
    test=apply_standardizer(raw_test,mu,sd)
    baseline=model(test)
    chosen=np.sort(np.random.default_rng(20261215).permutation(nte)[:64])
    timing={mode:[] for mode in ("reference","cached")}
    counts={mode:0 for mode in timing}
    issued=0
    transferred=0
    comparisons=0
    for i,j in enumerate(chosen):
        x=test[j]
        original=baseline[j]
        target=int(np.argsort(-original,kind="stable")[1])
        four=pick_donors(x,target,bank,screened)
        for method,prune in PAIRS:
            rows={}
            for mode in (("reference","cached") if comparisons%2==0 else ("cached","reference")):
                before=ledger["examples"]
                row=evaluate_one(x,original,four,groups,profiles,prior,model,ledger,
                                 method=method,prune_policy=prune,prune_diagnostics=True,
                                 feature_mode=mode)
                actual=ledger["examples"]-before
                if actual!=row["online_Q"]+row["posthoc_D3D4_queries"]:
                    raise AssertionError("incorrect query ledger")
                counts[mode]+=actual
                timing[mode].append(row.pop("search_wall_s"))
                rows[mode]=row
            if rows["reference"]!=rows["cached"]:
                raise AssertionError(f"search output mismatch: {j} {method} {prune}")
            issued+=rows["cached"]["online_certified"]
            transferred+=rows["cached"]["fresh_D3D4_transfer"]
            comparisons+=1
        if (i+1)%16==0:
            print(f"Strawberry parity: {i+1}/64 windows",flush=True)
    a,b=(float(np.sum(timing[n])) for n in ("reference","cached"))
    return {"dataset":dataset,"archive_sha256":hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "model_sha256":ledger["fitted_model_sha256"],"test_indices":chosen.tolist(),
            "full_accuracy":float(np.mean(np.argmax(baseline,axis=1)==ytest)),
            "windows":len(chosen),"paired_policy_comparisons":comparisons,
            "exact_output_matches":comparisons,"certified_count_across_policies":issued,
            "transferred_count_across_policies":transferred,"input_calls_by_mode":counts,
            "reference_total_search_s":a,"cached_total_search_s":b,
            "end_to_end_search_speedup":a/b if b else None,
            "offline_rank_fit":report}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--npz-path",type=Path,required=True)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--require-pinned-npz",action="store_true",
                        help="require the exact prior successful CI NPZ SHA-256")
    args=parser.parse_args()
    micro=microbenchmark()
    print(json.dumps({"microbenchmark":micro},indent=2),flush=True)
    expected=STRAWBERRY_EXPECTED_NPZ_SHA256 if args.require_pinned_npz else None
    if args.download:
        print(json.dumps(prepare_strawberry_for_parity(
            args.npz_path,expected_sha256=expected)),flush=True)
    if expected and hashlib.sha256(args.npz_path.read_bytes()).hexdigest()!=expected:
        raise ValueError("local NPZ differs from the previous successful CI archive")
    actual=real_parity(args.npz_path)
    result={"microbenchmark":micro,"real_search_parity":actual,
            "scope":"CPU implementation parity; not a new held-out efficacy test"}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"real_search_parity":actual},indent=2),flush=True)


if __name__=="__main__":
    main()
