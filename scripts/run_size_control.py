#!/usr/bin/env python3
"""Fixed-size control for budgeted transfer. See the protocol in artifacts/."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from urllib.request import Request, urlopen
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from beaconxai.cf_donor_robustness import exact_two_sided_mcnemar
from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer, load_npz_dataset
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transfer_candidate_policy import fit_candidate_transfer_prior
from scripts.preprocess_ucr_active_transfer import prepare_ucr_transfer
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_ucr_transfer_prune import mean
from scripts.run_ucr_active_transfer import (
    BANK_SEED, BANK_SIZE, BINS, SEED, TREES,
    evaluate_one, measure_training_candidates, pick_donors, stratified_threeway,
)

SPECS={"FordA":(3601,1320,500,2), "Strawberry":(613,370,235,2)}
TEST_SEEDS={"FordA":6215,"Strawberry":6216}
SPECS.update({"Wafer": (1000, 6164, 152, 2), "FreezerRegularTrain": (150, 2850, 301, 2)})
TEST_SEEDS.update({"Wafer": 5744, "FreezerRegularTrain": 1217})
PINNED = {"Strawberry": "d438cebd15f72ee92cddf2a6d8e405782e9b0a973d1d3df217d010c2d5b3e35c",
          "Wafer": "9fbbedaab7eb80a8c48ff8e0aba412eb0d2de7f73bcccae63c52e46ae708ef9a"}
N = 320
POLICIES = ("profile", "size", "learned")


def prepare_archive(dataset, out, *, specs=None):
    specs = SPECS if specs is None else specs
    if dataset not in specs:
        raise ValueError('unknown corpus')
    expected_sha256 = PINNED.get(dataset)
    # FordA contains multiple archive formats alongside the two .ts members.
    archive_limit = (128 if dataset in ("FordA", "FordB") else 32) * 1024**2
    split_limit = (64 if dataset in ("FordA", "FordB") else 32) * 1024**2
    from aeon.datasets import load_classification, load_from_ts_file
    import io

    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    failures=[]
    for source in ("official_tsc_zip","aeon_zenodo"):
        try:
            if source=="official_tsc_zip":
                request=Request(f"https://www.timeseriesclassification.com/aeon-toolkit/{dataset}.zip",headers={"User-Agent":"BeaconXAI-reproduction/1.0"})
                with urlopen(request,timeout=60) as response:
                    archive=response.read(archive_limit + 1)
                if len(archive) > archive_limit:
                    raise ValueError("unexpected archive size")
                with zipfile.ZipFile(io.BytesIO(archive)) as zf, tempfile.TemporaryDirectory() as tmp:
                    parsed=[]
                    for split in ("TRAIN","TEST"):
                        basename=f"{dataset}_{split}.ts"
                        matches=[info for info in zf.infolist()
                                 if Path(info.filename).name==basename and not info.is_dir()]
                        if len(matches)!=1 or matches[0].file_size > split_limit:
                            raise ValueError(f"expected exactly one bounded {basename}")
                        dst=Path(tmp)/basename
                        dst.write_bytes(zf.read(matches[0]))
                        parsed.append(load_from_ts_file(str(dst)))
                (x,y),(xt,yt)=parsed
            else:
                x,y=load_classification(dataset,split="train")
                xt,yt=load_classification(dataset,split="test")
            # Never destroy a valid pre-existing local archive on failure.
            with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
                candidate=Path(tmp)/"candidate.npz"
                meta=prepare_ucr_transfer(dataset,x,y,xt,yt,candidate,specs=specs)
                if expected_sha256 and meta["data_sha256"]!=expected_sha256:
                    raise ValueError(f"NPZ hash differs from pinned archive: {meta['data_sha256']}")
                candidate.replace(out)
            return {**meta,"download_source":source,"expected_npz_sha256":expected_sha256}
        except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as exc:
            failures.append(f"{source}: {type(exc).__name__}: {exc}")
            print(failures[-1],flush=True)
    raise RuntimeError("No matching official UCR download: "+"; ".join(failures))


def paired(rows, candidate, control, n=N, policies=POLICIES):
    idx={(int(r["sample"]),r["policy"]):r for r in rows}
    if len(rows)!=n*len(policies) or set(idx)!={
        (i,p) for i in range(n) for p in policies
    }:
        raise AssertionError("all paired policies and full TEST denominator required")
    a=np.asarray([idx[i,candidate]["fresh_D3D4_transfer"] for i in range(n)],dtype=int)
    b=np.asarray([idx[i,control]["fresh_D3D4_transfer"] for i in range(n)],dtype=int)
    if not np.isin(a,(0,1)).all() or not np.isin(b,(0,1)).all():
        raise AssertionError("invalid transfer indicator")
    d=a-b
    win=int(np.sum(d==1))
    loss=int(np.sum(d==-1))
    ci=np.percentile(d[np.random.default_rng(SEED).integers(0,n,(10000,n))].mean(axis=1)*100,[2.5,97.5])
    return {"candidate":candidate,"control":control,"n":n,
            "both":int(np.sum((a==1)&(b==1))),"candidate_only":win,
            "control_only":loss,"neither":int(np.sum((a==0)&(b==0))),
            "candidate_transfers":int(a.sum()),"control_transfers":int(b.sum()),
            "delta_pp":float(100*d.mean()),
            "exact_two_sided_mcnemar":exact_two_sided_mcnemar(win,loss),
            "descriptive_bootstrap_ci95_pp":ci.tolist()}


def summarize(rows,n=N,policies=POLICIES):
    out=[]
    for policy in policies:
        arm=[r for r in rows if r["policy"]==policy]
        if len(arm)!=n:
            raise AssertionError("invalid denominator")
        issued=[r for r in arm if r["online_certified"]]
        transferred=[r for r in arm if r["fresh_D3D4_transfer"]]
        out.append({
            "policy":policy,"N":n,"issued":len(issued),"transferred":len(transferred),
            "unconditional_transfer":len(transferred)/n,
            "conditional_transfer":len(transferred)/len(issued) if issued else None,
            "mean_Q":mean([r["online_Q"] for r in arm]),
            "max_Q":max(r["online_Q"] for r in arm),
            "mean_initial_search_Q":mean([r["initial_search_Q"] for r in arm]),
            "mean_pruning_Q":mean([r["pruning_Q"] for r in arm]),
            "mean_mask_size_issued":mean([len(r["selected"]) for r in issued]),
            "mean_mask_size_transferred":mean([len(r["selected"]) for r in transferred]),
            "mean_max_edited_fraction_issued":mean([r["online_max_support"] for r in issued]),
            "local_minimality_count":sum(r["local_minimality"] for r in arm),
            "mean_wall_s":mean([r["search_wall_s"] for r in arm]),
        })
    return out


def geometry_only(features):
    """Retain membership, cardinality, centre, adjacency. Refit on TRAIN."""
    from beaconxai.transfer_candidate_policy import BASE_FEATURES
    keep = {"n_selected_fraction", "time_mask_center", "adjacent_selected_pair_fraction"}
    keep.update(f"component_{i}" for i in range(10))
    if not keep.issubset(BASE_FEATURES):
        raise ValueError("unrecognized geometry features")
    result = np.zeros_like(features)
    for i, name in enumerate(BASE_FEATURES):
        if name in keep:
            result[:, i] = features[:, i]
    return result


def run(dataset, path, out, kind, *, geometry=False):
    ntr,nte,T,k=SPECS[dataset]
    raw,ytrain,raw_test,ytest=load_npz_dataset(path)
    with np.load(path) as z:
        protocol=str(z["dataset_protocol"])
        labels=z["labels"].tolist()
    if (raw.shape!=(ntr,T,1) or raw_test.shape!=(nte,T,1)
        or ytrain.shape!=(ntr,) or ytest.shape!=(nte,)
        or sorted(np.unique(ytrain).tolist())!=list(range(k))
        or sorted(np.unique(ytest).tolist())!=list(range(k))
        or not np.isfinite(raw).all() or not np.isfinite(raw_test).all()
        or not protocol.startswith(f"UCR {dataset} official aeon 1.5.0 TRAIN {ntr} TEST {nte} ")):
        raise ValueError("archive does not match frozen protocol")
    f,r,c=stratified_threeway(ytrain,k,expected_train_size=ntr)
    mu,sd,profiles,model,ledger=fit_predictor(raw[f],ytrain[f],kind,SEED,TREES)
    train,rank,calib=(apply_standardizer(raw[ix],mu,sd) for ix in (f,r,c))
    groups=make_components((T,1),BINS,"all_channels")
    bank=fit_real_donor_bank(train,ytrain[f],groups,max_donors=BANK_SIZE,seed=BANK_SEED)
    before=ledger["examples"]
    screened={lab:np.argmax(model(bank.donors[lab]),axis=1) for lab in sorted(bank.donors)}
    screening=ledger["examples"]-before
    before=ledger["examples"]
    original_rank=model(rank)
    original_calib=model(calib)
    originals=ledger["examples"]-before
    if originals!=len(rank)+len(calib):
        raise AssertionError("TRAIN original prediction accounting")
    X,y,fit_report=measure_training_candidates(
        rank,original_rank,bank,screened,groups,profiles,model,ledger,name="rank_fit")
    prior=fit_candidate_transfer_prior(X,y)
    if geometry:
        # Zero columns have zero coefficients under the fitted L2 penalty.
        # Apply the same transform at inference to avoid floating noise.
        reduced = fit_candidate_transfer_prior(geometry_only(X), y)
        class PositionPrior:
            def predict(self, features):
                return reduced.predict(geometry_only(features))
        positional = PositionPrior()
    Xc,yc,calib_report=measure_training_candidates(
        calib,original_calib,bank,screened,groups,profiles,model,ledger,name="rank_calibration")
    auc=ap=None
    if len(np.unique(yc))==2:
        score=prior.predict(Xc)
        auc=float(roc_auc_score(yc,score))
        ap=float(average_precision_score(yc,score))
    # No TEST model outputs are computed before all ranking decisions are frozen.
    test=apply_standardizer(raw_test,mu,sd)
    before=ledger["examples"]
    baseline=model(test)
    test_calls=ledger["examples"]-before
    if test_calls!=nte:
        raise AssertionError("full TEST original prediction accounting")
    pred=np.argmax(baseline,axis=1)
    accuracy=float(np.mean(pred==ytest))
    balanced=float(balanced_accuracy_score(ytest,pred))
    chosen = np.random.default_rng(TEST_SEEDS[dataset]).permutation(nte)[:N]
    costs = {"screening": screening, "train_original": originals, "test_original": test_calls,
             "fit_labels": fit_report["offline_model_input_evaluations"],
             "validation_labels": calib_report["offline_model_input_evaluations"]}
    report = dict(dataset=dataset, kind=kind, geometry=geometry, accuracy=accuracy, balanced=balanced,
                  adequate=bool(accuracy >= .70 and balanced >= .65),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  model=ledger["fitted_model_sha256"], fit=f.tolist(), rank=r.tolist(),
                  calibration=c.tolist(), test=chosen.tolist(), auc=auc, ap=ap,
                  fit_report=fit_report, validation_report=calib_report, costs=costs, results={})
    print("MODEL_SHA256", ledger["fitted_model_sha256"])
    print("MODEL", dataset, kind, accuracy, balanced, costs, flush=True)
    budgets = ((16, N), (8, 64), (32, 64))
    for budget, n in budgets:
        policies = POLICIES + (("geometry",) if geometry and budget == 16 else ())
        rows = []
        for i, j in enumerate(chosen[:n]):
            x, original = test[j], baseline[j]
            target = int(np.argsort(-original, kind="stable")[1])
            four = pick_donors(x, target, bank, screened)
            for policy in policies:
                ranking = positional if policy == 'geometry' else prior
                row = evaluate_one(
                    x, original, four, groups, profiles, ranking, model, ledger,
                    method="static_sparse" if policy == "profile" else "learned_static",
                    prune_diagnostics=True, size_control=policy == "size", budget=budget)
                if row["posthoc_D3D4_queries"] != 2 * row["online_certified"]:
                    raise AssertionError("incorrect audit charge")
                rows.append(dict(sample=i, test_index=int(j), policy=policy,
                                 source=int(pred[j]), target=target, **row))
            if (i + 1) % 80 == 0:
                print(dataset, kind, budget, i + 1, flush=True)
        costs[f"search_{budget}"] = sum(row["online_Q"] for row in rows)
        costs[f"audit_{budget}"] = sum(row["posthoc_D3D4_queries"] for row in rows)
        if sum(costs.values()) != ledger["examples"]:
            raise AssertionError("prediction ledger discrepancy")
        summary = summarize(rows, n, policies)
        tests = [paired(rows, "learned", ctrl, n, policies)
                 for ctrl in ("size", "profile", "geometry") if ctrl in policies]
        counts_by_class = {}
        for cls in sorted(set(row["source"] for row in rows)):
            counts = {name: sum(row["fresh_D3D4_transfer"] for row in rows
                                if row["source"] == cls and row["policy"] == name)
                      for name in policies}
            counts["n"] = sum(row["source"] == cls for row in rows) // len(policies)
            counts_by_class[cls] = counts
            print("CLASS", budget, cls, counts)
        result = dict(by_class=counts_by_class, summary=summary, paired=tests, total=ledger["examples"])
        report["results"][budget] = result
        with (out / f"rows_{budget}.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print("RESULT", budget, json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(SPECS))
    parser.add_argument("kind", choices=("extratrees", "raw_mlp"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", action="store_true", help="also evaluate an exploratory Q16 position-only refit")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.npz"
        print(prepare_archive(args.dataset, path), flush=True)
        run(args.dataset, path, args.out, args.kind, geometry=args.geometry)
