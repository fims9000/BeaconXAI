#!/usr/bin/env python3
"""Independent, matched Q16 test of bounded transfer-aware mask deletion."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from beaconxai.cf_donor_robustness import exact_two_sided_mcnemar
from beaconxai.contrastive import make_components
from beaconxai.datasets import apply_standardizer, load_npz_dataset
from beaconxai.real_donor import fit_real_donor_bank
from beaconxai.transfer_candidate_policy import BASE_FEATURES, fit_candidate_transfer_prior
from scripts.preprocess_ucr_active_transfer import prepare_ucr_transfer
from scripts.run_clean_calibrated_staged_budget import fit_predictor
from scripts.run_q16_matched_ablation import write_csv
from scripts.run_ucr_active_transfer import (
    BANK_SEED, BANK_SIZE, BINS, MASK_SEED, Q, SEED, SUPPORT, TAPER, TREES,
    evaluate_one, measure_training_candidates, pick_donors, stratified_threeway,
)

SPECS={"FordA":(3601,1320,500,2), "Strawberry":(613,370,235,2)}
TEST_SEEDS={"FordA":6215,"Strawberry":6216}
N=320
POLICIES=("ordinary","none","transfer")
PROTOCOL="artifacts/beacon_transfer_prune_protocol_2026-12-15.md"


def paired(rows, candidate, control, n=N):
    idx={(int(r["sample"]),r["policy"]):r for r in rows}
    if len(rows)!=n*len(POLICIES) or set(idx)!={
        (i,p) for i in range(n) for p in POLICIES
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


def assert_matched(results):
    if set(results)!=set(POLICIES):
        raise AssertionError("missing pruning arm")
    baseline=results["ordinary"]
    for row in results.values():
        for key in ("initial_mask","initial_search_Q","online_certified"):
            if row[key]!=baseline[key]:
                raise AssertionError("initial search/coverage differs across pruning arms")
        if not (0<=row["online_Q"]<=Q and
                row["online_Q"]==row["initial_search_Q"]+row["pruning_Q"]):
            raise AssertionError("incorrect shared search/pruning budget")
        if row["online_certified"]:
            if not row["selected"] or not set(row["selected"])<=set(row["initial_mask"]):
                raise AssertionError("final mask is not a verified subset")
            if row["posthoc_D3D4_queries"]!=2 or row["online_max_support"]>SUPPORT+1e-12:
                raise AssertionError("unmetered external audit or invalid support")
        elif row["fresh_D3D4_transfer"] or row["selected"] is not None or row["posthoc_D3D4_queries"]:
            raise AssertionError("abstention cannot be a transfer")
    if results["none"]["selected"]!=baseline["initial_mask"] or results["none"]["pruning_Q"]!=0:
        raise AssertionError("no-prune control must retain initial mask without new calls")


def mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(rows,n=N):
    out=[]
    for policy in POLICIES:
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


def run(dataset,path,out):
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
    mu,sd,profiles,model,ledger=fit_predictor(raw[f],ytrain[f],"extratrees",SEED,TREES)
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
    chosen=np.sort(np.random.default_rng(TEST_SEEDS[dataset]).permutation(nte)[:N])
    rows=[]
    for i,j in enumerate(chosen):
        x=test[j]
        original=baseline[j]
        target=int(np.argsort(-original,kind="stable")[1])
        four=pick_donors(x,target,bank,screened)
        arms={}
        for policy in POLICIES:
            arms[policy]=evaluate_one(
                x,original,four,groups,profiles,prior,model,ledger,
                method="learned_static",prune_policy=policy,prune_diagnostics=True)
        assert_matched(arms)
        for policy,row in arms.items():
            rows.append({"sample":i,"test_index":int(j),"policy":policy,
                         "source_pred":int(pred[j]),"target_pred":target,**row})
        if (i+1)%40==0:
            print(f"{dataset}: {i+1}/{N} matched windows",flush=True)
    online=sum(r["online_Q"] for r in rows)
    external=sum(r["posthoc_D3D4_queries"] for r in rows)
    total=(screening+originals+test_calls+fit_report["offline_model_input_evaluations"]
           +calib_report["offline_model_input_evaluations"]+online+external)
    if ledger["examples"]!=total:
        raise AssertionError("full model-input ledger does not reconcile")
    primary=paired(rows,"transfer","ordinary")
    control=paired(rows,"transfer","none")
    summary=summarize(rows)
    eligible=accuracy>=.70 and balanced>=.65
    report={
        "protocol":PROTOCOL,"dataset":dataset,"archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "model_sha256":ledger["fitted_model_sha256"],"scaler_sha256":ledger["training_standardizer_sha256"],
        "train_model_fit_indices":f.tolist(),"train_rank_fit_indices":r.tolist(),
        "train_rank_calibration_indices":c.tolist(),"class_labels":labels,
        "test_indices":chosen.tolist(),"test_seed":TEST_SEEDS[dataset],
        "test_accuracy":accuracy,"test_balanced_accuracy":balanced,"adequacy_pass":eligible,
        "Q":Q,"taper":TAPER,"max_support":SUPPORT,"bins":BINS,"mask_seed":MASK_SEED,
        "pruning_logit_loss_cap":.5,"rank_fit":fit_report,"rank_calibration":calib_report,
        "calibration_AUROC":auc,"calibration_AP":ap,"feature_names":BASE_FEATURES,
        "rank_coefficients":prior.model.coef_[0].tolist() if prior.model is not None else None,
        "rank_intercept":prior.model.intercept_.tolist() if prior.model is not None else None,
        "rank_scaler_mean":prior.scaler.mean_.tolist() if prior.scaler is not None else None,
        "rank_scaler_scale":prior.scaler.scale_.tolist() if prior.scaler is not None else None,
        "rank_constant":prior.constant,"donor_screen_inputs":screening,
        "train_original_inputs":originals,"test_original_inputs":test_calls,
        "online_inputs":online,"external_audit_inputs":external,"total_model_inputs":total,
        "primary":primary,"no_prune_comparison_descriptive":control,"summary":summary,
        "corpus_positive":bool(eligible and primary["delta_pp"]>0
                               and primary["exact_two_sided_mcnemar"]<.025),
        "cross_corpus_positive_not_decided_here":True,
        "limitations":["Archive row independence not established",
                       "No causal or physical interpretation",
                       "No external method superiority claim"],
    }
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"per_sample.csv",[
        {**r,**{key:(",".join(map(str,r[key])) if r[key] is not None else "")
                 for key in ("selected","initial_mask")}} for r in rows])
    write_csv(out/"summary.csv",summary)
    (out/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({key:report[key] for key in ("dataset","test_accuracy","test_balanced_accuracy",
                "adequacy_pass","primary","no_prune_comparison_descriptive","summary","corpus_positive",
                "total_model_inputs")},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=sorted(SPECS),required=True)
    parser.add_argument("--npz-path",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    if args.download:
        from aeon.datasets import load_classification
        x,y=load_classification(args.dataset,split="train")
        xt,yt=load_classification(args.dataset,split="test")
        print(json.dumps(prepare_ucr_transfer(args.dataset,x,y,xt,yt,args.npz_path,specs=SPECS)),flush=True)
    run(args.dataset,args.npz_path,args.out_dir)


if __name__=="__main__":
    main()
