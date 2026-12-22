#!/usr/bin/env python3
"""TRAIN-only SemgHandGenderCh2 development (more validation cases) for selective policy selection."""
from __future__ import annotations
import importlib.util, inspect, json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import aeon.datasets as aeon_datasets
_ORIG = aeon_datasets.load_classification
def _guard(orig):
    def g(*args, **kwargs):
        split=kwargs.get('split',None)
        if split is None and len(args)>=2: split=args[1]
        if split!='train': raise ValueError(f"forbidden split {split!r}: only official TRAIN may be loaded")
        return orig(*args, **kwargs)
    return g
aeon_datasets.load_classification=_guard(_ORIG)

spec=importlib.util.spec_from_file_location('pcons_ndev', ROOT/'artifacts/next_clean_candidate_2026_12_19/run_dev.py')
ndev=importlib.util.module_from_spec(spec); sys.modules[spec.name]=ndev; spec.loader.exec_module(ndev)
from beaconxai.explainer import BeaconConfig, BeaconExplainer
from scripts import run_counterfactual_card_audit as audit

AEON='ProximalPhalanxTW'; KEY='proximal_phalanx_tw'; T=80; LENGTHS=(4,5,6,7,9,12,13,16,18,20,24); CASES_PER_CLASS=4; N_CLASSES=6
SEEDS=(20262101,20262102,20262103,20262104,20262105)
CASES_PER_CLASS=4

def load_train(cache: Path):
    x,y=aeon_datasets.load_classification(name=AEON, split='train', extract_path=str(cache))
    x=np.asarray(x,dtype=float)
    classes=sorted(map(str,np.unique(y).tolist())); mp={l:i for i,l in enumerate(classes)}
    yy=np.asarray([mp[str(v)] for v in y],dtype=int)
    return np.ascontiguousarray(x.transpose(0,2,1)), yy, classes

def main():
    cache=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/tmp/opencode/aeon_cache')
    try:
        aeon_datasets.load_classification(name=AEON,split='test',extract_path=str(cache))
    except ValueError as e:
        print(json.dumps({'guard_rejection':str(e)}),flush=True)
    else:
        raise AssertionError('guard failed')
    windows,y,classes=load_train(cache)
    assert windows.shape==(400,T,1) and len(classes)==6, (windows.shape, classes)
    all_rows=[]; model_info=[]
    for seed in SEEDS:
        idx=np.arange(len(y))
        tr,va=train_test_split(idx,test_size=0.30,stratify=y,random_state=int(seed))
        tr=np.sort(tr.astype(int)); va=np.sort(va.astype(int))
        fit,don=train_test_split(tr,test_size=0.30,stratify=y[tr],random_state=int(seed)+1)
        fit=np.sort(fit.astype(int)); don=np.sort(don.astype(int))
        model=ndev.make_model('extra_trees_current12', windows[fit], y[fit])
        donor_acc=float(np.mean(np.argmax(model.predict_proba(windows[don]),axis=1)==y[don]))
        val_acc=float(np.mean(np.argmax(model.predict_proba(windows[va]),axis=1)==y[va]))
        cfg=BeaconConfig(lengths=LENGTHS,budget=25,n_random=100,specificity_threshold=0.10,seed=int(seed),selector='ranked_cal',max_intervals=1,beam_width=15,max_changed_fraction=0.35,taper=2,noise_std_fraction=0.10,noise_repeats=5,delay_fraction=0.10,candidate_selection='length_balanced')
        ex=BeaconExplainer(model, windows[don], y[don], config=cfg)
        selected=[]
        for c in range(len(classes)):
            positions=[int(p) for p in range(len(va)) if int(y[va[p]])==c]
            selected.extend(positions[:min(CASES_PER_CLASS,len(positions))])
        # sort positions to deterministic order? keep class-grouped? We want sample balanced; use sorted selected by position
        selected=sorted(selected)
        model_info.append({'seed':int(seed),'n_fit':int(len(fit)),'n_donor':int(len(don)),'n_val':int(len(va)),'val_accuracy':val_acc,'donor_accuracy':donor_acc,'validation_positions':[int(v) for v in selected]})
        print(json.dumps({'seed':int(seed),'val_acc':round(val_acc,3),'donor_acc':round(donor_acc,3),'n_cases':len(selected)}),flush=True)
        for vpos in selected:
            x=windows[va[vpos]]
            ex.config.seed=int(seed)+int(vpos)
            calls0=ex.model_calls
            t0=time.time()
            card=ex.explain_best_target(x,source_id=int(vpos),selection='working')
            dt=time.time()-t0
            calls=int(ex.model_calls-calls0)
            bank_dist=np.mean((ex.X_train-x[None])**2,axis=(1,2))
            feat=ndev.extract_independent_features(card,ex=ex,x=x,bank_dist=bank_dist,donor_accuracy=donor_acc)
            labels=ndev._labels(card)
            all_rows.append({
                'block_key': f'{KEY}__extra_trees_current12__mixed_b25__length_balanced',
                'dataset':KEY,'aeon_name':AEON,'model':'extra_trees_current12','config_name':'mixed_b25','candidate_selection':'length_balanced','target_selection':'working',
                'seed':int(seed),'validation_position':int(vpos),'va_index':int(va[vpos]),'source_id':int(vpos),
                'true_class':int(y[va[vpos]]),'predicted_class':int(card.predicted_class),'target_class':int(card.target_class),
                'seconds':float(dt),'model_calls':int(calls),'features':feat,'labels':labels,'baseline_W':float(card.working_confidence) if card.issued and card.working_confidence is not None else -1.0,
                'gates':dict(card.gates or {}),'working_gate_diagnostics':{},
                'target_probability_before':ndev._f(card.target_probability_before),'target_probability_after':ndev._f(card.target_probability_after),
                'counts':{'model_calls':int(calls),'n_candidate_masks':card.counts.get('n_candidate_masks'),'n_working_candidates':card.counts.get('n_working_candidates'),'n_audited_candidates':card.counts.get('n_audited_candidates')},
            })
    out={'protocol':'artifacts/proximal_candidate_2026_12_22/protocol.md','official_test_arrays_read':False,'loader_rejects_non_train':True,'block_key':'proximal_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced','dataset':KEY,'aeon_name':AEON,'model':'extra_trees_current12','config_name':'mixed_b25','candidate_selection':'length_balanced','target_selection':'working','config':{'lengths':list(LENGTHS),'budget':25,'n_random':100,'specificity_threshold':0.10,'selector':'ranked_cal','max_intervals':1,'beam_width':15,'max_changed_fraction':0.35,'taper':2,'noise_std_fraction':0.10,'noise_repeats':5,'delay_fraction':0.10,'candidate_selection':'length_balanced'},'seeds':list(SEEDS),'n_pairs':len(all_rows),'T':T,'C':1,'n_train_official':int(len(y)),'classes':sorted(map(str,classes)) if False else sorted(set(map(str,np.unique(y).tolist()))),'class_counts_train':{str(int(c)):int((y==c).sum()) for c in range(len(classes))},'model_info':model_info,'rows':all_rows,'wall_seconds':None}
    p=HERE/'features'/'proximal_phalanx_tw__extra_trees_current12__mixed_b25__length_balanced_120.json'
    p.write_text(json.dumps(out,indent=1)+"\n")
    print(json.dumps({'wrote':str(p),'n_rows':len(all_rows),'L3':sum(r['labels']['L3'] for r in all_rows),'L4':sum(r['labels']['L4'] for r in all_rows),'L5':sum(r['labels']['L5'] for r in all_rows),'issued':sum(r['labels']['issued'] for r in all_rows)}),flush=True)

if __name__=='__main__': main()
