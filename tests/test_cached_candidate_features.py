"""Exact parity of cached candidate features and complete search decisions."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from beaconxai.contrastive import make_components
from beaconxai.donor_robust_cf import search_sparse_robust_counterfactual
from beaconxai.transfer_candidate_policy import (
    N_FEATURES, candidate_features, candidate_feature_matrix,
    fit_candidate_transfer_prior, TransferAwareRanking,
)


MASKS=tuple(m for k in (1,2,3) for m in combinations(range(10),k))


def instance(T=53,C=3,seed=57):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(T,C))
    pool=rng.normal(size=(2,T,C))
    # Include exactly unchanged and near-threshold entries.
    pool[:,::5,:]=x[::5,:]
    pool[0,1::7,:]=x[1::7,:]+1e-8
    groups=make_components(x.shape,10,"all_channels")
    gains=rng.normal(size=(2,10))
    return x,pool,groups,gains,np.array([0.,-.1]),1


@pytest.mark.parametrize("T,C",[(13,1),(53,3),(152,1),(235,1),(500,1),(128,9)])
@pytest.mark.parametrize("taper",[0,2,7])
def test_exact_feature_matrix(T,C,taper):
    args=instance(T,C)
    reference=np.stack([candidate_features(*args,m,taper=taper)[0] for m in MASKS])
    cached=candidate_feature_matrix(*args,MASKS,taper=taper)
    np.testing.assert_array_equal(reference,cached)


def test_linked_regions_fall_back_to_reference():
    args=list(instance())
    args[2]=[SimpleNamespace(regions=(c,)) for c in args[2]]
    ref=np.stack([candidate_features(*args,m)[0] for m in MASKS])
    np.testing.assert_array_equal(ref,candidate_feature_matrix(*args,MASKS))


def test_feature_matrix_no_hidden_approximation_on_overlaps():
    args=list(instance())
    args[2][1]=args[2][0]
    with pytest.raises(ValueError,match="overlap"):
        candidate_feature_matrix(*args,((0,1),))
    m=((0,),(1,),(2,3))
    np.testing.assert_array_equal(
        candidate_feature_matrix(*args,m),
        np.stack([candidate_features(*args,a)[0] for a in m]))


@pytest.mark.parametrize("masks",[((0,0),), ((),), ((-1,),), ((10,),)])
def test_invalid_masks_rejected(masks):
    with pytest.raises(ValueError):
        candidate_feature_matrix(*instance(),masks)


def test_invalid_input_rejected_and_empty_matrix_shape():
    args=list(instance())
    assert candidate_feature_matrix(*args,()).shape==(0,N_FEATURES)
    args[0][0,0]=np.nan
    with pytest.raises(ValueError):
        candidate_feature_matrix(*args,MASKS)


@pytest.mark.parametrize("columns",[
    (0,), (1,2,3,4,5,6,7,8,9,10,23,24), tuple(range(11,19)),
    (24,), (13,14,15), (16,17,18), (19,20,21,22), (),
])
def test_partial_columns_match_full_layout(columns):
    args=instance()
    full=candidate_feature_matrix(*args,MASKS)
    part=candidate_feature_matrix(*args,MASKS,columns=columns)
    assert part.shape==full.shape
    if columns:
        np.testing.assert_array_equal(part[:,list(columns)],full[:,list(columns)])
    rest=[j for j in range(N_FEATURES) if j not in columns]
    assert np.all(part[:,rest]==0)


def test_unused_columns_are_not_computed(monkeypatch):
    import beaconxai.transfer_candidate_policy as policy
    import beaconxai.donor_robust_cf as core
    args=instance()
    calls={"splice":0,"margin":0}
    def counted_splice(*a,**kw):
        calls["splice"]+=1
        from beaconxai.verified_counterfactual import splice
        return splice(*a,**kw)
    def counted_margin(*a,**kw):
        calls["margin"]+=1
        from beaconxai.verified_counterfactual import target_margin
        return target_margin(*a,**kw)
    monkeypatch.setattr(policy,"splice",counted_splice)
    monkeypatch.setattr(core,"splice",counted_splice)
    monkeypatch.setattr(policy,"target_margin",counted_margin)
    position=tuple(range(11))+(23,24)
    candidate_feature_matrix(*args,MASKS,columns=position)
    assert calls=={"splice":0,"margin":0}
    candidate_feature_matrix(*args,MASKS,columns=(14,))
    assert calls=={"splice":0,"margin":0}
    candidate_feature_matrix(*args,MASKS,columns=(11,))
    assert calls["splice"]==20 and calls["margin"]==0


def test_support_splices_reduce_to_twice_component_count(monkeypatch):
    import beaconxai.transfer_candidate_policy as policy
    import beaconxai.donor_robust_cf as core
    from beaconxai.verified_counterfactual import splice
    calls=[]
    def counted(*a,**kw):
        calls.append(1)
        return splice(*a,**kw)
    monkeypatch.setattr(core,"splice",counted)
    monkeypatch.setattr(policy,"splice",counted)
    args=instance()
    ref=np.stack([candidate_features(*args,m)[0] for m in MASKS])
    assert len(calls)==2*len(MASKS)==350
    calls.clear()
    cached=candidate_feature_matrix(*args,MASKS)
    assert len(calls)==20
    np.testing.assert_array_equal(ref,cached)


@pytest.mark.parametrize("adaptive,prune",[(False,"ordinary"),(False,"none"),
                                           (False,"transfer"),(True,"ordinary")])
@pytest.mark.parametrize("constant",[False,True])
def test_full_search_query_log_and_certificate_parity(adaptive,prune,constant):
    rng=np.random.default_rng(42)
    X=rng.normal(size=(128,N_FEATURES))
    y=np.ones(128,dtype=int) if constant else (X[:,0]+X[:,3]>0).astype(int)
    prior=fit_candidate_transfer_prior(X,y)
    x=np.zeros((53,2))
    donors=(np.ones_like(x),np.full_like(x,.9))
    groups=make_components(x.shape,10,"all_channels")
    gains=rng.normal(size=(2,10))
    base=np.array([0.,-.035])
    outcomes=[]
    for mode in ("reference","cached"):
        ranker=TransferAwareRanking(x,donors,groups,gains,base,1,prior,
                                    adaptive=adaptive,feature_mode=mode)
        count=[0]
        def model(batch):
            count[0]+=len(batch)
            return np.column_stack((np.zeros(len(batch)),batch.mean(axis=(1,2))-.035))
        veto=(None if prune=="ordinary" else
              (lambda a,b:False) if prune=="none" else
              ranker.allow_transfer_preserving_deletion)
        result=search_sparse_robust_counterfactual(
            x,base,donors,groups,gains,model,target_class=1,budget=16,
            maximum_modified_fraction=.35,candidate_priority=ranker,prune_accept=veto)
        assert count[0]==result.queries<=16
        outcomes.append(result)
    assert outcomes[0]==outcomes[1]
