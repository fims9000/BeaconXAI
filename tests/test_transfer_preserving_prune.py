"""Mechanism checks for pruning, not empirical evidence on real datasets."""
import numpy as np
import pytest

from beaconxai.contrastive import make_components
from beaconxai.donor_robust_cf import search_sparse_robust_counterfactual
from beaconxai.transfer_candidate_policy import TransferAwareRanking
from scripts.run_ucr_active_transfer import evaluate_one, stratified_threeway
from scripts.run_ucr_transfer_prune import POLICIES, assert_matched, paired, summarize


class SizePrior:
    """Controlled ranking: three > two > one, with a cumulative logit gap."""
    def predict(self, features):
        size=np.rint(features[:,0]*10).astype(int)
        return np.asarray([.84 if n==1 else .87 if n==2 else .90 for n in size])


def fixture():
    x=np.zeros((50,1))
    groups=make_components(x.shape,10,"all_channels")
    donors=tuple(np.full_like(x,v) for v in (1.,.9,.45,.4))
    profiles={0:(np.zeros_like(x),np.ones_like(x)),1:(np.ones_like(x),np.ones_like(x))}
    return x,groups,donors,profiles


def test_cumulative_anchor_not_stepwise_allowance():
    x,groups,donors,_=fixture()
    ranker=TransferAwareRanking(
        x,donors[:2],groups,np.ones((2,10)),np.array([0.,-.035]),1,SizePrior())
    with pytest.raises(ValueError,match="initialized"):
        ranker.allow_transfer_preserving_deletion((0,1,2),(0,1))
    masks=((0,1,2),(0,1),(0,))
    ranker(masks,np.ones(3),np.ones(3)*.1,())
    assert ranker.allow_transfer_preserving_deletion((0,1,2),(0,1))
    assert not ranker.allow_transfer_preserving_deletion((0,1),(0,))
    assert not ranker.allow_transfer_preserving_deletion((0,1),(1,))
    with pytest.raises(ValueError,match="one-deletion"):
        ranker.allow_transfer_preserving_deletion((0,1,2),(0,))
    # Adjacent logit drops are individually below 0.5; their sum exceeds it.
    p=np.asarray([.90,.87,.84])
    logits=np.log(p/(1-p))
    assert (np.abs(np.diff(logits))<.5).all()
    assert logits[0]-logits[2]>.5


def evaluate_fixture(donors_override=None):
    x,groups,donors,profiles=fixture()
    if donors_override is not None:
        donors=donors_override
    counter={"examples":0}
    def model(batch):
        counter["examples"]+=len(batch)
        return np.column_stack((np.zeros(len(batch)),batch.mean(axis=(1,2))-.035))
    rows={}
    for policy in POLICIES:
        before=counter["examples"]
        rows[policy]=evaluate_one(
            x,np.array([0.,-.035]),donors,groups,profiles,SizePrior(),model,counter,
            method="learned_static",prune_policy=policy,prune_diagnostics=True)
        assert counter["examples"]-before==rows[policy]["online_Q"]+rows[policy]["posthoc_D3D4_queries"]
    assert_matched(rows)
    return rows


def test_guided_deletion_preserves_transfer_in_controlled_counterexample():
    rows=evaluate_fixture()
    assert [len(rows[p]["selected"]) for p in POLICIES]==[1,3,2]
    assert [rows[p]["fresh_D3D4_transfer"] for p in POLICIES]==[0,1,1]
    assert [rows[p]["online_Q"] for p in POLICIES]==[6,2,4]
    assert [rows[p]["local_minimality"] for p in POLICIES]==[1,0,0]
    assert all(rows[p]["initial_search_Q"]==2 for p in POLICIES)


def test_external_donors_cannot_change_online_search():
    x,_,donors,_=fixture()
    a=evaluate_fixture()
    b=evaluate_fixture(donors[:2]+(np.zeros_like(x),np.zeros_like(x)))
    for p in POLICIES:
        for key in ("selected","initial_mask","initial_search_Q","pruning_Q","online_Q","local_minimality"):
            assert a[p][key]==b[p][key]
        assert b[p]["fresh_D3D4_transfer"]==0


def test_veto_never_substitutes_for_certificate():
    x,groups,donors,_=fixture()
    count=[0]
    def impossible(batch):
        count[0]+=len(batch)
        return np.tile([0.,-1.],(len(batch),1))
    result=search_sparse_robust_counterfactual(
        x,np.array([0.,-1.]),donors[:2],groups,np.ones((2,10)),impossible,
        target_class=1,budget=16,maximum_modified_fraction=.35,
        prune_accept=lambda a,b:True)
    assert not result.is_certified
    assert result.certified_edit is None
    assert count[0]==result.queries==16


def test_default_and_explicit_all_deletions_are_identical():
    x,groups,donors,_=fixture()
    def model(batch):
        return np.column_stack((np.zeros(len(batch)),batch.mean(axis=(1,2))-.035))
    kw=dict(target_class=1,budget=16,maximum_modified_fraction=.35)
    args=(x,np.array([0.,-.035]),donors[:2],groups,np.ones((2,10)),model)
    a=search_sparse_robust_counterfactual(*args,**kw)
    b=search_sparse_robust_counterfactual(*args,**kw,prune_accept=lambda a,b:True)
    assert a==b


def test_paired_statistics_count_all_windows_and_reject_duplicates():
    rows=[]
    for i in range(8):
        for p in POLICIES:
            rows.append({"sample":i,"policy":p,
                         "fresh_D3D4_transfer":int(i<(6 if p=="transfer" else 2))})
    report=paired(rows,"transfer","ordinary",n=8)
    assert report["n"]==8 and report["both"]==2
    assert report["candidate_only"]==4 and report["control_only"]==0
    assert report["delta_pp"]==50 and report["exact_two_sided_mcnemar"]==.125
    with pytest.raises(AssertionError,match="paired"):
        paired(rows[:-1]+[rows[0]],"transfer","ordinary",n=8)


def test_nonhistorical_train_size_is_explicit_and_disjoint():
    y=np.arange(613)%2
    with pytest.raises(ValueError):
        stratified_threeway(y,2)
    a,b,c=stratified_threeway(y,2,expected_train_size=613)
    assert sorted(np.concatenate((a,b,c)).tolist())==list(range(613))


def test_summary_retains_abstentions_in_denominator():
    rows=[]
    for p,row in evaluate_fixture().items():
        rows.append({"policy":p,**row})
        missing={**row,"policy":p,"online_certified":0,"selected":None,
                 "fresh_D3D4_transfer":0,"online_Q":0,"initial_search_Q":0,
                 "pruning_Q":0,"local_minimality":0,"search_wall_s":0.}
        rows.append(missing)
    report={r["policy"]:r for r in summarize(rows,n=2)}
    assert report["transfer"]["conditional_transfer"]==1.
    assert report["transfer"]["unconditional_transfer"]==.5
