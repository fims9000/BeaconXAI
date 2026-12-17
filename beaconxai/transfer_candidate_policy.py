"""TRAIN-fitted candidate priority for donor-transfer-aware shared-Q16 search.

No model query occurs here: feature vectors use source, two ONLINE donors,
TRAIN-only class-profile gains and a CACHED original model prediction only.
TRAIN label for fitting is a separately measured four-donor joint target flip.
The learned probability is a ranking approximation, never a certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .donor_robust_cf import DonorProbe, _disjoint_support_counts
from .verified_counterfactual import splice, target_margin


BASE_FEATURES = (
    "n_selected_fraction",
    *(f"component_{i}" for i in range(10)),
    "support_mean_online", "support_max_online",
    "prior_gain_min", "prior_gain_mean", "prior_gain_spread",
    "component_gain_min", "component_gain_max", "component_gain_mean",
    "source_d1_mse", "source_d2_mse", "d1_d2_mse",
    "original_target_margin",
    "time_mask_center", "adjacent_selected_pair_fraction",
)
N_FEATURES = len(BASE_FEATURES)


def fixed_training_masks(
    generator: np.random.Generator,
    *,
    n_components: int = 10,
) -> tuple[tuple[int, ...], ...]:
    """Exactly 10 singles, 5 sampled pairs, 5 sampled triples per window."""
    if n_components != 10:
        raise ValueError("frozen component count must equal 10")
    pairs=list(combinations(range(n_components), 2))
    triples=list(combinations(range(n_components), 3))
    ix2=generator.choice(len(pairs),size=5,replace=False)
    ix3=generator.choice(len(triples),size=5,replace=False)
    masks=tuple((i,) for i in range(10))
    masks+=tuple(pairs[int(i)] for i in ix2)
    masks+=tuple(triples[int(i)] for i in ix3)
    if len(masks)!=20 or len(set(masks))!=20:
        raise AssertionError("frozen TRAIN candidate set changed")
    return masks


def candidate_features(
    source: np.ndarray,
    online_donors: Sequence[np.ndarray],
    components: Sequence,
    gains: np.ndarray,
    original_scores: np.ndarray,
    target: int,
    mask: Sequence[int],
    *,
    taper: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cheap [25] features and *exact* support on D1/D2 only."""
    x=np.asarray(source,dtype=float)
    pool=np.asarray(online_donors,dtype=float)
    prior=np.asarray(gains,dtype=float)
    base=np.asarray(original_scores,dtype=float)
    m=len(components)
    chosen=tuple(sorted(map(int,mask)))
    if (m!=10 or x.ndim!=2 or pool.shape!=(2,*x.shape)
        or prior.shape!=(2,m) or base.ndim!=1 or len(base)<2
        or not np.isfinite(x).all() or not np.isfinite(pool).all()
        or not np.isfinite(prior).all() or not np.isfinite(base).all()
        or not 0<=target<len(base) or target==int(np.argmax(base))
        or len(chosen)==0 or len(chosen)!=len(set(chosen))
        or min(chosen)<0 or max(chosen)>=m or taper<0):
        raise ValueError("invalid candidate, geometry, TRAIN gains or target")
    selected=np.zeros(m,dtype=float)
    selected[list(chosen)]=1.
    patched=np.stack([
        splice(x,d,components,chosen,taper=taper)
        for d in pool
    ])
    support=np.mean(np.abs(patched-x[None])>1e-8,axis=(1,2))
    sums=np.sum(prior[:,list(chosen)],axis=1)
    elements=prior[:,list(chosen)].reshape(-1)
    features=np.r_[
        len(chosen)/m,selected,
        np.mean(support),np.max(support),
        np.min(sums),np.mean(sums),np.ptp(sums),
        np.min(elements),np.max(elements),np.mean(elements),
        np.mean((x-pool[0])**2),
        np.mean((x-pool[1])**2),
        np.mean((pool[0]-pool[1])**2),
        target_margin(base,target),
        np.mean(chosen)/(m-1),
        sum(selected[i]*selected[i+1] for i in range(m-1))/(m-1),
    ]
    if features.shape!=(N_FEATURES,) or not np.isfinite(features).all():
        raise AssertionError("TRAIN-only candidate feature dimensions invalid")
    return features.astype(float),support.astype(float)


def candidate_feature_matrix(
    source: np.ndarray,
    online_donors: Sequence[np.ndarray],
    components: Sequence,
    gains: np.ndarray,
    original_scores: np.ndarray,
    target: int,
    masks: Sequence[Sequence[int]],
    *,
    taper: int = 2,
    columns: Sequence[int] | None = None,
) -> np.ndarray:
    """Exact batched equivalent of candidate_features for ordinary disjoint regions.

    Count modified coordinates once per donor and component. For disjoint
    edits the support of a mask is the union of those coordinates, so integer
    counts add exactly. Cache the four mask-independent features as well.
    Linked/overlapping/unknown geometries use the original reference path.
    No predictor or held-out donor is used. Keep the same reduction order
    as the reference when computing mask-specific floating-point features.

    ``columns`` restricts computation to the requested indices of the 25-column
    layout; unrequested columns stay exactly zero. With ``None`` all columns
    are computed. If support columns are not requested, no splices are needed.
    """
    if columns is None:
        columns=tuple(range(N_FEATURES))
    else:
        columns=tuple(columns)
        if (not all(isinstance(c,(int,np.integer)) and not isinstance(c,bool)
                    and 0<=c<N_FEATURES for c in columns)
            or len(set(map(int,columns)))!=len(columns)):
            raise ValueError("columns must be distinct indices in [0, 25)")
        columns=tuple(sorted(map(int,columns)))
    wanted=set(columns)
    chosen_masks=tuple(tuple(sorted(map(int,mask))) for mask in masks)
    if not chosen_masks:
        return np.empty((0,N_FEATURES),dtype=float)
    x=np.asarray(source,dtype=float)
    pool=np.asarray(online_donors,dtype=float)
    prior=np.asarray(gains,dtype=float)
    base=np.asarray(original_scores,dtype=float)
    m=len(components)
    if (m!=10 or x.ndim!=2 or pool.shape!=(2,*x.shape)
        or prior.shape!=(2,m) or base.ndim!=1 or len(base)<2
        or not np.isfinite(x).all() or not np.isfinite(pool).all()
        or not np.isfinite(prior).all() or not np.isfinite(base).all()
        or not 0<=target<len(base) or target==int(np.argmax(base))
        or taper<0 or not isinstance(taper,int)):
        raise ValueError("invalid candidate, geometry, TRAIN gains or target")
    for chosen in chosen_masks:
        if (not chosen or len(chosen)!=len(set(chosen))
            or min(chosen)<0 or max(chosen)>=m):
            raise ValueError("invalid candidate, geometry, TRAIN gains or target")
    # Refuse noninteger boundaries: the reference splice validates actual
    # geometry instead of silently casting it. Nonordinary regions fall back.
    ordinary=all(
        not hasattr(c,"regions") and not getattr(c,"preserve_gravity",False)
        and all(isinstance(getattr(c,k,None),(int,np.integer))
                for k in ("t0","t1","c0","c1"))
        for c in components
    )
    need_support=bool(wanted & {11,12})
    need_sums=bool(wanted & {13,14,15})
    need_elements=bool(wanted & {16,17,18})
    membership=set(range(1,11))
    need_membership=bool(wanted & membership)
    counts=(_disjoint_support_counts(x,tuple(pool),components,taper)
            if ordinary and need_support else None)
    if not ordinary or (need_support and counts is None):
        full=np.stack([
            candidate_features(x,pool,components,prior,base,target,mask,taper=taper)[0]
            for mask in chosen_masks
        ])
        if wanted==set(range(N_FEATURES)):
            return full
        out=np.zeros_like(full)
        if columns:
            out[:,list(columns)]=full[:,list(columns)]
        return out
    out=np.zeros((len(chosen_masks),N_FEATURES),dtype=float)
    if wanted & {19,20,21,22}:
        if 19 in wanted:
            out[:,19]=np.mean((x-pool[0])**2)
        if 20 in wanted:
            out[:,20]=np.mean((x-pool[1])**2)
        if 21 in wanted:
            out[:,21]=np.mean((pool[0]-pool[1])**2)
        if 22 in wanted:
            out[:,22]=target_margin(base,target)
    for i,chosen in enumerate(chosen_masks):
        indices=list(chosen)
        selected=np.zeros(m,dtype=float)
        selected[indices]=1.
        if need_membership:
            out[i,1:11]=selected
        if need_support:
            support=np.sum(counts[:,indices],axis=1)/x.size
            if 11 in wanted:
                out[i,11]=np.mean(support)
            if 12 in wanted:
                out[i,12]=np.max(support)
        if need_sums:
            sums=np.sum(prior[:,indices],axis=1)
            if 13 in wanted:
                out[i,13]=np.min(sums)
            if 14 in wanted:
                out[i,14]=np.mean(sums)
            if 15 in wanted:
                out[i,15]=np.ptp(sums)
        if need_elements:
            elements=prior[:,indices].reshape(-1)
            if 16 in wanted:
                out[i,16]=np.min(elements)
            if 17 in wanted:
                out[i,17]=np.max(elements)
            if 18 in wanted:
                out[i,18]=np.mean(elements)
        if 0 in wanted:
            out[i,0]=len(chosen)/m
        if 23 in wanted:
            out[i,23]=np.mean(chosen)/(m-1)
        if 24 in wanted:
            out[i,24]=sum(selected[j]*selected[j+1] for j in range(m-1))/(m-1)
    if not np.isfinite(out).all():
        raise AssertionError("TRAIN-only candidate feature dimensions invalid")
    return out


@dataclass(frozen=True)
class CandidateTransferPrior:
    scaler: StandardScaler | None
    model: LogisticRegression | None
    constant: float | None
    n_fit: int
    joint_successes: int

    def predict(self, features: np.ndarray) -> np.ndarray:
        array=np.asarray(features,dtype=float)
        if array.ndim!=2 or array.shape[1]!=N_FEATURES or not np.isfinite(array).all():
            raise ValueError("expected finite candidate features [N,25]")
        if self.model is None:
            probability=np.full(len(array),float(self.constant),dtype=float)
        else:
            probability=self.model.predict_proba(
                self.scaler.transform(array)
            )[:,1]
        return np.clip(probability,1e-6,1-1e-6)


def fit_candidate_transfer_prior(
    features: np.ndarray,
    joint_success: np.ndarray,
) -> CandidateTransferPrior:
    X=np.asarray(features,dtype=float)
    y=np.asarray(joint_success)
    if (X.ndim!=2 or X.shape[1]!=N_FEATURES or not np.isfinite(X).all()
        or y.shape!=(len(X),) or not np.isin(y,(0,1)).all()):
        raise ValueError("TRAIN-only candidate examples and binary measured labels required")
    n=len(y)
    pos=int(np.sum(y))
    if not n or len(np.unique(y))<2:
        return CandidateTransferPrior(None,None,(pos+1)/(n+2),n,pos)
    scaler=StandardScaler()
    z=scaler.fit_transform(X)
    model=LogisticRegression(
        C=1.,class_weight="balanced",solver="liblinear",
        random_state=57,max_iter=600,
    ).fit(z,y.astype(int))
    return CandidateTransferPrior(scaler,model,None,n,pos)


class TransferAwareRanking:
    """Query-free callback compatible with the existing sparse core.

    Fixed logistic scoring is computed once per TEST window. Only the
    chronological *actually measured* D1/D2 probes can adapt subsequent
    candidate order. No D3/D4 data are passed into this object.
    """
    def __init__(
        self,
        source: np.ndarray,
        donors: Sequence[np.ndarray],
        components: Sequence,
        gains: np.ndarray,
        original_scores: np.ndarray,
        target: int,
        prior: CandidateTransferPrior,
        *,
        taper: int = 2,
        adaptive: bool = False,
        feature_mode: str = "cached",
    ):
        if feature_mode not in ("cached","reference"):
            raise ValueError("unknown candidate feature mode")
        self.feature_mode=feature_mode
        self.source=source
        self.donors=tuple(donors)
        self.components=components
        self.gains=gains
        self.original_scores=original_scores
        self.target=target
        self.prior=prior
        self.taper=taper
        self.adaptive=bool(adaptive)
        self.call_count=0
        self.max_feedback=0
        self._cached_masks=None
        self._base_logits=None
        self._membership=None
        self._mask_index=None
        self._prune_anchor=None

    def allow_transfer_preserving_deletion(self, current, subset) -> bool:
        """Bound total frozen TRAIN logit loss by 0.5 relative to the first
        verified mask, not the most recent deletion.

        The static ranker must have scored the compact candidates first.
        The 0.5 margin is frozen before independent TEST, not fitted on
        TEST. A zero-loss rule degenerates into no-pruning for distinct
        scores: all higher ranked candidates already failed. This policy
        is a surrogate preference, never a calibrated risk guarantee.
        Actual two-donor validity is measured by the search core.
        """
        if self.adaptive or self._mask_index is None:
            raise ValueError("deletion requires an initialized static ranker")
        a=tuple(current)
        b=tuple(subset)
        if a not in self._mask_index or len(b)!=len(a)-1 or not set(b)<set(a):
            raise ValueError("expected a scored mask and its one-deletion subset")
        if self._prune_anchor is None:
            self._prune_anchor=a
        if not set(a)<=set(self._prune_anchor):
            raise ValueError("pruning must remain within the initial verified mask")
        if b not in self._mask_index:
            return False
        return bool(self._base_logits[self._mask_index[b]] + 1e-12
                    >= self._base_logits[self._mask_index[self._prune_anchor]] - 0.5)

    def __call__(self,masks,old_scores,support,probes):
        self.call_count+=1
        n=len(masks)
        if (np.asarray(old_scores).shape!=(n,)
            or np.asarray(support).shape!=(n,)):
            raise ValueError("policy mask meta geometry mismatch")
        if self._cached_masks is None:
            self._cached_masks=tuple(masks)
            self._mask_index={mask:i for i,mask in enumerate(self._cached_masks)}
            if len(self._mask_index)!=n:
                raise ValueError("candidate masks must be unique")
            if n:
                if self.feature_mode=="cached":
                    features=candidate_feature_matrix(
                        self.source,self.donors,self.components,self.gains,
                        self.original_scores,self.target,masks,taper=self.taper,
                    )
                else:
                    features=np.stack([
                        candidate_features(
                            self.source,self.donors,self.components,
                            self.gains,self.original_scores,self.target,mask,
                            taper=self.taper,
                        )[0] for mask in masks
                    ])
                p=self.prior.predict(features)
                self._base_logits=np.log(p/(1-p))
                self._membership=np.stack([
                    np.asarray([int(j in mask) for j in range(10)])
                    for mask in masks
                ])
            else:
                self._base_logits=np.empty(0)
                self._membership=np.empty((0,10),dtype=int)
        elif tuple(masks)!=self._cached_masks:
            raise ValueError("candidate set cannot change after first ranking")
        scores=self._base_logits.copy()
        if self.adaptive and probes and n:
            counted=0
            for evidence in probes:
                if evidence.donor_index not in (0,1):
                    raise ValueError("unseen donor probe leaked into adaptive policy")
                sample=np.asarray([
                    int(j in evidence.components) for j in range(10)
                ])
                hamming=np.sum(self._membership!=sample[None],axis=1)
                sign=1. if evidence.targeted_flip else -1.
                scores+=2.*sign*np.exp(-hamming/1.5)/len(probes)
                counted+=1
            self.max_feedback=max(self.max_feedback,counted)
        return scores


def match_size_schedule(masks, learned_scores):
    """Keep the learned size at each rank, break ties within size by profile.

    The search core supplies masks in deterministic maximin order. Refill
    each size's slots from that order. This negative control has access to
    exactly the same learned scores, but discards within-size preferences.
    """
    from collections import defaultdict, deque

    scores = np.asarray(learned_scores, dtype=float)
    if scores.shape != (len(masks),) or not np.isfinite(scores).all():
        raise ValueError("one finite score per mask required")
    queues = defaultdict(deque)
    for i, mask in enumerate(masks):
        queues[len(mask)].append(i)
    output = np.empty(len(masks), dtype=float)
    for rank, i in enumerate(np.argsort(-scores, kind="stable")):
        output[queues[len(masks[i])].popleft()] = -rank
    return output
