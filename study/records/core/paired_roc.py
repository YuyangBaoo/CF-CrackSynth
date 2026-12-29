"""Paired cluster bootstrap for a frozen evaluation cohort, with exact tie handling.

Each arm is a mapping from identical (source, seed) keys to a mapping of
unique parent/inspection IDs to (binary_reference, score) pairs. Provide the
same eligible pixels in the same order for every arm. Repeated tiles must
already be merged. Resampling conditions on the given models and source set.
Use one cohort at a time and report variation by seed separately.
"""
import numpy as np

def _prepare(data,keys):
    # Descending scores per cluster, split by label. Negation converts to
    # ascending order. Never create a new operating point within a score tie.
    a=[];b=[]
    for key in keys:
        y,s=data[key]
        y=np.asarray(y).ravel()
        s=np.asarray(s,dtype=np.float64).ravel()
        if not (s.shape==y.shape and s.size and np.isin(y,[0,1]).all()
                and np.isfinite(s).all() and s.min()>=0 and s.max()<=1):
            raise ValueError('expected aligned binary GT and probability arrays')
        y=y.astype(bool)
        a.append(np.sort(-s[y]))
        b.append(np.sort(-s[~y]))
    return a,b

def _recall(ready,weight,budget):
    # Find the (floor(B)+1)-st background pixel in each resample in descending
    # score order, then interpolate true-positive counts at this tie. Search
    # the active *observed* negative values, never a prescribed score grid.
    pos,neg=ready
    P=weight@np.array([len(t) for t in pos],np.int64)
    N=weight@np.array([len(t) for t in neg],np.int64)
    if not (np.all(P>0) and np.all(N>0)):
        raise ValueError('one or more resamples lack a class; report this and redesign the sampling unit')
    if not 0<=budget<1:raise ValueError('FPR must be in [0,1)')
    target=budget*N
    values=np.unique(np.concatenate(neg))
    lo=np.zeros(len(weight),np.int64)
    hi=np.full(len(weight),len(values)-1,np.int64)
    def counts(lists,q,side):
        out=np.zeros(len(weight),np.int64)
        for i,v in enumerate(lists):
            if len(v):
                out+=np.searchsorted(v,q,side=side)*weight[:,i]
        return out
    while (lo<hi).any():
        mid=(lo+hi)//2
        choose=counts(neg,values[mid],'right')>target
        hi=np.where(choose,mid,hi)
        lo=np.where(choose,lo,mid+1)
    t=values[lo]
    fp_a=counts(neg,t,'left');fp_b=counts(neg,t,'right')
    tp_a=counts(pos,t,'left');tp_b=counts(pos,t,'right')
    if not np.all((fp_a<=target)&(fp_b>target)):raise ArithmeticError('tie search failed')
    w=(target-fp_a)/(fp_b-fp_a)
    return (tp_a+w*(tp_b-tp_a))/P

def paired(arms,reference,challenger,budget=.01,draws=2000,seed=9187):
    """A percentile interval per control. Mirrors the proposed two primary tests.
    Reference code for an in-memory cohort. Report both 95 and 97.5% intervals.
    A single common vector of parent multiplicities is used across models.
    """
    reference=list(reference)
    if (len(set(reference))!=len(reference) or not reference or challenger in reference or
        set(arms)!={challenger,*reference} or draws<2):
        raise ValueError('expected all distinct predeclared arms and >=2 draws')
    models=list(arms[challenger])
    if not models:raise ValueError('no model pairs')
    keys=list(arms[challenger][models[0]])
    if len(keys)<2:raise ValueError('need at least two clusters')
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(keys),np.ones(len(keys))/len(keys),size=draws)
    counts=np.vstack((np.ones(len(keys),dtype=np.int64),counts)).astype(np.int64)
    z={};detail={}
    for arm,items in arms.items():
        if set(items)!=set(models):raise ValueError('model keys differ')
        results=[]
        for model in models:
            rows=items[model]
            if set(rows)!=set(keys):raise ValueError('missing or extra cluster')
            base=arms[challenger][models[0]]
            if any(not np.array_equal(rows[k][0],base[k][0]) for k in keys):
                raise ValueError('inconsistent ground truth across models')
            results.append(_recall(_prepare(rows,keys),counts,budget))
        z[arm]=np.mean(np.stack(results),axis=0)
        detail[arm]={str(key):float(res[0]) for key,res in zip(models,results)}
    res={}
    for key in reference:
        diff=z[challenger]-z[key]
        res[key]=dict(delta=float(diff[0]),ci95=np.quantile(diff[1:],[.025,.975]).tolist(),
                      ci975=np.quantile(diff[1:],[.0125,.9875]).tolist())
    return dict(draws=draws,seed=seed,clusters=len(keys),budget=budget,challenger=challenger,
                means={k:float(s[0]) for k,s in z.items()},by_model=detail,comparisons=res)
