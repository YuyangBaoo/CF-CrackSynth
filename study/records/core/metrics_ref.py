"""Reference calculations on ONE route and ONE model seed. Evaluation only.
Use validation data to set deployment thresholds. Matched empirical budgets are
retrospective comparisons on frozen predictions. Do not feed them back into training.
"""
import numpy as np
from scipy import ndimage as ndi

def _ratio(a,b):
    return float(a/b) if b else float('nan')

def _scores(y,score):
    y=np.asarray(y)
    s=np.asarray(score)
    if y.shape!=s.shape or not y.size or not np.isfinite(s).all() or not np.isin(y,[0,1]).all():
        raise ValueError('same nonempty shape, binary labels and finite scores required')
    return y.astype(bool,copy=False),s

def boundary_match(pred,gt,radius=2):
    """Two-sided boundary with a cross structuring element, as in legacy extraction.
    Returns counts, P, R, F1. Both empty -> undefined. One empty -> F1 zero.
    When averaging by image report the count of excluded all-empty boundaries.
    """
    p,g=_scores(pred,gt)
    if p.ndim!=2 or not np.isin(g,[0,1]).all() or not isinstance(radius,int) or radius<0:
        raise ValueError('binary 2D masks, radius is an integer >= 0')
    def contour(x): return ndi.binary_dilation(x)&ndi.binary_dilation(~x)
    def widen(x): return ndi.binary_dilation(x,iterations=radius) if radius else x
    pb,gb=contour(p),contour(g.astype(bool))
    npb,ngb=int(pb.sum()),int(gb.sum())
    mp,mg=int((pb&widen(gb)).sum()),int((gb&widen(pb)).sum())
    precision,recall=_ratio(mp,npb),_ratio(mg,ngb)
    f1=(2*precision*recall/(precision+recall)) if mp and mg else (0.0 if npb+ngb else np.nan)
    return dict(n_pred=npb,n_gt=ngb,matched_pred=mp,matched_gt=mg,precision=precision,recall=recall,f1=f1)

def centerline_match(pred,gt):
    """Binary clDice. No smoothing over a second harmonic mean.
    For a dataset with ignored pixels, define their treatment before calling
    this fully observed 2D reference. Do not concatenate different images."""
    from skimage.morphology import skeletonize
    p,g=_scores(pred,gt)
    if p.ndim!=2 or not np.isin(g,[0,1]).all():
        raise ValueError('binary 2D masks required')
    g=g.astype(bool,copy=False)
    sp,sg=(skeletonize(np.ascontiguousarray(x)) for x in (p,g))
    a,b=int(sp.sum()),int(sg.sum())
    ua,ub=int((sp&g).sum()),int((sg&p).sum())
    tp,ts=_ratio(ua,a),_ratio(ub,b)
    val=2*tp*ts/(tp+ts) if ua and ub else (0. if a+b else np.nan)
    return dict(n_pred=a,n_gt=b,matched_pred=ua,matched_gt=ub,tprec=tp,tsens=ts,cldice=val)

def pixel_operating_point(gt,score,threshold):
    """Micro statistics on the specified non-ignored pixels, no tolerance."""
    g,s=_scores(gt,score)
    pred=s>=threshold
    tp=int((pred&g).sum()); fp=int((pred&~g).sum())
    pos=int(g.sum()); neg=int(g.size-pos)
    return dict(tp=tp,fp=fp,npos=pos,nneg=neg,precision=_ratio(tp,tp+fp),
                recall=_ratio(tp,pos),fpr=_ratio(fp,neg),dice=_ratio(2*tp,pos+tp+fp))

def at_fpr(gt,score,budget=0.01):
    """Exact grouped-score ROC interpolation at a specified MICRO FPR.
    Use a deterministic sensitivity analysis at the largest feasible point.
    Precision at interpolation is derived from interpolated counts. A score tie
    is included fractionally for description only, never used to set a threshold.
    Reference implementation for data that fit RAM. Store sufficient score/count
    pairs in sorted chunks and merge for large datasets. Never compare subsamples
    selected by GT. Undefined AP/ROC for a missing class is an explicit error.
    """
    g,s=_scores(gt,score)
    g=g.ravel(); s=s.ravel()
    if not np.issubdtype(s.dtype,np.floating):s=s.astype(np.float64)
    p=int(g.sum()); n=int(g.size-p)
    if not (p and n and 0<=budget<=1):raise ValueError('both classes and a valid FPR budget required')
    order=np.argsort(-s,kind='stable')
    ss=s[order]
    ends=np.r_[np.flatnonzero(ss[1:]!=ss[:-1]),g.size-1]
    tp=np.r_[0,np.cumsum(g[order],dtype=np.int64)[ends]]
    fp=np.r_[0,ends+1]-tp
    thresholds=np.r_[np.inf,ss[ends]]
    ap=float(np.dot(np.diff(tp)/p,tp[1:]/(tp[1:]+fp[1:])))
    target=budget*n
    k=int(np.searchsorted(fp,target,side='right')-1)
    w=0.0 if k+1==len(fp) else float((target-fp[k])/(fp[k+1]-fp[k]))
    hits=float(tp[k]) if not w else float((1-w)*tp[k]+w*tp[k+1])
    return dict(npos=p,nneg=n,budget=budget,ap=ap,precision=_ratio(hits,hits+target),
                recall=hits/p,tie_fraction=w,feasible_threshold=float(thresholds[k]),
                achieved_fpr=float(fp[k]/n),feasible_recall=float(tp[k]/p),
                feasible_precision=_ratio(tp[k],tp[k]+fp[k]))

def component_candidates(score,gt,tau_low,area=16,gt_area=8,tol=3,overlap=0.10):
    """Secondary proposal metric, distinct from the paper's legacy FROC.
    Fixed proposals before looking at GT. GT is only used for overlap edges.
    All areas in pixels on one common predeclared evaluation grid.
    """
    g,s=_scores(gt,score)
    if g.ndim!=2 or min(area,gt_area)<1 or not 0<overlap<=1 or tol<0:
        raise ValueError('invalid proposal parameters')
    def components(mask,floor):
        labels,n=ndi.label(mask,structure=np.ones((3,3),bool))
        counts=np.bincount(labels.ravel())
        return [labels==i for i in range(1,n+1) if counts[i]>=floor]
    props=components(s>=tau_low,area)
    truth=components(g,gt_area)
    bands=[ndi.binary_dilation(a,iterations=tol) if tol else a for a in truth]
    out=[]
    for cand in props:
        score95=float(np.quantile(s[cand],.95))
        matches=[i for i,t in enumerate(truth) if (t&cand).sum()>=overlap*t.sum()
                       and (cand&bands[i]).sum()>=overlap*cand.sum()]
        out.append((score95,matches))
    return len(truth),out

def ranked_froc(records,budgets=(1,2,3,4,5,6)):
    """Each record comes from component_candidates. One-to-one maximum matching.
    Add score ties as a group, compute a staircase. No extrapolation. An empty
    queue is a valid choice at zero FP. Flag under-filled proposal ranges.
    """
    records=list(records)
    if not records:raise ValueError('a nonempty image list is required')
    nimages=len(records)
    total=sum(ng for ng,_ in records)
    if not total:raise ValueError('no eligible GT components')
    arr=[]
    for i,(ng,props) in enumerate(records):
        for score,edges in props:
            if not np.isfinite(score) or any(not 0<=e<ng for e in edges): raise ValueError('bad proposal')
            arr.append((score,[(i,e) for e in sorted(set(edges))]))
    arr.sort(key=lambda x:-x[0])
    owners={}
    def augment(pred,seen):
        for key in arr[pred][1]:
            if key in seen: continue
            seen.add(key)
            if key not in owners or augment(owners[key],seen):
                owners[key]=pred
                return True
        return False
    points=[(0.,0.,0.)]
    for j,(score,edges) in enumerate(arr):
        augment(j,set())
        if j+1==len(arr) or arr[j+1][0]!=score:
            nt=len(owners)
            points.append(((j+1-nt)/nimages,nt/total,(j+1)/nimages))
    out=[]
    for b in budgets:
        if not np.isfinite(b) or b<0:raise ValueError('nonnegative budgets required')
        fp,r,q=max((p for p in points if p[0]<=b),key=lambda x:(x[1],-x[0]))
        out.append(dict(allowance=b,achieved_fppi=fp,recall=r,proposals_per_image=q,
                        covered=bool(points[-1][0]>=b)))
    return dict(nimages=nimages,n_gt=total,curve=points,summary=out)
