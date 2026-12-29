"""Streamed metrics for the prospective panel. The declared score is uint16
on [0,65535], rounded to nearest after averaging all overlapping windows.
Ties at that stored score are exact. This is NOT exact AP on float32 outputs.
Source calibration and fixed-threshold deployment use continuous predictions.
"""
import numpy as np
BINS=65536
def encode(p):
    if not np.isfinite(p).all() or np.min(p)<0 or np.max(p)>1:raise ValueError('probabilities')
    return np.rint(np.asarray(p,np.float64)*(BINS-1)).astype(np.uint16)
def histogram(y,p,use=None):
    y=np.asarray(y,bool);p=np.asarray(p)
    if y.shape!=p.shape or (use is not None and use.shape!=y.shape):raise ValueError('shape')
    h=np.zeros((2,BINS),np.int64)
    g=y.ravel();s=p.ravel();mask=use.ravel() if use is not None else None
    for off in range(0,len(g),2**20):
        sl=slice(off,off+2**20)
        idx=encode(s[sl]).astype(np.int32)+g[sl].astype(np.int32)*BINS
        if use is not None:idx=idx[mask[sl]]
        h+=np.bincount(idx,minlength=BINS*2).reshape(2,-1)
    if h.max()>np.iinfo('uint32').max:raise OverflowError('one parent histogram')
    return h.astype('uint32')
def pooled(h,budgets=(.005,.01,.02)):
    h=np.asarray(h)
    if h.shape!=(2,BINS) or h.min()<0:raise ValueError('histogram')
    q=np.flatnonzero(h.sum(axis=0))[::-1]
    fp,tp=np.cumsum(h[:,q],axis=1,dtype=np.int64)
    if not len(fp) or min(tp[-1],fp[-1])==0:raise ValueError('both classes required')
    P,N=int(tp[-1]),int(fp[-1])
    ap=np.sum((h[1,q]/P)*(tp/(fp+tp)))
    out=dict(npos=P,nneg=N,ap=float(ap),budgets={})
    for b in budgets:
        if not 0<=b<1:raise ValueError('budget')
        at=b*N
        j=int(np.searchsorted(fp,at,side='right'))
        lo=int(fp[j-1]) if j else 0
        hits=int(tp[j-1]) if j else 0
        a=(at-lo)/(int(fp[j])-lo)
        t=hits+a*(int(tp[j])-hits)
        out['budgets'][str(b)]=dict(precision=float(t/(t+at)) if t+at else None,recall=float(t/P),
            tie_fraction=float(a),feasible_recall=hits/P,feasible_fpr=lo/N,
            feasible_precision=hits/(lo+hits) if lo+hits else None,threshold=int(q[j-1]) if j else BINS)
    return out
def cluster_curve(hist,group,*,draws=2000,seed=9187,b=.01):
    """Return [observed, replicate1,...] recall. The same parent ordering,
    seed and group assignment are mandatory for every arm and source model.
    Internally index reversed cumulative counts by binary search per draw.
    """
    if len(hist)!=len(group) or not 0<b<1:raise ValueError('inputs')
    keys=sorted(set(group))
    if len(keys)<2:raise ValueError('need >=2 clusters')
    loc={k:j for j,k in enumerate(keys)}
    stack=np.zeros((2,len(keys),BINS),np.int64)
    for k,h in zip(group,hist):stack[:,loc[k]]+=h[:,::-1]
    np.cumsum(stack,axis=2,out=stack)
    rng=np.random.default_rng(seed)
    w=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=draws)
    w=np.vstack((np.ones((1,len(keys)),np.int64),w))
    N=w@stack[0,:,-1]; P=w@stack[1,:,-1]
    usable=(N>0)&(P>0)
    v=w[usable]
    target=b*N[usable]
    def count(cls,index):
        return np.einsum('ij,ij->i',v,stack[cls,:,index],dtype=np.int64)
    a=np.zeros(len(target),int);z=np.full_like(a,BINS-1)
    while (a<z).any():
        mid=(a+z)//2
        keep=count(0,mid)>target
        z=np.where(keep,mid,z);a=np.where(keep,a,mid+1)
    before=np.maximum(0,a-1)
    prevneg=np.where(a==0,0,count(0,before))
    prevpos=np.where(a==0,0,count(1,before))
    alpha=(target-prevneg)/(count(0,a)-prevneg)
    values=np.full(draws+1,np.nan)
    values[usable]=(prevpos+alpha*(count(1,a)-prevpos))/P[usable]
    return values
def paired_summary(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError('paired model arrays')
    d=a-b
    avg=d.mean(axis=0)
    valid=avg[1:][np.isfinite(avg[1:])]
    if not np.isfinite(avg[0]):raise ValueError('observed panel lacks a class')
    res=dict(n_models=len(a),n_resamples=len(avg)-1,usable=len(valid),
             mean_A=float(a[:,0].mean()),mean_B=float(b[:,0].mean()),delta=float(avg[0]),
             individual=d[:,0].tolist())
    if len(valid)==len(avg)-1:
        res['ci95']=np.quantile(valid,[.025,.975]).tolist()
        res['ci975']=np.quantile(valid,[.0125,.9875]).tolist()
    else:res['warning']='Incomplete resamples. No positive claim.'
    return res
