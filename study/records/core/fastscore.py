"""Exact tie-grouped ROC and non-interpolated micro AP on the 256 grid.
The uint16 panel evaluator uses panel_metrics.pooled instead.
"""
import numpy as np, torch
def metrics(y,p,device='cuda',budgets=(.005,.01,.02),parents=None,draws=2000,seed=9187):
    y=np.asarray(y);p=np.asarray(p)
    if y.shape!=p.shape or p.size>=2**31 or not np.isfinite(p).all() or not np.isin(y,[0,1]).all():
        raise ValueError('score vectors')
    a=torch.as_tensor(np.ascontiguousarray(p),device=device).flatten()
    b=torch.as_tensor(np.ascontiguousarray(y,dtype=bool),device=device).flatten()
    score,idx=torch.sort(a,descending=True)
    hit=b[idx]
    if parents is not None:
        import cluster
        boot=cluster.ordered(score,idx,hit,parents,draws=draws,seed=seed)
    del idx,b,a
    n=score.numel()
    tp=hit.cumsum(0,dtype=torch.int32)
    end=torch.ones(n,dtype=torch.bool,device=device)
    end[:-1]=score[:-1]!=score[1:]
    loc=end.nonzero().flatten()
    del end,hit
    t=tp[loc];del tp
    f=(loc+1).int()-t
    P,N=int(t[-1]),int(f[-1])
    if not P or not N:raise ValueError('both classes needed')
    added=torch.diff(t,prepend=t.new_zeros(1))
    ap=(added.double()*t/(loc+1)).sum().item()/P
    out=dict(npos=P,nneg=N,ap=ap,budgets={})
    for bgt in budgets:
        if not 0<bgt<1:raise ValueError('budget')
        target=bgt*N
        # Search floor(target) as an integer to avoid fp32 rounding near a tie.
        j=int(torch.searchsorted(f,int(np.floor(target)),right=True))
        f0=int(f[j-1]) if j else 0
        t0=int(t[j-1]) if j else 0
        frac=(target-f0)/(int(f[j])-f0)
        h=t0+frac*(int(t[j])-t0)
        out['budgets'][str(bgt)]=dict(precision=h/(h+target) if h+target else None,
              recall=h/P,tie_fraction=frac,feasible_recall=t0/P,achieved_fpr=f0/N,
              feasible_precision=t0/(f0+t0) if f0+t0 else None,
              feasible_threshold=float(score[loc[j-1]]) if j else None,
              boundary_score=float(score[loc[j]]))
    if parents is not None:
        if abs(boot[0]-out['budgets']['0.01']['recall'])>1.e-10:raise AssertionError('bootstrap point')
        return out,boot
    return out
def calibrate(y,p):
    if p.shape!=y.shape or not np.isfinite(p).all():raise ValueError('arrays')
    gp=y.sum((1,2))
    curve={}
    for k in range(10,91,5):
        t=k/100;pred=p>=t
        den=pred.sum((1,2))+gp
        both=(pred&y).sum((1,2))
        g=den>0
        if not g.any():raise ValueError('all-empty')
        curve[t]=float((2.*both[g]/den[g]).mean())
    return dict(threshold=max(curve,key=lambda t:(curve[t],-t)),curve=curve,n=len(y))
def deploy(y,p,t):
    pos=p>=t
    g=y.sum((1,2));k=pos.sum((1,2))
    tp=(pos&y).sum((1,2))
    den=k+g
    keep=den>0
    G=int(g.sum());K=int(k.sum());T=int(tp.sum())
    return dict(dice_macro=float((2.*tp[keep]/den[keep]).mean()) if keep.any() else None,
                n=len(y),n_scored=int(keep.sum()),empty=int((~keep).sum()),
                dice_micro=(2*T/(K+G)) if G+K else None,
                fpr=(K-T)/(y.size-G),precision=T/K if K else None,recall=T/G if G else None,
                tp=T,fp=K-T,fn=G-T,predicted=K,threshold=t)
