"""Exact, fixed-model, parent bootstrap for micro recall at a pixel FPR.
No score quantization. Locate the weighted boundary block without expanding
resampled images. Then pool all pixels tied at the boundary, even across blocks.
The same multinomial counts are used by every source, arm and seed for a target.
"""
import torch,numpy as np
def counts(parents,draws=2000,seed=9187):
    keys=sorted(set(parents));mapping={k:i for i,k in enumerate(keys)}
    k=len(keys)
    if k<2:raise ValueError('need two parent groups')
    w=np.random.default_rng(seed).multinomial(k,np.repeat(1/k,k),size=draws)
    return np.array([mapping[x] for x in parents],np.int64),np.vstack([np.ones((1,k),np.int64),w])
@torch.no_grad()
def ordered(score,order,hits,parents,*,draws=2000,seed=9187,b=.01,step=2048):
    # Inputs descend in score, with hits in that order and indices into the original batch.
    col,w=counts(parents,draws,seed)
    n=len(score); m=len(parents); k=w.shape[1]
    if n%m or n>=2**31 or n<1 or not 0<b<1 or step<1:raise ValueError('regular grids only')
    dev=score.device
    ww=torch.as_tensor(w,dtype=torch.long,device=dev)
    ids=torch.as_tensor(col,device=dev)
    tag=ids[order//(n//m)].int()
    size=(n+step-1)//step
    pad=size*step-n
    key=torch.nn.functional.pad(tag,(0,pad)).reshape(-1,step).long()
    def accum(mask):
        z=torch.zeros((size+1,k),dtype=torch.int32,device=dev)
        v=torch.nn.functional.pad(mask.to(torch.int32),(0,pad)).reshape(-1,step)
        z[1:].scatter_add_(1,key,v)
        return z.cumsum(0,dtype=torch.int32)
    neg=accum(~hits)
    pos=accum(hits)
    del key
    P=(ww*pos[-1]).sum(1)
    N=(ww*neg[-1]).sum(1)
    ok=(P>0)&(N>0)
    if not bool(ok[0]):raise ValueError('no valid observed sample')
    v=ww[ok]
    target=N[ok].double()*b
    def prev(table,idx):return (v*table[idx]).sum(1)
    lo=torch.zeros_like(target,dtype=torch.long)
    hi=torch.full_like(lo,size)
    for _ in range(size.bit_length()):
        ix=(lo+hi)//2
        side=prev(neg,ix)>target
        lo,hi=torch.where(side,lo,ix),torch.where(side,ix,hi)
    offsets=torch.arange(step,device=dev)
    z=lo[:,None]*step+offsets
    zp=z.clamp_max(n-1)
    inc=(~hits[zp])*(z<n)*v.gather(1,tag[zp].long())
    over=inc.cumsum(1)+prev(neg,lo)[:,None]>target[:,None]
    idx=lo*step+over.int().argmax(1)
    if not bool(over.any(1).all()):raise AssertionError('search block')
    del z,zp,inc,over
    q=-score[idx]
    rev=-score
    i0=torch.searchsorted(rev,q)
    i1=torch.searchsorted(rev,q,right=True)
    del rev
    def at(i):
        xi=i//step
        px=xi[:,None]*step+offsets
        clipped=px.clamp_max(n-1)
        nw=v.gather(1,tag[clipped].long())*(px<i[:,None])
        yes=hits[clipped]
        return prev(neg,xi)+(nw*(~yes)).sum(1),prev(pos,xi)+(nw*yes).sum(1)
    f0,t0=at(i0)
    f1,t1=at(i1)
    if not bool(((f1>target)&(f0<=target)).all()):raise AssertionError('invalid tie')
    frac=(target-f0)/(f1-f0)
    vals=torch.full((draws+1,),float('nan'),dtype=torch.float64,device=dev)
    vals[ok]=(t0+frac*(t1-t0))/P[ok]
    return vals.cpu().numpy()
