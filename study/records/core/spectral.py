"""Exploratory paired response detector on the development validation folds.
The scale rule and all model fits consume only source parameters, source masks, and target RGB."""
import numpy as np,torch,json
from torch.nn import functional as F
from pathlib import Path
import ruler as ru, ridge, scalecheck as sc, material as m, anchors, intervention as it
from scipy.optimize import nnls
def select_scale(tx,sel):
    sk=[]
    for i in range(0,len(sel),8):
        v,b,_,_=ridge.signature(ru.tensors(tx[sel[i:i+8]])).unbind(2)
        sk.append((v.square()-b.square()).mean((2,3)))
    a=torch.cat(sk).cpu().numpy()
    val=a.mean(0)
    eligible=np.flatnonzero(val>0)
    index=int(eligible[0]) if len(eligible) else int(np.argmax(val))
    return index,dict(energy=val.astype(float).tolist(),sem=(a.std(0)/np.sqrt(len(a))).astype(float).tolist(),index=index)
def bank(tx,tid,masks,mids):
    order=ru.perm(tid,'scene')[:64]
    t,log=select_scale(tx,order)
    items=ru.build(tx,tid,masks,mids,backgrounds=order)
    for a in items:
        r=(2**t)*(.55,.75,1.,1.35)[ru.R.index(a['width'])]
        gen=np.random.default_rng(a['seed'])
        c=ru.draw(masks[a['mask']],gen)
        p,y=ru.laminate(a['base'],c,r,a['alpha'],gen)
        a.update(width=r,probe=p,core=y)
    return items,t,log
def phi(net,x,index):
    v,b,nv,nb=ridge.signature(x).unbind(2)
    rag=[min(4,max(0,index+j)) for j in (-1,0,1)]
    g=x.mean(1,True)
    win=min(63,2**(index+3)-1)
    avg=sc.smooth(g,win)
    sd=(sc.smooth(g*g,win)-avg.square()).clamp_min(.0004).sqrt()
    f=[v[:,[index]],v[:,rag].mean(1,True),nv[:,[index]],v[:,[rag[-1]]],v[:,[rag[0]]],
       1-g,avg-g,((avg-g)/sd).clamp(-5,5),sc.smooth(avg-g,2*(2**index//2)+1)]
    q=(sc.multiscale(net,x)/5).clamp(-5,5)
    f.extend([q,q.amax(1,True)])
    return torch.cat(f,1)
def inputs(net,items,t):
    proc=lambda net,x:phi(net,x,t)
    p,n=ru.paired(net,items,n=128,fn=proc)
    xx=np.stack([a['base'] for a in items])
    u=ru.extract(net,xx,np.ones(xx.shape[:3],bool),512,311,fn=proc)
    return [x.detach().cpu().numpy().reshape(-1,x.shape[-1]).astype('float64') for x in (p,n,u)]
def solve(p,n,u,arm='paired',sub=None):
    K=p.shape[-1]
    if sub is None:sub=list(range(K))
    p,n,u=[x[:,sub] for x in (p,n,u)]
    scale=u.std(0).clip(1.e-5)
    if arm=='shuffle':n=np.roll(n,len(n)//2,axis=0)
    delta=(p-n)/scale
    d=delta.mean(0)
    A=np.cov((u/scale).T)
    B=np.cov(delta.T)
    if arm=='unlinked':B=np.cov((p/scale).T)+np.cov((n/scale).T)
    if arm=='null_only':B=0
    if arm=='absolute':d=(p.mean(0)-u.mean(0))/scale;B=np.cov((p/scale).T)
    Q=np.atleast_2d(A+B)+.1*np.eye(len(sub))
    root=np.linalg.cholesky(Q)
    w,err=nnls(root.T,np.linalg.solve(root,d))
    out=np.zeros(K)
    out[sub]=w/scale
    if not np.any(w):out[9]=1
    return out
def fit(net,items,t):
    p,n,u=inputs(net,items,t)
    W={}
    for name,j in [('scale',0),('neighbor',1),('zscore',2),('fine',4),('wide',3),('contrast',6),('smoothed',8),('anchor',9)]:
        W[name]=np.eye(p.shape[-1])[j]
    for k in ('paired','unlinked','shuffle','null_only','absolute'):
        W[k]=solve(p,n,u,k)
        W[k+'_photo']=solve(p,n,u,k,range(9))
    return W
@torch.no_grad()
def evals(net,xy,t,W):
    x,y=xy
    w=torch.as_tensor(np.stack(list(W.values())).T,dtype=torch.float32,device='cuda')
    arr=[]
    for i in range(0,len(x),8):
        f=phi(net,ru.tensors(x[i:i+8]),t)
        arr.append((f.permute(0,2,3,1)@w).permute(3,0,1,2).contiguous().cpu().numpy())
    scores=np.concatenate(arr,axis=1)
    return {k:it.at_fpr_fast(y,val)['recall_at_fpr_1pct'] for k,val in zip(W,scores)}
def run(C,out,progress):
    rows={}
    for r,d in C.items():
        anchors.setup(0)
        progress.update(route=r,stage='scale')
        a,t,cal=bank(d['tx'],d['tid'],d['xy'][1],d['ids'])
        net=ru.prepnet(d['state'])
        progress.update(stage='fit',index=t)
        W=fit(net,a,t)
        progress.update(stage='score')
        rows[str(r)]=dict(cal=cal,weights={k:w.tolist() for k,w in W.items()},tv=evals(net,d['tv'],t,W))
        Path(out).write_text(json.dumps(rows,indent=2))
    return rows
