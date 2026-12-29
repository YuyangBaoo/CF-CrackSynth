"""Training-free readout on a frozen model. Label-free on the target side.
No evaluation code is called here. At the cap K=64 the 4 x 4 grid is balanced.
The paired mean uses the two *marginal* averages exactly. The angular control
depends on correspondence. All controls use the same 64 target RGB images.
"""
from pathlib import Path
import json,hashlib,time
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import nnls
import spectral as sp, ruler as ru, scalecheck as sc, ridge, material as m, scenes
BASE=('probe','ridge','brightness','pyramid','equal','photo','net_only','native_mean','angular','permuted','response_noise')
CONTROLS=BASE+('fixed_width',)
# A smaller set for external evaluation; set comparisons in the protocol before opening the panel.
EXTERNAL=('probe','ridge','photo','angular','permuted')
def response(p,n,u,arm,channels=None):
    K=p.shape[1]
    if channels is None:channels=list(range(K))
    p,n,u=[x[:,channels] for x in (p,n,u)]
    s=u.std(0).clip(1e-5)
    L=(u-u.mean(0))/s
    Q=np.cov(L.T)+.1*np.eye(len(channels))
    # Same pixel marginals, alternative ordering only.
    if arm=='permuted':n=np.roll(n,len(n)//2,axis=0)
    if arm=='response_noise':Q+=np.cov(((p-n)/s).T)
    R=np.linalg.cholesky(Q)
    d=(p.mean(0)-(u if arm=='native_mean' else n).mean(0))/s
    if arm in ('angular','permuted'):
        a=np.linalg.solve(R,((p-n)/s).T).T
        z=(a/np.linalg.norm(a,axis=1,keepdims=True).clip(1e-8)).mean(0)
    else:z=np.linalg.solve(R,d)
    w,error=nnls(R.T,z)
    norm=np.linalg.norm(R.T@w)
    out=np.zeros(K)
    if norm>1.e-12:out[channels]=w/s/norm
    return out
def inputs(net,items,t):
    return sp.inputs(net,items,t)
def basis(net,x,t):
    v,b,nv,nb=ridge.signature(x).unbind(2)
    rag=[min(4,max(0,t+j)) for j in (-1,0,1)]
    g=x.mean(1,True)
    win=min(63,2**(t+3)-1)
    avg=sc.smooth(g,win)
    sd=(sc.smooth(g*g,win)-avg.square()).clamp_min(.0004).sqrt()
    f=[v[:,[t]],v[:,rag].mean(1,True),nv[:,[t]],v[:,[rag[-1]]],v[:,[rag[0]]],
       1-g,avg-g,((avg-g)/sd).clamp(-5,5),sc.smooth(avg-g,2*(2**t//2)+1)]
    q=(sc.multiscale(net,x)/5).clamp(-5,5)
    f.extend([q,q.amax(1,True)])
    return torch.cat(f,1)
def reliability(p,n,u,w):
    # Finite-bank diagnostic for a fixed direction, not a sampling CI.
    b=(n@w).reshape(64,-1).mean(1)
    a=(p@w).reshape(64,-1).mean(1)
    vi=float(a.var(ddof=1)+b.var(ddof=1))
    vp=float((a-b).var(ddof=1))
    return dict(raw_mean_shift=float((a-b).mean()),scene_variance=vp,mean_permutation_variance=vi,
                variance_ratio=vp/vi if vi>0 else None,
                support_fraction=float(((p@w)>(n@w)).mean()),
                n_native=int(len(u)),n_pairs=int(len(p)),n_scenes=len(b))
def spec(u,w):
    # Reference 0.5 corresponds to the native RGB training 99th percentile.
    # This is a score link, not a calibrated probability or a target-FPR claim.
    w=np.asarray(w,dtype='float64')
    s=u@w
    sd=s.std()
    if sd<1.e-8:
        w=np.zeros_like(w);w[9]=1.
        s=u@w;sd=max(1.e-5,float(s.std()))
        fallback=True
    else:fallback=False
    q=float(np.quantile(s,.99,method='linear'))
    return dict(w=w.tolist(),center=q,sd=float(sd),fallback=fallback)
def metadata(items):
    def fingerprint(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    return [dict(uid=v['uid'],origin=v['origin'],seed=int(v['seed']),width=float(v['width']),
                 opacity=float(v['alpha']),core_count=int(v['core'].sum()),base=fingerprint(v['base']),
                 core=fingerprint(v['core']),probe=fingerprint(v['probe'])) for v in items]
def fixed(items,masks):
    out=[]
    for a in items:
        gen=np.random.default_rng(a['seed'])
        c=ru.draw(masks[a['mask']],gen)
        # At t=0 the bank has width .55,.75,1,1.35. Recover its ordinal even after a scale choice.
        r=next(w for w in (.55,.75,1.,1.35) if any(np.isclose(a['width'],w*2**i) for i in range(5)))
        p,y=ru.laminate(a['base'],c,r,a['alpha'],gen)
        out.append(dict(a,width=r,probe=p,core=y))
    return out
def make_bank(tx,tid,masks,mids):
    if len(set(tid))!=len(tid) or len(tx)!=len(tid) or len(mids)!=len(masks):raise ValueError('image identities')
    if tx.dtype!=np.uint8 or tx.shape[1:]!=(256,256,3):raise ValueError('RGB grid')
    if len(tx)<64 or not masks.any():raise ValueError('insufficient RGB or masks')
    items,t,cal=sp.bank(tx,tid,masks,mids)
    assert len({v['uid'] for v in items})==64
    return items,t,cal
@torch.no_grad()
def estimate(net,bank,masks,arms=CONTROLS):
    items,t,cal=bank
    p,n,u=inputs(net,items,t)
    assert p.shape==n.shape==(8192,13) and u.shape==(32768,13)
    assert all(np.isfinite(l).all() for l in [p,n,u])
    starts=time.perf_counter()
    main=response(p,n,u,'probe')
    # Reordering is a negative control. This tests the numerical implementation as well as the algebra.
    alt=response(p,np.roll(n,len(n)//2,axis=0),u,'probe')
    gap=float(np.max(np.abs(main-alt)))
    if not np.allclose(main,alt,rtol=1e-7,atol=1e-7):raise AssertionError('paired mean permutation')
    main_spec=spec(u,main)
    solve_seconds=time.perf_counter()-starts
    info=dict(index=t,calibration=cal,permutation_error=gap,reliability=reliability(p,n,u,main),
              readout_seconds=solve_seconds,heads={},bank_digest=scenes.ids_digest([v['uid'] for v in items]),
              zscore_mean=u.mean(0).tolist(),zscore_std=u.std(0).tolist(),effect=(p.mean(0)-n.mean(0)).tolist(),
              empirical_covariance=np.cov(u.T).tolist())
    for arm in arms:
        if arm=='probe':info['heads'][arm]=dict(**main_spec,t=t);continue
        if arm in ('ridge','brightness','pyramid'):
            w=np.eye(13)[dict(ridge=0,brightness=5,pyramid=12)[arm]]
        elif arm=='equal':w=1./u.std(0).clip(1.e-5)
        elif arm=='photo':w=response(p,n,u,arm,range(9))
        elif arm=='net_only':w=response(p,n,u,arm,range(9,13))
        elif arm in ('native_mean','angular','permuted','response_noise'):w=response(p,n,u,arm)
        elif arm=='fixed_width':
            if t==0:info['heads'][arm]=dict(**main_spec,t=0);continue
            p0,n0,u0=inputs(net,fixed(items,masks),0)
            info['heads'][arm]=dict(**spec(u0,response(p0,n0,u0,'probe')),t=0)
            continue
        else:raise ValueError(arm)
        info['heads'][arm]=dict(**spec(u,w),t=t)
    return info
def coeff(info,keys,device='cuda'):
    groups={}
    for arm in keys:
        md=info['heads'][arm]
        groups.setdefault(md['t'],[]).append((arm,np.asarray(md['w'])/md['sd'],-md['center']/md['sd']))
    tensors=[]
    for t,rows in groups.items():
        tags,ww,cc=zip(*rows)
        tensors.append((t,tags,torch.tensor(np.stack(ww),dtype=torch.float32,device=device),
                        torch.tensor(cc,dtype=torch.float32,device=device)))
    return tensors
@torch.no_grad()
def pred_batch(net,x,weights):
    result={}
    for t,tags,w,c in weights:
        f=basis(net,x,t)
        values=((f.permute(0,2,3,1)@w.T)+c).sigmoid().permute(0,3,1,2)
        for key,v in zip(tags,values.unbind(1)):result[key]=v
    return result
@torch.no_grad()
def apply(net,x,info,keys,batch=8):
    keys=list(keys);weights=coeff(info,keys,next(net.parameters()).device)
    out={key:np.empty((len(x),256,256),np.float32) for key in keys}
    for i in range(0,len(x),batch):
        scores=pred_batch(net,m.image_tensor(x[i:i+batch],next(net.parameters()).device),weights)
        for key in keys:out[key][i:i+batch]=scores[key].cpu().numpy()
    return out
