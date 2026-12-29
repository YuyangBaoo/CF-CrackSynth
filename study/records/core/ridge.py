"""Development measurement of cross-sectional valley excess and blind probe response."""
import numpy as np, torch,json
from pathlib import Path
import torch.nn.functional as F
from scipy.optimize import nnls
import material as m, ruler as ru, scalecheck as sc, intervention as it
def axis_kernel(radius,device):
    # Central and two flanking line strips. sigma=r/4 transverse, r longitudinal.
    h=round(2*radius)
    t=torch.arange(-h,h+1,dtype=torch.float,device=device)
    yy,xx=torch.meshgrid(t,t,indexing='ij')
    out=[]
    for theta in np.arange(6)*np.pi/6:
        along=xx*np.cos(theta)+yy*np.sin(theta)
        cross=yy*np.cos(theta)-xx*np.sin(theta)
        for i in [0,1,-1]:
            s=torch.exp(-.5*((along/(.8*radius))**2+((cross-i*radius)/(.28*radius))**2))
            out.append(s/s.sum())
    return torch.stack(out)[:,None]
FILT={}
def strips(x):
    # Fixed sampling grid at fine scales, anti-alias and downsample at coarse scales.
    key=str(x.device)
    if key not in FILT:FILT[key]=axis_kernel(2,x.device)
    a=F.conv2d(F.pad(x,(4,4,4,4),mode='reflect'),FILT[key])
    f,l,r=a.reshape(len(x),6,3,*a.shape[-2:]).unbind(2)
    v=(torch.minimum(l,r)-f).amax(1,True).clamp_min(0.)
    b=(f-torch.maximum(l,r)).amax(1,True).clamp_min(0.)
    return v,b
def signature(x):
    g=x.mean(1,True)
    raw=[]
    for k in (1,2,4,8,16):
        y=F.avg_pool2d(g,k) if k>1 else g
        v,b=strips(y)
        s=(sc.smooth(y*y,13)-sc.smooth(y,13)**2).clamp_min(.0004).sqrt()
        features=torch.cat([v,b,v/s,b/s],1)
        if k>1:features=F.interpolate(features,g.shape[-2:],mode='bilinear',align_corners=False)
        raw.append(features)
    return torch.stack(raw,1)
def profile(net,x):
    basic=ru.score_features(net,x)
    v=signature(x)
    scaled=torch.cat([v[:,:,:2]*8,v[:,:,2:]],2)
    return torch.cat([basic,scaled.flatten(1,2)],1)
def stats(s):
    v,b,nv,nb=s.unbind(2)
    return torch.cat([v**2-b**2,(nv**2-nb**2)*.01,(v-b)*.1],1).mean((2,3))
def measure(base,probe,bank):
    y=base.mean(0)
    c=torch.tensor([v['core'].mean() for v in bank],device=base.device)
    resp=(probe-base)/c[:,None]
    mat=[]
    for rad in sorted({v['width'] for v in bank}):
        k=[i for i,v in enumerate(bank) if v['width']==rad]
        mat.append(resp[k].mean(0))
    A=torch.stack(mat).T
    fit,err=nnls(A.cpu().numpy(),y.cpu().numpy())
    return dict(dark_excess=y.cpu().tolist(),response=A.cpu().tolist(),coef=fit.tolist(),rel_residual=float(err/max(float(y.norm()),1e-8)))
@torch.no_grad()
def study(C,out):
    res={}
    for r,d in C.items():
        bank=ru.build(d['tx'],d['tid'],d['xy'][1],d['ids'])
        def bat(k):
            x=np.stack([b[k] for b in bank])
            return torch.cat([stats(signature(ru.tensors(x[i:i+8]))) for i in range(0,len(x),8)])
        b=bat('base');p=bat('probe')
        dq=measure(b,p,bank)
        x,y=d['tv']
        tests=[]
        for i in range(0,len(x),8):
            s=signature(ru.tensors(x[i:i+8]))
            v,b,nv,nb=s.unbind(2)
            z=torch.cat([v,v.amax(1,True),nv,nv.amax(1,True),v.sum(1,True),nv.sum(1,True)],1)
            tests.append(z.cpu().numpy())
        u=np.concatenate(tests)
        dq['rec']=[it.at_fpr_fast(y,pt)['recall_at_fpr_1pct'] for pt in u.transpose(1,0,2,3)]
        res[str(r)]=dq
    Path(out).write_text(json.dumps(res,indent=2))
    return res
