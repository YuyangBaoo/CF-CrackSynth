"""Deterministic common renderer. The interface accepts RGB, source masks and
opaque IDs only. No target labels enter ROI generation or QC. See design.json."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import sobel
import torch
import torch.nn.functional as F
import material as m
from factorial_views import render

def edges(x):
    return sobel(np.asarray(Image.fromarray(x).convert('L'),np.float32)/255.)

def hardness(xx,p):
    u=float((p*(1-p)).mean())
    a=float((p>=.5).mean())
    return float(u+edges(xx).mean()+min(a,.08)-2*max(0.,a-.08))

def get_preds(ck,x,flip,device):
    net=m.model()
    net.load_state_dict(ck,strict=True)
    net.to(device).eval()
    return m.predict(net,x,flip=flip,batch=8)

def safe(a):
    s=F.interpolate(torch.as_tensor(a)[None,None],size=(512,512),mode='bilinear',align_corners=False)[0,0].numpy()
    ignore=ndi.binary_dilation(s>=.10,iterations=5)
    v=(s<=.05)&~ignore
    # The 256 training pixel is allowed only when all four children are allowed.
    return v.reshape(256,2,256,2).all((1,3))

def edge_roi(im,c,v):
    bg=v & ~ndi.binary_dilation(c,iterations=3)
    e=edges(im)
    h=bg&(e>=np.quantile(e[bg],.8)) if bg.any() else np.zeros_like(c)
    return h

def ids_digest(seq):
    return hashlib.sha256(('\n'.join(seq)+'\n').encode()).hexdigest()

def clearance(v):
    # Radius of largest L1 ball in V. Padding prevents accepting image borders.
    return int(ndi.distance_transform_cdt(np.pad(v,1),metric='taxicab').max())-1

def select(xx,ids,ck,device='cuda',random_order=False,*,gate=True):
    if len(ids)!=len(xx) or len(set(ids))!=len(ids) or not len(ids):raise ValueError('empty or duplicate image ID')
    if random_order:
        order=sorted(range(len(xx)),key=lambda i:m.sid('CPENG-9187|random|'+ids[i]))
        ranks=[dict(uid=ids[i],score=None) for i in order]
    else:
        s=get_preds(ck[1],xx,False,device)
        scores=[hardness(x,p) for x,p in zip(xx,s)]
        order=sorted(range(len(ids)),key=lambda i:(-scores[i],ids[i]))
        ranks=[dict(uid=ids[i],score=scores[i]) for i in order]
    net=m.model()
    net.load_state_dict(ck[0],strict=True)
    net.to(device).eval()
    keep=[];vs=[];ts=[]
    for start in range(0,len(order),96):
        group=order[start:start+96]
        tf=m.predict(net,xx[group],batch=8,flip=True)
        for idx,(i,t) in enumerate(zip(group,tf)):
            v=safe(t);r=clearance(v)
            ok=r>=32 or not gate
            ranks[start+idx].update(radius=r,eligible=bool(ok),rank=start+idx+1)
            if ok:
                keep.append(i);vs.append(v);ts.append(t)
                if len(keep)==96:break
        if len(keep)==96:break
    if not keep:raise RuntimeError('no eligible image; report this route and retain the anchor')
    return ([ids[i] for i in keep],xx[keep],np.stack(vs),np.stack(ts)),ranks

def native_negative(xx,ids,ck,K,device='cuda',random_order=False):
    # No injection-based feasibility filter. This arm has no positive branch.
    (bgid,bg,V,tf),ranks=select(xx,ids,ck,device,random_order,gate=False)
    items=[]
    for i in range(K):
        j=i%len(bgid);v=V[j]
        z=np.zeros_like(v)
        items.append(dict(images=bg[j:j+1],core=z,support=z,nuisance=z,edge=z,placement=v,teacher=tf[j],bgid=bgid[j]))
    return items,dict(ranks=ranks,digest=ids_digest([r['bgid'] for r in items]),screened=len(bgid),
                      unique=len({r['bgid'] for r in items}),eligible_fraction=float(V.mean()))

def bank(xx,ids,masks,mids,ck,device='cuda',K=256,random_order=False,progress=None):
    """Generate a nested sequence (the three caps use prefixes). Rotate the
    top backgrounds in rank order, use a deterministic source-mask permutation,
    reject a failed draw and log the attempted background and mask."""
    if len(mids)!=len(masks) or len(set(mids))!=len(mids):raise ValueError('mask IDs')
    if xx.shape[1:]!=(256,256,3) or xx.dtype!=np.uint8:raise ValueError('uint8 images, final grid')
    allowed=[i for i,a in enumerate(masks) if a.any()]
    if not allowed:raise ValueError('no source crack pixels')
    allowed=sorted(allowed,key=lambda i:m.sid('CPENG-9187|2029|'+mids[i]))
    (bgid,bg,V,tf),ranks=select(xx,ids,ck,device,random_order)
    logs=[];items=[];rejected=collections.Counter()
    for j in range(64*K):
        b=j%len(bgid)
        k=allowed[j%len(allowed)]
        seed=2029+j
        rec=dict(draw=j,seed=seed,bg=bgid[b],source=mids[k],status='accepted')
        try:
            v=render(bg[b],masks[k],V[b],seed=seed,attempts=128)
        except ValueError as er:
            rec.update(status='rejected',reason=str(er))
            rejected[str(er)]+=1
            logs.append(rec)
            continue
        v['edge']=edge_roi(bg[b],v['core'],v['placement'])
        v['teacher']=tf[b]
        v['bgid']=bgid[b]
        v['mid']=mids[k]
        rec.update(v.pop('log'))
        rec['fingerprint']=hashlib.sha256(b''.join(v[t].tobytes() for t in
                      ('images','core','support','nuisance','placement','edge'))).hexdigest()
        logs.append(rec)
        items.append(v)
        if progress is not None:progress.update(n=len(items),attempts=j+1)
        if len(items)==K:break
    if len(items)!=K:
        raise RuntimeError('QC bank incomplete, no silent replacement or relaxed constraints. '+str((len(items),K,dict(rejected))))
    dig=ids_digest([a['fingerprint'] for a in logs if a['status']=='accepted'])
    return items,dict(ranks=ranks,draws=logs,digest=dig,failed=dict(rejected),unique=len({v['bgid'] for v in items}),
                      eligible_fraction=float(V.mean()),screened=len(V),source_masks=len(allowed))

def summary(bank,log,cap):
    accepted=[r for r in log['draws'] if r['status']=='accepted'][:cap]
    return dict(cap=cap,digest=ids_digest([r['fingerprint'] for r in accepted]),
                n_candidates=log['screened'],eligible_fraction=log['eligible_fraction'],
                attempts=accepted[-1]['draw']+1,unique=len(set(r['bg'] for r in accepted)),
                unique_masks=len(set(r['source'] for r in accepted)),median_abs_change=float(np.median([r['visible'] for r in accepted])),
                with_core_light_change=sum(int((u['core']&u['nuisance']).any()) for u in bank[:cap]),
                outside_motion_pixels=sum(int(((((u['images'][0]!=u['images'][1])|(u['images'][2]!=u['images'][3])).any(-1))&~u['support']).sum()) for u in bank[:cap]))
