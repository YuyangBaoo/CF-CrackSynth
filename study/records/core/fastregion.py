"""CPU implementation of the compatibility curve, queue, and corrected structure.
8-connectivity for queue proposals and its GT. The legacy budget uses 4.
"""
from pathlib import Path
import os
import numpy as np, cv2 as cv,torch
import torch.nn.functional as F
from skimage.morphology import skeletonize
import metrics_ref as ref
cv.setNumThreads(1)
CROSS=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype='uint8')
def dil(x,k):return cv.dilate(np.ascontiguousarray(x,dtype=np.uint8),CROSS,iterations=k).astype(bool)
def edge(x):return dil(x,1)&dil(~x,1)
def cnt(mask):return int(np.count_nonzero(mask))
def structure(pred,g):
    pred=np.ascontiguousarray(pred,bool)
    g=np.ascontiguousarray(g,bool)
    p=cnt(pred);n=cnt(g)
    tp=cnt(pred&g)
    if not (p+n):return [p,n,tp,None,None,None]
    if not (p*n):return [p,n,tp,0.,0.,None if p+n==g.size else 0.]
    cp=skeletonize(pred.copy());gt=skeletonize(g.copy())
    a=cnt(cp&g)/max(1,cnt(cp));b=cnt(gt&pred)/max(1,cnt(gt))
    cl=2.*a*b/(a+b) if a*b else 0.
    e=edge(pred);h=edge(g)
    a=cnt(e&dil(h,2))/max(1,cnt(e))
    b=cnt(h&dil(e,2))/max(1,cnt(h))
    bf=2.*a*b/(a+b) if a*b else 0. if (cnt(e)+cnt(h)) else None
    return [p,n,tp,2.*tp/(p+n),cl,bf]
def label(g,c=8):
    k,l,boxes,_=cv.connectedComponentsWithStats(np.ascontiguousarray(g,dtype=np.uint8),connectivity=c,ltype=cv.CV_32S)
    return l,boxes
def candidate(g,s):
    c,box=label(s>=.10,8)
    gt,gb=label(g,8)
    ng=0
    valid=np.flatnonzero(box[1:,4]>=16)+1
    info={k:[] for k in valid}
    for idx in np.flatnonzero(gb[1:,4]>=8)+1:
        x,y,w,h,t=gb[idx]
        rect=(slice(max(0,y-3),y+h+3),slice(max(0,x-3),x+w+3))
        patch=c[rect]
        mask=gt[rect]==idx
        hits=np.bincount(patch[mask],minlength=len(box))
        pos=np.flatnonzero(hits>=.10*t)
        pos=[a for a in pos if a in info]
        if pos:
            band=dil(mask,3)
            count=np.bincount(patch[band],minlength=len(box))
            for a in pos:
                if count[a]>=.10*box[a,4]:info[a].append(ng)
        ng+=1
    queue=[]
    for k,v in info.items():
        x,y,w,h,t=box[k]
        rect=(slice(y,y+h),slice(x,x+w))
        p=s[rect][c[rect]==k]
        queue.append((float(np.quantile(p,.95)),v))
    return ng,queue
def initial(g):
    lab,box=label(g,4)
    counts=box[1:,4]
    ok=(counts>=8)
    return lab,counts,ok,~dil(g,3)
def compatibility(s,data):
    lab,areas,ok,bg=data
    total=int(ok.sum())
    comp=[]
    for step in range(1,10):
        pred=s>=(step/10)
        matched=np.bincount(lab[pred],minlength=len(areas)+1)[1:]
        _,labels=label(pred&bg,4)
        comp.append([total,cnt(ok&(matched>=.1*areas)),cnt(labels[1:,4]>=16)])
    return comp
def reduced(stats,records):
    c=np.asarray(stats,dtype=np.int64).sum(0)
    if not c[0,0]:raise ValueError('no qualifying components')
    curve=[dict(threshold=j/10,recall=float(t/g),fppi=float(f/len(stats))) for j,(g,t,f) in enumerate(c,1)]
    out=[]
    for k in range(1,7):
        elig=[a for a in curve if a['fppi']<=k]
        point=max(elig,key=lambda x:(x['recall'],-x['fppi'])) if elig else None
        out.append(dict(allowance=k,point=point,covered=bool(elig and max(v['fppi'] for v in curve)>=k)))
    queued=ref.ranked_froc(records)
    return dict(legacy=curve,legacy_budget=out,inversions=cnt(np.diff(c[:,2])>0),
           fixed_queue=queued['summary'],gt_components=int(queued['n_gt']),legacy_gt=int(c[0,0]))
def region(yy,pp):
    comp=[];queue=[]
    for i in range(0,len(yy),8):
        x=np.asarray(pp[i:i+8]).copy()
        s=F.interpolate(torch.from_numpy(x)[:,None],size=(512,512),mode='bilinear',align_corners=False)[:,0].numpy()
        for p,g in zip(s,yy[i:i+8],strict=True):
            comp.append(compatibility(p,initial(g)))
            queue.append(candidate(g,p))
    return reduced(comp,queue)
def process(predfile,gfile,g512file,t,reg):
    torch.set_num_threads(1)
    p=np.load(predfile,mmap_mode='r',allow_pickle=False)
    y=np.load(gfile,mmap_mode='r',allow_pickle=False)
    rows=[structure(s>=t,g) for s,g in zip(p,y,strict=True)]
    metrics={}
    for j,k in enumerate(('dice','cldice','bf1'),3):
        vals=[a[j] for a in rows if a[j] is not None]
        metrics[k]=float(np.mean(vals)) if vals else None
        metrics['n_'+k]=len(vals)
    if reg:
        z=np.load(g512file,mmap_mode='r',allow_pickle=False)
        metrics['regions']=region(z,p)
    return metrics,rows
