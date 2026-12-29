"""Evaluation only. Never import this module into training. Includes an isolated
source-validation regression for the old structural scorers."""
import json,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F
import metrics_ref as ref, matrix, anchors, material as m, scenes
from audit_archive import save

def clean(r):
    if isinstance(r,dict):return {k:clean(v) for k,v in r.items()}
    if isinstance(r,(list,tuple)):return [clean(a) for a in r]
    if isinstance(r,(np.bool_,bool)):return bool(r)
    if isinstance(r,np.integer):return int(r)
    if isinstance(r,(float,np.floating)):return float(r) if np.isfinite(r) else None
    return r
def thresholds(y,s):
    values={i/100:m.per_image_dice(y,s,i/100) for i in range(10,91,5)}
    if any(v is None for v in values.values()):raise ValueError('no scorable positives')
    return max(values,key=lambda t:(values[t],-t)),values
def structure(pred,gt):
    c=ref.centerline_match(pred,gt)
    b=ref.boundary_match(pred,gt,radius=2)
    eps=1.e-8
    def old(num1,d1,num2,d2):
        a=(num1+eps)/(d1+eps);d=(num2+eps)/(d2+eps)
        return (2*a*d+eps)/(a+d+eps)
    # Reconstruct the historical direction swap and epsilon terms using the same masks.
    oc=old(c['matched_pred'],c['n_pred'],c['matched_gt'],c['n_gt'])
    ob=old(b['matched_gt'],b['n_pred'],b['matched_pred'],b['n_gt'])
    p=int(pred.sum());g=int(gt.sum());tp=int((pred&gt).sum())
    return dict(n_pred=p,n_gt=g,tp=tp,dice=2*tp/(p+g) if p+g else np.nan,
                cldice=c['cldice'],bf1=b['f1'],old_cldice=oc,old_bf1=ob,
                disjoint_nonempty=int(p>0 and g>0 and tp==0),both_empty=int(p+g==0))
def describe(rows):
    valid=[r for r in rows if not r['both_empty']]
    pos=[r for r in rows if r['n_gt']>0]
    neg=[r for r in rows if r['n_gt']==0]
    a=dict(N=len(rows),both_empty=len(rows)-len(valid),disjoint_nonempty=sum(r['disjoint_nonempty'] for r in rows),
           n_neg=len(neg),negative_trigger_rate=float(np.mean([r['n_pred']>0 for r in neg])) if neg else None,
           all_positive_dice=float(np.mean([r['dice'] for r in pos])) if pos else None)
    for key in ['dice','cldice','bf1','old_cldice','old_bf1']:
        a[key]=float(np.mean([r[key] for r in valid])) if valid else None
    return a
def validate_source(z,out,progress=None,device='cuda'):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    allrows=[];sums=[]
    for source in matrix.D:
        u,(x,y)=matrix.samples(z,source,'val',labeled=True)
        for branch in ['real_only','csf50k_full40k']:
            state,info=m.checkpoint(z,source,branch,0)
            p=scenes.get_preds(state,x,False,device)
            meta=dict(domain=source,branch=branch,seed=0,threshold=.5,sha256=info['sha256'])
            rows=[dict(**meta,uid=uid,**structure(pred>=.5,gt)) for uid,pred,gt in zip(u,p,y)]
            allrows.extend(rows)
            sums.append(dict(**meta,**describe(rows)))
            if progress is not None:progress.update(source=source,branch=branch,rows=len(allrows))
    save(out,'source_structural.csv',allrows)
    save(out,'scoring_delta.csv',sums)
    return sums,describe(allrows)
def sparse_candidates(prob,gt,tau=.10,area=16,gt_area=8,tol=3,overlap=.10):
    # Same semantics as ref.component_candidates; use sparse bounding windows.
    c,n=ndi.label(prob>=tau,np.ones((3,3)))
    g,k=ndi.label(gt,np.ones((3,3)))
    cs=np.bincount(c.ravel());gs=np.bincount(g.ravel())
    valid={i:[] for i in range(1,n+1) if cs[i]>=area}
    ng=0
    for j,box in enumerate(ndi.find_objects(g),1):
        if gs[j]<gt_area:continue
        big=tuple(slice(max(0,a.start-tol),min(b,a.stop+tol)) for a,b in zip(box,gt.shape))
        inside=g[big]==j
        cover=np.bincount(c[big][inside],minlength=n+1)
        eligible=[i for i in np.flatnonzero(cover>=overlap*gs[j]) if i in valid]
        if eligible:
            band=ndi.binary_dilation(inside,iterations=tol) if tol else inside
            counts=np.bincount(c[big][band],minlength=n+1)
            for i in eligible:
                if counts[i]>=cs[i]*overlap:valid[i].append(ng)
        ng+=1
    objects=ndi.find_objects(c)
    return ng,[(float(np.quantile(prob[objects[i-1]][c[objects[i-1]]==i],.95)),links) for i,links in valid.items()]
def regions(y512,s256):
    """Compatibility curve and proposed queue. No interpolation when comparing
    discrete FP allowances. Explicit coverage/nonmonotonicity flags."""
    e2=np.zeros((9,3),np.int64);q=[]
    for g,s in zip(y512,s256,strict=True):
        p=F.interpolate(torch.as_tensor(s)[None,None],(512,512),mode='bilinear',align_corners=False)[0,0].numpy()
        lab,_=ndi.label(g);areas=np.bincount(lab.ravel())[1:]
        ok=areas>=8
        bg=~ndi.binary_dilation(g,iterations=3)
        for j in range(9):
            pred=p>=(j+1)/10
            matched=np.bincount(lab[pred],minlength=len(areas)+1)[1:]
            f,_=ndi.label(pred&bg)
            e2[j]+=np.array([int(ok.sum()),int((ok&(matched>=.1*areas)).sum()),int((np.bincount(f.ravel())[1:]>=16).sum())])
        q.append(sparse_candidates(p,g))
    n=len(s256)
    if not e2[0,0]:raise ValueError('no GT components')
    curve=[dict(threshold=(j+1)/10,recall=t/g,fppi=f/n) for j,(g,t,f) in enumerate(e2)]
    summary=[]
    for b in [1,2,3,4,5,6]:
        pool=[v for v in curve if v['fppi']<=b]
        best=max(pool,key=lambda v:(v['recall'],-v['fppi'])) if pool else None
        summary.append(dict(allowance=b,point=best,covered=bool(pool and max(v['fppi'] for v in curve)>=b)))
    queue=ref.ranked_froc(q)
    return dict(legacy=curve,legacy_budget=summary,inversions=int((np.diff(e2[:,2])>0).sum()),fixed_queue=queue['summary'],gt_components=queue['n_gt'])
def calibrate(z,desc,state,device='cuda'):
    u,(x,y)=matrix.samples(z,desc['source'],'val',labeled=True)
    p=scenes.get_preds(state,x,False,device)
    t,curve=thresholds(y,p)
    return dict(threshold=t,validation_count=len(u),curve=curve,uid_digest=scenes.ids_digest(u))
def score(z,modeldir,out,do_region=False,device='cuda'):
    src=Path(modeldir)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    info=json.loads((src/'protocol.json').read_text())
    t=info['target']
    if t not in matrix.D or info['source']==t:raise ValueError('retrospective off-diagonal only')
    st=torch.load(src/'model.pt',map_location='cpu',weights_only=True)
    if anchors.state_hash(st)!=info['model']:raise ValueError('weight mismatch')
    cal=calibrate(z,info,st,device)
    (out/'calibration.json').write_text(json.dumps(clean(cal)))
    records=matrix.getrows(z,t,'test')
    x,y=m.arr(z,records,need_mask=True)
    p=scenes.get_preds(st,x,False,device)
    th=cal['threshold']
    dims=[dict(uid=r['sample_id'],**structure(s>=th,g)) for r,s,g in zip(records,p,y)]
    save(out,'per_image.csv',dims)
    results=dict(protocol=info,calibration=cal,images=describe(dims),deployment=ref.pixel_operating_point(y,p,th),
            budgets={str(b):ref.at_fpr(y,p,b) for b in (.01,.005,.02)})
    if do_region:
        truth=m.arr(z,records,side=512,need_mask=True)[1]
        results.update(regions=regions(truth,p))
    (out/'scores.json').write_text(json.dumps(clean(results),indent=2,allow_nan=False))
    return results
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive');p.add_argument('out',type=Path)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--matrix-root',type=Path)
    p.add_argument('--regions',action='store_true')
    p.add_argument('--source-regression',action='store_true')
    a=p.parse_args()
    if sum(map(bool,(a.model_dir,a.matrix_root,a.source_regression)))!=1:p.error('choose exactly one task')
    anchors.setup(0)
    f,z=m.open_archive(a.archive)
    with f,z:
        if a.source_regression:print(validate_source(z,a.out)[1])
        elif a.model_dir:score(z,a.model_dir,a.out,a.regions)
        else:
            for j in sorted(a.matrix_root.glob('*/*/complete.json')):
                if j.parent.name.endswith('_to_cif'):continue
                for meta in sorted(j.parent.glob('*/*/protocol.json')):
                    dst=a.out/meta.parent.relative_to(a.matrix_root)
                    if (dst/'scores.json').exists():
                        result=json.loads((dst/'scores.json').read_text())
                        if result['protocol']!=json.loads(meta.read_text()):raise ValueError('stale score')
                        if a.regions and meta.parent.parent.name in matrix.PRIMARY and 'regions' not in result:raise ValueError('incomplete queue')
                        continue
                    score(z,meta.parent,dst,a.regions and meta.parent.parent.name in matrix.PRIMARY)
                    print(dst,flush=True)
