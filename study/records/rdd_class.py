"""Forensic RDD box stratification. Uses only archived training-split materials.
Report intervals for any per-image conflict, never silently substitute predictions.
Place core/ on PYTHONPATH. This module is independent of both new evaluations.
"""
from pathlib import Path
import hashlib,io,json,csv,time,sys,collections
import numpy as np, torch, cv2
import material as m
C=('D00','D10','D20')
N=19192
def paths(arm,s,k):
    md=None
    if arm=='V6':
        a,b=('v6/pilot','rdd/cf_crackguard_native_safe_v6') if k==0 else ('v6/formal_main_rdd','rdd_ours')
        md=a+'/models/'+('' if k==0 else b+'/')+f'{s}_to_rdd2022_field/seed{k}/final/best.pt'
    elif arm=='H':
        a,b='v6/formal_extras','rdd_hneg'
        md=a+'/models/'+b+f'/{s}_to_rdd2022_field/seed{k}/final/best.pt'
    elif arm=='ST':
        a,b='v5/rdd_decision','self_training_rdd_v5'
        md=a+'/models/'+b+f'/{s}/seed{k}/best.pt'
    elif arm in ('real_only','csf50k_full40k'):
        a,b='v4/rdd_adaptation_and_eval',arm
    else:raise ValueError(arm)
    return 'supplement_results_'+a+'/metrics/'+b+f'/{s}/seed{k}/rdd_per_image_primary.csv',('supplement_results_'+md) if md else None
def masks(v):
    x,y=256/max(1,v['width']),256/max(1,v['height'])
    ans=[];ignore=np.zeros((256,256),np.uint8)
    for r in v['boxes']:
        i,j,b,t=(max(0,min(256,round(s*f))) for s,f in zip(r['bbox_xyxy'],[x,y,x,y]))
        if r['class'] in C:ans.append((i,j,b,t,r['class']))
        else:ignore[j:t,i:b]=1
    return ans,ignore
def match(v,pred):
    pp,ignore=masks(v)
    n,a,st,cent=cv2.connectedComponentsWithStats((pred&~ignore).astype('uint8'),connectivity=4)
    seen=set();tp=fp=0
    for i in range(1,n):
        x,y,w,h,area=st[i].tolist()
        if area<25:continue
        m=a[y:y+h,x:x+w]==i
        cx,cy=(round(v) for v in cent[i].tolist())
        best=-1;mx=0.;ch=False
        for j,(x0,y0,x1,y1,c) in enumerate(pp):
            center=x0<=cx<x1 and y0<=cy<y1
            ov=float(m[max(y0-y,0):max(y1-y,0),max(x0-x,0):max(x1-x,0)].sum())/area
            if ov>mx or (center and not ch):
                best=j;mx=ov;ch=center
        if best>=0 and (mx>=.1 or ch):seen.add(best);tp+=1
        else:fp+=1
    return sorted(seen),tp,fp
def count(v):
    return [r['class'] for r in v['boxes'] if r['class'] in C]
def diag(z,base,out,arm,s,k,cache):
    fname=out/f'{arm}-{s}-{k}.json'
    if fname.exists():return json.loads(fname.read_text())['summary']
    p,md=paths(arm,s,k)
    raw=m.read(z,p);rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    rr={r['sample_id']:r for r in rows}
    assert len(rr)==len(rows)==N and set(rr)==set(base)
    assert set(r['min_area'] for r in rows)=={'25'} and set(r['threshold_mode'] for r in rows)=={'source_val'}
    t,=set(float(r['threshold']) for r in rows)
    cases=[]
    lower=collections.Counter();upper=collections.Counter();den=collections.Counter()
    num=fp=0
    for u,v in base.items():
        r=rr[u];c=count(v);n=int(r['detected_positive_boxes'])
        assert len(c)==int(r['positive_boxes']) and 0<=n<=len(c)
        num+=n;fp+=int(r['fp_regions']);den.update(c)
        if n==0:continue
        if n==len(c) or len(set(c))==1:
            lower.update(c[:n]);upper.update(c[:n])
        else:cases.append(u)
    if md:
        wb=m.read(z,md);sha=hashlib.sha256(wb).hexdigest()
        ww=torch.load(io.BytesIO(wb),map_location='cpu',weights_only=True)
    else:
        ww,rec=m.checkpoint(z,s,arm,k)
        sha,md=rec['sha256'],rec['path']+'best.pt'
    model=m.model();model.load_state_dict(ww,strict=True);model.eval().cuda()
    del ww
    details=[]
    neq=0;nr=0
    for j in range(0,len(cases),48):
        sub=cases[j:j+48]
        for u in sub:
            if u not in cache:cache[u]=m.load(z,base[u])
        a=np.stack([cache[u] for u in sub])
        pred=m.predict(model,a,batch=48)>=t
        for u,q in zip(sub,pred,strict=True):
            v=base[u];c=count(v);r=rr[u]
            seen,tp,fn=match(v,q)
            n=int(r['detected_positive_boxes'])
            agree=len(seen)==n;regions=tp==int(r['tp_regions']) and fn==int(r['fp_regions'])
            details.append([u,seen,tp,fn,n,int(r['tp_regions']),int(r['fp_regions'])])
            neq+=not agree;nr+=not regions
            if agree and regions:
                lower.update(c[i] for i in seen);upper.update(c[i] for i in seen)
            else:
                for cc in C:
                    lower[cc]+=max(0,n-len(c)+c.count(cc));upper[cc]+=min(n,c.count(cc))
    assert sum(lower.values())<=num<=sum(upper.values())
    assert (den['D00'],den['D10'],den['D20'])==(12927,5977,5264)
    summary=dict(arm=arm,source=s,seed=k,threshold=t,images=N,hits=num,boxes=sum(den.values()),recall=num/sum(den.values()),
                 unmatched_per_image=fp/N,replayed=len(cases),box_count_disagreements=neq,region_disagreements=nr,
                 weight_sha256=sha,record_sha256=hashlib.sha256(raw).hexdigest())
    for cc in C:
        summary.update({cc+'_ref':den[cc],cc+'_lo':lower[cc],cc+'_hi':upper[cc],cc+'_rlo':lower[cc]/den[cc],cc+'_rhi':upper[cc]/den[cc]})
    with fname.open('x') as f:json.dump(dict(summary=summary,checkpoint=md,record=p,replay=details),f)
    print(arm,s,k,round(t,2),num,'replay',len(cases),'box_diff',neq,'region_diff',nr,'round',int(time.monotonic()-T),flush=True)
    return summary
def main(src,out):
    global T
    T=time.monotonic()
    torch.set_num_threads(1);cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=True)
    f,z=m.open_archive(src);cache={};rows=[]
    with f,z:
        base={r['sample_id']:r for r in m.records(z,'rdd2022_field') if r['split']=='eval'}
        assert len(base)==N
        for a in ['V6','H','csf50k_full40k','real_only','ST']:
            for s in m.D:
                for k in range(3):rows.append(diag(z,base,out,a,s,k,cache))
    print(len(cache),'unique images')
    with (out/'summary.csv').open('x',newline='') as o:
        w=csv.DictWriter(o,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
