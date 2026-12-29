"""EVALUATOR ONLY. Never release partially scored results to a trainer.
A sealed panel is processed as a single comparison. The same inventory,
sample order, foreground union and paired resamples are required for all models.
Readable only after a full model manifest exists. See README for limitations."""
from collections import defaultdict
from pathlib import Path
import io,csv,json,time
import numpy as np
import cif_full,seal,panel_metrics as pm
from protocol_checks import fingerprint
def pairs(folder,rec):
    """Read labels only on evaluator side and associate by image_id."""
    import duckdb
    p=folder/Path(rec['path']).name
    cif_full.verify(p,rec)
    con=duckdb.connect(':memory:')
    try:
        con.execute('SET threads=1')
        cur=con.execute('SELECT image_id,objects FROM read_parquet(?)',[str(p)])
        by={}
        while True:
            r=cur.fetchone()
            if r is None:break
            key='cif/'+str(r[0])
            if key in by:raise ValueError('duplicate reference key')
            by[key]=r[1]
    finally:con.close()
    for meta,a in cif_full.rgb_only(p,rec):
        obj=by.pop(meta['uid'])
        yield meta,a,obj
    if by:raise ValueError('extra reference IDs')
def check_rgb(folder,training,roles,frozen):
    from PIL import Image
    meta=json.loads((training/'rgb.json').read_text(encoding='utf8'))
    if fingerprint(training/'rgb.json')!=frozen['cache_hash']:raise ValueError('training inventory mismatch')
    if sorted(r['uid'] for r in meta)!=frozen['train_ids']:raise ValueError('training set changed')
    ids=set(frozen['train_ids'])
    hashes={r['pixel_sha256'] for r in meta}
    with roles.open(encoding='utf-8-sig') as f:
        hashes.update(r['sha256_rgb'] for r in csv.DictReader(f))
    def small(a):
        x=np.array(Image.fromarray(a).convert('L').resize((24,24),Image.Resampling.BILINEAR),np.float32).ravel()
        x-=x.mean()
        return x/max(1.e-6,np.linalg.norm(x))
    # Compare native test downsampling with full training RGB descriptors, not the adaptation crop.
    train_features=[]
    for r in cif_full.fixed()['train_full']:
        for m,a in cif_full.rgb_only(folder/Path(r['path']).name,r):
            train_features.append(small(a))
    train_features=np.stack(train_features)
    panel=[]
    for r in cif_full.fixed()['test_full']:
        for m,a in cif_full.rgb_only(folder/Path(r['path']).name,r):
            if m['uid'] in ids or m['pixel_sha256'] in hashes:raise ValueError('RGB or identity overlap; do not claim independence')
            if (train_features@small(a)).max()>.995:raise ValueError('near duplicate warning; preserve the lock, investigate, no claim')
            ids.add(m['uid']);hashes.add(m['pixel_sha256'])
            panel.append(m)
    if len(panel)<2:raise ValueError('empty test panel')
    return panel
def resample_groups(meta):
    sites=[r['site_group'] for r in meta]
    # Primary inference conditions on this finite panel of sites and draws original images.
    # The site and file-level checks must also be displayed, without a geographic claim.
    out={'parent':[q['uid'] for q in meta],'shard':[q['shard'] for q in meta]}
    if all(sites) and len(set(sites))>=2:out['site']=sites
    return out
def one(predict,threshold,iterator,signature):
    h=[];extra={k:np.zeros((2,pm.BINS),np.int64) for k in ('2','23')}
    totals=np.zeros(4,np.int64)
    n=0;empty=0;trigger=0
    for meta,a,objects in iterator:
        if n>=len(signature) or meta!=signature[n]:raise ValueError('changed panel')
        p=cif_full.reconstruct(a,predict)
        y,valid=cif_full.reference(objects,*a.shape[:2])
        h.append(pm.histogram(y,p,valid))
        pred=p>=threshold
        g=y&valid;bg=~y&valid
        totals+=np.array([(g&pred).sum(),(bg&pred).sum(),(bg&~pred).sum(),(g&~pred).sum()])
        if not g.any() and bg.any():
            empty+=1;trigger+=int((pred&bg).any())
        for key,keep in [('2',(2,)),('23',(2,3))]:
            truth,use=cif_full.reference(objects,*a.shape[:2],keep=keep)
            extra[key]+=pm.histogram(truth,p,use)
        n+=1
    if n!=len(signature):raise ValueError('incomplete panel')
    result=pm.pooled(np.sum(h,axis=0,dtype=np.int64))
    result['deployment']=dict(zip(['tp','fp','tn','fn'],map(int,totals)))
    result['deployment'].update(n_negative=empty,n_negative_triggered=trigger,threshold=threshold)
    result['sensitivity']={k:pm.pooled(v) if v[0].sum() and v[1].sum() else None for k,v in extra.items()}
    groups=resample_groups(signature)
    result['clusters']={k:len(set(v)) for k,v in groups.items()}
    draws={k:pm.cluster_curve(h,v) for k,v in groups.items()}
    for k,values in draws.items():
        assert abs(values[0]-result['budgets']['0.01']['recall'])<1e-9
    return result,draws
def aggregate(results,out,groups):
    comparisons={}
    for group in groups:
        values={arm:np.stack([results[f'A/{s}_to_cif/{arm}/{i}'][group]
                               for s in seal.DOMAINS for i in range(3)]) for arm in seal.ARMS}
        for a,b in [('v6','v6_unlinked'),('v6','H'),('v6','native_H'),('v6','H_edge'),('v6','anchor'),('v6','st')]:
            comparisons[group+'__'+a+'_minus_'+b]=pm.paired_summary(values[a],values[b])
    with (out/'comparisons.json').open('x') as u:json.dump(comparisons,u,indent=2,allow_nan=False)
    return comparisons
def run(weights,folder,training,roles,frozen,out):
    import torch,material as mat,anchors
    anchors.setup(0)
    before=seal.validate(frozen,weights)
    lock=fingerprint(frozen)
    panel=check_rgb(folder,training,roles,before)
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(lock=lock,roles=fingerprint(roles),samples=panel)
    header=out/'evaluating.json'
    if header.exists():
        if json.loads(header.read_text())!=manifest:raise ValueError('resume conflict')
    else:
        if list(out.iterdir()):raise ValueError('destination not empty')
        with header.open('x') as f:json.dump(manifest,f)
    if (out/'comparisons.json').exists():raise ValueError('complete. No second unlock.')
    results={}
    for loc in seal.expected():
        dest=out/loc
        dest.mkdir(parents=True,exist_ok=True)
        fin=dest/'done.json';drawfile=dest/'draws.npz'
        if not fin.exists():
            cfg=before['models'][loc]
            net=mat.model()
            net.load_state_dict(torch.load(weights/loc/'model.pt',map_location='cpu',weights_only=True))
            net.to('cuda').eval()
            t=time.monotonic()
            stream=(v for rec in cif_full.fixed()['test_full'] for v in pairs(folder,rec))
            metrics,draws=one(lambda x:mat.predict(net,x,batch=8),cfg['calibration']['threshold'],stream,panel)
            del net
            np.savez_compressed(drawfile,**draws)
            temp=dest/'pending.json'
            temp.write_text(json.dumps(dict(lock=lock,model=loc,draw_sha=fingerprint(drawfile),
                            metrics=metrics,seconds=time.monotonic()-t),allow_nan=False))
            temp.rename(fin)
        data=json.loads(fin.read_text())
        if data['lock']!=lock or data['model']!=loc or data['draw_sha']!=fingerprint(drawfile):raise ValueError('resume mismatch')
        with np.load(drawfile,allow_pickle=False) as v:results[loc]={k:v[k].copy() for k in v}
        print(len(results),'of',len(before['models']),'complete',flush=True)
    if sorted(results)!=seal.expected():raise ValueError('incomplete')
    return aggregate(results,out,resample_groups(panel))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ['weights','folder','training','roles','frozen','out']:p.add_argument(k,type=Path)
    args=p.parse_args()
    run(**vars(args))
