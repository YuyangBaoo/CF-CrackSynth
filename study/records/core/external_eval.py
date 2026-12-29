"""Evaluate an already frozen external panel. Resumption never changes the model set.
Per-image native histograms yield exact ties at the declared uint16 resolution.
"""
import os,time,json,gc
from pathlib import Path
import numpy as np, torch,concurrent.futures as fut
from PIL import Image
import cif_full as cf, seal3 as sl, panel_metrics as pm, trainlab as tl, material as m
import observer as ob,reviewload as rl,anchors, ruler, scenes
from protocol_checks import fingerprint
def hist(code,p,t):
    """Integer codes 1,2,4 denote COCO classes 2,3,4 and 8 is void."""
    if p.shape!=code.shape or code.dtype!=np.uint8:raise ValueError('mask or shape')
    if not np.isfinite(p).all() or p.min()<0 or p.max()>1:raise ValueError('scores')
    a=code.ravel();v=p.ravel()
    vec=np.zeros(9*pm.BINS,np.int64)
    pop=np.zeros(9,np.int64)
    for j in range(0,len(v),2**21):
        x=v[j:j+2**21];y=a[j:j+2**21]
        ix=np.rint(x.astype('float64')*65535.).astype('int64')
        ix+=y.astype('int64')*65536
        vec+=np.bincount(ix,minlength=9*pm.BINS)
        pop+=np.bincount(y[x>=t],minlength=9)
    raw=vec.reshape(9,pm.BINS)
    hs=[]
    for bits in [7,3,1]:
        pos=raw[[k for k in range(1,8) if k&bits]].sum(0)
        hs.append(np.stack([raw[0],pos]).astype('uint32'))
    truth=int(hs[0][1].sum())
    return hs,[int(pop[1:8].sum()),int(pop[0]),truth,int(hs[0][0].sum())]
def restore(shape,tiles):
    h,w=shape
    probs=np.zeros(shape,np.float32);cnt=np.zeros(shape,np.uint8)
    for (i,j,hh,ww),layer in zip(cf.windows(h,w),tiles,strict=True):
        pred=np.asarray(Image.fromarray(layer).resize((1024,1024),Image.Resampling.BILINEAR))
        probs[i:i+hh,j:j+ww]+=pred[:hh,:ww]
        cnt[i:i+hh,j:j+ww]+=1
    if cnt.min()<1:raise ValueError('uncovered reference')
    probs/=cnt
    return probs
def process_one(ref,p,t):
    prob=restore(ref.shape,p)
    hh,operating=hist(ref,prob,t)
    return hh,operating,rl.cell_scores(prob)
def load_cache(path,lock):
    info=sl.read(path/'ready.json')
    assert info['lock']==fingerprint(lock) and info['identity']==fingerprint(path/'identity.json')
    items=info['items']
    refs=[];tiles=[];cards=[];valid=[]
    for k,a in enumerate(items):
        d=path/('%05d'%a['i'])
        for name,key in [('tiles.npy','rgb_tiles'),('ref.npz','reference'),('crop.npz','crop')]:
            if fingerprint(d/name)!=a[key]:raise ValueError('bad cache '+name)
        with np.load(d/'ref.npz',allow_pickle=False) as f:y=f['code']
        refs.append(y)
        cards.append(rl.bins((y&7)>0)[0])
        valid.append(rl.bins(y<8)[0])
        tiles.append(d/'tiles.npy')
    groups={a:[x['meta'][a] for x in items] for a in ['uid','shard','site_group']}
    return dict(items=items,refs=refs,tiles=tiles,cards=np.stack(cards),valid=np.stack(valid),groups=groups)
def audit_teachers(cache,info,models,lock,out):
    images=[];y=[]
    for a in info['items']:
        d=cache/('%05d'%a['i'])
        with np.load(d/'crop.npz',allow_pickle=False) as f:
            images.append(f['x']);y.append(f['code'])
    x=np.stack(images)
    rows=[]
    for source in sl.D:
        key=f'A/{source}_to_cif/anchor/0'
        state=tl.get_state(models,lock['models'][key]['model'])
        p=scenes.get_preds(state,x,True,'cuda')
        for code,teacher,meta in zip(y,p,info['items'],strict=True):
            g=(code&7)>0
            keep=code<8
            v=scenes.safe(teacher)&keep
            rows.append(dict(source=source,uid=meta['meta']['uid'],Y=int(g.sum()),V=int(v.sum()),
                             YV=int((g&v).sum()),valid=int(keep.sum())))
    sl.save(out,rows)
def summarize(path,rec,first,extra,op,rs,info,store):
    arr=np.stack(first)
    h0=arr.sum(0,dtype='int64')
    probs={'234':pm.pooled(h0)}
    for tag,z in zip(['23','2'],extra):
        probs[tag]=pm.pooled(z) if min(z.sum(1))>0 else None
    op=np.array(op,dtype='int64')
    tp,fp,pos,neg=[int(v) for v in op.sum(0)]
    assert probs['234']['npos']==pos and probs['234']['nneg']==neg
    o=dict(tp=tp,fp=fp,pos=pos,neg=neg,precision=tp/(tp+fp) if tp+fp else None,recall=tp/pos,fpr=fp/neg,
           dice=2*tp/(tp+fp+pos),blank=int((op[:,2]==0).sum()),
           flagged_blank=int(((op[:,2]==0)&(op[:,1]>0)).sum()))
    cards=rl.assess(np.stack(rs),info['cards'],info['valid'])
    curves={}
    main={a for pair in sl.cfg()['cif']['contrasts'] for a in pair}
    for name,groups in info['groups'].items():
        if len(set(groups))<2 or not all(groups):continue
        draws=10000 if name=='uid' and rec['arm'] in main else 2000
        v=pm.cluster_curve(arr,groups,draws=draws,seed=9187,b=.01)
        if not np.isclose(v[0],probs['234']['budgets']['0.01']['recall'],atol=1.e-12,rtol=0):
            raise ArithmeticError('pooled score inconsistency')
        curves[name]=v
    name=path.stem
    if store:
        np.savez_compressed(path.with_suffix('.counts.npz'),main=arr)
    res=path.with_suffix('.stats.npz')
    np.savez_compressed(res,**curves,pooled=h0,sensitivity=np.asarray(extra),operating=op)
    sl.save(path,dict(source=rec['source'],seed=rec['seed'],arm=rec['arm'],model=rec['model'],threshold=rec['cal']['threshold'],
         sha256=fingerprint(res),n_images=len(arr),scope='cif',aggregate=probs,operating=o,review=cards,
         usable={k:int(np.isfinite(x[1:]).sum()) for k,x in curves.items()}))
    return name
@torch.no_grad()
def predict_tiles(net,tile,group,weights):
    preds={k:np.empty((len(tile),256,256),np.float32) for k in group}
    for i in range(0,len(tile),8):
        x=m.image_tensor(tile[i:i+8],'cuda')
        if weights is None:o={group[0]:net(x).sigmoid()[:,0]}
        else:o=ob.pred_batch(net,x,weights)
        for k,p in o.items():preds[k][i:i+len(p)]=p.cpu().numpy()
    return preds
def evaluate_group(models,source,seed,group,info,lock,out,pool,stats,waiting,store):
    paths={a:out/(source+'_'+str(seed)+'_'+a+'.json') for a in group}
    for f in paths.values():
        if f.exists():
            assert sl.read(f)['sha256']==fingerprint(f.with_suffix('.stats.npz'))
    group=[a for a in group if not paths[a].exists()]
    if not group:return
    rec={a:lock['models'][f'A/{source}_to_cif/{a}/{seed}'] for a in group}
    assert len({v['model'] for v in rec.values()})==1
    md=rec[group[0]]
    if fingerprint(models/md['record'])!=md['record_hash']:raise ValueError('record')
    spec=sl.read(models/md['record'])
    anchors.setup(seed)
    net=ruler.prepnet(tl.get_state(models,md['model']))
    weights=ob.coeff(spec['estimate'],group) if 'estimate' in spec else None
    first={k:[] for k in group};ops={k:[] for k in group};rs={k:[] for k in group}
    extra={k:np.zeros((2,2,pm.BINS),np.int64) for k in group}
    q=[];tick=time.monotonic()
    def collect():
        k,job=q.pop(0)
        h,o,c=job.result()
        first[k].append(h[0]);ops[k].append(o);rs[k].append(c)
        extra[k][0]+=h[1];extra[k][1]+=h[2]
    for i,(src,ref) in enumerate(zip(info['tiles'],info['refs'],strict=True)):
        tile=np.load(src,allow_pickle=False)
        pred=predict_tiles(net,tile,group,weights)
        for name,v in pred.items():
            q.append((name,pool.submit(process_one,ref,v,rec[name]['cal']['threshold'])))
        while len(q)>=24:collect()
        if (i+1)%200==0:print('panels',source,seed,group[0],i+1,round(time.monotonic()-tick,1),flush=True)
    while q:collect()
    for k in group:
        while len(waiting)>=2:waiting.pop(0).result()
        waiting.append(stats.submit(summarize,paths[k],rec[k],first[k],extra[k],ops[k],rs[k],info,store))
    print('processed',source,seed,group,round(time.monotonic()-tick,2),flush=True)
    del net
def run(cache,models,lockfile,out,workers=10,store=False):
    lock=sl.validate(lockfile,models)
    out.mkdir(exist_ok=True,parents=True)
    info=load_cache(cache,lockfile)
    mark=out/'start.json'
    if not mark.exists():sl.save(mark,dict(utc=sl.now(),lock=fingerprint(lockfile),ready=fingerprint(cache/'ready.json')))
    assert sl.read(mark)['lock']==fingerprint(lockfile) and sl.read(mark)['ready']==fingerprint(cache/'ready.json')
    print('verified panel',len(info['items']),flush=True)
    if not (out/'teachers.json').exists():audit_teachers(cache,info,models,lock,out/'teachers.json')
    waiting=[]
    with fut.ThreadPoolExecutor(workers) as pool,fut.ThreadPoolExecutor(2) as stats:
        for source in sl.D:
            for seed in range(3):
                for group in [[k] for k in tl.PANEL]+[list(ob.EXTERNAL)]:
                    evaluate_group(models,source,seed,group,info,lock,out,pool,stats,waiting,store)
                gc.collect();torch.cuda.empty_cache()
        for job in waiting:job.result()
    files=[out/(s+'_'+str(k)+'_'+a+'.json') for s in sl.D for k in range(3) for a in sl.cfg()['cif']['panel_arms']]
    assert len(files)==len(lock['models']) and all(f.exists() for f in files)
    if not (out/'complete.json').exists():
        sl.save(out/'complete.json',dict(utc=sl.now(),lock=fingerprint(lockfile),runs={p.name:fingerprint(p) for p in files}))
    print('fully evaluated',len(files),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('cache','models','lockfile','out'):p.add_argument(k,type=Path)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--store',action='store_true')
    a=p.parse_args();run(**vars(a))
