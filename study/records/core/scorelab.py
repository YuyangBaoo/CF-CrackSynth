"""Retrospective scoring, isolated from fitting. Does not accept any external panel.
Use --role val for the one-seed development smoke run.
"""
import time,sys,json,os,io,multiprocessing as mp,concurrent.futures as fut
from pathlib import Path
import torch,numpy as np
from PIL import Image
import trainlab as tl, observer as ob, matrix, material as m, anchors,ruler,scenes,fastscore as fs,folds
from protocol_checks import fingerprint
from fastregion import process
import reviewload
D=m.D
REGION={'anchor','H','H_edge','native_H','v6','v6_unlinked','st','probe_H','probe','ridge'}
RESAMPLE=REGION|{'angular','permuted','photo','replay','native_mean'}
def items(z,target,role):
    if target not in D or role not in ('val','test'):raise ValueError('no external assessment here')
    keys=matrix.getrows(z,target,role)
    x,y=m.arr(z,keys,need_mask=True)
    def mask(r):
        with Image.open(io.BytesIO(m.read(z,r['label']))) as im:
            return np.array(im.convert('L').resize((512,512),Image.Resampling.NEAREST))>0
    ref=np.stack([mask(r) for r in keys])
    meta={r['uid']:r for r in folds.build(z) if r['dataset']==target}
    ids=[v['sample_id'] for v in keys]
    parents=[meta[k]['parent'] for k in ids]
    cards=y.reshape(len(y),16,16,16,16).sum((2,4))
    return dict(ids=ids,parents=parents,rgb=x,y=y,ref=ref,role=role,domain=target,cards=cards)
def training_audit(z,t,folder,dest):
    # Resolve references AFTER training is locked. Never passed to fit.
    if t not in D:raise ValueError('historical only')
    records={r['sample_id']:r for r in matrix.getrows(z,t,'train')}
    out={}
    for name in ['rank','native_rank','probe_H','native_random','random']:
        f=folder/(name+'.npz')
        if not f.exists():continue
        seen=set();rows=[]
        with np.load(f,allow_pickle=False) as ar:
            bg=ar['bgid']
            V=np.unpackbits(ar['placement'],axis=2).astype(bool)
            C=np.unpackbits(ar['core'],axis=2).astype(bool)
            masks={}
            for key,v,c in zip(bg,V,C,strict=True):
                if key not in records:raise ValueError('unregistered target UID')
                if key not in masks:
                    with Image.open(io.BytesIO(m.read(z,records[key]['label']))) as im:
                        masks[key]=np.array(im.convert('L').resize((256,256),Image.Resampling.NEAREST))>0
                y=masks[key]
                rows.append(dict(uid=str(key),unique=key not in seen,Y=int(y.sum()),V=int(v.sum()),C=int(c.sum()),
                                 YV=int((y&v).sum()),YC=int((c&y).sum()),out=int((c&~v).sum())))
                seen.add(key)
        out[name]=rows
    tl.dump(dest,out)
def pick_refs(dat):
    pos=dat['y'].any((1,2))
    select=[]
    for v in (True,False):
        ids=[i for i,a in enumerate(pos) if bool(a)==v]
        if ids:select.append(min(ids,key=lambda i:m.sid('9187_example_v3|'+dat['ids'][i])))
    return select
def calibration(z,source):
    ids,(x,y)=matrix.samples(z,source,'val',labeled=True)
    return x,y,scenes.ids_digest(ids)
def cal_all(net,info,keys,cal):
    x,y,dig=cal
    seconds=time.monotonic()
    if info is None:pred={keys[0]:m.predict(net,x,batch=8)}
    else:pred=ob.apply(net,x,info,keys)
    return {k:dict(**fs.calibrate(y,p),uid_digest=dig) for k,p in pred.items()}
def get_net(root,folder,main,key,seed):
    file=folder/('observer' if key in main['analytic'] else key)/(str(seed)+'.json')
    md=tl.read(file)
    ck=tl.get_state(root,md['model'])
    net=ruler.prepnet(ck)
    return net,md
def bench(net,x,full=None):
    # Warm measurements separate from the cost of displaying, scoring or disk I/O.
    tensor=m.image_tensor(x[:8],'cuda')
    times=[]
    with torch.no_grad():
        weights=None if full is None else ob.coeff(full,['probe'])
        for j in range(22):
            torch.cuda.synchronize()
            a=time.perf_counter()
            if weights is None:net(tensor).sigmoid()
            else:ob.pred_batch(net,tensor,weights)
            torch.cuda.synchronize()
            if j>=6:times.append((time.perf_counter()-a)*1000/len(tensor))
    return float(np.median(times))
def write_result(job):
    dest,sub,scratch,boot,resp=job
    stats,rows=resp.result()
    if abs(stats['dice']-sub['operating']['dice_macro'])>1.e-10:raise ArithmeticError('per-image Dice mismatch')
    sub['structure']=stats
    if boot is not None:
        path=dest.with_suffix('.boot.npy')
        np.save(path,boot,allow_pickle=False)
        sub['bootstrap']=dict(draws=len(boot)-1,usable=int(np.isfinite(boot[1:]).sum()),sha256=fingerprint(path))
    sub['images']=rows
    tl.dump(dest,sub)
    scratch.unlink()
def submit(pool,active,temp,dest,key,p,cal,d,props,limit):
    while len(active)>=limit:
        pending=[a[4] for a in active]
        fut.wait(pending,return_when=fut.FIRST_COMPLETED)
        for job in active.copy():
            if job[-1].done():
                write_result(job);active.remove(job)
    yy=d['y'];ds=D.index(d['domain'])
    if key in RESAMPLE:
        score,boot=fs.metrics(yy,p,parents=d['parents'],draws=2000,seed=9187+ds)
    else:score=fs.metrics(yy,p);boot=None
    t=cal['threshold']
    if not (0<=float(p.min()) and float(p.max())<=1):raise ValueError('score range')
    sub=dict(**props,cal=cal,role=d['role'],score=score,operating=fs.deploy(yy,p,t))
    sub['review']=reviewload.assess(reviewload.scores_batch(p),d['cards'])
    g=temp/(d['domain']+'.y.npy');gg=temp/(d['domain']+'.ref.npy')
    scratch=temp/(props['tag']+'_'+str(props['seed'])+'_'+key+'.npy')
    np.save(scratch,p,allow_pickle=False)
    resp=pool.submit(process,scratch,g,gg,t,key in REGION)
    active.append((dest,sub,scratch,boot,resp))
def route_eval(z,models,out,temp,b,source,t,d,cal,pool,active,limit,smoke=False):
    tag=tl.label(b,source,t);start=time.monotonic()
    if source==t or t not in D:raise ValueError('route')
    folder=tl.route(models,b,source,t)
    ready=tl.read(folder/'complete.json')
    assert ready['seeds']==([0] if smoke else [0,1,2])
    report=tl.route(out,b,source,t)
    report.mkdir(exist_ok=True,parents=True)
    if (report/'evaluated.json').exists():return
    regime=tl.read(folder/'design.json')
    assert regime['target']==t and regime['source']==source and regime['branch']==b
    if not (report/'screening.json').exists():training_audit(z,t,folder,report/'screening.json')
    ex=pick_refs(d)
    examples=report/'examples';examples.mkdir(exist_ok=True)
    np.savez_compressed(examples/'inputs.npz',rgb=d['rgb'][ex],label=d['y'][ex],ids=np.array(d['ids'])[ex])
    for seed in ready['seeds']:
        anchors.setup(seed)
        for keys in [[a] for a in ready['arms']]+([ready['analytic']] if ready['analytic'] else []):
            todo=[k for k in keys if not (report/f'{k}_{seed}.json').exists()]
            if not todo:continue
            net,md=get_net(models,folder,ready,todo[0],seed)
            assert md['regime']==regime and md['seed']==seed
            obs=md.get('estimate')
            cals=cal_all(net,obs,todo,cal)
            tick=time.monotonic()
            scores=ob.apply(net,d['rgb'],obs,todo) if obs is not None else {todo[0]:m.predict(net,d['rgb'],batch=8)}
            elapsed=time.monotonic()-tick
            for key in todo:
                dest=report/f'{key}_{seed}.json'
                props=dict(tag=tag,source=source,target=t,seed=seed,arm=key,branch=b,model=md['model'],
                     failure=md.get('failure'),group_predict_seconds=elapsed)
                if key in REGION and seed==0:
                    np.save(examples/(key+'.npy'),scores[key][ex],allow_pickle=False)
                submit(pool,active,temp,dest,key,scores[key],cals[key],d,props,limit)
            del scores,net
        print('score',tag,seed,round(time.monotonic()-start,2),'s',len(active),'pending',flush=True)
    for job in active:write_result(job)
    active.clear()
    expect=list(ready['arms'])+list(ready['analytic'])
    assert all((report/f'{a}_{k}.json').exists() for k in ready['seeds'] for a in expect)
    tl.dump(report/'evaluated.json',dict(methods=expect,seeds=ready['seeds'],role=d['role'],
        n=len(d['ids']),groups=len(set(d['parents'])),parent_seed=9187+D.index(t),scope='historical'))
    print('complete',tag,flush=True)
def run(z,models,out,temp,branch,pairs,workers,smoke=False):
    out=Path(out);temp=Path(temp);out.mkdir(parents=True,exist_ok=True);temp.mkdir(exist_ok=True,parents=True)
    role='val' if smoke else 'test'
    active=[];data={};cal={}
    with fut.ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for i,j in pairs:
            t=D[j];s=D[i]
            if t not in data:
                d=items(z,t,role)
                data[t]=d
                for k in ('y','ref'):np.save(temp/(d['domain']+'.'+k+'.npy'),d[k],allow_pickle=False)
                tl.dump(out/(t+'_sample.json'),dict(ids=d['ids'],parents=d['parents'],role=role,hash256=hashlib256(d['y'])))
            if s not in cal:cal[s]=calibration(z,s)
            route_eval(z,models,out,temp,branch,s,t,data[t],cal[s],pool,active,max(2,2*workers),smoke)
    for t in data:
        for k in ('y','ref'):(temp/(t+'.'+k+'.npy')).unlink(missing_ok=True)
def hashlib256(x):
    import hashlib
    return hashlib.sha256(x.tobytes()).hexdigest()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts');p.add_argument('models',type=Path);p.add_argument('out',type=Path);p.add_argument('temp',type=Path)
    p.add_argument('--branch',choices=('A','B'),required=True)
    p.add_argument('--source',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--target',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--role',choices=('val','test'),required=True)
    args=p.parse_args()
    if args.role=='test' and not (args.models/'design_lock.json').exists():p.error('Missing historical design record')
    raw,z=m.open_archive(args.parts)
    with raw,z:run(z,args.models,args.out,args.temp,args.branch,[(i,j) for i in args.source for j in args.target if i!=j],args.workers,args.role=='val')
