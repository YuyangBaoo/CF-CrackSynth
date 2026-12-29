"""One evaluation per locked model. No estimator, calibration or hyperparameter search.
Use only the existing protocols on the Liu et al. 256-grid cohort. All records
contain the 10000 matched filename-family resamples for R1. Each list pair has
a sparse workload ledger. Full labels and RGB are not in the derived records."""
from pathlib import Path
import sys,os,time,concurrent.futures as cf
import numpy as np
import deep_lock as lock
from deep_lock import sha,read,save,now,code,T,BRANCHES
import review_evidence as re
import reviewload as rl
from deep_input import parent
def structure(pred,y):
    import fastregion as fr
    rows=[fr.structure(s,g) for s,g in zip(pred,y,strict=True)]
    out={}
    for j,key in enumerate(['dice','cldice','bf1'],3):
        z=[v[j] for v in rows if v[j] is not None]
        out[key]=float(np.mean(z)) if z else None;out['n_'+key]=len(z)
    return out,rows
def stage(dest,record,p,y,cards,workers,uid):
    import fastscore as fs
    assert p.shape==y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    t=record['cal']['threshold']
    job=workers.submit(structure,p>=t,y)
    score,boot=fs.metrics(y,p,parents=uid,draws=10000,seed=9187)
    obs=fs.deploy(y,p,t)
    s=rl.scores_batch(p)
    workload=rl.assess(s,cards)
    path=dest.with_suffix('.boot.npy')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():np.save(path,boot,allow_pickle=False)
    else:assert np.array_equal(boot,np.load(path,allow_pickle=False),equal_nan=True)
    record.update(score=score,operating=obs,review=workload,
       bootstrap=dict(draws=10000,seed=9187,units=len(set(uid)),usable=int(np.isfinite(boot[1:]).sum()),sha256=sha(path)))
    return job
def finish(entry):
    dest,sub,job=entry
    st,rows=job.result()
    assert abs(st['dice']-sub['operating']['dice_macro'])<1e-10
    sub.update(structure=st,images=rows)
    save(dest,sub)
def eval_full(root,weights,threads=6):
    import trainlab as tl,anchors,observer as ob,material as m,scorelab as ev,torch
    import importlib.util as iu
    spec=iu.spec_from_file_location('frozen_reference',str(lock.paths()['reference_umit.py']))
    um=iu.module_from_spec(spec);spec.loader.exec_module(um)
    frozen=root/'freeze.json';models=root/'models';out=root/'results'
    seal=lock.validate(frozen,models=models);stamp=sha(frozen)
    assert not (out/'complete.json').exists()
    assert sha(weights)==seal['reference']['weights']==um.EXPECTED
    assert read(root/'input_started.json')['lock']==stamp
    man=read(root/'test_manifest.json')
    assert man['lock']==stamp and man['index']==sha(root/'test_identity.json') and man['grid']==sha(root/'test_grid.npz')
    assert len(man['records'])==237
    keep=[r for r in man['records'] if not r['exclude']]
    with np.load(root/'test_grid.npz',allow_pickle=False) as ar:
        ids=ar['ids'].tolist();x=ar['rgb'];y=ar['masks']
    uid=[r['parent'] for r in keep]
    assert ids==[r['uid'] for r in keep] and uid==['liudeep/'+parent(f) for f in ids]
    assert x.shape==(len(keep),256,256,3) and x.dtype==np.uint8 and y.shape==x.shape[:3] and y.dtype==bool
    assert np.array_equal(y.sum((1,2)),[r['positives'] for r in keep])
    import hashlib
    assert all(hashlib.sha256(a.tobytes()).hexdigest()==r['grid_sha256'] for a,r in zip(x,keep,strict=True))
    cards=y.reshape(len(y),16,16,16,16).sum((2,4))
    started=out/'started.json'
    if not started.exists():save(started,dict(lock=stamp,manifest=sha(root/'test_manifest.json'),utc=now()))
    assert read(started)['lock']==stamp and read(started)['manifest']==sha(root/'test_manifest.json')
    t0=time.monotonic()
    files={};ledgers={};ranks={}
    def verify(dest,rec):
        old=read(dest)
        for f,v in rec.items():assert old[f]==v,f
        assert old['bootstrap']['sha256']==sha(dest.with_suffix('.boot.npy'))
        files[dest.relative_to(out).as_posix()]=sha(dest)
        return old
    def props(row):
        sub={k:row[k] for k in ['branch','source','arm','seed','model','cal','failure']}
        sub.update(target=T,role='test',lock=stamp)
        return sub
    with cf.ThreadPoolExecutor(threads) as pool:
        for b in BRANCHES:
            for s in lock.seal3.D:
                folder=tl.route(models,b,s,T);ready=read(folder/'complete.json')
                xyz=tl.route(out,b,s,T)
                for k in range(3):
                    anchors.setup(k)
                    pending=[];lists={};prev={}
                    ledger=root/'reviews'/b/(s+'_to_'+T)/(str(k)+'.npz')
                    profile=root/'private_scores'/b/(s+'_to_'+T)/(str(k)+'.npz')
                    keep_scores={}
                    for keys in [[v] for v in ready['arms']]+[ready['analytic']]:
                        rows={a:seal['models'][code(b,s,a,k)] for a in keys}
                        paths={a:xyz/(a+'_'+str(k)+'.json') for a in keys}
                        if all(f.exists() for f in paths.values()) and ((ledger.exists() and profile.exists()) or not set(keys)&set(re.NAMES)):continue
                        net,md=ev.get_net(models,folder,ready,keys[0],k)
                        assert all(r['model']==md['model'] for r in rows.values())
                        obs=md.get('estimate')
                        pred=ob.apply(net,x,obs,keys) if obs is not None else {keys[0]:m.predict(net,x,batch=8)}
                        for a in keys:
                            path=paths[a];sub=props(rows[a])
                            if path.exists():sub=verify(path,sub)
                            else:
                                while len(pending)>=2*threads:finish(pending.pop(0))
                                job=stage(path,sub,pred[a],y,cards,pool,uid)
                                pending.append((path,sub,job))
                            if a in re.NAMES and not profile.exists():
                                keep_scores[a]=rl.scores_batch(pred[a]).reshape(len(y),256)
                            if a in re.NAMES and not ledger.exists():
                                prev[a]=sub['review']
                                lists[a]=re.prefix(pred[a],cards,prev[a])
                        del pred,net
                    for job in pending:finish(job)
                    for a in lock.methods():
                        sub=verify(xyz/(a+'_'+str(k)+'.json'),props(seal['models'][code(b,s,a,k)]))
                        if a in re.NAMES:prev[a]=sub['review']
                    if ledger.exists():
                        with np.load(ledger,allow_pickle=False) as ar:lists={a:ar[a] for a in re.NAMES}
                    ledgers[ledger.relative_to(root/'reviews').as_posix()]=re.sparse(lists,cards,ledger,prev)
                    if not profile.exists():
                        assert set(keep_scores)==set(re.NAMES)
                        profile.parent.mkdir(exist_ok=True,parents=True)
                        np.savez_compressed(profile,**keep_scores)
                    with np.load(profile,allow_pickle=False) as num:
                        for name in re.NAMES:
                            line=num[name]
                            assert line.shape==(len(y),256)
                            assert np.array_equal(np.argsort(-line.ravel(),kind='stable')[:len(y)*6],lists[name])
                    ranks[profile.relative_to(root/'private_scores').as_posix()]=sha(profile)
                    print('processed',b,s,k,len(files),round(time.monotonic()-t0,1),flush=True)
                torch.cuda.empty_cache()
        cal=seal['reference']
        sub=dict(branch='R',source='CSF',arm='UMiT',seed=0,target=T,role='test',model=cal['weights'],failure=None,
                 lock=stamp,cal=dict(threshold=cal['threshold'],normalization=cal['normalization'],n=cal['n_val']))
        ref=out/'reference.json'
        if not ref.exists():
            anchors.setup(0)
            net=um.read_model(weights)
            p=um.predict(net,x,cal['normalization'])
            job=stage(ref,sub,p,y,cards,pool,uid)
            finish((ref,sub,job));del p,net
        verify(ref,sub)
    assert len(files)==601 and len(ledgers)==len(ranks)==30
    save(out/'complete.json',dict(lock=stamp,utc=now(),manifest=sha(root/'test_manifest.json'),
              n=len(y),parents=len(set(uid)),files=files,ledgers=ledgers,profile_hashes=ranks))
    print('complete',sha(out/'complete.json'),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    eval_full(*map(Path,sys.argv[1:3]))
