"""Post hoc checks of spatial penalties on the two fixed external samples.
No thresholds, settings or data eligibility are chosen by this script.
"""
import sys,hashlib,itertools,time,os,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spatial_control import ROOT,HERE,W,C,L,V,U,fit,anchors,lc,m,matrix,tl,scenes,sl,score,np,ruler,torch
import external_eval as ev,panel_metrics as pm
DEST=HERE/'external'
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore_hist(y,p):
    pred=ev.restore(y.shape,p)
    s=pm.encode(pred).astype(np.int32)
    # Codes 1-7 denote crack labels. Code 8 denotes void.
    s[y>0]+=pm.BINS
    if (y==8).any():s=s[y!=8]
    return np.bincount(s.ravel(),minlength=2*pm.BINS).reshape(2,-1)
def cif_score(state,data,workers):
    net=ruler.prepnet(state)
    hist=np.zeros((2,pm.BINS),np.int64)
    queue=[]
    for ref,tile in data:
        with np.load(ref,allow_pickle=False)as f:y=f['code']
        x=np.load(tile,allow_pickle=False)
        pred=ev.predict_tiles(net,x,['net'],None)['net']
        queue.append(workers.submit(restore_hist,y,pred))
        if len(queue)>10:hist+=queue.pop(0).result()
    for j in queue:hist+=j.result()
    return pm.pooled(hist)
def testset(t,lock):
    if t=='deepcrack':
        with np.load(ROOT/'deep'/'test_grid.npz',allow_pickle=False)as ar:
            x,y=ar['rgb'],ar['masks']
        assert x.shape==(236,256,256,3) and y.shape==x.shape[:3]
        return dict(rgb=x,y=y)
    r=ROOT/'panelcache'
    q=tl.read(r/'ready.json')
    assert q['lock']==lock and len(q['items'])==480
    a=[]
    for i,v in enumerate(q['items']):
        f=r/('%05d'%(i+1))
        y,x=f/'ref.npz',f/'tiles.npy'
        assert digest(y)==v['reference'] and digest(x)==v['rgb_tiles'] and i+1==v['i']
        a.append((y,x))
    return a
def run(mode,archive,target):
    assert mode in ('pilot','run') and target in ('deepcrack','cif')
    pilot=mode=='pilot'
    out=DEST/target
    t=target
    ref=ROOT/'deep' if t=='deepcrack' else ROOT
    lock=digest(ref/'freeze.json')
    old=tl.read(ref/'freeze.json')
    hist=HERE/'spatial'
    assert tl.read(hist/'plan.json')['script']==lc.sha(HERE/'spatial_control.py')
    assert tl.read(hist/'pilot.json')['plan']==lc.sha(hist/'plan.json')
    plan=dict(exploratory=True,lock=lock,target=target,controls=[W,C,L],code=lc.sha(__file__),
              previous_plan=lc.sha(hist/'plan.json'),mode='Recalculate one original paired fit before full evaluation of the new controls. Real starts only.')
    tl.dump(out/'plan.json',plan)
    commit=lc.sha(out/'plan.json')
    if not pilot:
        pilot_note=tl.read(out/'pilot.json')
        assert pilot_note['plan']==commit and len(pilot_note['files'])==1
        assert all(lc.sha(out/k)==h for k,h in pilot_note['files'].items())
    if t=='deepcrack':
        with np.load(ref/'train_rgb.npz',allow_pickle=False)as f:
            tid,tx=f['ids'].tolist(),f['rgb']
        assert len(tid)==288
    else:
        tid,tx=matrix.cache_cif(ROOT/'cif_rgb')
        assert len(tid)==380
    raw,z=m.open_archive(archive)
    checked={};start=time.monotonic();test=None
    with raw,z,ThreadPoolExecutor(max_workers=7)as workers:
        for s in m.D[:1] if pilot else m.D:
            ids,xy=matrix.samples(z,s,labeled=True)
            pre=matrix.anchors_for(z,s,'A',ROOT/'A')
            replay,_=matrix.replay_source(z,xy,'A',64)
            anchors.setup(0)
            bank,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
            log['summary']=scenes.summary(bank,log,64)
            rec=tl.route(ref/'models','A',s,t)
            assert log==tl.read(rec/'rank.json')
            for i in range(1 if pilot else 3):
                original=old['models']['A/'+s+'_to_'+t+'/v6/'+str(i)]
                paired=tl.read(rec/'v6'/(str(i)+'.json'))
                assert paired['bank']==log['digest'] and paired['anchor']==anchors.state_hash(pre[i])
                assert paired['model']==original['model'] and paired['failure'] is None
                dest=out/s/(str(i)+'.json')
                isp=(s==m.D[0] and i==0)
                note=dict(source=s,target=t,branch='A',seed=i,anchor=paired['anchor'],bank=paired['bank'],
                          paired=paired['model'],plan=commit,pilot=isp)
                if not dest.exists():
                    assert pilot==isp
                    states={};info={}
                    for a in ((V,) if isp else ( ))+(W,C,L):
                        state,meta=fit(pre[i],replay,bank,i,a)
                        if a==V:
                            assert meta['sha256']==original['model'] and meta['loss']==paired['training']['loss']
                        info[a]=meta;states[a]=state
                        if pilot:print('trained',a,meta['sha256'][:12],flush=True)
                    if test is None:test=testset(t,lock)
                    records={}
                    for a,state in states.items():
                        u=score(state,test) if t=='deepcrack' else cif_score(state,test,workers)
                        if a==V:
                            expected=tl.read(tl.route(ref/'results','A',s,t)/('v6_'+str(i)+'.json'))['score'] if t=='deepcrack' else tl.read(ref/'panelresults'/(s+'_'+str(i)+'_v6.json'))['aggregate']['234']
                            assert expected==u,(expected,u)
                        records[a]=dict(score=u,training=info[a])
                        print('scored',s,i,a,round(time.monotonic()-start,1),flush=True)
                    tl.dump(dest,dict(**note,records=records))
                    del states,state
                data=tl.read(dest)
                assert all(data[k]==v for k,v in note.items())
                checked[dest.relative_to(out).as_posix()]=lc.sha(dest)
                print('verified',len(checked),s,t,i,flush=True)
            del bank
    assert len(checked)==(1 if pilot else 15)
    tl.dump(out/(mode+'.json'),dict(files=checked,plan=commit))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]),sys.argv[4])
