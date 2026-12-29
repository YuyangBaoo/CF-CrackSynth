"""Retrospective sensitivity to the starting point. Apply the identical probe
construction to the submission's strongest in-house unadapted source+CSF
segmentors. Keep this outside the protocol B rerun. No CiF support.
First call fit. Once all of B is complete, call score. Do not select the
better starting point for any target. These initializers are not independent.
"""
import sys, time, argparse, multiprocessing as mp, concurrent.futures as fut
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import torch,numpy as np,material as m,matrix,observer as ob,anchors,ruler,trainlab as tl,scorelab as ev
from protocol_checks import fingerprint
D=m.D
ARMS=['probe','photo','ridge','pyramid','net_only']
def fit(z,out):
    stage=out/'fit'
    cache={}
    for s in D:
        ids,(_,masks)=matrix.samples(z,s,labeled=True)
        states=matrix.anchors_for(z,s,'B')
        keys={k:anchors.state_hash(v) for k,v in states.items()}
        for t in D:
            if t==s:continue
            p=stage/(s+'_to_'+t)
            if t not in cache:cache[t]=matrix.samples(z,t)
            ti,x=cache[t];bk=ob.make_bank(x,ti,masks,ids)
            tl.dump(p/'probe_bank.json',ob.metadata(bk[0]))
            for k in tl.SEEDS:
                dest=p/(str(k)+'.json')
                if dest.exists():
                    prev=tl.read(dest);assert prev['model']==keys[k];continue
                anchors.setup(k)
                net=ruler.prepnet(states[k])
                result=ob.estimate(net,bk,masks,ARMS)
                tl.dump(dest,dict(model=keys[k],source=s,target=t,seed=k,estimate=result))
                del net
            del bk
            print('fitted',s,t,flush=True)
        del states
    paths=sorted(stage.glob('*/*.json'))
    assert len(paths)==80
    tl.dump(out/'ready.json',dict(records={p.relative_to(stage).as_posix():fingerprint(p) for p in paths},arms=ARMS,script=fingerprint(__file__)))
def score(z,out,models,temp,workers):
    stage=out/'fit';ready=tl.read(out/'ready.json')
    assert ready['arms']==ARMS and ready['script']==fingerprint(__file__)
    assert all(fingerprint(stage/k)==v for k,v in ready['records'].items())
    assert (models/'design_lock.json').is_file()
    for s in D:
        for t in D:
            if s!=t:
                bd=tl.route(models,'B',s,t)
                assert (bd/'complete.json').is_file()
                for k in tl.SEEDS:
                    assert tl.read(bd/'anchor'/(str(k)+'.json'))['model']==tl.read(stage/bd.name/(str(k)+'.json'))['model']
    temp.mkdir(exist_ok=True,parents=True)
    active=[];cal={}
    with fut.ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for t in D:
            data=ev.items(z,t,'test')
            for tag in ('y','ref'):np.save(temp/(t+'.'+tag+'.npy'),data[tag],allow_pickle=False)
            for s in D:
                if s==t:continue
                label=s+'_to_'+t
                p=stage/label;dest=out/'scores'/label
                if (dest/'evaluated.json').is_file():continue
                if s not in cal:cal[s]=ev.calibration(z,s)
                for k in tl.SEEDS:
                    src=tl.read(p/(str(k)+'.json'))
                    anchors.setup(k)
                    net=ruler.prepnet(tl.get_state(models,src['model']))
                    table=ev.cal_all(net,src['estimate'],ARMS,cal[s])
                    scores=ob.apply(net,data['rgb'],src['estimate'],ARMS)
                    for a in ARMS:
                        f=dest/(a+'_'+str(k)+'.json')
                        if f.exists():continue
                        meta=dict(tag='Bplus_'+label,source=s,target=t,seed=k,arm=a,branch='Bplus',model=src['model'],failure=None)
                        ev.submit(pool,active,temp,f,a,scores[a],table[a],data,meta,max(2,2*workers))
                    del net,scores
                for j in active:ev.write_result(j)
                active.clear()
                assert all((dest/(a+'_'+str(k)+'.json')).exists() for a in ARMS for k in tl.SEEDS)
                tl.dump(dest/'evaluated.json',dict(methods=ARMS,seeds=list(tl.SEEDS),role='test',n=len(data['ids'])))
                print('scored',s,t,flush=True)
            for tag in ('y','ref'):(temp/(t+'.'+tag+'.npy')).unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','score']);p.add_argument('part');p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path);p.add_argument('--temp',type=Path);p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    f,z=m.open_archive(args.part)
    with f,z:
        if args.action=='fit':fit(z,args.output)
        elif args.models and args.temp:score(z,args.output,args.models,args.temp,args.workers)
        else:p.error('pass --models and --temp for scoring')
