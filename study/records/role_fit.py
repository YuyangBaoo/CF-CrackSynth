"""Retrospective role permutations. Five historical targets only.
Each teacher, ranker and initial state is a different fit on the same real source.
Run pilot and role_score.py pilot before run. Do not read any target-test data here.
"""
from pathlib import Path
import json,sys,itertools,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
ARMS=['H','H_edge','v6_unlinked','v6','st']
ROLES=[''.join(p) for p in itertools.permutations('012')]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def work(pilot,raw,anchor,base,dev,out):
    import material as m,anchors,matrix,trainlab as tl,scenes,intervention as it
    design=matrix.readlock(dev)
    assert design['cap']==64 and design['rho']==1
    if not pilot:
        prev=tl.read(out/'pilot_verified.json')
        assert prev['arms']==ARMS and prev['role']=='012' and prev['fit_code']==sha(Path(__file__))
    name='pilot' if pilot else 'fit'
    settings=dict(branch='A',arms=ARMS,roles=ROLES,selection=design,fit_code=sha(Path(__file__)),
              domains=m.D,phase=name,paired_with='012',scope='retrospective; no new external estimates',
              main=['v6-H','v6-v6_unlinked','v6-st'],additional=['H_edge-H','v6_unlinked-H_edge'])
    tl.dump(out/(name+'_plan.json'),settings)
    part,z=m.open_archive(raw)
    start=time.monotonic()
    rgb={};register={}
    with part,z:
        for i,s in enumerate(m.D[:1] if pilot else m.D):
            anchors.setup(0)
            ids,train=matrix.samples(z,s,labeled=True)
            states=matrix.anchors_for(z,s,'A',anchor)
            dig={k:anchors.state_hash(v) for k,v in states.items()}
            for t in (m.D[1:2] if pilot else m.D):
                if s==t:continue
                root=tl.route(base,'A',s,t)
                orig=tl.read(root/'design.json')
                if t not in rgb:rgb[t]=matrix.samples(z,t)
                tid,tx=rgb[t]
                assert not set(tid)&set(ids)
                assert orig['source_ids']==scenes.ids_digest(ids) and orig['target_ids']==scenes.ids_digest(tid)
                assert orig['ranker']==dig[1] and orig['teacher']==dig[0] and orig['selection']==design
                for role in (['012'] if pilot else ROLES[1:]):
                    j,l,k=map(int,role)
                    dest=out/name/(s+'_to_'+t)/role
                    reg=dict(source=s,target=t,role=role,teacher=dig[j],ranker=dig[l],student=dig[k],
                             source_ids=orig['source_ids'],target_ids=orig['target_ids'])
                    anchors.setup(0)
                    if not (dest/'done.json').exists():
                        err=None
                        try:
                            bank,log=scenes.bank(tx,tid,train[1],ids,{0:states[j],1:states[l]},K=64)
                            log['summary']=scenes.summary(bank,log,64)
                        except RuntimeError as e:
                            if not str(e).startswith(('no eligible image','QC bank incomplete')):raise
                            err=str(e);log={'failure':err,'digest':'unavailable'}
                            bank=None
                        if pilot:assert log==tl.read(root/'rank.json')
                        tl.dump(dest/'rank.json',log)
                        if bank is not None:tl.cache_masks(dest/'rank.npz',bank)
                        for a in ARMS:
                            f=dest/(a+'.json')
                            if f.exists():continue
                            ck=states[k]
                            if err:
                                model=tl.put_state(out,ck)
                                info=dict(arm=a,updates=0,seconds=0,failure=err)
                            else:
                                result,info=it.adapt(ck,train,bank,k,a)
                                model=tl.put_state(out,it.fused(ck,result,design['rho']))
                                assert model==info['sha256']
                                del result
                            if pilot:
                                old=tl.read(root/a/(str(k)+'.json'))
                                assert model==old['model'] and log['digest']==old['bank'] and err==old['failure']
                            tl.dump(f,dict(**reg,arm=a,bank=log['digest'],model=model,training=info,failure=err))
                            if pilot:print('model',a,model,flush=True)
                        del bank
                        tl.dump(dest/'done.json',dict(**reg,bank=log['digest'],failure=err))
                    saved=tl.read(dest/'done.json')
                    assert all(saved[q]==v for q,v in reg.items())
                    for a in ARMS:
                        f=dest/(a+'.json')
                        meta=tl.read(f)
                        assert all(meta[q]==v for q,v in saved.items()) and meta['arm']==a
                        assert (out/'weights'/(meta['model']+'.pt')).is_file()
                        register[f.relative_to(out).as_posix()]=sha(f)
                    print(len(register),s,t,role,'s',round(time.monotonic()-start,2),flush=True)
    assert len(register)==(5 if pilot else 500)
    tl.dump(out/(name+'_sealed.json'),dict(settings=settings,files=register))
if __name__=='__main__':
    if not __debug__ or sys.argv[1] not in ('pilot','run'):raise ValueError('choose pilot or run')
    work(sys.argv[1]=='pilot',*map(Path,sys.argv[2:]))
