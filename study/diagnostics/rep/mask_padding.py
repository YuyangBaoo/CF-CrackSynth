"""Post hoc loss-mask sensitivity for the CiF training pairs.
H, Insert, Paired. Same image bytes, orders, donors and 64 accepted pairs.
Keep the valid subset in every target loss. Never change test scoring.
Compare with the original and the whole-photograph exclusion separately.
"""
from pathlib import Path
import numpy as np,sys,time,hashlib
from concurrent.futures import ThreadPoolExecutor
from spatial_control import ROOT,HERE,V,U,m,matrix,tl,scenes,anchors,torch
from spatial_external import digest
from correspondence_intervals import sample,calc_cif,blank
from padding import ARMS,audit,summary
import intervention as it
DEST=HERE/'masking'
def crop(items,table):
    filtered=[];x=np.arange(256)*4+2;sha=hashlib.sha256()
    for old,rec in zip(items,table,strict=True):
        valid=np.outer(x<rec['h'],x<rec['w'])
        assert bool(valid.all())== (not rec['padded'])
        new=old.copy()
        for k in ('placement','core','edge','support'):
            new[k]=old[k]&valid
            assert int(new[k].sum())==rec[k]-rec[k+'_outside']
            sha.update(new[k].tobytes())
        assert not (new['core']&~new['support']).any() and not (new['support']&~new['placement']).any()
        assert old['images'] is new['images'] and old['teacher'] is new['teacher']
        filtered.append(new)
    return filtered,sha.hexdigest()
def run(mode,archive):
    assert mode in ('pilot','run')
    pilot=mode=='pilot'
    lock=digest(ROOT/'freeze.json')
    meta=tl.read(ROOT/'cif_rgb'/'rgb.json')
    metadata={k['uid']:k for k in meta}
    tid,tx=matrix.cache_cif(ROOT/'cif_rgb')
    assert len(meta)==len(tid)==380
    plan=dict(posthoc=True,lock=lock,arms=list(ARMS),source=m.D,seed=[0,1,2],code=digest(Path(__file__)),
       deps={nm:digest(HERE/(nm+'.py'))for nm in ('padding','spatial_control','spatial_external','correspondence_intervals')},
       intervention='Keep the original ranked bank of 64 and unchanged input bytes. Remove target loss sites whose centers lie outside the native image (4i+2,4j+2). Intersect all four spatial masks. There is no change in source replay, updates, or random draws. Retain batch and image denominators as specified by the original loss implementation. An image with an empty valid mask contributes zero.',
       interpretation='This isolates the supervision mask in these fits, not the visual context, receptive field or site effects. The 480 test photographs have already been used. Descriptive only. No training settings will be selected.',
       endpoint='R1. Paired minus Hard and Paired minus Insert, and changes in those contrasts. Reuse 10000 draws of photographs in the original order, seed 9187. Equal means over seeds and sources. Descriptive 95% limits conditional on fitted models. Include every sign and all sources.')
    if pilot:tl.dump(DEST/'plan.json',plan)
    assert plan==tl.read(DEST/'plan.json')
    commit=digest(DEST/'plan.json')
    if not pilot:
        proof=tl.read(DEST/'pilot.json')
        assert proof['plan']==commit and len(proof['files'])==1
        assert all(digest(DEST/k)==v for k,v in proof['files'].items())
    checked={};start=time.monotonic()
    raw,z=m.open_archive(archive);test=None
    with raw,z,ThreadPoolExecutor(max_workers=4)as workers:
        for s in m.D[:1]if pilot else m.D:
            anchors.setup(0)
            ids,xy=matrix.samples(z,s,labeled=True)
            pre=matrix.anchors_for(z,s,'A',ROOT/'A')
            replay,_=matrix.replay_source(z,xy,'A',64)
            old,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
            log['summary']=scenes.summary(old,log,64)
            ref=tl.route(ROOT/'models','A',s,'cif')
            assert log==tl.read(ref/'rank.json')
            table=audit(old,metadata,log)
            assert summary(table)['padded']>0
            bank,signature=crop(old,table)
            for i in range(1 if pilot else 3):
                isp=(s==m.D[0] and i==0)
                dest=DEST/s/(str(i)+'.json')
                note=dict(source=s,seed=i,pilot=isp,plan=commit,bank=log['digest'],masked=signature,anchor=anchors.state_hash(pre[i]),audit=summary(table))
                if not dest.exists():
                    assert pilot==isp
                    records={};data={};fit={}
                    for a in ARMS:
                        if pilot:
                            state,check=it.adapt(pre[i],replay,old,i,a)
                            expected=tl.read(ref/a/(str(i)+'.json'))
                            assert check['sha256']==expected['model'] and check['loss']==expected['training']['loss']
                            print('recovered',a,check['sha256'][:16],flush=True)
                        state,info=it.adapt(pre[i],replay,bank,i,a)
                        assert info['sha256']==anchors.state_hash(state)
                        fit[a]=state,info
                        if pilot:print('masked',a,info['sha256'][:16],flush=True)
                    blank()
                    if test is None:test=sample(z,'cif')
                    for a in ARMS:
                        state,info=fit[a]
                        metrics,curve=calc_cif(state,test,workers)
                        orig=ROOT/'panelresults'/(s+'_'+str(i)+'_'+a+'.json')
                        refm=tl.read(orig)
                        assert all(metrics[k]==refm['aggregate']['234'][k] for k in ('npos','nneg'))
                        raw_file=orig.with_suffix('.stats.npz')
                        assert digest(raw_file)==refm['sha256']
                        with np.load(raw_file,allow_pickle=False)as inp:oldcurve=inp['uid']
                        assert oldcurve.shape==curve['uid'].shape==(10001,)
                        assert abs(curve['uid'][0]-metrics['budgets']['0.01']['recall'])<1.e-11
                        assert abs(oldcurve[0]-refm['aggregate']['234']['budgets']['0.01']['recall'])<1.e-11
                        data[a]=curve['uid'];data['old_'+a]=oldcurve
                        records[a]=dict(score=metrics,training=info,original=refm['model'])
                        blank()
                        print('scored',s,i,a,round(time.monotonic()-start,1),flush=True)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(dest.with_suffix('.npz'),**data)
                    tl.dump(dest,dict(**note,records=records,bootstrap=digest(dest.with_suffix('.npz'))))
                    del fit,state
                item=tl.read(dest)
                assert all(item[k]==v for k,v in note.items()) and item['bootstrap']==digest(dest.with_suffix('.npz'))
                checked[dest.relative_to(DEST).as_posix()]=digest(dest)
                print('verified',s,i,len(checked),flush=True)
    assert len(checked)==(1 if pilot else 15)
    tl.dump(DEST/(mode+'.json'),dict(plan=commit,files=checked))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
