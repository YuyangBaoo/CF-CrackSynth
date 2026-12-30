"""Post hoc check of edge replication in the CiF adaptation bank.
The fixed evaluation photographs and declared R1 metric are unchanged.
No target label, threshold or evaluation outcome controls a training choice.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,hashlib,time,json,numpy as np
from spatial_control import ROOT,HERE,V,U,m,tl,matrix,anchors,scenes,torch
from spatial_external import cif_score,digest,testset
import intervention as it
DEST=HERE/'padding'
ARMS=('H',U,V)
def audit(items,metadata,log):
    ds=[];u=np.arange(256)*4+2
    accepted=[d for d in log['draws']if d['status']=='accepted']
    for k,(item,r)in enumerate(zip(items,accepted,strict=True)):
        name=item['bgid'];h,w=metadata[name]['crop'][2:]
        assert r['bg']==name and r['source']==item['mid'] and r['core_pixels']==int(item['core'].sum())
        ok=np.outer(u<h,u<w)
        detail=dict(i=k,bg=name,h=int(h),w=int(w),padded=bool(h<1024 or w<1024),draw=r['draw'],source_mask=item['mid'])
        for key in ['placement','core','support','edge']:
            keep=item[key]
            detail[key]=int(keep.sum())
            detail[key+'_outside']=int((keep&~ok).sum())
        ds.append(detail)
    return ds
def summary(rows):
    out=dict(pairs=len(rows),padded=sum(r['padded']for r in rows),
             affected=sum(r['core_outside']>0 for r in rows),
             all_outside=sum(r['core_outside']==r['core']for r in rows))
    for k in ('placement','core','support','edge'):
        out[k]=sum(r[k]for r in rows)
        out[k+'_outside']=sum(r[k+'_outside']for r in rows)
    return out
def run(mode,archive):
    assert mode in ('pilot','run')
    pilot=mode=='pilot'
    lock=digest(ROOT/'freeze.json')
    meta=tl.read(ROOT/'cif_rgb'/'rgb.json')
    assert len(meta)==380
    metadata={k['uid']:k for k in meta}
    tid,tx=matrix.cache_cif(ROOT/'cif_rgb')
    selected=[i for i,v in enumerate(tid)if min(metadata[v]['crop'][2:])==1024]
    tid2=[tid[i] for i in selected];tx2=tx[selected]
    assert len(tid2)==336
    plan=dict(questions='Unplanned sensitivity after visual inspection of 64 training pairs from the first source. Evaluate all five sources and all seeds with three fixed arms. Report every sign. Original findings remain primary.',
             rule='Count a grid location as outside when its center (4i+2,4j+2) is outside the unpadded window. For the sensitivity fit, drop entire adaptation photographs requiring edge replication. No changes to scoring, loss coefficients, cap, steps or random number streams. Ranking and donor acceptance can change. This is a bank sensitivity analysis and cannot identify a causal effect of padding alone.',
             arms=list(ARMS),target='cif',original_rgb=380,full_window=len(tid2),kept=scenes.ids_digest(tid2),
             seed=[0,1,2],source=m.D,lock=lock,code=digest(Path(__file__)),score_code=digest(HERE/'spatial_external.py'),
             outcome='R1, precision at 1 percent pixel FPR and AP from 16-bit pooled rankings. Pairwise differences before and after adaptation pool restriction. Average seeds within source and weight sources equally.')
    tl.dump(DEST/'plan.json',plan)
    commit=digest(DEST/'plan.json')
    if not pilot:
        info=tl.read(DEST/'pilot.json')
        assert info['plan']==commit and len(info['files'])==1
        assert all(digest(DEST/k)==v for k,v in info['files'].items())
    checked={};t0=time.monotonic()
    raw,z=m.open_archive(archive)
    test=None
    with raw,z,ThreadPoolExecutor(max_workers=5)as workers:
        for s in m.D[:1]if pilot else m.D:
            out=DEST/s
            anchors.setup(0)
            ids,xy=matrix.samples(z,s,labeled=True)
            pre=matrix.anchors_for(z,s,'A',ROOT/'A')
            replay,_=matrix.replay_source(z,xy,'A',64)
            def bank(tx,tid):
                anchors.setup(0)
                items,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
                log['summary']=scenes.summary(items,log,64)
                assert len(items)==64 and log['summary']['outside_motion_pixels']==0
                table=audit(items,metadata,log)
                return items,log,table
            ref=tl.route(ROOT/'models','A',s,'cif')
            old,r0,d0=bank(tx,tid)
            assert r0==tl.read(ref/'rank.json')
            b,r1,d1=bank(tx2,tid2)
            assert not any(t['padded'] or t['core_outside']for t in d1)
            report={'source':s,'original':summary(d0),'restricted':summary(d1),'original_hash':r0['digest'],'restricted_hash':r1['digest'],
                    'retained_identical':len({k['fingerprint'] for k in r0['draws']if k['status']=='accepted'}&{k['fingerprint']for k in r1['draws']if k['status']=='accepted'})}
            tl.dump(out/'audit.json',dict(**report,detail=d0,changed=d1))
            tl.dump(out/'rank.json',r1)
            print('audit',s,report['original'],flush=True)
            for i in range(1 if pilot else 3):
                isp=(s==m.D[0] and i==0)
                file=out/(str(i)+'.json')
                note=dict(source=s,seed=i,pilot=isp,plan=commit,bank=r1['digest'],anchor=anchors.state_hash(pre[i]))
                if not file.exists():
                    assert pilot==isp
                    records={};states={};run={}
                    for a in ARMS:
                        if pilot:
                            state,check=it.adapt(pre[i],replay,old,i,a)
                            expected=tl.read(ref/a/(str(i)+'.json'))
                            assert check['sha256']==expected['model'] and check['loss']==expected['training']['loss']
                            print('recovered',a,check['sha256'][:16],flush=True)
                        state,info=it.adapt(pre[i],replay,b,i,a)
                        assert info['sha256']==anchors.state_hash(state)
                        states[a]=state;run[a]=info
                        if pilot:print('fit',a,info['sha256'][:16],flush=True)
                    if test is None:test=testset('cif',lock)
                    for a,state in states.items():
                        metrics=cif_score(state,test,workers)
                        refm=tl.read(ROOT/'panelresults'/(s+'_'+str(i)+'_'+a+'.json'))
                        assert all(metrics[k]==refm['aggregate']['234'][k] for k in ('npos','nneg'))
                        records[a]=dict(score=metrics,training=run[a])
                        print('scored',s,i,a,round(time.monotonic()-t0,2),flush=True)
                    tl.dump(file,dict(**note,records=records))
                    del state,states
                rec=tl.read(file)
                assert all(rec[k]==v for k,v in note.items())
                checked[file.relative_to(DEST).as_posix()]=digest(file)
                print('verified',s,i,len(checked),flush=True)
            del old,b
    assert len(checked)==(1 if pilot else 15)
    tl.dump(DEST/(mode+'.json'),dict(plan=commit,files=checked))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
