"""Single-seed, one-transfer feasibility check. Historical REAL-only anchors.
The seed-1 ranking model is loaded for fixed inference only. Validation for inspection,
not a confirmatory test, not the corrected five-domain rerun. Never read test.
"""
import numpy as np
import torch,time,json
from pathlib import Path
import matrix,material as m,anchors,scenes,intervention as it,metrics_ref as ref
from audit_archive import save
ARMS=['anchor','H','native_H','v6','st','four_unlinked','four','replay','v6_unlinked']
def trial(z,devdir,out,progress=None,route=('cracktree260','crack500'),fast=False,arms=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    lock=matrix.readlock(devdir)
    assert lock['cap']==64 and lock['rho']==1
    if not (route[0] in m.D and route[1] in m.D and route[0]!=route[1]):raise ValueError('single route')
    routes=[route]
    arms=ARMS if arms is None else arms
    cfg=dict(arms=arms,routes=routes,seeds=[0],locked=lock,fast=fast,
            status='retrospective_validation_only',anchor='archived_real_only',split='retained_validation')
    (out/'bridge_design.json').write_text(json.dumps(cfg,indent=2))
    result=[];timings=[];banks=[]
    for source,target in routes:
        su,xy=matrix.samples(z,source,labeled=True)
        tid,tx=matrix.samples(z,target)
        models={i:m.checkpoint(z,source,'real_only',i)[0] for i in [0,1]}
        K=lock['cap']
        b,log=scenes.bank(tx,tid,xy[1],su,models,K=K)
        first=scenes.summary(b,log,K)
        n,ln=scenes.native_negative(tx,tid,models,K=K)
        plain={k:v for k,v in ln.items() if k!='ranks'}
        banks.append(dict(source=source,target=target,gate=first,ungated=plain))
        # Control versus full eligibility is fixed before evaluating any arm.
        valid,(vx,vy)=matrix.samples(z,target,'val',labeled=True)
        assert not set(valid)&set(tid)
        keep=[]
        for seed,start in [(0,models[0])]:
            for arm in arms:
                if progress is not None:progress.update(source=source,target=target,seed=seed,method=arm,rows=len(result))
                if arm=='anchor':
                    state=start
                else:
                    bank=(n if arm=='native_H' else b)
                    trained,info=it.adapt(start,xy,bank,seed,arm.removeprefix('native_'),progress=progress)
                    state=it.fused(start,trained,lock['rho'])
                    timings.append(dict(source=source,target=target,method=arm,**info))
                p=scenes.get_preds(state,vx,False,'cuda')
                # Exact, tie-grouped AP and ROC for the retained validation images.
                stats=it.at_fpr_fast(vy,p) if fast else ref.at_fpr(vy,p,.01)
                result.append(dict(role='retrospective_validation',source=source,target=target,seed=seed,method=arm,
                              n_images=len(vx),dice50=m.per_image_dice(vy,p,.5),**stats,
                              anchor_sha256=anchors.state_hash(start),weights_sha256=anchors.state_hash(state)))
        save(out,f'{source}_to_{target}.csv',result[-len(arms):])
    save(out,'bridge.csv',result)
    save(out,'timings.csv',timings)
    (out/'banks.json').write_text(json.dumps(banks,indent=2))
    return result,timings,banks

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('devdir',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--source',default='cracktree260',choices=m.D)
    p.add_argument('--target',default='crack500',choices=m.D)
    p.add_argument('--fast',action='store_true',help='skip full sorting and AP during the feasibility screen')
    a=p.parse_args()
    anchors.setup(0)
    raw,z=m.open_archive(a.archive)
    with raw,z:trial(z,a.devdir,a.out,route=(a.source,a.target),fast=a.fast)
