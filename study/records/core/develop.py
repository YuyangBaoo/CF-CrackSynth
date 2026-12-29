"""One global cap and coefficient, selected on the TUT source-validation split.
Does not read official TUT test data, target-domain labels or CiF.
Smoke results below are internal development checks only."""
import time,json
from pathlib import Path
import numpy as np
import torch
import anchors, material as m, scenes, intervention as it
from protocol_checks import choose_global
from audit_archive import save

RULE=dict(global_selection=dict(cap_candidates=[64,128,256],fusion_candidates=[0,.25,.5,.75,1],seeds=[0,1,2],tie_epsilon=.001))
# All are internal controls. They are not further candidates for model selection.
CHECK_ARMS=('replay','H','H_edge','st','v6_unlinked','v6_no_zero','single_core','four_unlinked','four',
            'four_all_but_lift','four_all_but_inv','four_all_but_out')
def build(z,models,dev='cuda',progress=None):
    fit,proxy,val=m.dev_split(z)
    assert [len(a) for a in (fit,proxy,val)]==[783,196,139]
    x,y=m.arr(z,fit,need_mask=True)
    # Explicitly pass only RGB and opaque IDs, not proxy records.
    tx=m.arr(z,proxy)
    pids=[r['sample_id'] for r in proxy]
    fids=[r['sample_id'] for r in fit]
    start=time.monotonic()
    pool,log=scenes.bank(tx,pids,y,fids,models,device=dev,progress=progress)
    log.update(seconds=time.monotonic()-start,summary=[scenes.summary(pool,log,cap) for cap in RULE['global_selection']['cap_candidates']])
    assert log['summary'][-1]['outside_motion_pixels']==0
    vx,vy=m.arr(z,val,need_mask=True)
    return (x,y),pool,log,(vx,vy)
def evaluate(ck,dval,device):
    vx,vy=dval
    probs=scenes.get_preds(ck,vx,False,device)
    ret=it.at_fpr_fast(vy,probs)
    ret['dice50']=m.per_image_dice(vy,probs,t=.5)
    return ret
def selection(dataset,models,out,progress=None,device='cuda'):
    src,items,log,dval=dataset
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    (out/'design.json').write_text(json.dumps(RULE,indent=2),encoding='utf8')
    (out/'draws.json').write_text(json.dumps(log,ensure_ascii=False),encoding='utf8')
    rows=[];diag=[]; states={}
    for cap in RULE['global_selection']['cap_candidates']:
        for seed in RULE['global_selection']['seeds']:
            start=models[seed]
            trained,meta=it.adapt(start,src,items[:cap],seed,'v6',device,progress=progress)
            states[cap,seed]=trained
            diag.append(meta)
            for rho in RULE['global_selection']['fusion_candidates']:
                stats=evaluate(it.fused(start,trained,rho),dval,device)
                rows.append(dict(role='development_validation',cap=cap,seed=seed,rho=rho,**stats))
            if progress is not None:progress.update(grid_rows=len(rows))
    choice=choose_global(rows,RULE)
    save(out,'grid.csv',rows)
    save(out,'v6_runs.csv',diag)
    for seed in RULE['global_selection']['seeds']:
        assert len({r['recall_at_fpr_1pct'] for r in rows if r['seed']==seed and not r['rho']})==1
    (out/'selection.json').write_text(json.dumps(choice,indent=2),encoding='utf8')
    return choice,{s:states[choice['cap'],s] for s in models},rows
def check(dataset,models,selection,out,progress=None,device='cuda',arms=CHECK_ARMS):
    src,items,log,dval=dataset
    out=Path(out)
    result=[]
    diagnostics=[]
    selected,v6,grid=selection
    cap,rho=selected['cap'],selected['rho']
    for seed in RULE['global_selection']['seeds']:
        start=models[seed]
        for arm in ['anchor','v6']+list(arms):
            if arm=='anchor':
                trained=start
            elif arm=='v6':
                trained=v6[seed]
            else:
                trained,diag=it.adapt(start,src,items[:cap],seed,arm,device,progress=progress)
                diagnostics.append(diag)
            for c in sorted({float(rho),1.}):
                stats=evaluate(it.fused(start,trained,c),dval,device)
                result.append(dict(role='development_validation',arm=arm,seed=seed,cap=cap,rho=c,**stats))
            if progress is not None:progress.update(checks=len(result))
    save(out,'checks.csv',result)
    save(out,'controls.csv',diagnostics)
    return result,diagnostics
def run(z,models,out,progress=None,device='cuda'):
    d=build(z,models,device,progress)
    chosen=selection(d,models,out,progress,device)
    results=check(d,models,chosen,out,progress,device)
    return d[2]['summary'],chosen[0],results
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('archive');p.add_argument('anchor_dir',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--reproduce-selection',action='store_true')
    args=p.parse_args()
    if not args.reproduce_selection:p.error('Use the supplied grid and selection for the single-seed feasibility stage.')
    f,z=m.open_archive(args.archive)
    with f,z:
        ck={s:torch.load(args.anchor_dir/f'tut{s}.pt',map_location='cpu',weights_only=True) for s in range(3)}
        for s,state in ck.items():
            record=json.loads((args.anchor_dir/f'tut{s}.json').read_text())
            assert anchors.state_hash(state)==record['sha256'] and record['epochs']==120
        print(run(z,ck,args.out)[:2])
