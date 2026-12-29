"""Grouped fit and adaptation. No target reference masks or outcome data enter a fit.
Run on a private working copy. All model tensors are content addressed.
"""
import time,sys,json,hashlib,os
from pathlib import Path
import numpy as np,torch
import material as m, anchors, matrix, scenes, intervention as it, observer as ob, startup, ruler
from protocol_checks import fingerprint
D=m.D
SEEDS=(0,1,2)
LEGACY=['anchor','H','H_edge','native_H','v6_unlinked','v6','st']
A=matrix.FULL+['probe_H']
B=matrix.COMMON
PANEL=LEGACY+['probe_H']
def arms(branch,target):
    if branch=='B' and target=='cif':raise ValueError('no CSF in external data')
    return PANEL if target=='cif' else A if branch=='A' else B
def extra(branch,target):
    if branch=='B':return ()
    return ob.EXTERNAL if target=='cif' else ob.CONTROLS
def route(root,b,s,t):return Path(root)/b/f'{s}_to_{t}'
def label(b,s,t):return b+'_'+s+'_to_'+t
def dump(f,obj):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False)
    if f.exists():
        if json.loads(f.read_text(encoding='utf8'))!=json.loads(raw):raise ValueError('would replace different file '+str(f))
        return
    temp=f.with_suffix('.partial_'+str(os.getpid()))
    temp.write_text(raw,encoding='utf8');temp.replace(f)
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def put_state(root,state):
    h=anchors.state_hash(state)
    dest=Path(root)/'weights'/f'{h}.pt'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix('.partial_'+str(os.getpid()))
        torch.save(state,tmp)
        ck=torch.load(tmp,map_location='cpu',weights_only=True)
        assert anchors.state_hash(ck)==h
        tmp.replace(dest)
    return h
def get_state(root,h):
    if len(h)!=64 or any(c not in '0123456789abcdef' for c in h):raise ValueError('invalid key')
    ck=torch.load(Path(root)/'weights'/(h+'.pt'),map_location='cpu',weights_only=True)
    if anchors.state_hash(ck)!=h:raise ValueError('bad tensor content '+h)
    return ck
def ordered_h(tx,tid,models,order):
    indices={k:j for j,k in enumerate(tid)}
    pick=[indices[k] for k in order]
    t=scenes.get_preds(models[0],tx[pick],True,'cuda')
    blank=np.zeros((256,256),bool)
    return [dict(images=tx[idx:idx+1],teacher=p,placement=scenes.safe(p),core=blank,support=blank,
                 nuisance=blank,edge=blank,bgid=tid[idx]) for idx,p in zip(pick,t,strict=True)]
def cache_masks(dest,bank):
    # Training-side masks only, for the independent evaluator's contamination audit.
    content=dict(bgid=np.array([v['bgid'] for v in bank]),placement=np.packbits(np.stack([v['placement'] for v in bank]),axis=2),
                 core=np.packbits(np.stack([v['core'] for v in bank]),axis=2))
    if dest.exists():
        with np.load(dest,allow_pickle=False) as x:assert all(np.array_equal(x[k],v) for k,v in content.items())
    else:np.savez_compressed(dest,**content)
def source(z,name,branch,grouped,root):
    ids,data=matrix.samples(z,name,labeled=True)
    models=matrix.anchors_for(z,name,branch,grouped)
    weights={k:put_state(root,v) for k,v in models.items()}
    replay,csf=matrix.replay_source(z,data,branch,64)
    return dict(ids=ids,data=data,models=models,weights=weights,replay=replay,csf=csf)
def satisfy(root,folder,methods,seeds,regime):
    for seed in seeds:
        for arm in methods:
            rec=read(folder/arm/(str(seed)+'.json'))
            if rec['regime']!=regime or rec['arm']!=arm or rec['seed']!=seed:raise ValueError('protocol mismatch')
            if not (Path(root)/'weights'/(rec['model']+'.pt')).exists():raise FileNotFoundError(rec['model'])
def fit_route(root,branch,s,t,design,source_data,rgb,seeds=SEEDS):
    start=time.monotonic()
    d=source_data
    ids,xy,model,replay=d['ids'],d['data'],d['models'],d['replay']
    tid,tx=rgb
    if set(ids)&set(tid):raise ValueError('identity overlap')
    if s==t or s not in D or t not in D+['cif']:raise ValueError('domain')
    if design['cap']!=64 or design['rho']!=1:raise ValueError('wrong development choice')
    folder=route(root,branch,s,t);folder.mkdir(exist_ok=True,parents=True)
    methods=arms(branch,t)
    acc=extra(branch,t)
    tag=label(branch,s,t)
    regime=dict(branch=branch,source=s,target=t,selection=design,source_ids=scenes.ids_digest(ids),
                target_ids=scenes.ids_digest(tid),ranker=d['weights'][1],teacher=d['weights'][0],
                replay_csf=d['csf'])
    regime=json.loads(json.dumps(regime))
    dump(folder/'design.json',regime)
    complete=folder/'complete.json'
    if complete.exists():
        ready=read(complete)
        assert set(ready['seeds'])==set(seeds) and set(ready['arms'])==set(methods) and set(ready['analytic'])==set(acc)
        satisfy(root,folder,methods,seeds,regime)
        return
    print('start',tag,flush=True)
    errors={}
    if acc:
        bank=ob.make_bank(tx,tid,xy[1],ids)
        md=ob.metadata(bank[0]);dump(folder/'probe_bank.json',md)
        order=[v['uid'] for v in md]
        for seed in seeds:
            f=folder/'observer'/(str(seed)+'.json')
            if f.exists():
                r=read(f);assert r['model']==d['weights'][seed] and r['regime']==regime
                continue
            anchors.setup(seed)
            net=ruler.prepnet(model[seed])
            t0=time.monotonic()
            result=ob.estimate(net,bank,xy[1],acc)
            torch.cuda.synchronize()
            rec=dict(arm='observer',seed=seed,regime=regime,model=d['weights'][seed],estimate=result,seconds=time.monotonic()-t0)
            dump(f,rec)
            del net
        del bank
    def group_key(k):
        if k=='probe_H':return 'probe_H'
        return ('native_' if k.startswith('native_') else '')+('random' if 'random_' in k else 'rank')
    for kind in ['rank','random','native_rank','native_random','probe_H']:
        names=[k for k in methods if group_key(k)==kind]
        if not names:continue
        if all((folder/k/(str(seed)+'.json')).exists() for k in names for seed in seeds):
            meta=read(folder/(kind+'.json'))
            if meta.get('failure'):errors[kind]=meta['failure']
            continue
        native=kind.startswith('native')
        rnd='random' in kind
        tick=time.monotonic()
        try:
            if kind=='probe_H':
                bank=ordered_h(tx,tid,model,order)
                log=dict(screened=len(bank),digest=scenes.ids_digest(order),unique=len(set(order)),ordered=order)
            elif native:bank,log=scenes.native_negative(tx,tid,model,64,random_order=rnd)
            else:
                bank,log=scenes.bank(tx,tid,xy[1],ids,model,K=64,random_order=rnd)
                log['summary']=scenes.summary(bank,log,64)
        except RuntimeError as err:
            if not str(err).startswith(('no eligible image','QC bank incomplete')):raise
            errors[kind]=str(err)
            log={'failure':str(err),'digest':'unavailable'}
            bank=None
        dump(folder/(kind+'.json'),log)
        if bank is not None:cache_masks(folder/(kind+'.npz'),bank)
        print('bank',tag,kind,'seconds',round(time.monotonic()-tick,2),'error',kind in errors,flush=True)
        for seed in seeds:
            ck=model[seed]
            initial=d['weights'][seed]
            for name in names:
                f=folder/name/(str(seed)+'.json')
                if f.exists():continue
                base=name.removeprefix('native_').removeprefix('random_').removeprefix('probe_')
                failure=None if base in ('anchor','replay') else errors.get(kind)
                if base=='anchor' or failure:
                    ident=initial
                    info=dict(arm=base,updates=0,seconds=0,failure=failure)
                else:
                    state,info=it.adapt(ck,replay,bank or [],seed,base)
                    ident=put_state(root,it.fused(ck,state,design['rho']))
                    assert ident==info['sha256']
                    del state
                rec=dict(seed=seed,arm=name,anchor=initial,model=ident,regime=regime,training=info,
                         bank=log['digest'],kind=kind,failure=failure)
                dump(f,rec)
            print('stage',tag,kind,seed,'seconds',round(time.monotonic()-start,2),flush=True)
        del bank
    satisfy(root,folder,methods,seeds,regime)
    dump(complete,dict(seeds=list(seeds),arms=methods,analytic=list(acc),errors=errors,seconds=time.monotonic()-start))
    print('complete',tag,flush=True)
def run(z,root,grouped,dev,cif,b,indices,tasks):
    design=matrix.readlock(dev)
    assert design['rho']==1 and design['cap']==64
    if b=='B' and 'cif' in tasks:raise ValueError('external is CSF-free')
    rgb={}
    for i in indices:
        s=D[i]
        ss=source(z,s,b,grouped,root)
        for t in tasks:
            if t==s:continue
            if t not in rgb:
                rgb[t]=matrix.cache_cif(cif) if t=='cif' else matrix.samples(z,t)
            fit_route(root,b,s,t,design,ss,rgb[t])
        del ss
        torch.cuda.empty_cache()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts');p.add_argument('out',type=Path);p.add_argument('anchors',type=Path);p.add_argument('development',type=Path)
    p.add_argument('--branch',choices=('A','B'),required=True)
    p.add_argument('--cif',type=Path)
    p.add_argument('--sources',nargs='+',type=int,default=list(range(5)))
    p.add_argument('--targets',nargs='+',choices=D+['cif'],default=D)
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    if not args.full:p.error('Use pilot20.py for seed 0; pass --full to reproduce the multi-seed stage.')
    raw,z=m.open_archive(args.parts)
    with raw,z:run(z,args.out,args.anchors,args.development,args.cif,args.branch,args.sources,args.targets)
