"""Later replication on the official DeepCrack split from Liu et al.
The route loop below follows core/trainlab.py with these explicit differences.
The recipient is deepcrack. Both source families use the same eight fitting
arms, the original twelve readouts, and the original fixed settings.
No changes to ranked candidates, insertion, gradients or readout estimation.
"""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
from trainlab import *
def arms(branch,target):
    assert branch in ('A','B') and target=='deepcrack'
    return PANEL
def extra(branch,target):
    return ob.CONTROLS
def fit_route(root,branch,s,t,design,source_data,rgb,seeds=SEEDS):
    start=time.monotonic()
    d=source_data
    ids,xy,model,replay=d['ids'],d['data'],d['models'],d['replay']
    tid,tx=rgb
    if set(ids)&set(tid):raise ValueError('identity overlap')
    if s==t or s not in D or t!='deepcrack':raise ValueError('domain')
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


def run_deep(arch,grouped,dev,inputs,root,phase='full'):
    design=matrix.readlock(dev)
    plan=read(inputs/'train_manifest.json')
    assert plan['stage']=='train_RGB_only' and plan['rgb']==fingerprint(inputs/'train_rgb.npz')
    assert not (inputs/'test_grid.npz').exists()
    with np.load(inputs/'train_rgb.npz',allow_pickle=False) as ar:
        ids=ar['ids'].tolist();x=ar['rgb']
    assert ids==plan['selected'] and x.shape==(288,256,256,3) and x.dtype==np.uint8
    assert len(set(ids))==288
    assert plan['test_metadata_count']==237
    assert plan['test_families']==60
    assert phase in ('full','smoke')
    full=phase=='full'
    if full:assert (root.parent/'smoke/checked.json').exists()
    f,z=m.open_archive(arch)
    with f,z:
        for branch in (('A','B') if full else ('A',)):
            for s in (D if full else D[:1]):
                sd=source(z,s,branch,grouped,root)
                fit_route(root,branch,s,'deepcrack',design,sd,(ids,x),SEEDS if full else (0,))
                del sd
                torch.cuda.empty_cache()
    if not full:
        path=route(root,'A',D[0],'deepcrack')
        ready=read(path/'complete.json')
        assert not ready['errors']
        head=read(path/'observer/0.json')['estimate']
        assert len(head['heads'])==12
        assert not head['heads']['probe']['fallback']
        assert head['permutation_error']<1.e-6 and np.isfinite(head['effect']).all()
        assert len(read(path/'probe_bank.json'))==64
        assert all(read(path/arm/'0.json')['training']['updates']==100 for arm in PANEL if arm!='anchor')
        dump(root/'checked.json',dict(code=fingerprint(__file__),train=plan['rgb'],control=ready['arms'],readout=ready['analytic']))
        print('smoke passed. RGB only.')
    else:
        for s in D:
            for b in ('A','B'):
                check=read(route(root,b,s,'deepcrack')/'complete.json')
                assert len(check['seeds'])==3
        print('completed 10 groups without opening the test split')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run_deep(*map(Path,sys.argv[1:6]),sys.argv[6])
