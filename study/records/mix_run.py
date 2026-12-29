"""Stage a one-seed check, then the matched training and adaptation comparison.
The full run skips the pilot cases already checked. No new external estimates.
Store only trained source tensors, scores, schedules and state digests.
"""
from mix_design import *
import time
import torch
import material as m,anchors,matrix,intervention as it,scenes,trainlab as tl,scorelab as sl
from link_control import evaluate
assert D==m.D
def train(xy,syn,seed):
    # Same AdamW implementation as anchors.train with precomputed orders.
    anchors.setup(seed)
    net=m.model().to('cuda').train()
    n=len(xy[0]);mix=syn is not None
    data=[np.concatenate((v,a)) for v,a in zip(xy,syn,strict=True)] if mix else xy
    X,Y=anchors.data_tensors(*data,'cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    ix=order(n,seed)[int(mix)]
    history=[];steps=0;t0=time.monotonic()
    for ep,seq in enumerate(ix,1):
        losses=[]
        for j in range(0,n,16):
            take=torch.as_tensor(seq[j:j+16],device='cuda')
            opt.zero_grad(set_to_none=True)
            loss=anchors.seg(net(X.index_select(0,take)),Y.index_select(0,take))
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            steps+=1
        avg=float(torch.stack(losses).mean())
        if not np.isfinite(avg):raise FloatingPointError('source training')
        history.append(avg)
        if not ep%30:print('source pass',ep,steps,round(time.monotonic()-t0,1),flush=True)
    assert steps==design(n,seed)['steps']
    state=anchors.cp(net)
    return state,dict(seed=seed,steps=steps,epochs=120,lr=.001,batch=16,loss=history,
          seconds=time.monotonic()-t0,sha256=anchors.state_hash(state))
def archive(z,out,pilot):
    rows={x['sample_id']:x for x in m.records(z,'csf50k_full') if x['split']=='train'}
    seq=pool_ids(list(rows))
    if not (out/'plan.json').exists():
        assert pilot
        dump(out/'plan.json',dict(utc=utc(),plan=plan(),ids=seq))
    ident,lock=validate(out)
    assert seq==lock['ids']
    print('plan',ident,'loading',len(seq),'pairs',flush=True)
    data=m.arr(z,[rows[k] for k in seq],need_mask=True)
    f=out/'pairs.json'
    dump(f,dict(plan=ident,rgb=hashlib.sha256(data[0].tobytes()).hexdigest(),
        masks=hashlib.sha256(data[1].tobytes()).hexdigest(),positives=int(data[1].sum())))
    return ident,data
def weights(out,s,i,ids,real,art,ident,grouped,pilot):
    dest=out/'source'/s/(str(i)+'.json')
    path=dest.with_suffix('.pt')
    n=len(ids)
    start=dict(plan=ident,source=s,schedule=design(n,i),real=scenes.ids_digest(ids),
        pool=sha(out/'pairs.json'),control=sha(grouped/s/str(i)/'anchor.json'))
    if not dest.is_file():
        if pilot:
            # Model, all ordered training losses and number of steps must agree.
            state,note=train(real,None,i)
            old=read(grouped/s/str(i)/'anchor.json')
            assert note['sha256']==old['sha256'] and note['loss']==old['loss'] and note['steps']==old['steps']
            dump(out/'control.json',dict(**start,training=note))
            del state
            print('exact anchor and full loss history',s,i,flush=True)
        begin=utc()
        state,note=train(real,art,i)
        assert note['steps']==read(grouped/s/str(i)/'anchor.json')['steps']
        assert note['sha256']!=read(grouped/s/str(i)/'anchor.json')['sha256']
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix('.partial')
        torch.save(state,temp)
        os.replace(temp,path)
        dump(dest,dict(**start,begin=begin,end=utc(),training=note,checkpoint=sha(path)))
        del state
    saved=read(dest)
    assert {k:saved[k] for k in start}==start and sha(path)==saved['checkpoint']
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert anchors.state_hash(state)==saved['training']['sha256']
    print('verified source',s,i,flush=True)
    torch.cuda.empty_cache()
    return state
def score_source(state,i,data,cal):
    record=evaluate(state,'anchor',i,data,cal)
    return dict(model=anchors.state_hash(state),**record)
def verify_scores(leg,rec):
    assert leg['model']==rec['model']
    assert all(leg[k]==rec[k] for k in ['score','cal','operating'])
    assert len(leg['images'])==rec['n']
    for k,v in rec['structure'].items():assert v==leg['structure'][k]
def fit_bank(z,folder,old,models,xyz,xy,ids,domain,branch,ident):
    txid,tx=xyz
    assert not set(txid)&set(ids)
    anchors.setup(0)
    try:
        bank,log=scenes.bank(tx,txid,xy[1],ids,models,K=64,random_order=False)
        log['summary']=scenes.summary(bank,log,64)
        assert log['summary']['outside_motion_pixels']==0
    except RuntimeError as e:
        if not str(e).startswith(('no eligible image','QC bank incomplete')):raise
        log={'failure':str(e),'digest':'unavailable'}
        bank=None
    if branch=='A':assert log==read(old/'rank.json')
    meta=dict(plan=ident,source_ids=scenes.ids_digest(ids),target_ids=scenes.ids_digest(txid),
               ranker=anchors.state_hash(models[1]),teacher=anchors.state_hash(models[0]),rank=log)
    dump(folder/'bank.json',meta)
    if bank is not None:tl.cache_masks(folder/'rank.npz',bank)
    return bank,meta
def fit_case(comb,seed,bank,log,student,xy,fit_refs,pilot):
    key=anchors.state_hash(student)
    models={};reg={}
    for a in ARMS:
        if bank is None:
            state=student
            info=dict(sha256=key,updates=0,arm=a,failure=log['failure'])
        else:
            state,info=it.adapt(student,xy,bank,seed,a)
            state=it.fused(student,state,1)
            assert info['updates']==100 and info['seed']==seed and info['cap']==64
        assert info['sha256']==anchors.state_hash(state)
        if comb=='AA':
            assert pilot
            before=read(fit_refs/a/(str(seed)+'.json'))
            assert before['model']==info['sha256'] and before['anchor']==key
            assert before['bank']==log['digest'] and before['training']['loss']==info['loss']
        reg[a]=info
        models[a]=state
        if pilot:print('verified fit',comb,a,info['sha256'][:14],flush=True)
    return models,reg
def record(z,folder,s,t,student,seed,comb,xy,bank,log,fit_refs,score_refs,ident,pilot,cal,test):
    dest=folder/(comb+'_'+str(seed)+'.json')
    sample=dict(plan=ident,source=s,target=t,comb=comb,seed=seed,bank=sha(folder/'bank.json'),
                anchor=anchors.state_hash(student),failure=log.get('failure'))
    if not dest.exists():
        start=utc()
        trained,meta=fit_case(comb,seed,bank,log,student,xy,fit_refs,pilot)
        cutoff=utc()
        if s not in cal:cal[s]=sl.calibration(z,s)
        if t not in test:test[t]=sl.items(z,t,'test')
        scores={'anchor':score_source(student,seed,test[t],cal[s])}
        for a in ARMS:
            q=evaluate(trained[a],a,seed,test[t],cal[s])
            scores[a]=dict(model=meta[a]['sha256'],training=meta[a],**q)
        if comb=='AA':
            for a,r in scores.items():verify_scores(read(score_refs/(a+'_'+str(seed)+'.json')),r)
        dump(dest,dict(**sample,start=start,cutoff=cutoff,finished=utc(),records=scores))
    saved=read(dest)
    assert {k:saved[k] for k in sample}==sample and set(saved['records'])==set(['anchor']+ARMS)
    return dest


def run(mode,raw,grouped,base,dev,out,original):
    pilot=mode=='pilot'
    if mode not in ('pilot','run'):raise ValueError(mode)
    design_lock=matrix.readlock(dev)
    assert design_lock['rho']==1 and design_lock['cap']==64
    t0=time.monotonic()
    part,z=m.open_archive(raw)
    registry={};inputs={};cal={};test={};scores={}
    with part,z:
        ident,syn=archive(z,out,pilot)
        prior={}
        if not pilot:
            proof=read(out/'pilot.json')
            assert proof['plan']==ident and len(proof['cases'])==2
            prior=proof['cases']
            assert all(sha(out/f)==h for f,h in {**prior,**proof['ledger']}.items())
        def add(k):registry[k.relative_to(out).as_posix()]=sha(k)
        add(out/'pairs.json')
        for s in D[:1] if pilot else D:
            ids,xy=matrix.samples(z,s,labeled=True)
            A=matrix.anchors_for(z,s,'A',grouped)
            M={}
            for i in range(1 if pilot else 3):
                old=grouped/s/str(i)/'anchor.json'
                f=out/'real_meta'/s/(str(i)+'.json')
                f.parent.mkdir(parents=True,exist_ok=True)
                if not f.exists():f.write_bytes(old.read_bytes())
                assert sha(f)==sha(old)
                add(f)
                M[i]=weights(out,s,i,ids,xy,syn,ident,grouped,pilot)
                add(out/'source'/s/(str(i)+'.json'))
            add(out/'control.json')
            for t in D[1:2] if pilot else D:
                if t==s:continue
                ref=tl.route(base,'A',s,t)
                assert design_lock==read(ref/'design.json')['selection']
                if t not in inputs:inputs[t]=matrix.samples(z,t)
                old=tl.route(original,'A',s,t)
                for br,crew in [('A',A)] if pilot else [('A',A),('M',M)]:
                    folder=out/'adapt'/(s+'_to_'+t)/br
                    bank,reg=fit_bank(z,folder,ref,crew,inputs[t],xy,ids,t,br,ident)
                    add(folder/'bank.json')
                    for comb in (['AA','MA'] if pilot else ['MA'] if br=='A' else ['AM','MM']):
                        for seed in range(1 if pilot else 3):
                            student=(A if comb[0]=='A' else M)[seed]
                            dest=record(z,folder,s,t,student,seed,comb,xy,bank,reg['rank'],ref,old,ident,pilot,cal,test)
                            k=dest.relative_to(out).as_posix()
                            scores[k]=sha(dest)
                            if k in prior:assert prior[k]==scores[k]
                            print('checked',len(scores),s,t,comb,seed,round(time.monotonic()-t0,1),flush=True)
                    if bank is not None:
                        sl.training_audit(z,t,folder,folder/'screen.json')
                        if br=='A':assert read(folder/'screen.json')['rank']==read(old/'screening.json')['rank']
                        add(folder/'screen.json')
                    del bank
    assert len(scores)==(2 if pilot else 180)
    final=out/(mode+'.json')
    if not final.exists():
        dump(final,dict(utc=utc(),plan=ident,ledger=registry,cases=scores))
    assert read(final)['ledger']==registry and read(final)['cases']==scores
    print('checked',len(scores),'conditions',len(registry),'other inputs',round(time.monotonic()-t0,1),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
