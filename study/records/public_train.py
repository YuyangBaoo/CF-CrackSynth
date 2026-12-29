"""Transfer the same adaptation objectives to one published starting state.
Only the user-supplied licensed project and the original checkpoint are needed.
The same published initial state is restored before every new set of updates.
"""
from public_design import *
import sys,os,json,math,time,hashlib,gc
import numpy as np
import torch
import material as m,matrix,anchors,scenes,trainlab as tl,scorelab as sl
import reference_umit as pub
import fastregion as fr,fastscore as fs,intervention as it
def bytes_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def initialize(file,dev,out,reference,pilot):
    assert pub.EXPECTED==EXPECTED and sha(file)==EXPECTED and m.D==D
    conf=read(reference/'calibration.json')
    assert conf['normalization']=='unit' and conf['weights']==EXPECTED and conf['n_parameters']==64123409
    assert conf['n_val']==5000 and conf['size']==256
    choice=matrix.readlock(dev)
    assert choice['rho']==1 and choice['cap']==64
    code={Path(p).name:sha(Path(p))for p in [__file__,HERE/'public_design.py',HERE/'public_stats.py',HERE/'reference_umit.py',
             it.__file__,m.__file__,sl.__file__,tl.__file__,anchors.__file__,scenes.__file__,matrix.__file__,fs.__file__]}
    if not (out/'plan.json').exists():
        assert pilot
        dump(out/'plan.json',dict(rule=rule(),utc=utc(),selection=choice,code=code,
                       public_calibration=sha(reference/'calibration.json')))
    tag,plan=verify(out)
    assert plan['code']==code and plan['selection']==choice and plan['public_calibration']==sha(reference/'calibration.json')
    anchors.setup(0)
    net=pub.read_model(file).eval()
    assert sum(p.numel()for p in net.parameters())==64123409
    assert all(p.requires_grad for p in net.parameters())
    start=anchors.cp(net);key=anchors.state_hash(start)
    assert len(start)==894
    return tag,key,net,start,choice
def make_bank(source,target,z,real,srcids,teacher,ref,choice):
    ids,tx=matrix.samples(z,target)
    assert not set(ids)&set(srcids)
    assert read(ref/'design.json')['selection']==choice
    anchors.setup(0)
    bank,log=scenes.bank(tx,ids,real[1],srcids,teacher,K=64,random_order=False)
    log['summary']=scenes.summary(bank,log,64)
    assert len(bank)==64 and log==read(ref/'rank.json') and log['summary']['outside_motion_pixels']==0
    return bank,dict(accepted=len(bank),digest=log['digest'],original=sha(ref/'rank.json'),
                     source_ids=scenes.ids_digest(srcids),target_ids=scenes.ids_digest(ids))
def runfit(net,start,seed,mode,xy,bank,verbose=False):
    anchors.setup(seed)
    net.load_state_dict(start,strict=True)
    net.eval()
    assert mode in ALL[1:] and not any(m.training for m in net.modules())
    assert all(p.requires_grad for p in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.00005,weight_decay=.01,foreach=False)
    x,y=xy
    si=it.epochs(len(x),800,50007+seed).reshape(100,8)
    ti=it.epochs(64,800,70211+seed).reshape(100,8)
    if mode!='replay':
        xx,mm=it.collate(bank,'cuda')
    info=[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    for j in range(100):
        opt.zero_grad(set_to_none=True)
        ix=si[j]
        X,Y=anchors.data_tensors(x[ix],y[ix],'cuda')
        value=anchors.seg(net(X),Y)
        value.backward()
        aux=value.detach().new_zeros(())
        if mode!='replay':
            pick=torch.as_tensor(ti[j],device='cuda')
            im=xx.index_select(0,pick)
            roi={k:v.index_select(0,pick) for k,v in mm.items()}
            extra=it.special(net,im,roi,mode)
            extra.backward()
            aux=extra.detach()
        info.append(torch.stack([value.detach(),aux]))
        opt.step()
        if verbose and j in (0,24,49,74,99):
            torch.cuda.synchronize()
            print('trained',mode,j+1,'elapsed',round(time.monotonic()-t0,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    opt.zero_grad(set_to_none=True)
    hist=torch.stack(info).cpu().numpy()
    assert hist.shape==(100,2) and np.isfinite(hist).all()
    fit=anchors.cp(net)
    assert all(torch.equal(b.cpu(),start[k])for k,b in net.named_buffers()if k in start)
    assert all(torch.isfinite(p).all() for p in fit.values() if p.is_floating_point())
    step_set={int(v['step'])for v in opt.state.values()}
    assert step_set=={100}
    return fit,dict(mode=mode,seed=seed,steps=100,optimizer_entries=len(opt.state),
                 source_stream=bytes_hash(si),target_stream=None if mode=='replay'else bytes_hash(ti),
                 loss=hist.tolist(),state=anchors.state_hash(fit),
                 peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t0)
def evaluate(net,state,data,cal):
    net.load_state_dict(state,strict=True)
    net.eval()
    pred=m.predict(net,data['rgb'],batch=8)
    y=data['y']
    assert y.shape==pred.shape
    scores=fs.metrics(y,pred)
    op=fs.deploy(y,pred,cal['threshold'])
    rows=[fr.structure(v>=cal['threshold'],g)for v,g in zip(pred,y,strict=True)]
    structure={}
    for j,k in enumerate(('dice','cldice','bf1'),3):
        v=[r[j] for r in rows if r[j] is not None]
        structure[k]=float(np.mean(v)) if v else None
        structure['n_'+k]=len(v)
    assert math.isclose(op['dice_macro'],structure['dice'],abs_tol=1e-12)
    return dict(cal=cal,score=scores,operating=op,structure=structure,n=len(pred),prediction=bytes_hash(pred))
def threshold(net,state,cal):
    net.load_state_dict(state,strict=True);net.eval()
    return sl.cal_all(net,None,['state'],cal)['state']


def simulate(action,archive,grouped,model_dir,dev,out,reference,file,sourcelist=None):
    if action not in ('pilot','run'):raise ValueError
    pilot=action=='pilot'
    if sourcelist:assert not pilot and set(sourcelist)<=set(D)
    limit=float(os.environ.get('CPENG_MEMORY_GIB','0'))
    if limit:
        torch.cuda.set_per_process_memory_fraction((limit*2**30)/torch.cuda.get_device_properties(0).total_memory)
    tag,key,net,start,choice=initialize(file,dev,out,reference,pilot)
    if not pilot:
        proof=read(out/'pilot.json')
        assert proof['plan']==tag and proof['start']==key and proof['repeat']==proof['original']
        for f,h in proof['ledger'].items():assert sha(out/f)==h
    part,z=m.open_archive(archive)
    index={};tests={}
    def add(path):index[path.relative_to(out).as_posix()]=sha(path)
    t0=time.monotonic()
    with part,z:
        for s in (D[:1] if pilot else sourcelist or D):
            ids,xy=matrix.samples(z,s,labeled=True)
            anchors.setup(0)
            teacher=matrix.anchors_for(z,s,'A',grouped)
            cal=sl.calibration(z,s)
            first=threshold(net,start,cal)
            if pilot:
                with torch.no_grad():
                    demo=m.image_tensor(xy[0][:8],'cuda')
                    a=net(demo);b=net(demo)
                    assert torch.equal(a,b) and torch.isfinite(a).all()
                    del a,b,demo
            replays={}
            for i in range(1 if pilot else 3):
                p=out/'replay'/s/(str(i)+'.json')
                # Replay is fitted once per schedule within a full pass and
                # shared across four targets. Verify any repeated replay state.
                fit,stats=runfit(net,start,i,'replay',xy,None,pilot)
                if p.exists():
                    old=read(p)
                    assert old['start']==key and old['plan']==tag
                    assert all(stats[k]==old['fit'][k]for k in ['mode','seed','steps','source_stream','loss','state'])
                    stats=old['fit']
                else:dump(p,dict(start=key,plan=tag,fit=stats))
                add(p)
                replays[i]=fit,stats,threshold(net,fit,cal)
            for t in (D[1:2] if pilot else D):
                if s==t:continue
                root=out/'cases'/route(s,t)
                ref=tl.route(model_dir,'A',s,t)
                bank,metadata=make_bank(s,t,z,xy,ids,teacher,ref,choice)
                info=root/'bank.json';dump(info,dict(plan=tag,**metadata));add(info)
                for i in range(1 if pilot else 3):
                    path=root/(str(i)+'.json')
                    if not path.exists():
                        begin=utc()
                        learned={};log={}
                        for a in ARMS:
                            state,steps=runfit(net,start,i,a,xy,bank,pilot)
                            assert steps['state']!=key
                            learned[a]=state;log[a]=steps
                        if pilot:
                            original=log[V]['state']
                            repeatstate,again=runfit(net,start,i,V,xy,bank,True)
                            repeat=again['state']
                            assert repeat==original and again['loss']==log[V]['loss']
                            del repeatstate
                        cutoff=utc()
                        del state
                        torch.cuda.empty_cache()
                        if t not in tests:tests[t]=sl.items(z,t,'test')
                        data=tests[t]
                        score=evaluate(net,start,data,first)
                        # Use exactly the prior rank metrics. Only secondary
                        # operating thresholds change for source-matched comparison.
                        saved=read(reference/(t+'.json'))
                        assert score['n']==saved['n'] and score['score']==saved['score']
                        d={'anchor':dict(model=key,**score)}
                        fit,stats,level=replays[i]
                        d['replay']=dict(model=stats['state'],**evaluate(net,fit,data,level))
                        for a in ARMS:
                            level=threshold(net,learned[a],cal)
                            d[a]=dict(model=log[a]['state'],**evaluate(net,learned[a],data,level))
                        dump(path,dict(plan=tag,bank=sha(info),source=s,target=t,seed=i,start=key,
                            begin=begin,cutoff=cutoff,end=utc(),replay=sha(out/'replay'/s/(str(i)+'.json')),
                            records=d,training=log))
                        del learned,log,d
                        torch.cuda.empty_cache()
                    v=read(path)
                    assert v['plan']==tag and v['start']==key and v['bank']==sha(info)
                    assert v['records']['replay']['model']==replays[i][1]['state']
                    if pilot and 'original' not in locals():
                        raise ValueError('use an empty pilot output directory')
                    add(path)
                    print('record',s,t,i,'seconds',round(time.monotonic()-t0,2),flush=True)
                del bank
            del replays,teacher,xy
    if pilot:
        assert len(index)==3
        dump(out/'pilot.json',dict(utc=utc(),plan=tag,start=key,ledger=index,repeat=repeat,original=original))
    elif not sourcelist:
        assert len(index)==95 and all(index[k]==v for k,v in proof['ledger'].items())
        dump(out/'run.json',dict(utc=utc(),plan=tag,start=key,ledger=index,pilot=sha(out/'pilot.json')))
    print('Complete',action,len(index),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    simulate(sys.argv[1],*map(Path,sys.argv[2:9]),sourcelist=sys.argv[9:])
