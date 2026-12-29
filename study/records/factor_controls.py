"""Secondary historical readout ablations. Never used in the external suite.
Fit without any destination annotation. Separate directories, no changes to
the study's frozen core, head, calibration rule, or primary contrast list.
"""
from pathlib import Path
import argparse,sys,os,hashlib,itertools,math
import concurrent.futures as cf,multiprocessing as mp
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import numpy as np
from scipy.optimize import nnls
ARMS=['unit_cov','free_sign','native_tail','straight']
def solve(p,n,u,mode):
    """Match the supervised-free estimate except for the named factor."""
    if mode not in ARMS+['full']:raise ValueError(mode)
    s=u.std(0).clip(1.e-5)
    cov=np.cov(((u-u.mean(0))/s).T)+.10*np.eye(13)
    if mode=='native_tail':
        # Approx. 1% per image, ordered ties by sampling index.
        a=u.reshape((64,512,13))
        ix=np.argsort(-a[:,:,0],axis=1,kind='stable')[:,:5]
        selected=a[np.arange(64)[:,None],ix].reshape((-1,13))
        d=(selected.mean(0)-u.mean(0))/s
    else:d=(p.mean(0)-n.mean(0))/s
    Q=np.eye(13) if mode=='unit_cov' else cov
    R=np.linalg.cholesky(Q)
    if mode=='free_sign':w=np.linalg.solve(Q,d)
    else:w,_=nnls(R.T,np.linalg.solve(R,d))
    den=np.linalg.norm(R.T@w)
    return w/s/den if den>1.e-12 else np.zeros(13)
def line(r):
    # Random straight segment, long side in [120,208], 18-pixel clear border.
    k=int(r.integers(120,209));slope=float(r.uniform(-1.,1.))
    a=np.arange(k);v=np.rint(a*slope).astype(int);v-=v.min()
    y,x=r.integers(18,257-18-(v.max()+1)),r.integers(18,257-18-k)
    out=np.zeros((256,256),bool);out[v+y,x+a]=True
    return np.ascontiguousarray(out.T if r.random()<.5 else out)
def synthetic(items,scale):
    from ruler import laminate,ALPHA
    trials=[(w*(2**scale),a) for w in (.55,.75,1.,1.35) for a in ALPHA]*4
    np.random.default_rng(41683).shuffle(trials)
    data=[];h=hashlib.sha256()
    for i,(q,(r,alpha)) in enumerate(zip(items,trials,strict=True)):
        assert q['width']==r and q['alpha']==alpha
        rng=np.random.default_rng(457109+i)
        center=line(rng);im,y=laminate(q['base'],center,r,alpha,rng)
        h.update(im.tobytes());h.update(y.tobytes())
        data.append(dict(base=q['base'],core=y,probe=im))
    return data,h.hexdigest()
def selftest():
    r=np.random.default_rng(9187)
    u=r.normal(size=(32768,13));n=r.normal(size=(8192,13))
    p=n+r.normal(size=(8192,13))+np.linspace(-1.,1.,13)
    s=u.std(0);d=(p.mean(0)-n.mean(0))/s
    a=solve(p,n,u,'unit_cov')*s
    assert np.allclose(a,d.clip(0)/np.linalg.norm(d.clip(0)))
    c=solve(p,n,u,'free_sign')*s
    q=np.cov((u/s).T)+.1*np.eye(13)
    assert np.isclose(c@q@c,1.) and (c<0).any() and np.allclose(q@c,d/np.sqrt(d@np.linalg.solve(q,d)))
    assert np.array_equal(solve(None,None,u,'native_tail'),solve(p,n,u,'native_tail'))
    assert (solve(p,n,u,'full')>=0).all()
    for i in range(300):
        y=line(r);assert 120<=y.sum()<=208 and y[18:-18,18:-18].sum()==y.sum()
    print('passed four readout controls')
def fit(z,weights,stage):
    import anchors,matrix,material as m,trainlab as tl,observer as ob,ruler,torch
    from protocol_checks import fingerprint
    reg=[]
    for s in m.D:
        ids,(_,mask)=matrix.samples(z,s,labeled=True)
        ck=matrix.anchors_for(z,s,'A',weights)
        for t in m.D:
            if t==s:continue
            part=stage/'fit'/(s+'_to_'+t)
            txid,xx=matrix.samples(z,t)
            data,scale,cal=ob.make_bank(xx,txid,mask,ids)
            synth,sha=synthetic(data,scale)
            for k in tl.SEEDS:
                dest=part/f'{k}.json'
                if not dest.is_file():
                    anchors.setup(k);net=ruler.prepnet(ck[k])
                    p,n,u=ob.inputs(net,data,scale);q,v=ruler.paired(net,synth,n=128,fn=lambda net,x:ob.basis(net,x,scale))
                    q,v=[a.cpu().numpy().reshape(-1,13).astype('float64') for a in (q,v)]
                    ref=ob.response(p,n,u,'probe')
                    assert np.allclose(ref,solve(p,n,u,'full'),atol=1e-8,rtol=1e-8)
                    heads={}
                    for a in ARMS:
                        w=solve(q,v,u,a) if a=='straight' else solve(p,n,u,a)
                        heads[a]=dict(**ob.spec(u,w),t=scale)
                    obj=dict(source=s,target=t,seed=k,model=anchors.state_hash(ck[k]),script=fingerprint(__file__),
                       reference=dict(**ob.spec(u,ref),t=scale),line_sha=sha,estimate=dict(heads=heads))
                    tl.dump(dest,obj);del net
                assert tl.read(dest)['script']==fingerprint(__file__)
                reg.append((s,t,k,fingerprint(dest)))
            print(s,t,'complete',flush=True)
    assert len(reg)==60
    tl.dump(stage/'ready.json',dict(arms=ARMS,files=reg,script=fingerprint(__file__)))
def score(z,models,stage,temp,workers):
    import anchors,matrix,material as m,trainlab as tl,observer as ob,ruler,torch,scorelab as ev
    from protocol_checks import fingerprint
    ready=tl.read(stage/'ready.json')
    assert fingerprint(__file__)==ready['script'] and ready['arms']==ARMS
    seals={(s,t,k):h for s,t,k,h in ready['files']};assert len(seals)==60
    for s,t in itertools.permutations(m.D,2):
        p=tl.route(models,'A',s,t);assert (p/'complete.json').is_file()
        for k in tl.SEEDS:
            path=stage/'fit'/(s+'_to_'+t)/f'{k}.json';assert fingerprint(path)==seals[s,t,k]
            u=tl.read(path);ref=tl.read(p/'observer'/f'{k}.json')
            assert u['model']==ref['model']
            origin=ref['estimate']['heads']['probe']
            assert u['reference']['t']==origin['t']
            for x in ('w','sd','center'):assert np.allclose(origin[x],u['reference'][x],rtol=1e-6,atol=1e-6)
    temp.mkdir(exist_ok=True,parents=True);active=[];cal={}
    with cf.ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for t in m.D:
            d=ev.items(z,t,'test')
            for field in ('y','ref'):np.save(temp/(t+'.'+field+'.npy'),d[field],allow_pickle=False)
            for s in m.D:
                if s==t:continue
                label=s+'_to_'+t;p=stage/'scores'/label
                if (p/'evaluated.json').exists():continue
                if s not in cal:cal[s]=ev.calibration(z,s)
                for k in tl.SEEDS:
                    record=tl.read(stage/'fit'/label/f'{k}.json')
                    anchors.setup(k);net=ruler.prepnet(tl.get_state(models,record['model']))
                    th=ev.cal_all(net,record['estimate'],ARMS,cal[s])
                    estimates=ob.apply(net,d['rgb'],record['estimate'],ARMS)
                    for a in ARMS:
                        file=p/(a+'_'+str(k)+'.json')
                        if file.exists():continue
                        props=dict(tag='factors_'+label,source=s,target=t,seed=k,arm=a,branch='factors',model=record['model'],failure=None)
                        ev.submit(pool,active,temp,file,a,estimates[a],th[a],d,props,max(2,2*workers))
                    del net,estimates
                for j in active:ev.write_result(j)
                active.clear()
                assert all((p/(a+'_'+str(k)+'.json')).exists() for k in tl.SEEDS for a in ARMS)
                tl.dump(p/'evaluated.json',dict(methods=ARMS,seeds=list(tl.SEEDS),role='test',n=len(d['ids'])))
                print('scored',s,t,flush=True)
            for field in ('y','ref'):(temp/(t+'.'+field+'.npy')).unlink()
def summarize(root,out):
    import aggregate as ag
    f=root/'factors';runs,_,_=ag.hist(root/'retrospective_scores','A')
    rows=[r for r in runs if r['arm'] in ['probe','photo','net_only','ridge','fixed_width','equal','native_mean']]
    check={(r['source'],r['target'],r['seed']):r for r in rows if r['arm']=='probe'}
    for s,t in itertools.permutations(ag.D,2):
        p=f/'scores'/f'{s}_to_{t}';assert ag.read(p/'evaluated.json')['methods']==ARMS
        for k,a in itertools.product(ag.K,ARMS):
            file=p/f'{a}_{k}.json';v=ag.read(file)
            assert v['model']==check[s,t,k]['model'] and v['role']=='test'
            assert [v[q] for q in ['source','target','seed','arm']]==[s,t,k,a]
            rows.append(dict(source=s,target=t,arm=a,seed=k,branch=v['branch'],model=v['model'],failure=v['failure'],
                             sha=ag.sha(file),**ag.flat(v,'hist')))
    assert len(rows)==660
    out=out/'factors';ag.write(out/'records.csv',rows)
    for x in [['arm'],['target','arm'],['source','target','arm']]:
        ag.write(out/('_'.join(x)+'.csv'),ag.macro(rows,x))
    result=[]
    for a in ARMS:
        r=[v for v in rows if v['arm']==a]
        for t in ['all',*ag.D,'without_crack500']:
            u=[v for v in r if t=='all' or t==v['target'] or (t=='without_crack500' and v['target']!='crack500')]
            def diff(v,m):return ag.delta(check[v['source'],v['target'],v['seed']][m],v[m])
            result.append(dict(first='probe',second=a,target=t,n=len(u),
                **{m:ag.ave(diff(v,m) for v in u) for m in ('r1','p1','ap','dice','cldice','bf1','capture5','reach5')},
                **{'seed'+str(k):ag.ave(diff(v,'r1') for v in u if v['seed']==k) for k in ag.K}))
    ag.write(out/'differences.csv',result)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if len(sys.argv)==1:selftest()
    elif sys.argv[1]=='summary':summarize(*map(Path,sys.argv[2:]))
    else:
        import material as m
        action,parts,stage,location,*args=sys.argv[1:]
        raw,z=m.open_archive(parts)
        with raw,z:
            if action=='fit':fit(z,Path(location),Path(stage))
            elif action=='score':score(z,Path(location),Path(stage),Path(args[0]),int(args[1]))
            else:raise ValueError(action)
