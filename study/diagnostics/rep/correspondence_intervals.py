"""Paired uncertainty for the pixel identity versus within-image comparison.

This is post hoc, conditional on trained weights. We reproduce the exact W
checkpoint hash and point estimate before differencing parent bootstrap draws.
Each pilot also reproduces the original aligned draw vector, not only its mean.
"""
import numpy as np,sys,time,itertools,hashlib,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from spatial_control import ROOT,HERE,V,W,m,tl,lc,anchors,sl,matrix,scenes,ruler,torch,fs
from spatial_external import pm,ev,testset,restore_hist,digest
OUT=HERE/'uncertainty'
def blank():
    torch.cuda.empty_cache()
def calc_cif(state,sample,pool):
    test,group=sample
    net=ruler.prepnet(state)
    hist=np.empty((len(group),2,pm.BINS),np.uint32)
    qq=[]
    def add(j,y,q):
        mat=restore_hist(y,q)
        assert mat.max()<2**32
        hist[j]=mat
    for j,(ref,tiles) in enumerate(test):
        with np.load(ref,allow_pickle=False)as d:y=d['code']
        pred=ev.predict_tiles(net,np.load(tiles,allow_pickle=False),['net'],None)['net']
        qq.append(pool.submit(add,j,y,pred))
        if len(qq)>6:qq.pop(0).result()
    for a in qq:a.result()
    return pm.pooled(hist.sum(0,dtype=np.int64)),dict(uid=pm.cluster_curve(hist,group,draws=10000,seed=9187))
def calc_grid(state,test,target):
    net=ruler.prepnet(state)
    p=m.predict(net,test['rgb'],batch=8)
    deep=target=='deepcrack'
    val,boot=fs.metrics(test['y'],p,parents=test['parents'],draws=10000 if deep else 2000,seed=9187 if deep else 9187+m.D.index(target))
    return val,dict(uid=boot)
def cached(b,s,t,i):
    if t=='cif':
        orig=ROOT/'panelresults'/(s+'_'+str(i)+'_v6.json')
        info=tl.read(orig)
        path=orig.with_suffix('.stats.npz')
        assert digest(path)==info['sha256']
        with np.load(path,allow_pickle=False)as f:curve=f['uid']
        return info['model'],info['aggregate']['234'],curve
    src=ROOT/'deep/results'if t=='deepcrack'else ROOT/'retrospective_scores'
    orig=tl.route(src,b,s,t)/('v6_'+str(i)+'.json')
    info=tl.read(orig)
    path=orig.with_suffix('.boot.npy')
    assert digest(path)==info['bootstrap']['sha256']
    return info['model'],info['score'],np.load(path,allow_pickle=False)
def recover(z,selection,t):
    if t=='deepcrack':
        with np.load(ROOT/'deep/train_rgb.npz')as inp:return inp['ids'].tolist(),inp['rgb']
    if t=='cif':return matrix.cache_cif(ROOT/'cif_rgb')
    return matrix.samples(z,t)
def sample(z,t):
    if t=='cif':
        data=testset(t,digest(ROOT/'freeze.json'))
        group=[r['meta']['uid']for r in tl.read(ROOT/'panelcache/ready.json')['items']]
        assert len(group)==len(data)==len(set(group))==480
        return data,group
    if t=='deepcrack':
        o=testset(t,None)
        a=tl.read(ROOT/'deep/test_manifest.json')
        assert a['grid']==digest(ROOT/'deep/test_grid.npz')
        keep=[v for v in a['records'] if not v['exclude']]
        with np.load(ROOT/'deep/test_grid.npz') as inp:assert [v['uid'] for v in keep]==inp['ids'].tolist()
        o['parents']=[v['parent']for v in keep]
        return o
    return sl.items(z,t,'test')
def run(mode,archive,series):
    assert mode in ('pilot','run') and series in ('historical','cif','deepcrack')
    pilot=mode=='pilot'
    hist=series=='historical'
    out=OUT/series
    plan=dict(study=series,posthoc=True,design='Compare V with the prior W control on the same resampled parents, using the original fitted models as the unit of conditioning. Descriptive percentile intervals. No equivalence or independent test claim.',
              code=digest(Path(__file__)),fit=lc.sha(lc.__file__),metric='R1',comparators=[V,W],replicates=2000 if hist else 10000)
    tl.dump(out/'plan.json',plan)
    key=digest(out/'plan.json')
    if not pilot:
        proof=tl.read(out/'pilot.json')
        assert proof['plan']==key and len(proof['files'])==1
        assert all(digest(out/k)==v for k,v in proof['files'].items())
    raw,z=m.open_archive(archive)
    done={};t0=time.monotonic()
    tests={};inputs={}
    with raw,z,ThreadPoolExecutor(max_workers=5)as pool:
        for b in (['A','B'] if hist and not pilot else ['A']):
            for s in (m.D[:1]if pilot else m.D):
                anchors.setup(0)
                ids,xy=matrix.samples(z,s,labeled=True)
                pre=matrix.anchors_for(z,s,b,ROOT/'A')
                replay,_=matrix.replay_source(z,xy,b,64)
                for t in ((m.D[1:2]if pilot else m.D) if hist else [series]):
                    if t==s:continue
                    bank=None
                    loc=ROOT/'deep/models'if t=='deepcrack' else ROOT/'models'
                    for i in range(1 if pilot else 3):
                        isp=(b=='A' and i==0 and s==m.D[0]and(t==m.D[1]or not hist))
                        outp=tl.route(out,b,s,t)/(str(i)+'.npz')
                        base=tl.route(ROOT/'links',b,s,t)if hist else HERE/'external'/series/s
                        w=tl.read(base/(str(i)+'.json'))
                        anchor=anchors.state_hash(pre[i])
                        assert all(w[j]==x for j,x in [('source',s),('target',t),('seed',i),('branch',b),('anchor',anchor)])
                        h,metrics,orig=cached(b,s,t,i)
                        if not outp.exists():
                            assert pilot==isp
                            if bank is None:
                                anchors.setup(0)
                                if t not in inputs:inputs[t]=recover(z,b,t)
                                tid,tx=inputs[t]
                                bank,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
                                log['summary']=scenes.summary(bank,log,64)
                                assert log==tl.read(tl.route(loc,b,s,t)/'rank.json')
                            assert log['digest']==w['bank']
                            boot={}
                            for a in ((V,W)if isp else (W,)):
                                state,meta=lc.update(pre[i],replay,bank,i,a)
                                expected=w['records'][W]
                                assert meta['sha256']==(h if a==V else expected['training']['sha256'])
                                if a==W:assert meta['loss']==expected['training']['loss']
                                if pilot:print('checkpoint verified',a,meta['sha256'][:12],flush=True)
                                if t not in tests:tests[t]=sample(z,t)
                                anchors.setup(i)
                                blank()
                                recovered,curve=calc_cif(state,tests[t],pool)if t=='cif'else calc_grid(state,tests[t],t)
                                assert recovered==(metrics if a==V else expected['score'])
                                assert abs(curve['uid'][0]-recovered['budgets']['0.01']['recall'])<1.e-11
                                if a==V:assert np.array_equal(curve['uid'],orig,equal_nan=True)
                                boot[a]=curve['uid']
                                del state
                                blank()
                            outp.parent.mkdir(exist_ok=True,parents=True)
                            temp=outp.with_suffix('.building.npz')
                            np.savez_compressed(temp,aligned=orig,within=boot[W],V=h,W=w['records'][W]['training']['sha256'],plan=key)
                            temp.replace(outp)
                        with np.load(outp,allow_pickle=False)as f:
                            assert f['plan'].item()==key and f['W'].item()==w['records'][W]['training']['sha256'] and f['V'].item()==h
                            assert np.array_equal(f['aligned'],orig,equal_nan=True)
                            assert f['within'].shape==orig.shape==(plan['replicates']+1,)
                            assert abs(f['within'][0]-w['records'][W]['score']['budgets']['0.01']['recall'])<1.e-11
                        done[outp.relative_to(out).as_posix()]=digest(outp)
                        print('verified',len(done),b,s,t,i,round(time.monotonic()-t0,2),flush=True)
                    del bank
    assert len(done)==(1 if pilot else 120 if hist else 15)
    tl.dump(out/(mode+'.json'),dict(files=done,plan=key))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]),sys.argv[4])
