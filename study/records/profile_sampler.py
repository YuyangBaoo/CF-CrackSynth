"""Cohort sensitivity for the later replication only. Complete before looking at
results of this diagnostic. Resample the filename families jointly, rerank all
cells in the resulting cohort, then build each policy again at each budget.
No predictions or rules are fitted here. The zero-th draw is the original data.
Repetitions are separate review inputs. Ties follow original file, copy, cell.
"""
from pathlib import Path
import os,sys,json,time,concurrent.futures as cf
import numpy as np
import aggregate as ag
from coverage_evidence import policies
NAMES=['anchor','probe','H','protected','footprint','merge','split','spread_split','spread_union']
STAT=['hit','reach','capture','represented','on_blank','image_bound','card_bound']
DRAWS=2000
def select(a,limit):
    # Argpartition to the boundary. Sort the strictly higher subset stably,
    # then take the earliest cells at the boundary in the declared order.
    flat=a.ravel()
    v=np.partition(flat,len(flat)-limit)[len(flat)-limit]
    high=np.flatnonzero(flat>v);ties=np.flatnonzero(flat==v)[:limit-len(high)]
    return np.concatenate([high[np.argsort(-flat[high],kind='stable')],ties])
def draw_ids(parent):
    keys=sorted(set(parent));n=len(keys)
    ix=np.array([keys.index(v) for v in parent])
    multi=np.random.default_rng(9187).multinomial(n,np.full(n,1/n),size=DRAWS)
    return np.vstack([np.ones(n,dtype=int),multi])[:,ix]
def measure(a,b,h,y):
    n=len(y);mass=y.ravel();per=y.sum(1);seen=per>0;g=np.arange(256*n)//256
    rec=np.empty((2,len(NAMES),len(STAT)),np.float64)
    xx,yy,zz=[select(u,n*6) for u in [a,b,h]]
    for idx,q in enumerate([5,6]):
        k=q*n;x=xx[:k];v=yy[:k]
        choices=policies(x,v,g);choices['H']=zz[:k]
        for i,lab in enumerate(NAMES):
            sel=choices[lab]
            take=np.zeros(len(g),bool);take[sel]=True
            assert int(take.sum())==k
            losses=[u[~take[u]] for u in (x,v)]
            rc=max(len(o) for o in losses)
            ri=max(np.count_nonzero(np.bincount(g[o],minlength=n)) for o in losses)
            value=mass[sel];hits=sel[value>0]
            imagehit=int(np.count_nonzero(np.bincount(g[hits],minlength=n)))
            represented=int(np.count_nonzero(np.bincount(g[sel],minlength=n)))
            rec[idx,i]=len(hits)/k,imagehit/seen.sum() if seen.any() else np.nan,value.sum()/per.sum() if per.sum() else np.nan,represented/n,(~seen[g[sel]]).mean(),ri/n,rc/k
    return rec
def process_job(args):
    root,out,rel,sig=args
    f=root/'private_scores'/rel
    assert ag.sha(f)==sig
    with np.load(f,allow_pickle=False) as ar:all_scores=[ar[i] for i in NAMES[:3]]
    with np.load(root/'test_grid.npz',allow_pickle=False) as ar:
        y=ar['masks'];cards=y.reshape(len(y),16,16,16,16).sum((2,4)).reshape(len(y),256)
    identity=[r['parent'] for r in ag.read(root/'test_manifest.json')['records'] if not r['exclude']]
    assert len(identity)==len(y)
    draws=draw_ids(identity)
    dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as ar:
            assert ar['raw'].shape==(DRAWS+1,2,len(NAMES),len(STAT)) and ar['signature'].item()==sig
        return rel,ag.sha(dest)
    ix=np.arange(len(y))
    raw=np.empty((DRAWS+1,2,len(NAMES),len(STAT)),np.float64)
    n=np.empty(DRAWS+1,int)
    for z,weights in enumerate(draws):
        take=np.repeat(ix,weights);n[z]=len(take)
        if z<2:
            for data in all_scores:
                values=data[take]
                assert np.array_equal(select(values,n[z]*6),np.argsort(-values.ravel(),kind='stable')[:n[z]*6])
        raw[z]=measure(*[s[take] for s in all_scores],cards[take])
    assert n[0]==len(y)
    temp=dest.with_suffix('.work.npz')
    np.savez_compressed(temp,raw=raw,n=n,signature=np.array(sig));temp.replace(dest)
    return rel,ag.sha(dest)
def run(root,workers):
    idx=ag.read(root/'results/complete.json')
    assert len(idx['files'])==601 and idx['lock']==ag.sha(root/'freeze.json')
    assert ag.read(root/'test_manifest.json')['grid']==ag.sha(root/'test_grid.npz')
    out=root/'profiles'
    assert not (out/'complete.json').exists()
    files={};jobs=[(root,out,rel,sig) for rel,sig in sorted(idx['profile_hashes'].items())]
    assert len(jobs)==30
    t=time.monotonic()
    with cf.ProcessPoolExecutor(workers) as pool:
        work=[pool.submit(process_job,a) for a in jobs]
        for done in cf.as_completed(work):
            key,val=done.result();files[key]=val
            print('profile',key,len(files),'elapsed',round(time.monotonic()-t,1),flush=True)
    assert len(files)==len(jobs)
    data=dict(files=files,code=ag.sha(Path(__file__)),lock=idx['lock'],names=NAMES,stat=STAT,draws=DRAWS)
    with (out/'complete.json').open('x',encoding='utf8') as f:json.dump(data,f,sort_keys=True,indent=1)
def summary(root,output):
    out=root/'profiles';complete=ag.read(out/'complete.json');idx=ag.read(root/'results/complete.json')
    assert complete['lock']==ag.sha(root/'freeze.json')==idx['lock']
    assert complete['code']==ag.sha(Path(__file__)) and complete['stat']==STAT and complete['names']==NAMES
    assert complete['draws']==DRAWS and len(complete['files'])==30
    table={};n0=None
    for rel,dig in sorted(complete['files'].items()):
        b,t,f=rel.split('/');source=t.split('_to_')[0];seed=int(Path(f).stem)
        path=out/rel;assert ag.sha(path)==dig
        with np.load(path,allow_pickle=False) as ar:
            assert ar['signature'].item()==idx['profile_hashes'][rel]
            if n0 is None:n0=ar['n']
            assert np.array_equal(n0,ar['n'])
            table[b,source,seed]=ar['raw']
    assert len(table)==30
    rows=[];pairs=[]
    for b in ('A','B'):
        mean=np.mean([table[b,s,k] for s in ag.D for k in ag.K],axis=0)
        assert mean.shape==(DRAWS+1,2,len(NAMES),len(STAT))
        def value(i,c):return mean[:,i,NAMES.index(c),:]
        for i,q in enumerate([5,6]):
            for a in NAMES:
                for m,x in enumerate(STAT):
                    raw=value(i,a)[:,m]
                    rows.append(dict(branch=b,q=q,method=a,metric=x,**ag.stat([raw],DRAWS)))
            for a in ['protected','footprint']:
                for c in NAMES:
                    if a==c:continue
                    for m,x in enumerate(STAT):
                        raw=(value(i,a)-value(i,c))[:,m]
                        pairs.append(dict(branch=b,q=q,first=a,second=c,metric=x,**ag.stat([raw],DRAWS)))
    ag.write(output/'batch_estimates.csv',rows);ag.write(output/'batch_comparisons.csv',pairs)
    ag.write(output/'batch_sizes.csv',[dict(draw=i,n=v) for i,v in enumerate(n0)])
    print('verified',len(table),'lists for',len(n0)-1,'matched resamples')
def test():
    rng=np.random.default_rng(1)
    for n in (1,7,49):
        for _ in range(3):
            a,b,h=[rng.integers(0,7,(n,256)) for _ in range(3)]
            for r in [a,b,h]:
                for q in (5,6):assert np.array_equal(select(r,n*q),np.argsort(-r.ravel(),kind='stable')[:n*q])
            y=rng.integers(0,4,(n,256))
            val=measure(a,b,h,y)
            assert np.isfinite(val).all() and val.min()>=0 and val.max()<=1
    print('tied orders checked for 54 prefixes')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='run':run(Path(sys.argv[2]),int(sys.argv[3]))
    elif sys.argv[1]=='summary':summary(*map(Path,sys.argv[2:]))
    else:raise ValueError('unknown action')
