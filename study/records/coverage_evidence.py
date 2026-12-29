"""Check what protecting the source-list image sets costs. No fitting.
The original decision and both adverse and favorable comparisons remain.
No independent claim for variants made in response to historical outcomes.
"""
import sys,itertools
from pathlib import Path
import numpy as np
import aggregate as ag
from coverage_choice import retain,stats,ordered_caps
import review_choice as rc
from review_comparators import coverage
def policies(a,b,g):
    p,_=rc.choose(a,b,g);f,cert=retain(a,b,g);ss,su=coverage(a,b)
    return dict(anchor=a,probe=b,merge=rc.interleave(a,b),split=rc.even_split(a,b),protected=p,
                spread_split=ss,spread_union=su,footprint=f)
def evaluate(a,b,n,mass,total):
    k=len(a);g=np.arange(256*n)//256
    sets=policies(a,b,g);oracle=stats(a,b,sets['footprint'],g)
    common=set(a)&set(b)
    for name,pick in sets.items():
        assert len(pick)==len(set(pick))==k
        wc,m,ms,wi,ws=stat=stats(a,b,pick,g)
        if name in ('anchor','probe','split','protected','spread_split','footprint'):
            assert common<=set(pick) and oracle<=stat
        orig_images=set(g[a])|set(g[b]);represented=len(set(g[pick]))
        if ms==0:assert represented==len(orig_images)
        missing=np.concatenate([np.bincount(g[list(set(arm)-set(pick))],minlength=n)[None] for arm in [a,b]])
        assert np.max(missing.sum(1))==wc and np.max((missing>0).sum(1))==wi
        val=mass[pick];assert val.min()>=0
        yield dict(method=name,card_bound=wc/k,image_bound=wi/n,card_missed=wc,image_missed=wi,
             full_both=int(ms==0),source_omission=m/n,both_omissions=ms,all_images=int(represented==len(orig_images)),
             coverage=represented/n,possible=len(orig_images)/n,hit=(val>0).mean(),reach=len(set(g[pick[val>0]]))/(total>0).sum(),
             capture=val.sum()/total.sum(),empty_image=(total[g[pick]]==0).mean(),
             capped2=np.minimum(missing,2).sum(1).max()/n,capped3=np.minimum(missing,3).sum(1).max()/n,
             extra_cost=(wi-(rc.risk(a,b,sets['protected'],g)[1]))/n)
def load(p):
    with np.load(p,allow_pickle=False) as ar:
        total=ar['total_image'];n=len(total);m=np.full(n*256,-1,int);m[ar['indices']]=ar['positive']
        a=ar['anchor'];b=ar['probe']
    for q in [5,6]:
        for r in evaluate(a[:q*n],b[:q*n],n,m,total):yield dict(q=q,**r)
def run(base,out,rep=True):
    inputs=[('historical',base/'reviews',ag.read(base/'reviews/complete.json')['files'])]
    if rep:inputs.append(('replication',base/'deep/reviews',ag.read(base/'deep/results/complete.json')['ledgers']))
    rows=[]
    for stage,folder,files in inputs:
        for rel,dig in sorted(files.items()):
            path=folder/rel;assert ag.sha(path)==dig
            b,route,f=rel.split('/');s,t=route.split('_to_');k=int(Path(f).stem)
            for r in load(path):rows.append(dict(stage=stage,branch=b,source=s,target=t,seed=k,**r))
    ag.write(out/'model.csv',rows)
    metrics=list(rows[0])[7:]
    assert 'hit' in metrics and 'method' not in metrics
    for fname,ext in [('macro',[]),('target',['target']),('seed',['seed']),('direction',['source','target'])]:
        axes=['stage','branch','q','method']+ext
        def table():
            for tag,block in sorted(ag.grouping(rows,axes).items()):
                r=dict(zip(axes,tag));r['runs']=len(block)
                r.update({i:ag.ave(v[i] for v in block) for i in metrics})
                yield r
        ag.write(out/(fname+'.csv'),table())
    answers=[]
    for (stage,br,q),data in sorted(ag.grouping(rows,['stage','branch','q']).items()):
        d=ag.grouping(data,['source','target','seed'])
        for f in ('footprint','protected'):
            for ref in sorted({r['method'] for r in data}-{f}):
                diffs=[]
                for (s,t,k),rr in d.items():
                    m={r['method']:r for r in rr}
                    diffs.append(dict(source=s,target=t,seed=k,**{j:m[f][j]-m[ref][j] for j in metrics}))
                outrow=dict(stage=stage,branch=br,q=q,first=f,second=ref,n=len(diffs))
                directions=list(ag.grouping(diffs,['source','target']).values())
                outrow['n_directions']=len(directions)
                for j in ('reach','hit','capture','card_bound','image_bound','coverage','empty_image'):
                    v=[ag.ave(y[j] for y in sub) for sub in directions]
                    outrow.update({j:ag.ave(v),j+'_min':min(v),j+'_max':max(v),j+'_higher':sum(t>1.e-12 for t in v),
                       j+'_lower':sum(t< -1.e-12 for t in v),j+'_seed_sd':ag.sd([ag.ave(r[j] for r in diffs if r['seed']==k) for k in ag.K])})
                answers.append(outrow)
    ag.write(out/'contrasts.csv',answers)
    print('verified',len(rows),'list rows and',len(answers),'paired comparisons')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    run(*map(Path,sys.argv[1:3]),rep='--past-only' not in sys.argv)
