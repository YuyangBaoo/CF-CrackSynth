"""Match complete proposal prefixes on the SAME integer false count, with no
randomization, interpolation, or removal of runs. Retrospective comparisons.
"""
from pathlib import Path
import sys,itertools
import numpy as np
import aggregate as ag,exact_queue as eq
SETS={'pair':['H','v6'],'chain':['H','H_edge','v6_unlinked','v6'],'six':list(eq.ARMS)}
def common(bank,methods,n,b):
    # Score ties may jump over a false count. Equal fp can have several tp.
    support=None
    for a in methods:
        f,t=bank[a]
        possible=f[:np.searchsorted(f,n*b,side='right')]
        support=np.unique(possible) if support is None else np.intersect1d(support,possible)
    assert support[0]==0
    shared=int(support[-1])
    out={}
    for a in methods:
        f,t=bank[a]
        idx=np.searchsorted(f,shared,side='right')-1
        assert int(f[idx])==shared
        out[a]=int(t[idx])
    return shared,out,len(support)
def smoke():
    a=(np.array([0,0,1,1,3,6]),np.array([0,1,1,4,6,7]))
    b=(np.array([0,1,2,4,6]),np.array([0,2,3,4,5]))
    bank={'a':a,'b':b}
    assert common(bank,bank,1,0)==(0,dict(a=1,b=0),1)
    assert common(bank,bank,1,5)==(1,dict(a=4,b=2),2)
    assert common(bank,bank,1,6)==(6,dict(a=7,b=5),3)
    assert common(bank,bank,2,5)==(6,dict(a=7,b=5),3)
    rng=np.random.default_rng(9187)
    for _ in range(1000):
        bank={}
        for a in range(4):
            f,t=np.cumsum(rng.integers(0,4,(2,18)),axis=1)
            bank[a]=(np.r_[0,f],np.r_[0,t])
        budget=int(rng.integers(1,36))
        x,rec,k=common(bank,bank,1,budget)
        viable=[u for u in range(budget+1) if all(u in f for f,t in bank.values())]
        assert x==max(viable) and k==len(viable)
        assert rec=={a:max(t[f==x]) for a,(f,t) in bank.items()}
    print('integer queue tests OK')
def run(work,out):
    root=work/'queues';q=eq.read(root/'run.json');pi=eq.read(root/'pilot.json')
    assert eq.sha(Path(eq.__file__))==q['script']==pi['script']
    assert len(pi['files'])==6 and len(q['files'])==720
    assert all(q['files'][k]==h for k,h in pi['files'].items())
    records=[];summ=[];pairs=[];targets=[];directions=[]
    for b in ('A','B'):
        for s,t in itertools.permutations(ag.D,2):
            label=s+'_to_'+t
            for i in range(3):
                bank={};ns=set();gs=set()
                for a in eq.ARMS:
                    name=a+'_'+str(i)
                    path=Path(b)/label/(name+'.npz')
                    f=root/path
                    assert eq.sha(f)==q['files'][path.as_posix()]
                    prev=work/'retrospective_scores'/path.with_suffix('.json')
                    old=eq.read(prev)
                    assert old['arm']==a and old['source']==s and old['target']==t and old['seed']==i
                    with np.load(f,allow_pickle=False) as z:
                        n=int(z['n']);g=int(z['g'])
                        assert n==len(old['images']) and g==old['structure']['regions']['gt_components']
                        assert str(z['prior'])==eq.sha(prev) and str(z['model'])==old['model']
                        bank[a]=(z['fp'],z['tp']);ns.add(n);gs.add(g)
                        eq.validate(*bank[a],n,g,old['structure']['regions']['fixed_queue'])
                assert len(ns)==len(gs)==1
                for family,methods in SETS.items():
                    for bgt in [5,6]:
                        x,recovered,k=common(bank,methods,n,bgt)
                        base=dict(branch=b,set=family,cap=bgt,source=s,target=t,seed=i,n=n,g=g,fp=x,
                                   actual=x/n,at_cap=int(x==n*bgt),support=k)
                        for a in methods:
                            records.append(dict(**base,arm=a,tp=recovered[a],recall=recovered[a]/g))
                        for left in methods:
                            for right in methods:
                                if left!=right:
                                    pairs.append(dict(**base,first=left,second=right,diff=(recovered[left]-recovered[right])/g))
    for by in ([],['target'],['source','target']):
        keys=['branch','set','cap']+by+['arm']
        for k,vals in ag.grouping(records,keys).items():
            assert len(vals)==[60,12,3][len(by)]
            f=[r['actual'] for r in vals]
            row=dict(zip(keys,k))
            row.update(n=len(f),mean_fp=ag.ave(f),min_fp=min(f),max_fp=max(f),empty=f.count(0.),
                       full=sum(v['at_cap'] for v in vals),recall=ag.ave(v['recall'] for v in vals))
            [summ,targets,directions][len(by)].append(row)
    effects=[]
    keys=['branch','set','cap','first','second']
    for k,vals in ag.grouping(pairs,keys).items():
        assert len(vals)==60
        changes=[ag.ave(v['diff'] for v in a) for a in ag.grouping(vals,['source','target']).values()]
        assert len(changes)==20
        effects.append(dict(zip(keys,k),diff=ag.ave(changes),wins=sum(x>0 for x in changes),ties=changes.count(0.),
                            minimum=min(changes),maximum=max(changes)))
    for key,rows in [('record',records),('macro',summ),('target',targets),('direction',directions),('contrast',effects)]:
        ag.write(out/(key+'.csv'),rows)
    print('verified',len(q['files']),'queues. exact comparisons',len(records))
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    smoke()
    if sys.argv[1:]!=['smoke']:run(*map(Path,sys.argv[1:]))
