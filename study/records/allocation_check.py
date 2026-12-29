"""Post-evaluation attribution, never used to choose a rule.
Decompose photograph reach relative to uniform review in every photograph.
Read the original study E allocation record. Verify every chosen set by digest.
All selections and the four joint decisions remain unchanged.
"""
from pathlib import Path
import sys,hashlib,math,itertools,csv,collections
from fractions import Fraction
import numpy as np
import field_stats as fs
from field_choices import choose
import aggregate as ag

def read(f):
    with f.open(encoding='utf-8-sig')as fp:return list(csv.DictReader(fp))
def exact(m,p,k):
    return 1-Fraction(math.comb(m-p,k),math.comb(m,k))
def prove():
    # Check every count and marginal increment on arbitrary small grids by enumeration.
    samples=0
    for m in range(1,10):
        for p in range(m+1):
            terms=[exact(m,p,k)for k in range(m+1)]
            for k,term in enumerate(terms):
                picks=list(itertools.combinations(range(m),k))
                yes=sum(any(j<p for j in slots)for slots in picks)
                assert Fraction(yes,len(picks))==term
                samples+=len(picks)
            diffs=[b-a for a,b in zip(terms,terms[1:])]
            if p:
                assert diffs==[Fraction(math.comb(m-k-1,p-1),math.comb(m,p))for k in range(m)]
            assert diffs==sorted(diffs,reverse=True)
    cases=0
    for m in (2,3,4):
        for c in itertools.combinations_with_replacement(range(m+1),3):
            for ks in itertools.product(range(m+1),repeat=3):
                if sum(ks)%3:continue
                hist=[[exact(m,p,k)for k in ks] for p in c]
                product_sum=sum(map(sum,hist))/3
                brute=sum(sum(exact(m,p,k)for p,k in zip(c,perm))for perm in itertools.permutations(ks))/6
                uniform=sum(exact(m,p,sum(ks)//3)for p in c)
                assert brute==product_sum<=uniform
                cases+=1
    return samples,cases
def nominal(base,output):
    old,=read(base/'analysis/E/audit.csv')
    raw=read(base/'analysis/E/shards.csv')
    totals={k:sum(int(r[k]) for r in raw) for k in raw[0] if k!='rank'}
    exclusions=collections.Counter(x for v in fs.rd(base/'field/identity.json')['rows']for x in v['exclude'])
    # The original audit.csv metadata used the label "pixels" twice.
    # Preserve that file. Report each exclusion flag under a distinct name here.
    assert set(totals)&set(exclusions)=={'pixels'}
    assert all(int(old[k])==v for k,v in exclusions.items())
    assert all(int(old[k])==v for k,v in totals.items()if k!='pixels')
    assert totals['pixels']==20693566616 and exclusions['pixels']==6
    corrected={**{k:int(x) for k,x in old.items()if k not in exclusions},**totals}
    corrected.update({'excluded_flag_'+k:v for k,v in sorted(exclusions.items())})
    count=sum(int(r['exclude']!=[]) for r in fs.rd(base/'field/identity.json')['rows'])
    assert count==corrected['excluded']==54
    ag.write(output/'counts.csv',[corrected])
def rates(counts):
    m=256
    # A stable exact rational reference for all eligible and selected cell counts.
    return np.array([[float(exact(m,p,j))for j in range(m+1)]for p in range(m+1)])[counts]
def audit(base,output):
    if output.exists():raise FileExistsError(output)
    samples,cases=prove()
    _,complete,_,_,parts,_=fs.inspect(base)
    ledger=read(base/'analysis/E/batch.csv')
    bank={(x['source'],int(x['seed']),int(x['rank']),x['method'],int(x['q'])):x for x in ledger}
    assert len(bank)==len(ledger)==29700
    rules=fs.NAMES
    prob=rates(np.arange(257))
    data=[];blocks={}
    for rank,ix,y in parts:
        pos=(y['union'].reshape(-1,256)>0)
        nt=pos.sum(1);n=len(nt)
        blocks[rank]=(pos,prob[nt],int((nt>0).sum()))
    for s,i in itertools.product(fs.sl.D,range(3)):
        scores={}
        for mode in fs.MODES:
            file=s+'_'+str(i)+'_'+mode+'.npz'
            with np.load(base/'field/scores'/file,allow_pickle=False)as obj:scores[mode]=obj['scores']
        for rank,ix,y in parts:
            pos,g,positive=blocks[rank];n=len(pos)
            for q in fs.BUDGET:
                picks,_=choose({a:x[ix]for a,x in scores.items()},q)
                for rule in rules:
                    x=bank.pop((s,i,rank,rule,q))
                    ordered=np.asarray(sorted(picks[rule]),dtype='<i8')
                    assert hashlib.sha256(ordered.tobytes()).hexdigest()==x['selection_sha']
                    k=np.bincount(ordered//256,minlength=n)
                    yflag=pos.ravel()[ordered]
                    realized=len(set(ordered[yflag]//256))
                    assert realized==int(x['images']) and int(x['npos'])==positive and sum(k)==n*q
                    flat=float(g[:,q].sum())
                    perm=float(g[:,k].sum()/n)
                    own=float(g[np.arange(n),k].sum())
                    assert abs(flat-float(x['random_images']))<1.e-9
                    assert perm<=flat+1.e-10
                    if rule.startswith('per_'):
                        assert np.all(k==q) and np.isclose(flat,perm) and np.isclose(flat,own)
                        perm=own=flat
                    gap=realized-flat
                    terms=dict(concentration=perm-flat,assignment=own-perm,location=realized-own)
                    assert abs(sum(terms.values())-gap)<1.e-10
                    data.append(dict(source=s,seed=i,rank=rank,method=rule,q=q,n=n,npos=positive,uniform=flat,
                           permuted=perm,allocated=own,observed=realized,**terms,net=gap))
        print('matched allocations',s,i,len(data),flush=True)
    assert not bank
    labels=['uniform','permuted','allocated','observed','concentration','assignment','location','net']
    macro=[];summaries=[];rs={}
    levels=sorted(blocks)
    weights=np.random.default_rng(9187).multinomial(len(levels),[1/len(levels)]*len(levels),size=2000)
    weights=np.vstack((np.ones(len(levels)),weights))
    den=weights@np.asarray([blocks[k][2]for k in levels])
    assert den[0]==829 and den.min()>0
    raw={(v['method'],int(v['q'])):v for v in read(base/'analysis/E/macro.csv')}
    for (q,name),rows in ag.grouping(data,['q','method']).items():
        obs=[]
        for b,x in ag.grouping(rows,['source','seed']).items():
            y=sorted(x,key=lambda v:v['rank'])
            assert [v['rank']for v in y]==levels
            obs.append([[v[k]for k in labels]for v in y])
        assert len(obs)==15
        # Averaging numerators is exact here because all fits use the same positive denominator.
        draws=weights@np.mean(obs,axis=0)/den[:,None]
        assert np.max(np.abs(draws[:,3]-draws[:,0]-draws[:,4:7].sum(1)))<1e-10
        assert abs(float(raw[name,q]['reach'])-draws[0,3])<1.e-11
        assert abs(float(raw[name,q]['random_reach'])-draws[0,0])<1.e-11
        rs[q,name]=draws
        item=dict(q=q,method=name)
        for k,vec in zip(labels,draws.T):
            lo,hi=np.percentile(vec[1:],[2.5,97.5])
            item.update({k:float(vec[0]),k+'_lo':float(lo),k+'_hi':float(hi)})
        macro.append(item)
    for q in fs.BUDGET:
        for first,second in [(f'per_{m}',m)for m in fs.MODES]+[('per_anchor','footprint'),('per_H','footprint'),('per_H','per_anchor'),('footprint','spread_split')]:
            obs=rs[q,first][:,3]-rs[q,second][:,3]
            lo,hi=np.percentile(obs[1:],[2.5,97.5])
            summaries.append(dict(q=q,first=first,second=second,estimate=float(obs[0]),lo95=float(lo),hi95=float(hi),draws=2000))
    nominal(base,output)
    ag.write(output/'batch.csv',data)
    ag.write(output/'macro.csv',macro)
    ag.write(output/'contrasts.csv',summaries)
    ag.write(output/'proof.csv',[dict(elementary=samples,permutations=cases,allocations=len(data),draws=2000)])
    print('attribution verified',samples,cases,len(data))
if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:raise SystemExit('python -B allocation_check.py ARCHIVE NEW_FOLDER')
    audit(*map(Path,sys.argv[1:]))
