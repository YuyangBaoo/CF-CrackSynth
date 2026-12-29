"""Small public verification of the fixed-list guarantee in Section S7.
Only generated cell IDs and image memberships are used. No neural-network
packages, images, trained states, stochastic search, or labels are needed.
"""
from collections import Counter
from itertools import product, combinations
from math import comb
from functools import lru_cache
import json,sys
from pathlib import Path
from coverage_choice import side,retain

def prefixes(v):
    a=sorted(v, reverse=True)
    return tuple(sum(a[:j]) for j in range(1,len(v)+1))
def bounds(v,limit):
    return tuple(sum(min(x,j) for x in v) for j in range(1,limit+1))
def cases(n,start=(1,0)):
    """One ordering per multiset of (exclusive count, missing common cell)."""
    if n==0:
        yield ()
    for e in range(start[0],n+1):
        for flag in (0,1):
            st=(e,flag)
            if st>=start:
                for tail in cases(n-e,st):yield (st,)+tail

def path(profile):
    group=[i for i,(e,u) in enumerate(profile) for _ in range(e)]
    n=len(group)
    group.extend(i for i,(e,u) in enumerate(profile) if u==0)
    common=set(range(n,len(group)))
    # Interleave image memberships so that rank order need not match size.
    ranked=sorted(range(len(group)),key=lambda i:((i*7)%13,-i))
    carry=set();by=[]
    expected=[None]*(n+1)
    for r in range(n+1):
        rem,miss,photos,_,res=side(ranked,common,group,r)
        assert carry<=rem and len(rem-carry)==int(r>0) and not rem&common
        carry=rem
        bag=Counter(group[j]for j in rem)
        drop=tuple(bag[j]for j in range(len(profile)))
        assert sum(drop)==r and photos==sum(int(x>0)for x in drop)
        assert res==sum(u for e,u in profile)
        assert miss==max(0,r-sum(e-u for e,u in profile))
        assert miss==sum(u for x,(e,u) in zip(drop,profile)if x==e)
        expected[r]=(miss,prefixes(drop),bounds(drop,n))
    compared=0;admissible=0
    for x in product(*(range(e+1)for e,u in profile)):
        r=sum(x);miss,goal,reward=expected[r]
        short=sum(u for v,(e,u) in zip(x,profile) if v==e)
        assert miss<=short
        if miss==short:
            assert all(l>=h for l,h in zip(goal,prefixes(x)))
            assert all(l<=h for l,h in zip(reward,bounds(x,n)))
            admissible+=1
        compared+=1
    return expected,compared,admissible

def small_cases(maximum):
    total=profiles=paths=exhaustive=retained=0
    max_excess=0
    for n in range(1,maximum+1):
        inventory=[]
        for profile in cases(n):
            out,all_,admissible=path(profile)
            profiles+=1;paths+=n;exhaustive+=all_;retained+=admissible
            inventory.append(out)
        for a,b in product(inventory,repeat=2):
            splits=[]
            for r in sorted({n//2,(n+1)//2}):
                l=a[r];h=b[n-r]
                rep=(max(l[0],h[0]),l[0]+h[0])
                loss=tuple(max(i,j)for i,j in zip(l[2],h[2]))
                splits.append((rep,loss))
            best=min(z[0] for z in splits)
            comp=[v for u,v in splits if u==best]
            for cap in range(n):
                excess=max(d[cap]for d in comp)-min(d[cap]for d in comp)
                assert 0<=excess<=int(n%2==1)
                max_excess=max(max_excess,excess)
                total+=1
    return dict(max_exclusive=maximum,profile_count=profiles,successive_choices=paths,
                omission_vectors=exhaustive,maximum_representation_vectors=retained,
                capped_orientation_checks=total,largest_checked_difference=max_excess)

def sharp():
    # Disjoint ranked lists with disjoint image sets.
    sizes=[5,2,2,2,4,4,3]
    group=[i for i,v in enumerate(sizes)for _ in range(v)]
    a=list(range(11));b=list(range(11,22))
    selected,cert=retain(a,b,group)
    assert cert['common']==0 and cert['worst_cards']==6 and cert['full_footprint']==1
    sets=[sum(1<<i for i,g in enumerate(group) if g==j)for j in range(7)]
    def report(mask):
        counts=[(mask&w).bit_count() for w in sets]
        r=sum(counts[:4])
        if r not in (5,6) or any(v==s for v,s in zip(counts,sizes)):return None
        assert sum(counts)==11
        vals=[max(sum(min(z,c)for z in part) for part in [counts[:4],counts[4:]])for c in (1,3)]
        return r,tuple(vals)
    full=(1<<22)-1
    picked=report(full^sum(1<<int(i)for i in selected))
    assert picked==(5,(2,6))
    total=survive=0;hist=Counter()
    for omitted in combinations(range(22),11):
        total+=1
        note=report(sum(1<<x for x in omitted))
        if note is not None:
            survive+=1;hist[note]+=1
    assert total==comb(22,11) and survive
    opt={r:tuple(min(loss[j]for q,loss in hist if q==r)for j in (0,1))for r in (5,6)}
    assert opt=={5:(2,6),6:(3,5)}
    assert all((r,v)in hist for r,v in opt.items())
    best=[min(loss[j]for _,loss in hist)for j in (0,1)]
    assert best==[2,5]
    gap=min(max(u-v for u,v in zip(loss,best))for r,loss in hist)
    assert gap==1
    return dict(first=sizes[:4],second=sizes[4:],all_lists=total,
                balanced_and_representative=survive,best_losses_at_caps_1_3=best,
                by_first_drop_count={str(k):list(v)for k,v in opt.items()},
                F_first_drops=picked[0],F_losses=list(picked[1]),best_uniform_excess=gap)
def compute():
    return dict(generated_only=True,side=small_cases(7),tightness=sharp())
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    value=compute()
    if sys.argv[1:]:
        with Path(sys.argv[1]).open('x',encoding='utf8')as f:json.dump(value,f,indent=2,sort_keys=True)
    print(json.dumps(value,sort_keys=True))
