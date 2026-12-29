"""A separate, deterministic coverage-constrained two-list rule. No labels.
Given equal-length ordered lists, preserve their intersection. Among subsets
of their union of that size minimize in this order
  (i) maximum loss of positive cells against either list under arbitrary labels,
 (ii) maximum, then sum, of unrepresented list-specific images,
(iii) maximum, then sum, of worst losses of positive images to the two lists.
Each image in a list is represented if at least one of *that list's* cells
on the image remains. For a fixed side and omission count the largest-capacity
construction also minimizes the worst loss for every increasing concave
within-image value with zero value at zero. The orientation for odd disagreements
need not be optimal for an intermediate concave objective.
"""
from collections import Counter,defaultdict
import itertools,sys
import numpy as np
from review_choice import unique_list,choose,risk
def side(ranked,common,group,r):
    """Choose r omissions. Group by photos, sorted by exclusive candidate rank."""
    free={int(group[j]) for j in common}
    bins=defaultdict(list)
    for i,j in enumerate(ranked):
        if j not in common:bins[int(group[j])].append((i+1,j))
    protect=[g for g in bins if g not in free]
    capacity={g:len(v)-int(g not in free) for g,v in bins.items()}
    total=sum(capacity.values())
    assert total==len(ranked)-len(common)-len(protect)
    if not 0<=r<=len(ranked)-len(common):raise ValueError('omission count')
    shortfall=max(0,r-total)
    # If r exceeds free removal capacity every represented uncovered group
    # must retain a singleton. Drop entire groups in descending capacity order.
    extra=set(sorted(protect,key=lambda g:(-capacity[g],-bins[g][0][0],g))[:shortfall])
    supply={g:v[int(g not in free and g not in extra):] for g,v in bins.items()}
    order=sorted(supply,key=lambda g:(-len(supply[g]),-sum(i for i,j in supply[g]),g))
    drop=set();cost=0;count=0
    for g in order:
        if len(drop)==r:break
        n=min(len(supply[g]),r-len(drop))
        if n:
            count+=1
            for rank,j in supply[g][-n:]:
                drop.add(j);cost+=rank
    assert len(drop)==r
    return drop,shortfall,count,cost,len(protect)
def retain(first,second,groups):
    a=unique_list(first);b=unique_list(second);g=np.asarray(groups)
    if not a or len(a)!=len(b) or g.ndim!=1 or max(max(a),max(b))>=len(g):raise ValueError('lists or groups')
    x=set(a);y=set(b);both=x&y;k=len(a);d=k-len(both)
    solutions=[]
    for ra in sorted({d//2,(d+1)//2}):
        ea,ma,ga,ca,pa=side(a,both,g,ra)
        eb,mb,gb,cb,pb=side(b,both,g,d-ra)
        key=(max(ma,mb),ma+mb,max(ga,gb),ga+gb,-(ca+cb),ra)
        solutions.append((key,ea,eb,ma,mb,ga,gb,pa,pb))
    _,ea,eb,ma,mb,ga,gb,pa,pb=min(solutions,key=lambda r:r[0])
    selected=(x|y)-(ea|eb)
    assert len(selected)==k and both<=selected
    u={v:i for i,v in enumerate(a)};v={j:i for i,j in enumerate(b)}
    listing=sorted(selected,key=lambda j:(min(u.get(j,k),v.get(j,k)),max(u.get(j,k),v.get(j,k)),j))
    cert=dict(k=k,common=k-d,disagree=d,worst_cards=(d+1)//2,worst_images=max(ga,gb),
          missed_first=len(ea),missed_second=len(eb),missed_images_first=ga,missed_images_second=gb,
          eligible_first=pa,eligible_second=pb,unrepresented_first=ma,unrepresented_second=mb,
          full_footprint=int((ma+mb)==0))
    return np.array(listing,np.int64),cert
def stats(a,b,s,g):
    a,b,s=map(set,[a,b,s])
    f=lambda cells:{int(g[i]) for i in cells}
    count=lambda q:len(q-s)
    n,m=sorted(len(f(q)-f(q&s)) for q in (a,b))
    u,v=sorted(len(f(q-s)) for q in (a,b))
    return max(count(a),count(b)),m,n+m,v,u+v
def ordered_caps(q,chosen,group,k):
    missing=Counter(group[i] for i in set(q)-set(chosen))
    return tuple(sum(min(c,t)for c in missing.values())for t in range(1,k+1))
def tests():
    rng=np.random.default_rng(9187)
    cases=0;verified=0;total=0
    for n in range(1,8):
        labels=np.arange(n)
        for k in range(1,n+1):
            options=list(itertools.combinations(range(n),k))
            for xx,yy in itertools.product(options,repeat=2):
                a=list(xx);b=list(yy)[::-1];x=set(a);y=set(b)
                good=[set(s) for s in options if x&y<=set(s)<=x|y]
                for groups in (labels,labels//2,np.zeros(n,int),rng.integers(0,3,n)):
                    proposed,cert=retain(a,b,groups);chosen=set(proposed)
                    scores={tuple(sorted(s)):stats(a,b,s,groups) for s in good}
                    best=min(scores.values());actual=stats(a,b,chosen,groups)
                    assert actual==best and actual[0]==cert['worst_cards'] and actual[3]==cert['worst_images']
                    assert (actual[1]==0)==bool(cert['full_footprint'])
                    for q in (x,y):
                        caps=ordered_caps(q,chosen,groups,k)
                        f=lambda s:len(set(groups[j] for j in q)-set(groups[j] for j in q&s))
                        for s in good:
                            if len(q-s)==len(q-chosen) and f(s)==f(chosen):
                                assert all(r<=t for r,t in zip(caps,ordered_caps(q,s,groups,k),strict=True))
                                verified+=1
                    cases+=1;total+=len(good)
    print('decisions',cases,'feasible comparisons',total,'side-profile checks',verified)
if __name__=='__main__':tests()
