"""Choose exactly k inspection cells given two top-k lists and an image map.
No scores, reference labels or outcomes enter choose(). A unit reward is either
a positive cell or a distinct reached image. The two minimax bounds apply to
counts under arbitrary binary cell labels. They impose no bound on human time.
"""
import numpy as np
from collections import defaultdict
from itertools import combinations,product
def unique_list(a):
    q=[int(i) for i in a]
    if len(set(q))!=len(q) or min(q,default=0)<0:raise ValueError('distinct nonnegative cell identifiers required')
    return q
def omissions(q,rank,group,n):
    # Concentrate losses on as few images as possible. Among equal-size groups
    # put the one with the larger mean rank number first, then the lower image id.
    if not n:return set(),0
    g=defaultdict(list)
    for i in q:g[int(group[i])].append(i)
    bags=sorted(g,key=lambda j:(-len(g[j]),-sum(rank[i]for i in g[j]),j))
    eligible=[]
    for b in bags:
        eligible.extend(g[b])
        if len(eligible)>=n:break
    drop=set(sorted(eligible,key=lambda i:-rank[i])[:n])
    count=len(set(int(group[i])for i in drop))
    assert count==bags.index(b)+1
    return drop,count
def choose(first,second,groups):
    """A budget-specific selection. Keeps the intersection and takes only from the union."""
    a=unique_list(first);b=unique_list(second);g=np.asarray(groups)
    if len(a)!=len(b) or not len(a) or g.ndim!=1 or max(max(a),max(b))>=len(g):
        raise ValueError('two equal nonempty lists and a valid image map required')
    k=len(a);x=set(a);y=set(b);l=x-y;r=y-x;d=len(l)
    rankA={v:i+1 for i,v in enumerate(a)};rankB={v:i+1 for i,v in enumerate(b)}
    options=[]
    for na in sorted(set([d//2,(d+1)//2])):
        aa,ga=omissions(l,rankA,g,na);bb,gb=omissions(r,rankB,g,d-na)
        ordinal=sum(rankA[i] for i in aa)+sum(rankB[i] for i in bb)
        options.append(((max(ga,gb),ga+gb,-ordinal,na),aa,bb,ga,gb))
    _,aa,bb,ga,gb=min(options,key=lambda v:v[0])
    chosen=(x|y)-(aa|bb)
    assert len(chosen)==k and (x&y)<=chosen and max(len(x-chosen),len(y-chosen))==(d+1)//2
    def key(i):
        q=rankA.get(i,k+1);s=rankB.get(i,k+1)
        return (min(q,s),max(q,s),i)
    stats=dict(k=k,common=k-d,disagree=d,worst_cards=(d+1)//2,worst_images=max(ga,gb),
               missed_first=len(aa),missed_second=len(bb),missed_images_first=ga,missed_images_second=gb)
    return np.array(sorted(chosen,key=key),np.int64),stats
def interleave(first,second):
    # Better rank first, then worse rank, then cell ID. With k available slots,
    # no item below both k-prefixes can enter the answer.
    a=unique_list(first);b=unique_list(second);k=len(a)
    x={v:i for i,v in enumerate(a)};y={v:i for i,v in enumerate(b)}
    return np.array(sorted(set(x)|set(y),key=lambda i:(min(x.get(i,k),y.get(i,k)),max(x.get(i,k),y.get(i,k)),i))[:k],np.int64)
def even_split(first,second):
    # Agreement plus earliest exclusive cells, favor the anchor on odd differences.
    a,b=unique_list(first),unique_list(second);c=set(a)&set(b)
    d=len(a)-len(c)
    return np.array(sorted(c)+[i for i in a if i not in c][:(d+1)//2]+[i for i in b if i not in c][:d//2],np.int64)
def risk(first,second,selection,group):
    a,b=set(first),set(second);s=set(selection)
    return max(len(a-s),len(b-s)),max(len(set(group[j] for j in f-s)) for f in [a,b])
def brute():
    # Check optimality against every admissible selection on small universes and
    # equality with the explicit adversary on every two-list decision with n<=5.
    cases=0;adversaries=0
    rng=np.random.default_rng(9187)
    for n in range(1,8):
        items=range(n)
        layouts=[np.array([i//2 for i in items]),np.arange(n),rng.integers(0,3,n),np.zeros(n,int)]
        for k in range(1,n+1):
            opts=list(combinations(items,k))
            for a,b in product(opts,repeat=2):
                a=list(a);b=list(b)[::-1]
                common=set(a)&set(b)
                valid=[set(s) for s in opts if common<=set(s)<=set(a)|set(b)]
                for g in layouts:
                    p,cert=choose(a,b,g)
                    optimum=min(risk(a,b,s,g) for s in valid)
                    assert optimum==risk(a,b,p,g)==(cert['worst_cards'],cert['worst_images'])
                    assert len(even_split(a,b))==len(interleave(a,b))==k
                    cases+=1
                    if n<=5 and g is layouts[0]:
                        lo=[0,0]
                        for truth in product([False,True],repeat=n):
                            def score(q):
                                ids=[i for i in q if truth[i]]
                                return len(ids),len(set(g[ids]))
                            xa,xb,u=map(score,[a,b,p])
                            lo=[max(lo[i],xa[i]-u[i],xb[i]-u[i])for i in (0,1)]
                            adversaries+=1
                        assert tuple(lo)==optimum
    print('Exhaustive selection tests',cases,'adversarial assignments',adversaries,flush=True)
if __name__=='__main__':brute()
