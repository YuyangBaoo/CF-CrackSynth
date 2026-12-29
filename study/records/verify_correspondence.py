"""Exact arithmetic for the two correspondence identities of S9.
Three aligned positions are split into groups of sizes two and one. All values
are in tenths and summed over six permutations (two permutations repeated three
times for the restricted group). The common normalization by the valid count
plus epsilon cancels. Tie subgradients are zero. No images or ML packages.
"""
from itertools import permutations,product
from collections import Counter
from bisect import bisect_left,bisect_right
from pathlib import Path
import sys,json

values=(0,2,5,8,10)
orders=list(permutations(range(3)))
within=[p for p in orders if p[2]==2]*3
groups=[(0,1),(2,)]
whole=[(0,1,2)]
def function(a,b,hinge):
    return max(0,a-b) if hinge else abs(a-b)
def direct(a,b,orders_,hinge):
    dx=[0]*3;dy=[0]*3;obj=0
    for order in orders_:
        for i,j in enumerate(order):
            x=a[i];y=b[j];obj+=function(x,y,hinge)
            step=int(x>y)-int(not hinge and y>x)
            dx[i]+=step;dy[j]-=step
    return obj,dx,dy
def via_counts(a,b,bins,hinge):
    dx=[0]*3;dy=[0]*3
    for indices in bins:
        sx=sorted(a[i]for i in indices);sy=sorted(b[i]for i in indices)
        n=len(indices);factor=6//n
        for i in indices:
            lo=bisect_left(sy,a[i]);hi=n-bisect_right(sy,a[i])
            dx[i]=factor*(lo if hinge else lo-hi)
            lo=bisect_left(sx,b[i]);hi=n-bisect_right(sx,b[i])
            dy[i]=factor*(-hi if hinge else lo-hi)
    return sum(dx[i]*a[i]+dy[i]*b[i]for i in range(3)),dx,dy
def integral(a,b,hinge):
    numerator=0;context=0
    for t in range(10):
        x=[int(q>t)for q in a];y=[int(q>t)for q in b]
        empirical=6*sum(u*v for u,v in zip(x,y))
        within_product=sum(6//len(g)*sum(x[i]for i in g)*sum(y[i]for i in g)for g in groups)
        independent=2*sum(x)*sum(y)
        numerator+=empirical-within_product
        context+=within_product-independent
    factor=1 if hinge else 2
    return factor*numerator,factor*context
def run():
    tests=checks=paths=0;rates={}
    for hinge in (False,True):
        classes=Counter()
        for triple in product(values,repeat=3):
            x=tuple(a+(2 if hinge else 0)for a in triple)
            for y in product(values,repeat=3):
                j=6*sum(function(a,b,hinge)for a,b in zip(x,y))
                g=direct(x,y,orders,hinge)
                w=direct(x,y,within,hinge)
                assert g==via_counts(x,y,whole,hinge)
                assert w==via_counts(x,y,groups,hinge)
                a,b=integral(x,y,hinge)
                assert a==w[0]-j and b==g[0]-w[0] and a+b==g[0]-j
                classes['zero'if g[0]==j else 'positive'if g[0]>j else 'negative']+=1
                tests+=1;checks+=2;paths+=8
        rates['hinge' if hinge else 'absolute']=dict(classes)
    assert tests==2*5**6
    return {'units':'integer tenths, sixfold weight, shared loss denominator omitted',
        'levels':list(values),'cases':tests,'permutation_assignments':paths,
        'values_with_both_gradients':checks,'signs_of_G_minus_J':rates}
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    output=run()
    if sys.argv[1:]:
        with Path(sys.argv[1]).open('x',encoding='utf8')as fp:json.dump(output,fp,sort_keys=True,indent=2)
    print(json.dumps(output,sort_keys=True))
