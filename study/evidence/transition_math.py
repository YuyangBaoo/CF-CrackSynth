"""Exact counts for signed targets. This audit runs after fitting and never returns a training label."""
import numpy as np
def describe(y,a,b):
    y,a,b=(np.asarray(x,dtype=bool).reshape(-1) for x in (y,a,b))
    if not y.shape==a.shape==b.shape or not len(y):raise ValueError("identical nonempty shape required")
    h=int((y&~a&~b).sum())
    m=int((~b).sum())
    k=int((y&~b).sum())
    z=int((y&(a^b)).sum())
    direct=int((y&~a).sum()+(y&~b).sum())
    assert direct==2*h+z
    ex=2*h*(m-k)/max(m,1)
    var=4*h*(m-k)*k*(m-h)/(m*m*(m-1)) if m>1 else 0.
    return dict(n=len(y),native=int(y.sum()),edited=int(a.sum()+b.sum()),xor=int((a^b).sum()),
                m=m,k=k,h=h,direct=direct,aligned=z,additional=ex,variance=var,maximum=2*min(h,m-k))
def verify(y,a,b,perm,r=None):
    if r is None:r=describe(y,a,b)
    y,a,b=(np.asarray(x,dtype=bool).reshape(-1)for x in (y,a,b))
    if not (np.array_equal(b[perm],b) and np.array_equal(np.sort(perm),np.arange(len(b)))):raise ValueError('invalid within-second-mask permutation')
    target=a.astype('int8')-b.astype('int8')
    occ1=(y|a).astype('int8')
    occ2=(y|b).astype('int8')
    lo=int(np.count_nonzero(occ1-occ2!=target))
    hi=int(np.count_nonzero(occ1-occ2[perm]!=target))
    assert lo==r['aligned'] and hi-lo==2*int((y&~a&~b&~y[perm]).sum()) and 0<=hi-lo<=r['maximum']
    assert int((occ1!=a).sum()+(occ2[perm]!=b).sum())==r['direct']
    return hi
def soft(s,t,a,b):
    # Sum of squared errors from the ordered transition, with the two mask marginals fixed.
    v,w,a,b=(np.asarray(x,float).reshape(-1)for x in (s,t,a,b))
    x=v-a;z=w-b
    p=np.square(x-z).sum()
    corr=0.
    for c in [0,1]:
        rows=(b==c)
        u=x[rows];r=z[rows]
        if len(u):corr+=2*np.dot(u-u.mean(),r-r.mean())
    return float(p),float(p+corr)
def test():
    import itertools,random
    rng=np.random.default_rng(502)
    cases=checks=0;gap=0.;riskgap=0.
    for n in range(1,8):
        for _ in range(25):
            y,a,b=rng.integers(0,2,(3,n)).astype(bool)
            if n==7 and b.max()==b.min():b[0]=~b[0]
            p,q=rng.random((2,n))
            r=describe(y,a,b)
            v,w=soft(p,q,a,b)
            base,expected=soft(a|y,b|y,a,b)
            assert abs(base-r['aligned'])<1e-8 and abs(expected-base-r['additional'])<1e-8
            nn=[];vals=[]
            for perm in itertools.permutations(range(n)):
                idx=np.array(perm)
                if not np.array_equal(b,b[idx]):continue
                nn.append(verify(y,a,b,idx,r))
                vals.append(np.square((p-q[idx])-(a.astype('int8')-b.astype('int8'))).sum())
                checks+=1
            gap=max(gap,abs(np.mean(vals)-w))
            riskgap=max(riskgap,abs(np.var(nn)-r['variance']),abs(np.mean(nn)-r['aligned']-r['additional']))
            assert min(nn)==r['aligned'] and max(nn)==r['aligned']+r['maximum']
            cases+=1
    assert gap<1.e-10 and riskgap<1.e-10
    return dict(cases=cases,adjustments=checks,moment_error=float(riskgap),soft_error=float(gap))
if __name__=='__main__':
    import json
    print(json.dumps(test()))
