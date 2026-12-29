"""A second, NumPy-only reconstruction of the fixed projection from moments.
No deep-learning dependencies, images or test metrics. Uses an iterative projection
onto the nonnegative orthant, independent of the training program's NNLS solver.
"""
from pathlib import Path
import numpy as np,json,csv,hashlib,sys,itertools,argparse
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
def solve(q,d):
    # Lipschitz gradient with a strict contraction since q is positive definite.
    a=np.linalg.eigvalsh(q)
    assert a[0]>=.099999
    step=1./a[-1];v=np.zeros(len(d))
    tol=1.e-14*max(1.e-12,float(np.linalg.norm(d)))
    for it in range(20000):
        x=np.maximum(0.,v+step*(d-q@v))
        if np.abs(x-v).max()<tol:break
        v=x
    else:raise RuntimeError('projected gradient did not converge')
    strength=np.sqrt(max(float(x@q@x),0.))
    if strength<=1.e-12:return x,None,0.
    g=q@x-d
    assert abs(float(x@g))<1.e-8 and g.min()>-1.e-8
    return x,x/strength,strength
def discordance(f,p,margin=1.):
    """f is sorted. Count unordered pairs separated in f but reversed or tied in p.
    Denominator for the stated probability is all n(n-1)/2 pairs, including close pairs.
    """
    f=np.asarray(f);p=np.asarray(p)
    assert f.shape==p.shape and np.all(np.diff(f)>=0) and margin>0
    rank=np.searchsorted(np.sort(p),p,'left').tolist()
    tree=[0]*(len(f)+1)
    i=0;total=0;reverse=0
    vals=f.tolist()
    for j,high in enumerate(vals):
        while i<j and high-vals[i]>=margin:
            k=rank[i]+1
            while k<len(tree):
                tree[k]+=1;k+=k&-k
            i+=1
        # i prior positions have sufficiently low f. Subtract points with strictly lower p.
        total+=i;reverse+=i;k=rank[j]
        while k:
            reverse-=tree[k];k-=k&-k
    assert 0<=reverse<=total
    return int(reverse),int(total)
def check(md,bank=None):
    e=md['estimate'];s=np.maximum(np.array(e['zscore_std']),1.e-5)
    c=np.array(e['empirical_covariance'])/np.outer(s,s)
    d=np.array(e['effect'])/s
    q=c+.1*np.eye(13)
    v,w,t=solve(q,d)
    a,r,j=solve(q[:9,:9],d[:9])
    status=dict(fallback=int(w is None or r is None))
    if w is None or r is None:
        assert e['heads']['probe']['fallback'] or e['heads']['photo']['fallback']
        return status
    z=np.r_[r,np.zeros(4)]
    y=np.r_[a,np.zeros(4)]
    residual=d[9:]-q[9:,:9]@a
    inc=np.maximum(residual,0.)
    benefit=t**2-j**2
    lower=inc@inc/np.linalg.eigvalsh(q[9:,9:])[-1];upper=inc@inc/np.linalg.eigvalsh(q)[0]
    assert lower-1.e-8<=benefit<=upper+1.e-8
    var=float((w-z)@c@(w-z))
    bound=2*(1-j/t);tighter=bound-.1*((w-z)@(w-z))
    assert -1.e-9<=var<=tighter+1.e-8
    assert abs((v-y)@q@(v-y)+2*y@(q@v-d)-benefit)<1.e-8
    status.update(full=t,image_only=j,ratio=j/t,increment_squared=benefit,increment_lower=lower,
                  increment_upper=upper,max_residual=residual.max(),neural_active=int(np.any(w[9:]>1.e-7)),
                  variance=var,variance_bound=bound,variance_refined=tighter,margin_bound=min(1.,2*bound))
    for name,h in [('probe',w),('photo',z)]:
        val=e['heads'][name]
        assert not val['fallback']
        raw=np.asarray(val['w'])
        delta=float(np.max(np.abs(h-raw*s)))
        assert delta<1.e-7,delta
        status[name+'_direction_error']=delta
        # Covariance was recorded with n-1 denominator. Link uses population SD.
        sd=float(np.sqrt(h@c@h*(32767/32768)))
        assert abs(sd-val['sd'])<1.e-7
        status[name+'_sd_error']=abs(sd-val['sd'])
        if bank is not None:
            arr=bank['p' if name=='probe' else 'f']
            assert arr.shape==(32768,) and np.isfinite(arr).all()
            assert abs(float(arr.mean())-raw@np.array(e['zscore_mean']))<1.e-7
            assert abs(float(arr.std())-val['sd'])<1.e-7
            error=abs(float(np.quantile(arr,.99,method='linear'))-val['center'])
            assert error<1.e-7
            status[name+'_center_error']=error
    if bank is not None:
        f,p=bank['f'],bank['p']
        assert abs(np.var(p-f,ddof=1)-var)<1.e-7
        n=int(len(f)*(len(f)-1)//2)
        a,b=discordance(f,p)
        status.update(pairs=n,margin_pairs=b,margin_flips=a,margin_rate=a/n,
                      margin_share=b/n,conditional_rate=a/b if b else None)
        assert a/n<=2*var+1.e-8
    return status
def run(root,out):
    rows=[]
    for t in [*D,'cif']:
        for s,k in itertools.product(D,range(3)):
            if s==t:continue
            run=s+'_to_'+t
            r=root/'models'/'A'/run/'observer'/f'{k}.json'
            info=json.loads(r.read_text(encoding='utf8'))
            assert info['seed']==k and info['regime']['target']==t and info['regime']['source']==s
            with np.load(root/'projections'/f'{run}_{k}.npz',allow_pickle=False) as bank:
                assert str(bank['record'])==hashlib.sha256(r.read_bytes()).hexdigest()
                rows.append(dict(source=s,target=t,seed=k,**check(info,bank)))
    assert len(rows)==75
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',encoding='utf8',newline='') as f:
        h=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));h.writeheader();h.writerows(rows)
    print('Validated moment records',len(rows),'fallbacks',sum(r['fallback']for r in rows))
def test():
    rng=np.random.default_rng(871)
    for no in range(77):
        n=no+2
        f=np.sort(rng.integers(-3,4,size=n)).astype(float);p=rng.integers(-5,6,size=n)
        a,b=discordance(f,p)
        g=(f[:,None]-f[None,:]>=1)
        assert a==int(np.sum((p[:,None]<=p[None,:])&g)) and b==g.sum()
        raw=rng.normal(size=(28,13));q=np.cov(raw.T)+.1*np.eye(13);d=rng.normal(size=13);d[0]=.1
        if no%2:d[9:]-=4.
        v,w,t=solve(q,d);a,x,j=solve(q[:9,:9],d[:9]);z=np.r_[x,np.zeros(4)]
        assert j<=t+1.e-10 and (w-z)@q@(w-z)<=2*(1-j/t)+1.e-9
        rp=np.maximum(d[9:]-q[9:,:9]@a,0.)
        assert rp@rp/np.linalg.eigvalsh(q[9:,9:])[-1]-1.e-8<=t*t-j*j<=rp@rp/np.linalg.eigvalsh(q)[0]+1.e-8
    print('Passed 77 projection and exact pair-count checks.')
if __name__=='__main__':
    if len(sys.argv)==1:test()
    else:run(*map(Path,sys.argv[1:]))
