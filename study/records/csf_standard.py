"""Descriptive size-adjusted difference using the same CSF rows.
Bins pooled across test examples before aggregation. Reference distribution
is the empirical test. No changes to normalization, threshold or membership."""
from pathlib import Path
import sys,numpy as np
from csf_rgb import table,write
def group_adjust(X,y,overlap,cuts,w):
    n=np.searchsorted(cuts,X,side='left')
    assert n.min()==0 and n.max()==len(cuts)
    ret=np.zeros((w.shape[0],2))
    for i in range(len(cuts)+1):
        group=(n==i);weight=group.sum()/len(n)
        for j in range(2):
            mask=group&(overlap==j)
            assert mask.any()
            wi=w[:,mask]
            ret[:,j]+=weight*(wi@y[mask])/wi.sum(1)
    return ret
def run(src,out):
    counts={r['uid']:r for r in table(src/'signatures.csv') if r['dataset']=='csf50k_full' and r['split']=='test'}
    flags={r['uid']:r for r in table(out/'overlap_flags.csv')}
    rows=table(src/'umit_rows.csv')
    bins=[];effect=[]
    for tag in ('half','selected'):
        v=sorted((r for r in rows if r['tag']==tag),key=lambda r:r['uid'])
        g,k,h=map(lambda key:np.array([int(r[key]) for r in v]),['truth','pred','tp'])
        label=np.array([int(flags[r['uid']]['direct_train']) for r in v])
        grp=np.unique([counts[r['uid']]['orbit'] for r in v],return_inverse=True)[1]
        assert len(v)==5000 and label.sum()==1802
        cuts=np.quantile(g,np.arange(1,10)/10,method='inverted_cdf')
        yi=2*h/(g+k)
        n=np.searchsorted(cuts,g,side='left')
        for i in range(10):
            for j in [0,1]:
                sel=(n==i)&(label==j)
                bins.append(dict(tag=tag,decile=i+1,in_train=j,n=int(sel.sum()),minimum=int(g[sel].min()),maximum=int(g[sel].max()),
                         truth=float(g[sel].mean()),image_dice=float(yi[sel].mean())))
        rng=np.random.default_rng(9187)
        trials={c:[] for c in ['crude','standardized']}
        for i in range(21):
            r=grp.max()+1
            m=np.ones((1,r)) if i==0 else rng.multinomial(r,np.full(r,1/r),100).astype(float)
            w=m[:,grp]
            for c in trials:trials[c].append(group_adjust(g,yi,label,cuts if c=='standardized' else [],w))
        for name,seq in trials.items():
            a=np.concatenate(seq)
            d=a[:,1]-a[:,0];assert len(a)==2001 and np.isfinite(a).all()
            lo,hi=np.quantile(d[1:],[.025,.975])
            effect.append(dict(tag=tag,analysis=name,n=len(v),group='D4',clusters=r,no_repeat=a[0,0],repeat=a[0,1],gap=d[0],lo95=lo,hi95=hi))
    write(out/'size_bins.csv',bins);write(out/'gap.csv',effect)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
