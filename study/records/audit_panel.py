"""Independent arithmetic audit of the native-grid histograms.
Requires NumPy, no GPU, no learned model and no source photos.
Optional --counts performs direct weighted recomputation of specified replicates
from per-parent histograms retained when the evaluation uses --store.
"""
from pathlib import Path
import sys,argparse,json,hashlib,math
import numpy as np
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):
    if a is None or b is None:assert a==b
    else:assert math.isclose(a,b,rel_tol=0.,abs_tol=5.e-12),(a,b)
def direct(h,full=False):
    # Ascending bin order and suffix sums by subtraction from class totals.
    assert h.shape==(2,65536) and np.min(h)>=0
    N,P=(int(x) for x in h.sum(axis=1,dtype=np.int64))
    if not N or not P:
        if full:return None
        return math.nan
    f=N-np.cumsum(h[0],dtype=np.int64);r=P-np.cumsum(h[1],dtype=np.int64)
    def query(b):
        budget=b*N
        # Lowest boundary whose strictly-higher tail uses at most the budget.
        j=int(np.argmax(f<=budget))
        assert f[j]<=budget<f[j]+h[0,j]
        prop=(budget-int(f[j]))/int(h[0,j])
        hits=int(r[j])+prop*int(h[1,j])
        return dict(recall=hits/P,precision=hits/(hits+budget),tie_fraction=prop,
                    feasible_recall=int(r[j])/P,feasible_fpr=int(f[j])/N,
                    feasible_precision=int(r[j])/(int(r[j])+int(f[j])) if r[j]+f[j] else None)
    if not full:return query(.01)['recall']
    usable=h[1]>0
    newpos=(r+h[1])[usable];newneg=(f+h[0])[usable]
    area=np.dot(h[1,usable].astype('float64'),newpos.astype('float64')/(newpos+newneg))/P
    return dict(npos=P,nneg=N,ap=area,budgets={str(b):query(b) for b in (.005,.01,.02)})
def check(h,meta):
    part=direct(h,True)
    if part is None:assert meta is None;return
    for k in ('npos','nneg','ap'):close(part[k],meta[k])
    for b,v in part['budgets'].items():
        for k,a in v.items():close(a,meta['budgets'][b][k])
def verify(root,dest,counts=False):
    fold=root/'panelresults';c=root/'panelcache';lock=root/'freeze.json';ready=read(c/'ready.json')
    index=read(fold/'complete.json')
    assert sha(lock)==index['lock']==ready['lock'] and sha(c/'identity.json')==ready['identity']
    assert len(index['runs'])==195
    roster=read(lock)['models']
    assert len(roster)==195
    parents=ready['items']
    totals=np.array([r['mask_mass'] for r in parents],np.int64)
    assert totals.shape==(len(parents),9) and np.all(totals>=0)
    n=totals[:,0];y=totals[:,1:8].sum(axis=1)
    assert len(set(r['meta']['uid'] for r in parents))==len(parents)
    m={'files':0,'per_parent_rows':0,'direct_interpolated_points':0,'direct_resamples':0,
       'source_thresholds':0,'files_with_counts':0,'scope':'Exact arithmetic agreement at the stored score resolution, tolerance 5e-12. This does not test model generalization.'}
    cache={}
    for j,(relative,ref) in enumerate(sorted(index['runs'].items())):
        path=fold/relative;assert sha(path)==ref
        r=read(path);file=path.with_suffix('.stats.npz')
        md=roster['A/{source}_to_cif/{arm}/{seed}'.format(**r)]
        assert r['model']==md['model'] and r['threshold']==md['cal']['threshold']
        assert sha(file)==r['sha256']
        m['source_thresholds']+=1
        with np.load(file,allow_pickle=False) as z:
            h=z['pooled'].astype(np.int64)
            checks=[('234',h,7),('23',z['sensitivity'][0],3),('2',z['sensitivity'][1],1)]
            for tag,hist,bits in checks:
                assert hist[0].sum()==n.sum()
                assert hist[1].sum()==totals[:,[i for i in range(1,8) if i&bits]].sum()
                check(hist,r['aggregate'][tag]);m['direct_interpolated_points']+=3*int(r['aggregate'][tag] is not None)
            calls=z['operating'].astype(np.int64)
            assert np.array_equal(y,calls[:,2]) and np.array_equal(n,calls[:,3])
            op=r['operating']
            assert (calls[:,:2]>=0).all() and (calls[:,:2]<=calls[:,2:]).all()
            a,b=map(int,calls[:,:2].sum(0))
            assert (a,b)==(op['tp'],op['fp'])
            close(a/(a+b) if a+b else None,op['precision'])
            close(a/y.sum(),op['recall']);close(b/n.sum(),op['fpr'])
            close(2*a/(y.sum()+a+b),op['dice'])
            assert int((y==0).sum())==op['blank'] and int(((y==0)&(calls[:,1]>0)).sum())==op['flagged_blank']
            for cnum,value in r['review'].items():
                assert int(cnum)*len(parents)==value['cards']
                close(value['captured_pixels']/y.sum(),value['reference_capture'])
                close(value['reached_parents']/int((y>0).sum()),value['reach'])
            m['per_parent_rows']+=len(parents)
            if counts:
                with np.load(path.with_suffix('.counts.npz'),allow_pickle=False) as per:full=per['main']
                assert np.array_equal(full.sum(0,dtype=np.int64),h)
                assert np.array_equal(full.sum(2,dtype=np.int64),calls[:,[3,2]])
                m['files_with_counts']+=1
            for kind,usable in r['usable'].items():
                v=z[kind];close(direct(h),v[0])
                assert np.isfinite(v[1:]).sum()==usable
                if not counts:continue
                if kind not in cache:
                    ids=[r0['meta'][kind] for r0 in parents]
                    unique,idx=np.unique(ids,return_inverse=True);k=len(unique)
                    w=np.random.default_rng(9187).multinomial(k,np.full(k,1/k),size=3)
                    cache[kind]=w[:,idx]
                # The reference routine indexes cumulative counts by binary search.
                # Here we collapse weighted parent rows first, preceding any ROC computation.
                for rep,wt in enumerate(cache[kind],1):
                    a=np.einsum('i,ijk->jk',wt,full,dtype=np.int64)
                    score=direct(a)
                    if math.isnan(score):assert math.isnan(v[rep])
                    else:close(score,v[rep])
                    m['direct_resamples']+=1
            if counts:del full
        m['files']+=1
        if j%25==24:print('checked',j+1,flush=True)
    m['lock']=sha(lock);m['complete']=sha(fold/'complete.json');m['script']=sha(__file__)
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(m,indent=1),encoding='utf8')
    print(m)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);parser.add_argument('--counts',action='store_true')
    args=parser.parse_args()
    if not __debug__:parser.error('Keep assertions enabled.')
    verify(args.root,args.out,args.counts)
