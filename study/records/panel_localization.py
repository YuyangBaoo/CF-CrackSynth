"""Post-analysis extraction from per-photo count histograms (no prediction).
For each photo retain counts above and equal to the common boundary at 1%,
and the exact pooled R1 after deleting each photo or file, including a new ROC
boundary for that deletion. No model settings, cutoffs for field use or cases
are chosen here. A compact ledger avoids redistributing 4+ GB of histograms.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import aggregate as ag
def boundary(hist):
    # Index by ascending stored score. Prefix subtraction avoids float32 sums.
    assert hist.dtype==np.int64
    n=int(hist[0].sum());v=n*.01
    total=n-hist[0].cumsum()
    j=int((total<=v).argmax())
    assert total[j]<=v<total[j]+hist[0,j]
    f=(v-total[j])/hist[0,j]
    r=(hist[1,j+1:].sum()+f*hist[1,j])/hist[1].sum()
    return j,f,r
def jackknife(hist,rows):
    """One omitted group for each row, recomputing all weighted tie fractions."""
    full=(hist.sum(axis=1)[:,None]-hist.cumsum(1,dtype=np.int64))
    n,g=hist.sum(1)
    collected=[]
    for idx in range(0,len(rows),24):
        block=rows[idx:idx+24]
        neg,pos=block.sum(2,dtype=np.int64).T
        target=.01*(n-neg)
        cand=full[0]-neg[:,None]+block[:,0].cumsum(1,dtype=np.int64)
        j=(cand<=target[:,None]).argmax(axis=1)
        ids=np.arange(len(block))
        high=cand[ids,j];den=hist[0,j]-block[ids,0,j]
        assert (high<=target).all() and (target<high+den).all()
        f=(target-high)/den
        hot=full[1,j]-pos+block[:,1].cumsum(1,dtype=np.int64)[ids,j]
        mass=hot+f*(hist[1,j]-block[ids,1,j])
        assert np.all(g>pos)
        collected.append(mass/(g-pos))
    values=np.concatenate(collected)
    for i in [0,len(rows)//2,len(rows)-1]:
        assert abs(boundary(hist-rows[i])[2]-values[i])<1.e-12
    return values
def extract(root,dest):
    parent=ag.read(root/'panelcache/ready.json')['items']
    shard=np.array([r['meta']['shard'] for r in parent])
    order=sorted(set(shard));assert len(order)==20
    dest.mkdir(parents=True,exist_ok=True)
    complete=ag.read(root/'panelresults/complete.json')
    inventory={}
    for i,(rel,dig) in enumerate(sorted(complete['runs'].items())):
        path=root/'panelresults'/rel
        assert ag.sha(path)==dig
        j=ag.read(path);file=dest/(path.stem+'.npz')
        if not file.exists():
            f=path.with_suffix('.stats.npz')
            assert ag.sha(f)==j['sha256']
            with np.load(f,allow_pickle=False) as a:hist=a['pooled'].astype(np.int64);op=a['operating']
            with np.load(path.with_suffix('.counts.npz'),allow_pickle=False) as a:rows=a['main']
            assert np.array_equal(hist,rows.sum(0,dtype=np.int64))
            assert np.array_equal(rows.sum(2,dtype=np.int64),op[:,[3,2]])
            cut,w,r=boundary(hist)
            point=j['aggregate']['234']['budgets']['0.01']
            assert abs(point['recall']-r)<1e-12 and abs(point['tie_fraction']-w)<1e-12
            high=rows[:,:,cut+1:].sum(axis=2,dtype=np.int64);tie=rows[:,:,cut].copy()
            spread=np.stack([rows[shard==s].sum(0,dtype=np.int64) for s in order])
            assert np.array_equal(spread.sum(0),hist)
            photo=jackknife(hist,rows)
            file_out=jackknife(hist,spread)
            np.savez_compressed(file,cut=np.array(cut),fraction=np.array(w),high=high,tie=tie,
                  photo=photo,shard=file_out,stats=np.array(j['sha256']))
            del rows,spread
        with np.load(file,allow_pickle=False) as a:
            assert a['stats'].item()==j['sha256'] and a['photo'].shape==(480,) and a['shard'].shape==(20,)
        inventory[file.name]=ag.sha(file)
        if (i+1)%20==0:print('localized',i+1,flush=True)
    assert len(inventory)==195
    record=dict(files=inventory,shards=order,script=ag.sha(Path(__file__)),index=ag.sha(root/'panelresults/complete.json'))
    out=dest/'complete.json'
    if out.exists():assert ag.read(out)==record
    else:out.write_text(json.dumps(record,sort_keys=True,indent=1),encoding='utf8')
    print('localized all',len(inventory),flush=True)
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    extract(*map(Path,sys.argv[1:]))
