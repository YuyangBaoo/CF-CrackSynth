"""Post-fit descriptive checks. Condition on the frozen screening choices.
Preserve the four/five teacher observations of a photograph when resampling."""
from pathlib import Path
import csv,itertools,collections,sys
import numpy as np
import aggregate as ag
def table(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def col(v):
    return np.array([int(v[a]) for a in ['Y','V','YV']]+[1,int(v['Y'])>0,int(v['YV'])>0],np.int64)
def sample(rows,key,draws=2000):
    base=collections.defaultdict(lambda:np.zeros(6,np.int64))
    for r in rows:base[(r.get('target','cif'),key[r['uid']])]+=col(r)
    sums=np.sum(list(base.values()),axis=0)
    rng=np.random.default_rng(9187)
    result=np.zeros((draws+1,6),np.int64)
    for t in sorted({a[0] for a in base}):
        block=np.stack([base[k] for k in sorted(base) if k[0]==t])
        n=len(block)
        w=rng.multinomial(n,np.full(n,1/n),size=draws)
        result[0]+=block.sum(0)
        result[1:]+=w@block
    assert np.array_equal(sums,result[0]) and sums[3]==len(rows)
    for m,i,j in [('missed',2,0),('contamination',2,1),('image_rate',5,4)]:
        v=np.divide(result[:,i],result[:,j],out=np.full(draws+1,np.nan),where=result[:,j]>0)
        rec=ag.stat([v],draws)
        loo=np.stack([sums-b for b in base.values()])
        good=loo[:,j]>0
        a=loo[good,i]/loo[good,j]
        yield dict(metric=m,clusters=len(base),observations=len(rows),numerator=sums[i],denominator=sums[j],
                   **rec,lo_delete=a.min() if len(a) else None,hi_delete=a.max() if len(a) else None)
def run(root,analysis):
    keys={r['uid']:r['parent'] for r in table(root/'catalog/CPENG9187-INDEX.csv')}
    photo={r['uid']:r['shard'] for r in ag.read(root/'panelcache/identity.json')['rows'] if not r['exclude']}
    data=[]
    for b in 'ABC':
        r=table(analysis/b/'teacher_rows.csv')
        for row in table(analysis/b/'teacher.csv'):
            if row['by']!='mask':continue
            k=row['mask']
            arr=[u for u in r if u.get('mask','held_out')==k and u.get('unique','True')=='True']
            assert len({(s['source'],s['uid']) for s in arr})==len(arr)==int(row['contexts'])
            groups={'shard':photo,'photo':{i:i for i in photo}} if b=='C' else {'parent':keys}
            for label,group in groups.items():
                for val in sample(arr,group):
                    if val['metric']!='image_rate':assert abs(val['estimate']-float(row[val['metric']]))<1e-12
                    else:assert val['numerator']==int(row['any_overlap']) and val['denominator']==int(row['positive_contexts'])
                    data.append(dict(branch=b,mask=k,unit=label,**val))
    ag.write(analysis/'teacher_ranges.csv',data)
    print(len(data),'clustered ratio summaries')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
