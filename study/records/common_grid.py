"""Descriptive average over all shared integer false counts, including zero.
Each fitted comparison keeps equal weight irrespective of queue length.
This is a finite-support average, not a continuously interpolated area.
"""
from pathlib import Path
import numpy as np
import itertools,sys
from exact_stats import SETS
import aggregate as ag
def run(root,dest):
    rows=[];summary=[]
    for b,s,t,i in itertools.product(['A','B'],ag.D,ag.D,range(3)):
        if s==t:continue
        data={};images=set();total=set()
        for a in SETS['six']:
            fp=root/'queues'/b/(s+'_to_'+t)/(a+'_'+str(i)+'.npz')
            with np.load(fp,allow_pickle=False) as z:
                n=int(z['n']);g=int(z['g']);images.add(n);total.add(g)
                f=z['fp'];h=z['tp']
                final=np.r_[np.diff(f)>0, True]
                # Last point at a given false count has the most true positives.
                data[a]={int(k):int(v) for k,v in zip(f[final],h[final]) if k<=n*6}
        assert len(images)==len(total)==1
        for family,methods in SETS.items():
            allowed=set.intersection(*(set(data[a]) for a in methods))
            for bgt in [5,6]:
                pts=sorted(k for k in allowed if k<=n*bgt)
                assert pts and pts[0]==0
                record=dict(branch=b,set=family,source=s,target=t,seed=i,cap=bgt,points=len(pts),
                      complete=(len(pts)==1+n*bgt),last=pts[-1]/n,average=sum(pts)/len(pts)/n)
                for a in methods:
                    v=[data[a][k] for k in pts]
                    rows.append(dict(**record,arm=a,r=v[-1]/g,mean=sum(v)/len(v)/g))
    fields=['branch','set','cap','arm']
    for key,block in ag.grouping(rows,fields).items():
        assert len(block)==60
        summary.append(dict(zip(fields,key),n=len(block),no_gaps=sum(r['complete'] for r in block),
                     min_points=min(r['points'] for r in block),
                     **{k:ag.ave(r[k] for r in block) for k in ['last','average','r','mean']}))
    import csv
    with (dest/'macro.csv').open(encoding='utf-8-sig') as f:
        for x,y in zip(csv.DictReader(f),summary,strict=True):
            assert all(x[k]==str(y[k]) for k in fields)
            assert abs(float(x['recall'])-y['r'])<1.e-12 and abs(float(x['mean_fp'])-y['last'])<1.e-12
    ag.write(dest/'grid.csv',rows);ag.write(dest/'grid_summary.csv',summary)
    print('independently checked all endpoint averages and the discrete common grid')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
