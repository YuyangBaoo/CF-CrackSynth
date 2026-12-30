"""Descriptive sensitivity of paired differences to seed and source.
A seed mean is a summary of fitted networks. No sampling model for seeds or
sources is assumed. Omission changes only the averaging set, never a fit.
"""
from pathlib import Path
from statistics import fmean,stdev
from collections import defaultdict
import csv, sys, math
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def summarize(seq):
    for series in 'ABCD':
        runs=[r for r in seq if r['series']==series]
        seeds=sorted({r['seed']for r in runs})
        sources=sorted({r['source']for r in runs})
        assert seeds==list('012') and len(sources)==5
        for name,key in [('Hard','aligned_vs_hard'),('Insert','linked_vs_insert'),('Within','aligned_vs_within'),
                         ('Local','aligned_vs_local')]:
            grouped=defaultdict(list);units=defaultdict(list);omit=defaultdict(list)
            for r in runs:
                d=float(r[key])
                grouped[r['seed']].append(d)
                units[r['source'],r['target']].append(d)
                for s in sources:
                    if r['source']!=s:omit[s].append(d)
            n=20 if series in 'AB'else 5
            assert len(runs)==3*n and len(units)==n and all(len(v)==3 for v in units.values())
            assert all(len(v)==n for v in grouped.values())and all(len(v)==3*n*4//5 for v in omit.values())
            m=[fmean(grouped[i])for i in seeds]
            means={s:fmean(omit[s])for s in sources}
            assert math.isclose(fmean(m),fmean(means.values()),abs_tol=1.e-14)
            yield dict(series=series,first='Paired',second=name,units=n,positive=sum(fmean(x)>0 for x in units.values()),
                       mean=fmean(m),seed0=m[0],seed1=m[1],seed2=m[2],seed_sd=stdev(m),
                       **{'omit_'+s:means[s]for s in sources},min_omission=min(means.values()),max_omission=max(means.values()))
def run(folder):
    data=list(summarize(rows(folder/'spatial_fits.csv')))
    with (folder/'by_seed.csv').open('w',encoding='utf8',newline='')as f:
        out=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        out.writeheader();out.writerows(data)
    print('Checked',len(data),'seed profiles and',len(data)*5,'source omission estimates.')
if __name__=='__main__':
    if not __debug__:raise ValueError('Keep assertions enabled')
    run(Path(sys.argv[1]))
