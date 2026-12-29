"""Recalculate timing summaries and check the deployment agreement reports."""
from pathlib import Path
import csv,itertools,sys
import numpy as np
import aggregate as ag
def run(base,out):
    timer=ag.read(base/'timing.json')
    assert timer['script']==ag.sha(base/'timing.py')
    obs=timer['results']
    assert len(obs)==90
    table=[]
    for (m,b),v in ag.grouping(obs,['method','batch']).items():
        assert len(v)==15 and len({(a['source'],a['seed']) for a in v})==15
        for r in v:
            assert len(r['raw_ms'])==24
            assert np.allclose(np.percentile(r['raw_ms'],[25,50,75]),[r['q25_ms'],r['median_ms'],r['q75_ms']],atol=1e-11,rtol=1e-13)
        q=np.quantile([r['median_ms'] for r in v],[.25,.50,.75])
        table.append(dict(method=m,batch=b,net_parameters=v[0]['weights'],n=15,q25=q[0],median=q[1],q75=q[2],
                          median_MB=np.median([r['workspace_bytes']/1e6 for r in v]),max_error=max(r['ridge_error'] or 0 for r in v)))
    fits=[]
    for b in ['A','B']:
        for a in ['H','H_edge','v6_unlinked','v6','st']+(['readouts'] if b=='A' else []):
            times=[];peaks=[]
            for s,t in itertools.permutations(ag.D,2):
                for k in range(3):
                    path=base/'models'/b/(s+'_to_'+t)/('observer' if a=='readouts' else a)/(str(k)+'.json')
                    r=ag.read(path)
                    if a!='readouts':
                        assert not r['failure'] and r['training']['updates']==100
                        r=r['training'];peaks.append(r['peak_gib'])
                    times.append(r['seconds'])
            q=np.quantile(times,[.25,.50,.75])
            fits.append(dict(branch=b,arm=a,n=len(times),q25=q[0],median=q[1],q75=q[2],max_GB=max(peaks)*2**30/1e9 if peaks else None))
    deployment=[]
    for p,q in [('agreement','A+C'),('agreement_D','D')]:
        d=ag.read(base/'record'/(p+'.json'))['cases']
        for method in ['anchor','probe']:
            if p=='agreement':v=[r for k,r in d.items() if k.split('/')[-1]==method]
            else:v=[r for k,r in d.items() if k.split('/')[-1]==method or k.endswith('_'+method)]
            assert len(v)==(75 if p=='agreement' else 15),(method,p,list(d)[:2])
            assert all((r['top5_same_order'] if p=='agreement' else (r['cells5'] and r['cells6'])) for r in v)
            deployment.append(dict(scope=q,method=method,n=len(v),pixels=sum(r['pixels'] for r in v),worst_mean=max(r['mean'] for r in v),
                  peak=max(r['peak'] for r in v),flips=sum(r['flips'] for r in v),lists_ok=len(v)))
    for k,t in [('device',table),('fit',fits),('portable',deployment)]:ag.write(out/(k+'.csv'),t)
    print('verified device, fit and portability reports')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
