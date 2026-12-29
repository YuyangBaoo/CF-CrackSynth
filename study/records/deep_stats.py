"""NumPy-only tables for the later replication. No pooling across studies.
The five paired intervals in A (99% per comparison) are the planned replication
family. All other intervals and all conclusions for B and U-MiT are descriptive.
Reuses precisely one reference curve, never treating it as 15 fitted models."""
from pathlib import Path
import numpy as np
import itertools,sys,datetime
import aggregate as ag
from deep_lock import code,BRANCHES,T,methods
def run(root,output):
    out=root/'results';seal=root/'freeze.json'
    inv=ag.read(seal);complete=ag.read(out/'complete.json');plan=ag.read(root/'followup_plan.json')
    train=ag.read(root/'train_manifest.json');test=ag.read(root/'test_manifest.json')
    assert complete['lock']==test['lock']==ag.sha(seal)
    assert complete['manifest']==ag.sha(root/'test_manifest.json')
    assert inv['plan']==ag.sha(root/'followup_plan.json') and inv['training']==ag.sha(root/'train_manifest.json')
    assert inv['contrasts']==plan['primary_contrasts'] and inv['review']==plan['review']
    ids=ag.read(root/'test_identity.json')
    assert test['index']==ag.sha(root/'test_identity.json')
    started=ag.read(root/'input_started.json')
    assert started['lock']==ag.sha(seal)
    stamps=[train['utc'],plan['utc'],inv['started'],inv['utc'],started['start'],ids['before_labels'],test['utc'],
            ag.read(out/'started.json')['utc'],complete['utc']]
    dates=[datetime.datetime.fromisoformat(s) for s in stamps]
    assert dates==sorted(dates)
    kept=[r for r in test['records'] if not r['exclude']]
    assert len(kept)==complete['n'] and len({r['parent'] for r in kept})==complete['parents']
    assert not ({r['parent'] for r in train['records'] if not r['exclude']}&{r['parent'] for r in kept})
    assert min((r['positives'] for r in kept))>=0
    gt=[r['positives'] for r in kept]
    assert len(complete['files'])==601
    rows=[];lookup={};boot={}
    for file,sh in sorted(complete['files'].items()):
        p=out/file;assert ag.sha(p)==sh
        d=ag.read(p);b=d['branch'];a=d['arm'];s=d['source'];k=d['seed']
        token=(b,a,s,k);assert token not in lookup and d['lock']==ag.sha(seal)
        assert d['target']==T and d['role']=='test' and d['operating']['n']==len(kept)
        assert [r[1] for r in d['images']]==gt
        if b=='R':
            assert (a,s,k)==('UMiT','CSF',0) and d['model']==inv['reference']['weights']
            assert d['cal']['threshold']==inv['reference']['threshold']
        else:
            orig=inv['models'][code(b,s,a,k)]
            assert all(d[i]==orig[i] for i in ('cal','failure','model','arm','seed','source','branch'))
        row=dict(branch=b,source=s,target=T,arm=a,seed=k,model=d['model'],failure=d['failure'],sha=sh,**ag.flat(d,'hist'))
        rows.append(row);lookup[token]=row
        j=p.with_suffix('.boot.npy')
        assert ag.sha(j)==d['bootstrap']['sha256']
        v=np.load(j,allow_pickle=False)
        assert v.shape==(10001,) and abs(row['r1']-v[0])<1.e-10
        assert d['bootstrap']['seed']==9187 and d['bootstrap']['units']==complete['parents']
        boot[token]=v
    expected=set(itertools.product(BRANCHES,methods(),ag.D,ag.K))|{('R','UMiT','CSF',0)}
    assert set(lookup)==expected
    ag.write(output/'model.csv',rows)
    for tag,keys in [('macro',[]),('source',['source']),('seed',['seed'])]:
        ag.write(output/(tag+'.csv'),ag.macro(rows,['branch','arm']+keys))
    uni=[];contrasts=[];seeds=[]
    for (b,a),z in ag.grouping(rows,['branch','arm']).items():
        uni.append(dict(branch=b,arm=a,n_models=len(z),**ag.stat([boot[b,a,r['source'],r['seed']] for r in z],10000)))
    comparisons=[tuple(a) for a in plan['primary_contrasts']]
    secondary=[('H','anchor'),('v6','anchor'),('probe','H'),('probe','photo'),('v6_unlinked','H'),
        ('v6','H_edge'),('H_edge','H'),('v6','st'),('native_H','anchor'),('probe','net_only'),
        ('probe','fixed_width'),('probe','native_mean'),('probe','pyramid'),('probe','angular'),('probe','permuted')]
    for b in BRANCHES:
        for a,c in comparisons+secondary:
            pairs=list(itertools.product(ag.D,ag.K))
            curves=[boot[b,a,s,k]-boot[b,c,s,k] for s,k in pairs]
            points={m:[ag.delta(lookup[b,a,s,k][m],lookup[b,c,s,k][m]) for s,k in pairs]
                 for m in ('r1','p1','ap','r05','r2','p05','p2','dice','dice_micro','cldice','bf1','fpr','p','r','capture5','reach5','capture6','reach6')}
            sr={s:ag.ave([v for (j,q),v in zip(pairs,points['r1']) if j==s]) for s in ag.D}
            seedpoint=[ag.ave([v for (j,q),v in zip(pairs,points['r1']) if q==k]) for k in ag.K]
            for k in ag.K:
                seeds.append(dict(branch=b,first=a,second=c,seed=k,**{m:ag.ave(v[k::3]) for m,v in points.items()}))
            planned=(a,c) in comparisons and b=='A'
            st=ag.stat(curves,10000)
            assert abs(st['estimate']-ag.ave(points['r1']))<1e-10
            contrasts.append(dict(branch=b,first=a,second=c,planned_A=int(planned),
              n_sources=5,n_models=15,positive_sources=sum(v>0 for v in sr.values()),min_source=min(sr.values()),max_source=max(sr.values()),
              seed0=seedpoint[0],seed1=seedpoint[1],seed2=seedpoint[2],sd_seed=ag.sd(seedpoint),**st,
              **{m:ag.ave(v) for m,v in points.items() if m!='r1'}))
    ag.write(output/'individual_intervals.csv',uni);ag.write(output/'contrasts.csv',contrasts)
    ag.write(output/'seed_contrasts.csv',seeds);ag.write(output/'planned.csv',[r for r in contrasts if r['planned_A']])
    ag.write(output/'audit.csv',[dict(train_total=len(train['records']),train_kept=len(train['selected']),test_total=len(test['records']),
       n=complete['n'],families=complete['parents'],positives=sum(gt),positive_images=sum(v>0 for v in gt),
       prevalence=sum(gt)/(len(gt)*256**2),max_pixel_share=max(gt)/sum(gt),records=len(rows),lock=complete['lock'])])
    ag.write(output/'timeline.csv',[dict(event=e,time=t) for e,t in zip(
       ['training','plan','freeze_started','freeze','test_requested','identity_closed','masks_read','evaluation_started','complete'],stamps,strict=True)])
    print('replication records',len(rows),'names',len(kept),'planned pairs',len(comparisons))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    run(*map(Path,sys.argv[1:3]))
