"""Secondary diagnostics for CPENG-9187. No training or selection.
Supply the evidence directory with the recorded output tree. For Bplus keep
the B control fits unchanged, then add the five observer sensitivities.
"""
import sys,itertools,csv,argparse
from pathlib import Path
import numpy as np
import aggregate as ag
from aggregate import read,write,sha,grouping,D,K,ave,sd,stat,ci

def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def verify(v,point):
    assert len(v)==2001 and abs(v[0]-point)<1e-9
def arm_map(rows):return {(r['source'],r['target'],r['seed'],r['arm']):r for r in rows}
def sensitivity(root,out):
    raw=root/'retrospective_scores'
    runs,curves,_=ag.hist(raw,'B')
    m=arm_map(runs)
    supplemental=['probe','photo','ridge','pyramid','net_only']
    for s,t in itertools.permutations(D,2):
        f=root/'strong'/'scores'/f'{s}_to_{t}'
        assert read(f/'evaluated.json')['methods']==supplemental
        for k,a in itertools.product(K,supplemental):
            p=f/f'{a}_{k}.json';d=read(p)
            assert all(d[name]==v for name,v in [('seed',k),('arm',a),('role','test'),('source',s),('target',t),('branch','Bplus')])
            assert d['model']==m[s,t,k,'anchor']['model']
            r=dict(branch='Bplus',source=s,target=t,seed=k,arm=a,role='historical',
                model=d['model'],failure=None,sha=sha(p),**ag.flat(d,'hist'))
            runs.append(r)
            if 'bootstrap' in d:
                fp=p.with_suffix('.boot.npy');assert sha(fp)==d['bootstrap']['sha256']
                vals=np.load(fp,allow_pickle=False)
                verify(vals,r['r1'])
                curves[s,t,k,a]={'parent':vals}
    assert len(runs)==840
    ag.summary(runs,curves,out/'Bplus','Bplus')
def umit(root,out):
    """One independent reference prediction per target. Comparison conditional on historical cohort."""
    f=root/'reference2';d=read(f/'calibration.json')
    boot={};scores=[];comps=[]
    for t in D:
        r=read(f/f'{t}.json')
        assert r['cal']==d and r['operating']['threshold']==d['threshold']
        j=ag.flat(r,'hist')
        j.update(half_dice=r['half']['dice_macro'],half_dice_micro=r['half']['dice_micro'],half_fpr=r['half']['fpr'])
        boot[t]=np.load(f/f'{t}.boot.npy',allow_pickle=False);verify(boot[t],j['r1'])
        scores.append(dict(target=t,n=r['n'],**j))
    use=['r1','p1','ap','r05','r2','dice','cldice','bf1','dice_micro','fpr','r','p','capture5','reach5','queue_r5','queue_fp5','half_dice','half_dice_micro','half_fpr']
    scores.append(dict(target='all',n=sum(r['n'] for r in scores),**{k:ave(r[k] for r in scores) for k in use}))
    write(out/'UMiT'/'target.csv',scores)
    for b in ['A','B']:
        runs,curves,_=ag.hist(root/'retrospective_scores',b)
        for a in ('anchor','H','v6','probe','ridge','photo','st'):
            if not any(r['arm']==a for r in runs):continue
            for targets in ([t] for t in D+[None]):
                v=targets[0]
                targetset=[v] if v else D
                # Compare the mean of the four sources and three seeds against one fixed reference per target.
                steps=[]
                for t in targetset:
                    ref=boot[t]
                    q=np.mean([curves[s,t,k,a]['parent'] for s in D if s!=t for k in K],axis=0)
                    steps.append(q-ref)
                z=stat(steps,2000)
                match=[r for r in runs if r['arm']==a and r['target'] in targetset]
                key=v or 'all';reference=next(r for r in scores if r['target']==key)
                assert abs(ave(r['r1'] for r in match)-reference['r1']-z['estimate'])<1.e-9
                comps.append(dict(branch=b,first=a,second='UMiT',target=key,**z))
    write(out/'UMiT'/'conditional_r1_differences.csv',comps)
def grad(root,out,b):
    data=[]
    for s,t in itertools.permutations(D,2):
        d=read(root/'grads'/b/f'{s}_to_{t}.json')
        for e in d['records']:
            r=dict(e,branch=b,source=s,target=t)
            if r['available']:
                assert r['n']==64 and r['max_bias_error']<2e-6
                assert abs(r['bias_gap']-.08*r['contamination'])<1e-10
                assert r['bias_reversal']==int(0<r['p_mean']<r['contamination'])
                assert r['reversal']==int(r['direction']<0) if r['direction'] is not None else r['reversal'] is None
            data.append(r)
    g=out/'gradient'
    write(g/(b+'_records.csv'),data)
    records=[]
    for axes in [['arm'],['arm','target'],['arm','source','target']]:
        for key,items in grouping(data,axes).items():
            ok=[r for r in items if r['available']]
            v=dict(zip(axes,key));v.update(branch=b,fields='+'.join(axes),models=len(ok),routes=len({(r['source'],r['target']) for r in ok}))
            if ok:
                v.update(opposite_bias=sum(r['bias_reversal'] for r in ok),
                       opposite_full=sum(bool(r['reversal']) for r in ok),defined=sum(r['direction'] is not None for r in ok),
                       peak_error=max(r['max_bias_error'] for r in ok))
                for col in ['contamination','missed','p_mean','direction','bias_zero','bias_ref','bias_gap','rel_error','score_share_on_crack','unique']:
                    vals=[r[col] for r in ok]
                    v[col]=ave(vals)
                    if any(x is not None for x in vals):v['median_'+col]=float(np.median([x for x in vals if x is not None]))
            records.append(v)
    write(g/(b+'_summary.csv'),records)
def check_observer(root,out):
    stats=[];scales=[];grids=[];frows=[]
    for t in D+['cif']:
        d=read(root/'mechanism'/(t+'-scale.json'))
        assert sum(d['boot'])==10000 and len(d['by_scene'])==64
        i=d['index']
        scales.append(dict(target=t,index=i,stride=2**i,flank=2**(i+1),stability=d['rate'],max_rule=d['no_positive']/10000,
            **{f'energy.{2**(j+1)}':e for j,e in enumerate(d['mean'])},**{f'frequency.{2**(j+1)}':e/10000 for j,e in enumerate(d['boot'])}))
        for s in D:
            if s==t:continue
            d=read(root/'mechanism'/f'{s}_to_{t}.json')
            assert [r['seed'] for r in d['reports']]==[0,1,2]
            for rec in d['reports']:
                k=rec['seed']
                reg=read(root/'models'/'A'/f'{s}_to_{t}'/'observer'/f'{k}.json')
                assert rec['model']==reg['model']
                info=reg['estimate'];assert info['index']==i
                c=dict(rec['certificate']);detail=c.pop('contributions',[])
                assert info['permutation_error']<1.e-5
                assert len(rec['folds'])==4 and len(rec['width_opacity'])==16
                meta=dict(source=s,target=t,seed=k)
                for entry in rec['width_opacity']:
                    grids.append(dict(**meta,stride=2**i,nominal=entry['width']/2**i,**entry))
                for row in rec['folds']:
                    frows.append(dict(**meta,fold=row['fold'],**{key+'.'+var:x for key in ('fit','probe','ridge') for var,x in row[key].items()}))
                stats.append(dict(**meta,**c,**info['reliability'],permutation_error=info['permutation_error'],
                    index=i,seconds=reg['seconds'],**{f'contribution.{j+1}':v for j,v in enumerate(detail)},
                    **{arm+'.'+key:ave(x[arm][key] for x in rec['folds']) for key in ('mean','fraction') for arm in ('probe','ridge','fit')}))
    assert len(stats)==75
    f=out/'mechanism'
    write(f/'model.csv',stats);write(f/'scale.csv',scales);write(f/'fold.csv',frows);write(f/'design.csv',grids)
    summ=[]
    for t in D+['cif','historical','combined']:
        v=[r for r in stats if r['target']==t or t=='historical' and r['target'] in D or t=='combined']
        q=[r for r in v if not r['fallback']]
        a=dict(target=t,total=len(v),fallback=len(v)-len(q),max_identity_error=max(r['permutation_error'] for r in v))
        if q:
            a.update(max_optimality_error=max(r['certificate_error'] for r in q),with_network=sum(r['net_active'] for r in q))
            for key in ['nonzero_features','strength','net_signal_share','effect_net','effect_photo','variance_ratio','support_fraction',
                         'fit.mean','probe.mean','ridge.mean','fit.fraction','probe.fraction','ridge.fraction','seconds']:
                values=[r[key] for r in q if r[key] is not None]
                a[key]=ave(values)
                a['median.'+key]=float(np.median(values)) if values else None
        summ.append(a)
    write(f/'summary.csv',summ)


def dual(root,out):
    data=[];scores=arm_map(ag.hist(root/'retrospective_scores','A')[0])
    for s,t in itertools.permutations(D,2):
        for k in K:
            z=read(root/'dual'/f'{s}_to_{t}_{k}.json')
            assert (z['source'],z['target'],z['seed'])==(s,t,k)
            for b,v in z['result'].items():
                p=v['joint'];base=v['adaptive']
                assert p['cards']==base['cards']==v['fine']['cards']
                assert v['guaranteed_prefix_union']['cards']<=p['cards']
                for side,arm in [('adaptive','probe'),('fine','fixed_width')]:
                    for m in ['capture','reach']:
                        assert abs(scores[s,t,k,arm][m+b]-v[side][m])<1e-10
                        assert p[m]>=v[side+'_half'][m]
                for side,r in v.items():
                    data.append(dict(source=s,target=t,seed=k,budget=b,mode=side,**r))
    assert len(data)==720
    write(out/'dual'/'records.csv',data)
    summary=[]
    for axes in [['budget','mode'],['budget','mode','target']]:
        for k,q in grouping(data,axes).items():
            summary.append(dict(**dict(zip(axes,k)),runs=len(q),mean_capture=ave(r['capture'] for r in q),mean_reach=ave(r['reach'] for r in q),
                         no_reference=ave(r['zero']/r['cards'] for r in q),empty_images=ave(r['empty']/r['cards'] for r in q)))
    write(out/'dual'/'summary.csv',summary)

def negatives(root,out):
    data=[]
    fields=['rank_before','rank_after','rank_lift','top01_after','base_alert','alert_after','added_alert','removed_alert']
    for s in D[:-1]:
        for k in K:
            x=table(root/'negative_controls'/f'{s}_{k}.csv')
            assert len(x)==66*11*6
            for r in x:
                assert str(r['seed'])==str(k) and r['source']==s
                for field in fields:r[field]=float(r[field])
                assert abs(r['alert_after']-r['base_alert']-r['added_alert']+r['removed_alert'])<1e-8
                data.append(r)
    assert len(data)==52272
    cases=grouping(data,['arm','kind','dose','uid'])
    assert all(len(v)==12 for v in cases.values())
    per=[dict(zip(['arm','kind','dose','uid'],k))|{f:ave(r[f] for r in q) for f in fields} for k,q in cases.items()]
    write(out/'negative'/'by_image.csv',per)
    order=sorted({r['uid'] for r in per})
    assert len(order)==66
    # Matched descriptive intervals conditional on the 66 photographs, 12 model states per method.
    weights=np.random.default_rng(9187).multinomial(66,[1/66]*66,2000)/66
    blocked=grouping(per,['arm','kind','dose'])
    summary=[];paired=[]
    def gather(a,k,d):
        h=sorted(blocked[a,k,d],key=lambda r:r['uid'])
        assert [r['uid'] for r in h]==order
        return np.array([[r[f] for f in fields] for r in h])
    for arm,kind,dose in sorted(blocked):
        q=gather(arm,kind,dose)
        summary.append(dict(arm=arm,kind=kind,dose=dose,n_images=len(q),n_models=12,**dict(zip(fields,q.mean(0)))))
        if kind=='meander':
            for cmp in ('line','shade'):
                z=q-gather(arm,cmp,dose);bs=weights@z
                for j,f in enumerate(fields):
                    lo,hi=ci(bs[:,j]);paired.append(dict(arm=arm,dose=dose,first=kind,second=cmp,metric=f,estimate=z[:,j].mean(),lo95=lo,hi95=hi))
    write(out/'negative'/'summary.csv',summary);write(out/'negative'/'paired.csv',paired)

def masks_info(root,out,branch):
    assert branch in ['A','B']
    items=[];qual=[];props=[]
    for s,t in itertools.product(D,D+(['cif'] if branch=='A' else [])):
        if s==t:continue
        p=root/'models'/branch/f'{s}_to_{t}'
        info=read(p/'complete.json')
        init=dict(source=s,target=t,branch=branch)
        for k,a in itertools.product(K,info['arms']):
            rec=read(p/a/(str(k)+'.json'))
            r=rec['training']
            items.append(dict(**init,seed=k,arm=a,failed=bool(rec['failure']),seconds=r['seconds'],
                updates=r['updates'],loss=r.get('loss'),epoch_peak_gib=r.get('peak_gib'),anchor=rec['anchor'],model=rec['model'],bank=rec['bank']))
        for kind in ['rank','random','native_rank','native_random','probe_H']:
            f=p/(kind+'.json')
            if not f.is_file():continue
            z=read(f)
            if z.get('failure'):
                qual.append(dict(**init,kind=kind,failed=True,reason=z['failure']));continue
            diag=z.get('summary',{})
            if kind in ['rank','random']:
                assert diag['cap']==64 and diag['outside_motion_pixels']==0
                assert len(z['draws'])==diag['attempts']==64+sum(z['failed'].values())
                assert len(set(e['bg'] for e in z['draws'] if e['status']=='accepted'))==z['unique']
            qual.append(dict(**init,kind=kind,failed=False,unique=z['unique'],screened=z['screened'],
                       digest=z['digest'],eligible_share=z.get('eligible_fraction'),**{k:v for k,v in diag.items() if k not in ('digest','unique','n_candidates','eligible_fraction')}))
        if branch=='A':
            for k in K:
                reg=read(p/'observer'/f'{k}.json')
                for a,head in reg['estimate']['heads'].items():
                    props.append(dict(**init,seed=k,arm=a,degenerate=head['fallback'],scale=head['t'],sd=head['sd'],center=head['center'],**{f'w{j+1}':v for j,v in enumerate(head['w'])}))
    write(out/branch/'bank.csv',qual);write(out/branch/'optimization.csv',items)
    if props:write(out/branch/'heads.csv',props)
    summ=[]
    for scope in ('historical','cif') if branch=='A' else ['historical']:
        for label,entries in grouping([r for r in qual if (r['target']=='cif')==(scope=='cif')],['kind']).items():
            available=[r for r in entries if not r['failed']]
            summ.append(dict(branch=branch,scope=scope,bank=label[0],routes=len(entries),failed=len(entries)-len(available),
             min_unique=min((r['unique'] for r in available),default=None),max_unique=max((r['unique'] for r in available),default=None),
             mean_unique=ave(r['unique'] for r in available),attempts=sum(r.get('attempts',0) for r in available),
             accepted=sum(r.get('cap',0) for r in available),outside_motion_pixels=sum(r.get('outside_motion_pixels',0) for r in available)))
    write(out/branch/'bank_summary.csv',summ)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    jobs=dict(gradA=lambda r,o:grad(r,o,'A'),gradB=lambda r,o:grad(r,o,'B'),bplus=sensitivity,
              umit=umit,mechanism=check_observer,dual=dual,negative=negatives,
              banksA=lambda r,o:masks_info(r,o,'A'),banksB=lambda r,o:masks_info(r,o,'B'))
    p.add_argument('jobs',nargs='*');args=p.parse_args()
    for key in args.jobs or jobs:
        jobs[key](args.root,args.out);print('done',key,flush=True)
