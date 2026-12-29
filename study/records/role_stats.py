"""Reconstruct 120 disjoint role assignments. All comparisons are retrospective;
the six permutations reuse the same three weights and the same evaluation examples."""
from pathlib import Path
import itertools,sys,collections
import numpy as np
import aggregate as ag
from role_fit import ARMS,ROLES
CON=[('v6','H'),('v6','v6_unlinked'),('v6','st'),('v6_unlinked','H_edge'),('H_edge','H')]
MEAS=['r1','p1','ap','dice','fpr']
def verify(work,mode):
    verify=ag.read(work/(mode+'_verified.json'));sf=work/(mode+'_sealed.json')
    fit=ag.read(sf)
    assert verify['seal']==ag.sha(sf)
    assert verify['fit_code']==ag.sha(Path(__file__).with_name('role_fit.py'))==fit['settings']['fit_code']
    assert verify['score_code']==ag.sha(Path(__file__).with_name('role_score.py'))
    assert verify['arms']==fit['settings']['arms']==ARMS
    assert fit['settings']['roles']==ROLES
    assert len(fit['files'])==len(verify['files'])==(5 if mode=='pilot' else 500)
    for k,h in fit['files'].items():assert ag.sha(work/k)==h
    for k,h in verify['files'].items():assert ag.sha(work/k)==h
    return verify
def run(base,out):
    w=base/'roles'
    for mode in ('pilot','fit'):verify(w,mode)
    records=[];banks=[];bycase=[];pairs=[]
    for s,t in itertools.permutations(ag.D,2):
        label=s+'_to_'+t;source=base/'models'/'A'/label
        before=base/'retrospective_scores/A'/label
        cut=ag.read(source/'design.json')['selection'];assert cut['cap']==64 and cut['rho']==1
        h={i:ag.read(source/'anchor'/(str(i)+'.json'))['model'] for i in range(3)}
        for role in ROLES:
            j,l,i=map(int,role)
            default=role=='012'
            use=source if default else w/'fit'/label/role
            path=before if default else w/'fit_scores'/label/role
            bank=ag.read(use/'rank.json')
            err=bank.get('failure');vals={}
            spec=dict(source=s,target=t,role=role,teacher=j,ranker=l,update=i)
            if err:
                a=[];Y=V=YV=0
            else:
                entries=ag.read(path/'screening.json')['rank']
                a=[r for r in entries if r['unique']]
                assert len(a)==len(set(r['uid'] for r in entries))==bank['unique']
                Y,V,YV=[sum(r[k] for r in a) for k in ['Y','V','YV']]
                assert bank['summary']['outside_motion_pixels']==0
            banks.append(dict(**spec,digest=bank['digest'],failure=err,n=len(a),Y=Y,V=V,YV=YV))
            for arm in ARMS:
                meta=ag.read(use/arm/(str(i)+'.json')) if default else ag.read(use/(arm+'.json'))
                rep=ag.read(path/((arm+'_'+str(i) if default else arm)+'.json'))
                assert meta['model']==rep['model'] and rep['failure']==meta['failure']==err
                assert meta['bank']==bank['digest'] and meta['arm']==rep['arm']==arm
                if default:
                    assert meta['anchor']==h[i] and meta['regime']['teacher']==h[j] and meta['regime']['ranker']==h[l]
                else:
                    assert meta['teacher']==h[j] and meta['ranker']==h[l] and meta['student']==h[i] and meta['role']==role
                    assert rep['fit']==ag.sha(use/(arm+'.json'))
                assert meta['training']['updates']==(0 if err else 100)
                op=rep['operating'];r=rep['score']['budgets']['0.01']
                v=dict(r1=r['recall'],p1=r['precision'] or 0.,ap=rep['score']['ap'],dice=op['dice_macro'],fpr=op['fpr'])
                records.append(dict(**spec,arm=arm,model=rep['model'],failure=err,threshold=rep['cal']['threshold'],**v))
                vals[arm]=v
                if default and s==ag.D[0] and t==ag.D[1]:
                    check=ag.read(w/'pilot_scores'/label/'012'/(arm+'.json'))
                    assert all(check[k]==rep[k] for k in ['model','cal','score','operating','failure'])
            for a,c in CON:
                pairs.append(dict(**spec,first=a,second=c,**{k:vals[a][k]-vals[c][k] for k in MEAS}))
    assert len(records)==600 and len(banks)==120
    summary=[];effects=[];audit=[]
    for name in ROLES+['all']:
        selection=lambda rows:[v for v in rows if v['role']==name or name=='all']
        for (arm,),sub in ag.grouping(selection(records),['arm']).items():
            summary.append(dict(role=name,arm=arm,n=len(sub),**{k:ag.ave(r[k] for r in sub) for k in MEAS}))
        for (a,c),sub in ag.grouping(selection(pairs),['first','second']).items():
            effects.append(dict(role=name,first=a,second=c,n=len(sub),wins=sum(r['r1']>0 for r in sub),
                  **{k:ag.ave(r[k] for r in sub) for k in MEAS}))
        sub=selection(banks)
        Y,V,YV=[sum(r[k] for r in sub) for k in ['Y','V','YV']]
        audit.append(dict(role=name,failed=sum(r['failure'] is not None for r in sub),n=len(sub),Y=Y,V=V,YV=YV,missed=YV/Y,contamination=YV/V))
    for key,block in ag.grouping(pairs,['source','target','first','second']).items():
        assert len(block)==6
        q=[v['r1'] for v in block]
        # At the same initial update state, change which other model screens or ranks.
        spans={i:np.ptp([r['r1'] for r in block if r['update']==i]) for i in range(3)}
        bycase.append(dict(zip(['source','target','first','second'],key),mean=ag.ave(q),lo=min(q),hi=max(q),
                   wins=sum(v>0 for v in q),max_swap=max(spans.values()),mean_swap=ag.ave(spans.values())))
    agreement=[]
    for (a,c),z in ag.grouping(bycase,['first','second']).items():
        assert len(z)==20
        agreement.append(dict(first=a,second=c,wins=sum(v['mean']>0 for v in z),all_wins=sum(v['lo']>0 for v in z),
               all_losses=sum(v['hi']<0 for v in z),mean_swap=ag.ave(v['mean_swap'] for v in z),
               max_swap=max(v['max_swap'] for v in z)))
    for key,r in [('model',records),('bank',banks),('pairs',pairs),('macro',summary),('contrasts',effects),
                     ('teacher',audit),('stability',bycase),('agreement',agreement)]:
        ag.write(out/(key+'.csv'),r)
    print('all roles checked',len(records))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
