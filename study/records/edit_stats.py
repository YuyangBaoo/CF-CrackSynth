"""Factorial test of a second forward pass, an altered view and a mask.
The clean contrast compares U with a repeated labeled-as-background native image.
Mismatched treatments are adverse controls, not candidate models."""
import numpy as np
from pathlib import Path
import sys,itertools,collections,datetime
import aggregate as ag,edit_control as lk
FIELDS='r1 p1 ap r05 r2 dice cldice bf1 fpr'.split()
E,U=lk.ORIGINAL
V='v6'
def summarize(rows):
    return {k:ag.ave(x[k] for x in rows) for k in FIELDS}
def read_rows(base):
    root=base/'edit'
    plan=ag.read(root/'plan.json');sid=ag.sha(root/'plan.json')
    assert plan==lk.plan()
    pilot=ag.read(root/'pilot.json');run=ag.read(root/'run.json')
    assert pilot['plan']==run['plan']==sid and len(pilot['files'])==2 and len(run['files'])==120
    assert all(run['files'][k]==v for k,v in pilot['files'].items())
    tests=ag.read(root/'tests.json')
    assert {r['device'] for r in tests}=={'cpu','cuda'} and all(r['grid']==81 and r['masks']==10 and r['err']<1.e-11 and r['grad']<1.e-12 for r in tests)
    models=[];loss=[]
    for b,s,t,i in itertools.product(['A','B'],ag.D,ag.D,range(3)):
        if s==t:continue
        label=s+'_to_'+t;leg=base/'models'/b/label
        x=root/b/label/(str(i)+'.json')
        name=x.relative_to(root).as_posix();assert ag.sha(x)==run['files'][name]
        r=ag.read(x);spec=dict(branch=b,source=s,target=t,seed=i)
        assert all(r[k]==v for k,v in spec.items()) and r['plan']==sid
        assert r['pilot']==(name in pilot['files'])==(i==0 and s==ag.D[0] and t==ag.D[1])
        assert r['design']==ag.sha(leg/'design.json') and r['bank']==ag.read(leg/'rank.json')['digest']
        assert r['anchor']==ag.read(leg/'anchor'/(str(i)+'.json'))['model']
        assert r['start']<=r['cutoff']<=r['finished']<=run['utc']
        assert set(r['records'])==set(lk.ALL)
        for arm in lk.ALL:
            q=r['records'][arm];train=q['training']
            assert train['arm']==arm and train['seed']==i and train['cap']==64 and train['updates']==100
            assert train['lr']==.00005 and train['batch']==8 and train['bn_buffers']>0
            if arm in lk.ORIGINAL:
                old=ag.read(base/'retrospective_scores'/b/label/(arm+'_'+str(i)+'.json'))
                assert old['model']==train['sha256']
                assert all(old[k]==q[k] for k in ['score','cal','operating'])
                assert all(old['structure'][k]==v for k,v in q['structure'].items())
                assert q['n']==len(old['images'])
                items=r['checks'][arm]
                assert [z['group']for z in items]==list(range(8))
                for z in items:
                    assert z['valid']>=z['core']>0 and 0<=z['above']<=z['core']
                    assert abs(z['core']*z['per_core']/z['valid']-z['bce'])<1.e-11
                    assert abs(z['identity']-z['bce'])==z['err']<1.e-11
                    loss.append(dict(**spec,arm=arm,**z,above_rate=z['above']/z['core'],share=z['core']/z['valid']))
            else:
                assert len(train['sha256'])==64 and np.isfinite(train['loss']) and train['loss']>=0
                assert 0<train['peak_gib']<5.81
            budget=q['score']['budgets'];main=budget['0.01'];struct=q['structure']
            vals=dict(r1=main['recall'],p1=main['precision'] or 0.,r05=budget['0.005']['recall'],r2=budget['0.02']['recall'],
                    ap=q['score']['ap'],dice=struct['dice'],cldice=struct['cldice'],bf1=struct['bf1'],fpr=q['operating']['fpr'])
            assert all(np.isfinite(a) and 0<=a<=1 for a in vals.values())
            models.append(dict(**spec,arm=arm,model=train['sha256'],bank=r['bank'],threshold=q['cal']['threshold'],**vals))
    assert len(models)==600 and len(loss)==1920
    for b in ('A','B'):
        # Existing H and V6 offer endpoint comparisons for the additive path.
        for s,t,i in itertools.product(ag.D,ag.D,range(3)):
            if s==t:continue
            spec=dict(branch=b,source=s,target=t,seed=i)
            label=s+'_to_'+t
            digest=ag.read(base/'models'/b/label/'rank.json')['digest']
            for arm in ('H',V):
                q=ag.read(base/'retrospective_scores'/b/label/(arm+'_'+str(i)+'.json'))
                fit=ag.read(base/'models'/b/label/arm/(str(i)+'.json'))
                assert fit['bank']==digest and fit['model']==q['model']
                budget=q['score']['budgets']; main=budget['0.01'];struct=q['structure']
                vals=dict(r1=main['recall'],p1=main['precision'] or 0.,r05=budget['0.005']['recall'],r2=budget['0.02']['recall'],
                        ap=q['score']['ap'],dice=struct['dice'],cldice=struct['cldice'],bf1=struct['bf1'],fpr=q['operating']['fpr'])
                models.append(dict(**spec,arm=arm,model=q['model'],bank=digest,threshold=q['cal']['threshold'],**vals))
    assert len(models)==840
    return models,loss
def run(base,out):
    records,loss=read_rows(base)
    for key,name in [([],'macro'),(['source','target'],'direction'),(['target'],'target'),(['seed'],'seed')]:
        ret=[]
        keys=['branch','arm']+key
        for k,vs in ag.grouping(records,keys).items():
            ret.append(dict(zip(keys,k),n=len(vs),**summarize(vs)))
        ag.write(out/(name+'.csv'),ret)
    ratios=[]
    for key,sub in ag.grouping(loss,['branch','arm']).items():
        assert len(sub)==480
        ratios.append(dict(zip(['branch','arm','term'],key),n=len(sub),**{k:ag.ave(a[k] for a in sub)
                    for k in ['bce','identity','per_core','lift','share','above_rate','err']}))
    pairs=collections.defaultdict(list)
    for spec,vs in ag.grouping(records,['branch','source','target','seed']).items():
        b,s,t,i=spec;assert len(vs)==7 and len({r['bank']for r in vs})==1
        m={r['arm']:r for r in vs}
        for field in FIELDS:
            differences=[m[a][field]-m[c][field] for a,c in [(E,'H'),('repeat',E),(U,'repeat'),(V,U)]]
            assert abs(sum(differences)-(m[V][field]-m['H'][field]))<1.e-12
        for a,c in itertools.permutations(lk.ALL+('H',V),2):
            pairs[b,a,c].append(dict(source=s,target=t,seed=i,**{k:m[a][k]-m[c][k] for k in FIELDS}))
        pairs[b,'cell_sum','off_diagonal'].append(dict(source=s,target=t,seed=i,
              **{k:m[U][k]-m['image_only'][k]-m['label_only'][k]+m['repeat'][k] for k in FIELDS}))
    main=[];bytarget=[];bysource=[]
    for (b,a,c),vs in pairs.items():
        assert len(vs)==60
        r=dict(branch=b,first=a,second=c)
        direction=[summarize(t)['r1'] for t in ag.grouping(vs,['source','target']).values()]
        seeds=[summarize(t)['r1'] for t in ag.grouping(vs,['seed']).values()]
        assert len(direction)==20 and len(seeds)==3
        other=[summarize([v for v in vs if v['target']!=t])['r1'] for t in ag.D]
        main.append(dict(**r,wins=sum(x>0 for x in direction),ties=direction.count(0.),minimum=min(direction),
             maximum=max(direction),seed_min=min(seeds),seed_max=max(seeds),without_min=min(other),
             without_max=max(other),**summarize(vs)))
        for key,dest in [('target',bytarget),('source',bysource)]:
            for (d,),group in ag.grouping(vs,[key]).items():
                dest.append(dict(**r,**{key:d},**summarize(group)))
    for name,rows in [('model',records),('diagnostic',loss),('endpoint',ratios),('contrasts',main),
                      ('by_target',bytarget),('by_source',bysource)]:
        ag.write(out/(name+'.csv'),rows)
    print('verified historical edit controls',len(records),'model outcomes and',len(loss),'component measurements')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
