"""Matched historical link analysis. Each arm uses the same two labeled views.
All finite products and estimates are empirical. The two older controls retain
their original outcome values and are never counted as additional runs."""
import numpy as np
from pathlib import Path
import sys,itertools,collections,datetime
import aggregate as ag,link_control as lk
FIELDS='r1 p1 ap r05 r2 dice cldice bf1 fpr'.split()
U,V=lk.ORIGINAL
def summarize(rows):
    return {k:ag.ave(x[k] for x in rows) for k in FIELDS}
def read_rows(base):
    root=base/'links'
    plan=ag.read(root/'plan.json');sid=ag.sha(root/'plan.json')
    assert plan==lk.plan()
    pilot=ag.read(root/'pilot.json');run=ag.read(root/'run.json')
    assert pilot['plan']==run['plan']==sid and len(pilot['files'])==2 and len(run['files'])==120
    assert all(run['files'][k]==v for k,v in pilot['files'].items())
    tests=ag.read(root/'tests.json')
    assert {r['device'] for r in tests}=={'cpu','cuda'} and all(r['n']==32 and r['error']<1.e-12 for r in tests)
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
                assert len(r['checks'][arm])==16
                for term in ['outside','lift']:
                    v=[v for v in r['checks'][arm] if v['term']==term]
                    assert sorted(z['group'] for z in v)==list(range(8))
                    assert all(z['n']>=0 for z in v)
                    for z in v:
                        loss.append(dict(**spec,arm=arm,**z,alignment=z['within']-z['paired'],
                                   context=z['product']-z['within'],total=z['product']-z['paired']))
            budget=q['score']['budgets'];main=budget['0.01'];struct=q['structure']
            vals=dict(r1=main['recall'],p1=main['precision'] or 0.,r05=budget['0.005']['recall'],r2=budget['0.02']['recall'],
                    ap=q['score']['ap'],dice=struct['dice'],cldice=struct['cldice'],bf1=struct['bf1'],fpr=q['operating']['fpr'])
            assert all(np.isfinite(a) and 0<=a<=1 for a in vals.values())
            models.append(dict(**spec,arm=arm,model=train['sha256'],bank=r['bank'],threshold=q['cal']['threshold'],**vals))
    assert len(models)==960 and len(loss)==3840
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
    for key,sub in ag.grouping(loss,['branch','arm','term']).items():
        assert len(sub)==480
        ratios.append(dict(zip(['branch','arm','term'],key),n=len(sub),**{k:ag.ave(a[k] for a in sub)
                    for k in ['paired','within','product','context','alignment','total']}))
    pairs=collections.defaultdict(list)
    for spec,vs in ag.grouping(records,['branch','source','target','seed']).items():
        b,s,t,i=spec;assert len(vs)==8
        m={r['arm']:r for r in vs}
        for a,c in itertools.permutations(lk.ALL,2):
            pairs[b,a,c].append(dict(source=s,target=t,seed=i,**{k:m[a][k]-m[c][k] for k in FIELDS}))
        pairs[b,'two_term','additive'].append(dict(source=s,target=t,seed=i,
              **{k:m[V][k]-m['outside'][k]-m['lift'][k]+m[U][k] for k in FIELDS}))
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
    print('verified historical correspondence controls',len(records),'model outcomes and',len(loss),'component measurements')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
