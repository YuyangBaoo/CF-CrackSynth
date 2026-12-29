"""Rebuild the checkpoint-transfer sensitivity. No framework, model or images."""
from public_design import *
import sys,json,math,collections,numpy as np
from mix_stats import measurements,MEAS
import aggregate as ag
def recover(base,pilot_only=False):
    root=base/'xfer';tag,plan=verify(root)
    proof=read(root/'pilot.json')
    run=proof if pilot_only else read(root/'run.json')
    assert plan['utc']<=proof['utc']<=run['utc']
    assert proof['repeat']==proof['original'] and run['start']==proof['start']
    assert len(proof['ledger'])==3 and len(run['ledger'])==(3 if pilot_only else 95)
    assert all(run['ledger'][f]==h for f,h in proof['ledger'].items())
    assert run['plan']==proof['plan']==tag
    if not pilot_only:assert run['pilot']==sha(root/'pilot.json')
    for f,h in run['ledger'].items():assert sha(root/f)==h
    header=read(base/'reference2/calibration.json')
    assert header['weights']==EXPECTED and sha(base/'reference2/calibration.json')==plan['public_calibration']
    sources=[];series=[];timing=[]
    cases=[(D[0],D[1],0)] if pilot_only else [(s,t,i)for s,t in itertools.permutations(D,2)for i in range(3)]
    ranks={};source_ref={};replay={};fit_key=set();inputs={}
    for s,t,i in cases:
        folder=root/'cases'/route(s,t)
        r=read(folder/f'{i}.json')
        prior=base/'models/A'/route(s,t)/'rank.json'
        q=read(prior);record=read(folder/'bank.json')
        assert record['original']==sha(prior) and record['digest']==q['digest'] and record['accepted']==64
        assert record['plan']==r['plan']==tag and r['bank']==sha(folder/'bank.json')
        assert r['source']==s and r['target']==t and r['seed']==i and r['start']==run['start']
        assert plan['utc']<=r['begin']<=r['cutoff']<=r['end']<=run['utc']
        assert set(r['training'])==set(ARMS) and set(r['records'])==set(ALL)
        b=root/'replay'/s/f'{i}.json'
        assert sha(b)==r['replay']
        u=read(b);assert u['plan']==tag and u['start']==r['start']
        saved=read(base/'reference2'/(t+'.json'))
        assert saved['score']==r['records']['anchor']['score']
        trial=r['training']
        assert len(set(trial[a]['target_stream']for a in ARMS))==1
        assert {trial[a]['source_stream'] for a in ARMS}=={u['fit']['source_stream']}
        if s==D[0] and t==D[1] and not i:assert trial[V]['state']==proof['repeat'] and r['end']<=proof['utc']
        if (s,t) not in ranks:ranks[s,t]=dict(source=s,target=t,**record)
        for a in ALL:
            z=r['records'][a]
            if a=='anchor':
                assert z['model']==run['start']
                assert source_ref.setdefault(t,z['prediction'])==z['prediction']
            else:
                f=u['fit'] if a=='replay' else r['training'][a]
                assert f['state']==z['model']!=run['start'] and f['mode']==a and f['seed']==i
                assert np.shape(f['loss'])==(100,2) and np.isfinite(f['loss']).all()
                assert f['steps']==100 and f['optimizer_entries']>0
                k=(s,None if a=='replay'else t,i,a)
                if k not in fit_key:
                    timing.append(dict(source=s,target='shared'if a=='replay'else t,seed=i,arm=a,
                        seconds=f['seconds'],peak_bytes=f['peak_bytes'],state=f['state'],entries=f['optimizer_entries']))
                    fit_key.add(k)
            c=z['cal'];assert z['n']==saved['n'] and len(c['curve'])==17
            assert c['threshold']==min(float(v)for v,y in c['curve'].items()if y==max(c['curve'].values()))
            assert inputs.setdefault(s,c['uid_digest'])==c['uid_digest']
            if a in ['anchor','replay']:
                assert replay.setdefault((s,i if a=='replay'else 0,a),c)==c
            v=measurements(z)
            assert all(0<=b<=1 for b in v.values())
            series.append(dict(source=s,target=t,seed=i,arm=a,n=z['n'],threshold=c['threshold'],**v))
    assert len(series)==(7 if pilot_only else 420)
    assert len(fit_key)==(6 if pilot_only else 315)
    assert len(ranks)==(1 if pilot_only else 20)
    return series,list(ranks.values()),timing
def means(v):return {k:math.fsum(r[k] for r in v)/len(v) for k in MEAS}
def run(base,out):
    model,banks,training=recover(base)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('model',model),('bank',banks),('training',training)]:ag.write(out/(name+'.csv'),rows)
    for extra,name in [([],'macro'),(['source'],'source'),(['target'],'target'),(['source','target'],'direction'),(['seed'],'seed')]:
        keys=['arm']+extra
        ag.write(out/(name+'.csv'),[dict(zip(keys,k),**means(z),n=len(z))for k,z in ag.grouping(model,keys).items()])
    pairs=[]
    for k,items in ag.grouping(model,['source','target','seed']).items():
        a={d['arm']:d for d in items}
        for x,y in CONTRASTS:
            pairs.append(dict(source=k[0],target=k[1],seed=k[2],first=x,second=y,**{v:a[x][v]-a[y][v] for v in MEAS}))
    def full(items):
        dirs=[means(v)['r1']for v in ag.grouping(items,['source','target']).values()]
        seeds=[means(v)['r1']for v in ag.grouping(items,['seed']).values()]
        omit=[means([x for x in items if x['target']!=t])['r1'] for t in D]
        assert len(dirs)==20 and len(seeds)==3 and len(items)==60
        return dict(**means(items),wins=sum(v>0 for v in dirs),ties=dirs.count(0),
            order_low=min(seeds),order_high=max(seeds),omit_low=min(omit),omit_high=max(omit))
    for extra,name in [([],'contrasts'),(['target'],'contrasts_target'),(['seed'],'contrasts_seed')]:
        keys=['first','second']+extra
        f=means if extra else full
        ag.write(out/(name+'.csv'),[dict(zip(keys,k),**f(z))for k,z in ag.grouping(pairs,keys).items()])
    print('verified',len(training),'fits on',len(banks),'banks;',len(model),'scores including shared references')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    if sys.argv[1]=='pilot':
        a,b,c=recover(Path(sys.argv[2]),True)
        print([len(v) for v in [a,b,c]],'pilot checks passed')
    else:run(*map(Path,sys.argv[1:]))
