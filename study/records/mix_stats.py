"""Regenerate the matched replacement experiment using only compact records."""
from mix_design import *
import aggregate as ag
from collections import defaultdict
MEAS='r1 p1 ap r05 r2 fpr dice cldice bf1'.split()
def measurements(q):
    b=q['score']['budgets'];r=q['structure']
    return dict(r1=b['0.01']['recall'],p1=b['0.01']['precision'] or 0.,ap=q['score']['ap'],
          r05=b['0.005']['recall'],r2=b['0.02']['recall'],fpr=q['operating']['fpr'],
          dice=r['dice'],cldice=r['cldice'],bf1=r['bf1'])
def verify(s,p):
    assert s['model']==p['model'] and s['cal']==p['cal']
    assert s['operating']==p['operating'] and s['score']==p['score']
    assert measurements(s)==measurements(p)
def sources(base):
    w=base/'mix'
    tag,planfile=validate(w)
    pilot,full=[read(w/(f+'.json')) for f in ['pilot','run']]
    assert len(pilot['cases'])==2 and len(full['cases'])==180
    same=set(pilot['cases'])&set(full['cases'])
    assert len(same)==1 and all(pilot['cases'][k]==full['cases'][k] for k in same)
    assert planfile['utc']<=pilot['utc']<=full['utc']
    for obj in (pilot,full):
        assert obj['plan']==tag
        for paths in [obj['cases'],obj['ledger']]:
            for rel,h in paths.items():assert sha(w/rel)==h
    assert read(w/'pairs.json')['plan']==tag
    cases=defaultdict(dict);rows=[]
    for s,i in itertools.product(D,range(3)):
        f=w/'real_meta'/s/(str(i)+'.json')
        a=read(f);m=read(w/'source'/s/(str(i)+'.json'))
        assert a['source']==s and a['seed']==i
        assert m['plan']==tag and m['control']==sha(f) and m['pool']==sha(w/'pairs.json')
        assert m['source']==s and m['real']==a['fit_digest']
        assert m['schedule']==design(a['N'],i)
        assert planfile['utc']<=m['begin']<=m['end']<=full['utc']
        b=m['training']
        assert a['steps']==b['steps']==m['schedule']['steps']
        assert a['epochs']==b['epochs']==len(a['loss'])==len(b['loss'])==120
        assert a['batch']==b['batch']==16 and a['lr']==b['lr']==.001
        assert a['sha256']!=b['sha256']
        if s==D[0] and not i:
            r=read(w/'control.json')
            assert r['plan']==tag and all(r['training'][k]==a[k] for k in ['steps','loss','sha256'])
        for arm,meta in [('A',a),('M',b)]:cases[s,arm][i]=meta['sha256']
        rows.append(dict(source=s,**m['schedule'],a=a['sha256'],m=b['sha256'],seconds=b['seconds'],file=m['checkpoint']))
    return tag,full,cases,rows
def recover(base):
    w=base/'mix'
    tag,full,weights,training=sources(base)
    model=[];banks=[];controls=[]
    for s,t in itertools.permutations(D,2):
        route=s+'_to_'+t
        old=base/'retrospective_scores'/'A'/route
        init=base/'models'/'A'/route
        lock=read(init/'design.json')
        assert lock['selection']['rho']==1 and lock['selection']['cap']==64 and not lock['replay_csf']
        for side in ('A','M'):
            folder=w/'adapt'/route/side
            ref=folder/'bank.json';reg=read(ref);log=reg['rank']
            assert reg['plan']==tag and reg['teacher']==weights[s,side][0] and reg['ranker']==weights[s,side][1]
            assert all(reg[k]==lock[k] for k in ['source_ids','target_ids'])
            if side=='A':assert log==read(init/'rank.json')
            fail=log.get('failure')
            r=[]
            if fail is None:
                assert log['summary']['outside_motion_pixels']==0
                seq=read(folder/'screen.json')['rank']
                if side=='A':assert seq==read(old/'screening.json')['rank']
                r=[v for v in seq if v['unique']]
                assert len(seq)==64 and len(r)==log['unique']
            banks.append(dict(source=s,target=t,bank=side,failure=fail,unique=len(r),
                **{k:sum(q[k] for q in r) for k in ['Y','V','YV','YC','C']}))
            for kind,i in itertools.product([k for k in COMBOS if k[1]==side],range(3)):
                case=folder/(kind+'_'+str(i)+'.json')
                refcase=(kind=='AA')
                if not refcase or (s==D[0] and t==D[1] and not i):
                    rec=read(case)
                    assert rec['plan']==tag and rec['bank']==sha(ref) and rec['comb']==kind
                    assert (s,t,i)==(rec['source'],rec['target'],rec['seed'])
                    assert rec['anchor']==weights[s,kind[0]][i] and rec['failure']==fail
                    assert rec['start']<=rec['cutoff']<=rec['finished']<=full['utc']
                    if not refcase:assert full['cases'][case.relative_to(w).as_posix()]==sha(case)
                for a in ['anchor']+ARMS:
                    if refcase:
                        q=read(old/(a+'_'+str(i)+'.json'))
                        if s==D[0] and t==D[1] and not i:
                            verify(q,rec['records'][a])
                            if a!='anchor':assert rec['records'][a]['training']['loss']==read(init/a/(str(i)+'.json'))['training']['loss']
                    else:
                        q=rec['records'][a]
                        if a!='anchor':
                            m=q['training']
                            assert m['sha256']==q['model'] and m['arm']==a
                            assert m['updates']==(0 if fail else 100)
                            if not fail:assert m['seed']==i and m['cap']==64 and m['batch']==8 and m['lr']==.00005
                    if a=='anchor':
                        assert q['model']==weights[s,kind[0]][i]
                        if kind=='AM':verify(read(old/('anchor_'+str(i)+'.json')),q)
                        if kind=='MM':verify(read(folder.parent/'A'/('MA_'+str(i)+'.json'))['records']['anchor'],q)
                    v=measurements(q)
                    assert all(np.isfinite(r) and 0<=r<=1 for r in v.values())
                    model.append(dict(source=s,target=t,seed=i,comb=kind,arm=a,model=q['model'],
                           fallback=int(bool(fail) and a!='anchor'),threshold=q['cal']['threshold'],**v))
    assert len(model)==1440 and len(banks)==40
    return training,model,banks
def means(rows):return {k:ag.ave(x[k] for x in rows) for k in MEAS}
def mean_record(z):
    assert len(z)==60
    dirs=[means(v)['r1'] for v in ag.grouping(z,['source','target']).values()]
    seeds=[means(v)['r1'] for v in ag.grouping(z,['seed']).values()]
    omit=[means([r for r in z if r['target']!=t])['r1'] for t in D]
    assert len(dirs)==20 and len(seeds)==3 and len(omit)==5
    return dict(**means(z),wins=sum(v>0 for v in dirs),ties=dirs.count(0),seed_low=min(seeds),seed_high=max(seeds),
                omit_low=min(omit),omit_high=max(omit),direction_min=min(dirs),direction_max=max(dirs))


def run(base,out):
    training,model,banks=recover(base)
    for key,val in [('sources',training),('bank',banks),('model',model)]:ag.write(out/(key+'.csv'),val)
    for extra,name in [([],'macro'),(['source'],'source'),(['target'],'target'),(['source','target'],'direction'),(['seed'],'seed')]:
        keys=['comb','arm']+extra
        ag.write(out/(name+'.csv'),[dict(zip(keys,k),**means(z),n=len(z),fallback=sum(x['fallback'] for x in z)) for k,z in ag.grouping(model,keys).items()])
    compar=[];effects=[]
    for (s,t,i),group in ag.grouping(model,['source','target','seed']).items():
        assert len(group)==24
        z={(r['comb'],r['arm']):r for r in group}
        info=dict(source=s,target=t,seed=i)
        for a,c in PAIRS+[('anchor','zero')]:
            differences={}
            for comb in COMBOS:
                d={p:z[comb,a][p]-(z[comb,c][p] if c!='zero' else 0.) for p in MEAS}
                differences[comb]=d
                compar.append(dict(**info,comb=comb,first=a,second=c,**d))
            for fac,signs in [('student_A_bank',[1,0,0]),('bank_A_student',[0,1,0]),('student_M_bank',[0,-1,1]),
                              ('bank_M_student',[-1,0,1]),('joint',[0,0,1]),('interaction',[-1,-1,1])]:
                weights=[-sum(signs)]+signs
                d={p:math.fsum(w*differences[k][p] for k,w in zip(COMBOS,weights)) for p in MEAS}
                if c=='zero' and (fac.startswith('bank_') or fac=='interaction'):assert all(x==0 for x in d.values())
                effects.append(dict(**info,factor=fac,first=a,second=c,**d))
    for keys,sub,name in [(['comb'],compar,'contrasts'),(['factor'],effects,'differences')]:
        keys=keys+['first','second']
        ag.write(out/(name+'.csv'),[dict(zip(keys,k),**mean_record(v)) for k,v in ag.grouping(sub,keys).items()])
        for by in ['seed','target']:
            ag.write(out/(name+'_'+by+'.csv'),[dict(zip(keys+[by],k),**means(v)) for k,v in ag.grouping(sub,keys+[by]).items()])
    audit=[]
    for (b,),v in ag.grouping(banks,['bank']).items():
        assert len(v)==20
        a={k:sum(t[k] for t in v) for k in ['Y','V','YV','YC','C','unique']}
        audit.append(dict(bank=b,**a,failed=sum(t['failure'] is not None for t in v),
            missed=a['YV']/a['Y'] if a['Y'] else None,impurity=a['YV']/a['V'] if a['V'] else None))
    ag.write(out/'teacher.csv',audit)
    print('verified',len(training),'matched streams',len(banks),'banks',len(model),'scores including repeated controls')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    run(*map(Path,sys.argv[1:]))
