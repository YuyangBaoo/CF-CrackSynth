"""Generate per-batch ledgers, pooled ratios, and paired batch uncertainty.
Only cell scores and reference counts are needed, never thresholds, images or weights."""
from field_plan import *
from field_choices import choose,outcomes
import aggregate as ag
import collections
RATIOS=dict(reach=('images','npos'),hit=('hits','slots'),capture=('captured','mass'),reach10=('images10','npos'),
        reach_class2=('images2','pos2'),reach_class3=('images3','pos3'),on_blank=('blank','slots'),
        void_share=('void','slots'),area_fraction=('budget_area','area'),coverage=('represented','n'),
        card_bound=('card_bound','slots'),image_bound=('image_bound','n'),
        card_regret=('loss_cards','slots'),image_regret=('loss_imgs','n'),
        random_reach=('random_images','npos'),random_hit=('random_hits','slots'))
def inspect(base):
    f=base/'field'
    plan=check(base)
    orig=sl.validate(base/'freeze.json')
    access,received,identity,ready,start,complete=[rd(f/(n+'.json')) for n in
        ['access','received','identity','ready','start_scores','complete']]
    sid=sha(f/'plan.json')
    assert all(x['plan']==sid for x in [access,received,identity,ready,complete])
    assert received['files']=={Path(r['path']).name:r['sha256'] for r in partition()}
    assert ready['identity']==sha(f/'identity.json') and complete['start']==sha(f/'start_scores.json')
    stamps=[x['utc'] for x in [plan,access,received,identity,ready,start,complete]]
    assert stamps==sorted(stamps)
    assert start['ready']==complete['ready']==sha(f/'ready.json') and len(complete['files'])==90
    rows=identity['rows'];parts=[];entries=[];pos=0
    assert len(rows)==ready['n'] and [k for k,x in enumerate(rows) if not x['exclude']]==ready['keep']
    for r,sh in zip(ready['shards'],partition(),strict=True):
        a=r['rank'];assert a==sh['rank']
        path=f/'cache'/('%02d.json'%a);assert sha(path)==r['cache']
        note=rd(path)
        assert note['plan']==sid and note['rank']==a and note['identity']==sha(f/'identity.json')
        for x in note['entries']:
            md=rows[x['index']]
            assert x['uid']==md['uid'] and x['exclude']==md['exclude'] and md['rank']==a
            if not x['exclude']:
                assert x['index']==ready['keep'][pos]
                entries.append(x);pos+=1
        if r['n']:
            assert len(entries)==r['n']
            for x in entries:
                assert len(x['counts']['union'])==256 and sum(x['counts']['total'])==x['height']*x['width']
            counts={k:np.asarray([x['counts'][k] for x in entries]) for k in ('union','class2','class3','total','valid')}
            parts.append((a,slice(pos-len(entries),pos),counts))
            entries=[]
    assert pos==len(ready['keep']) and len(parts)>=2
    for name,d in complete['files'].items():assert sha(f/'scores'/name)==d
    return orig,complete,ready,rows,parts,stamps
def collapse(rows):
    d={k:sum(r[k] for r in rows) for k in set(itertools.chain.from_iterable(RATIOS.values()))}
    return {k:d[a]/d[b] if d[b] else None for k,(a,b) in RATIOS.items()}
def estimate(x):
    a=x[1:];v=a[np.isfinite(a)]
    assert len(a)==NREP
    q=np.quantile(v,[.025,.975,.00625,.99375]) if len(v) else [None]*4
    return dict(estimate=float(x[0]) if np.isfinite(x[0]) else None,usable=len(v),draws=NREP,
                lo95=q[0],hi95=q[1],lo9875=q[2],hi9875=q[3])
def curves(records,seq):
    axes=['q','method','rank']
    d=ag.grouping(records,axes);n=len(seq)
    assert len(d)==n*len(NAMES)*2 and all(len(g)==15 for g in d.values())
    weights=np.random.default_rng(9187).multinomial(n,np.full(n,1./n),size=NREP)
    w=np.vstack([np.ones((1,n)),weights])
    results={};macro=[];tables=[];diff=[];family=[]
    for q,m in itertools.product(BUDGET,NAMES):
        p={};flat=dict(q=q,method=m)
        parts=[d[(q,m,g)] for g in seq]
        for k,(a,b) in RATIOS.items():
            assert all(len(set(t[b] for t in v))==1 for v in parts)
            num=w@np.array([np.mean([t[a] for t in v]) for v in parts])
            den=w@np.array([v[0][b] for v in parts])
            p[k]=np.divide(num,den,out=np.full(NREP+1,np.nan),where=den>0)
            rr=estimate(p[k])
            tables.append(dict(q=q,method=m,metric=k,**rr));flat[k]=rr['estimate']
            check_val=[collapse([v[i] for v in parts])[k] for i in range(15)]
            if flat[k] is not None:assert abs(flat[k]-np.mean(check_val))<1e-11
            else:assert all(a is None for a in check_val)
        flat.update(preserved_both=sum(t['full_both'] for v in parts for t in v),allocations=n*15)
        macro.append(flat);results[q,m]=p
    for q,c in itertools.product(BUDGET,NAMES):
        if c=='footprint':continue
        for k in RATIOS:
            row=dict(q=q,first='footprint',second=c,metric=k,**estimate(results[q,'footprint'][k]-results[q,c][k]))
            diff.append(row)
            if q==5 and k=='reach' and c in CON:
                decision=bool(row['usable']==NREP and row['lo9875']>0)
                family.append(dict(**row,positive=int(decision)))
    assert len(family)==len(CON)==4
    return macro,tables,diff,family
def run(base,out):
    orig,complete,ready,identity,parts,stamps=inspect(base)
    f=base/'field';full=[];models=[];shards=[]
    for s,i in itertools.product(sl.D,range(3)):
        scores={}
        for m in MODES:
            k=s+'_'+str(i)+'_'+m+'.npz';model=orig['models'][f'A/{s}_to_cif/{m}/{i}']
            assert k in complete['files']
            with np.load(f/'scores'/k,allow_pickle=False) as z:
                assert z['session'].item()==complete['ready'] and z['model'].item()==model['model']
                assert z['record'].item()==model['record_hash'] and z['sequence'].tolist()==ready['keep']
                scores[m]=z['scores']
        for rank,ix,y in parts:
            p={m:v[ix] for m,v in scores.items()}
            for q in BUDGET:
                order,cert=choose(p,q)
                for rec in outcomes(order,cert,y,q):
                    full.append(dict(source=s,seed=i,rank=rank,**rec))
            if s==sl.D[0] and i==0:
                z=[r for r in identity if not r['exclude'] and r['rank']==rank]
                assert len(z)==ix.stop-ix.start
                shards.append(dict(rank=rank,n=len(z),n_positive=int((y['union'].sum(1)>0).sum()),
                    positives=int(y['union'].sum()),pixels=int(y['total'].sum()),valid=int(y['valid'].sum()),
                    images2=int((y['class2'].sum(1)>0).sum()),images3=int((y['class3'].sum(1)>0).sum()),
                    shared_site=sum(x['site_overlap'] for x in z),unknown_site=sum(not x['site_group'] for x in z),
                    shared_structure=sum(x['structure_overlap'] for x in z),unknown_structure=sum(not x['structure_group'] for x in z)))
        print('scored',s,i,len(full),flush=True)
    for key,block in ag.grouping(full,['source','seed','q','method']).items():
        models.append(dict(zip(['source','seed','q','method'],key),**collapse(block)))
    per_source=[]
    for key,block in ag.grouping(models,['source','q','method']).items():
        per_source.append(dict(zip(['source','q','method'],key),**{k:ag.ave(x[k] for x in block) for k in RATIOS}))
    macro,intervals,diff,dec=curves(full,[r['rank'] for r in shards])
    count=collections.Counter(x for y in identity for x in y['exclude'])
    totals={k:sum(v[k] for v in shards) for k in shards[0] if k!='rank'}
    totals.update(assessed=len(identity),excluded=len(identity)-totals['n'],used_shards=len(shards),**count,
             unique_sites=len(set(r['site_group'] for r in identity if not r['exclude'] and r['site_group'])),
             positive=sum(x['positive'] for x in dec),all_positive=int(all(x['positive'] for x in dec)))
    for tab,arr in [('batch',full),('model',models),('source',per_source),('shards',shards),('macro',macro),('intervals',intervals),
             ('differences',diff),('decision',dec),('audit',[totals]),('times',[dict(zip(
              ['plan','access','received','identity','cache','start','complete'],stamps))])]:ag.write(out/(tab+'.csv'),arr)
    print('verified',len(full),'allocations',len(shards),'shards')
def test():
    seq=[21,22,23,24];records=[]
    for q,m,r,i in itertools.product(BUDGET,NAMES,seq,range(15)):
        v={k:1 for k in itertools.chain.from_iterable(RATIOS.values())}
        v.update(q=q,method=m,rank=r,images=(i+r)%5+int(m=='footprint'),npos=r,full_both=1)
        records.append(v)
    macro,tables,diffs,dec=curves(records,seq)
    assert all(abs(r['estimate']-4/sum(seq))<1e-13 and r['positive'] for r in dec)
    print('batch pooling, family and 10000 paired draws checked')
if __name__=='__main__':
    if not __debug__:raise ValueError('assertions required')
    if sys.argv[1]=='test':test()
    else:run(*map(Path,sys.argv[1:]))
