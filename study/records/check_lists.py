"""Independent arithmetic path for all the additional CiF review decisions.
Only NumPy is required for full verification. No field images or models are used.
The self-test compares constructed examples to the study implementation. The
full verification never imports the study code or reads fitted thresholds.
"""
from pathlib import Path
import math,statistics,sys,hashlib,json,csv,collections,itertools,functools,struct
import numpy as np
BASE=Path(__file__).resolve().parent
NAMES=('anchor','H','v6_unlinked','v6','st','probe')
PRIMARY=('anchor','probe','split','spread_split')
FORMULA={
    'hit':('hits','slots'),'reach':('images','npos'),'capture':('captured','mass'),'reach10':('images10','npos'),
    'reach_class2':('images2','pos2'),'reach_class3':('images3','pos3'),'on_blank':('blank','slots'),
    'void_share':('void','slots'),'area_fraction':('budget_area','area'),'coverage':('represented','n'),
    'card_bound':('card_bound','slots'),'image_bound':('image_bound','n'),
    'card_regret':('loss_cards','slots'),'image_regret':('loss_imgs','n'),
    'random_reach':('random_images','npos'),'random_hit':('random_hits','slots')}
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def load(f):
    with f.open(encoding='utf-8-sig',newline='') as z:return list(csv.DictReader(z))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def eq(a,b):
    if a=='' or a is None or (isinstance(a,float) and not math.isfinite(a)):
        assert b=='' or b is None or not math.isfinite(float(b)),(a,b)
    elif isinstance(a,(str,bytes)):assert a==b,(a,b)
    else:assert math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=5e-12),(a,b)
def bins(items):
    g={}
    for x in items:g.setdefault(x>>8,[]).append(x)
    return g
def spread(order,common,n):
    # Give each item its priority tuple before sorting. This replaces a dynamic heap.
    counts=collections.Counter(x>>8 for x in common)
    priorities=[]
    for i,x in enumerate(order):
        priorities.append((counts[x>>8],i,x))
        counts[x>>8]+=1
    return [x for _,_,x in sorted(priorities)[:n]]
def remove(seq,inter,k,protect):
    ranked={x:i for i,x in enumerate(seq,start=1)}
    grouped=bins(x for x in seq if x not in inter)
    initial=set(bins(inter))
    key=lambda v:(-len(v),-sum(map(ranked.get,v)),v[0]>>8)
    if not protect:
        eligible=[]
        for v in sorted(grouped.values(),key=key):
            if len(eligible)>=k:break
            eligible+=v
        return set(sorted(eligible,key=ranked.get,reverse=True)[:k])
    # Reserve the best item on each still-unrepresented photo. If capacity
    # is insufficient, release the largest such groups, breaking ties by rank.
    reserve=[v for g,v in grouped.items() if g not in initial]
    needed=max(0,k+len(reserve)+len(inter)-len(seq))
    skip={v[0] for v in sorted(reserve,key=lambda v:(-len(v),-ranked[v[0]]))[needed:]}
    fixed=inter|skip
    allowed=bins(x for x in seq if x not in fixed)
    drop=[x for v in sorted(allowed.values(),key=key) for x in reversed(v)]
    return set(drop[:k])
def resolve(a,p,protect):
    C=set(a)&set(p);d=len(a)-len(C);pairs=[]
    loss=lambda side,omit:len(set(bins(side))-set(bins(set(side)-omit)))
    for n in {d//2,d-d//2}:
        x=remove(a,C,n,protect);y=remove(p,C,d-n,protect)
        assert len(x)==n and len(y)==d-n
        uncovered=loss(a,x),loss(p,y);touched=len(bins(x)),len(bins(y))
        ranks=sum(i for z,om in [(a,x),(p,y)] for i,j in enumerate(z,1) if j in om)
        key=((max(uncovered),sum(uncovered)) if protect else ())+ (max(touched),sum(touched),-ranks,n)
        pairs.append((key,(set(a)|set(p))-(x|y)))
    return min(pairs,key=lambda t:t[0])[1]
def select(scores,q):
    n=len(scores['anchor']);k=n*q
    res={}
    for tag in NAMES:
        v=scores[tag]
        assert v.shape==(n,256) and np.isfinite(v).all()
        res[tag]=np.lexsort((np.arange(v.size),-v.ravel()))[:k].tolist()
        res['per_'+tag]=[i*256+j for i,row in enumerate(v.tolist()) for j in sorted(range(256),key=row.__getitem__,reverse=True)[:q]]
    a=res['anchor'];p=res['probe'];A=set(a);P=set(p);C=A&P
    ai={v:i for i,v in enumerate(a)};pi={v:i for i,v in enumerate(p)}
    def order(i):return *sorted([ai.get(i,k),pi.get(i,k)]),i
    merged=sorted(A|P,key=order)
    res['merge']=merged[:k]
    res['spread_union']=spread(merged,[],k)
    l=[v for v in a if v not in C];r=[v for v in p if v not in C]
    nr=len(r)//2;nl=len(l)-nr
    res['split']=C|set(l[:nl]+r[:nr])
    res['spread_split']=C|set(spread(l,C,nl)+spread(r,C,nr))
    res['protected']=resolve(a,p,False)
    res['footprint']=resolve(a,p,True)
    return {s:sorted(v) for s,v in res.items()}
def measure(selections,counts,q):
    y=np.asarray(counts['union'],dtype='int64')
    n=len(y)
    y2=np.asarray(counts['class2'],dtype='int64')
    y3=np.asarray(counts['class3'],dtype='int64')
    valid=np.asarray(counts['valid'],dtype='int64')
    size=np.asarray(counts['total'],dtype='int64')
    assert y.shape==y2.shape==y3.shape==valid.shape==size.shape==(n,256)
    assert ((y>=y2)&(y>=y3)&(y<=valid)&(valid<=size)&(size>0)).all()
    by=y.sum(axis=1);z=by>0
    base=[set(selections[v])for v in ('anchor','probe')]
    rand=[1-math.comb(256-p,q)/math.comb(256,q) for p in np.count_nonzero(y,axis=1).tolist()]
    together=dict(n=n,npos=int(z.sum()),slots=q*n,mass=y.sum(),mass2=y2.sum(),mass3=y3.sum(),area=size.sum(),
         pos2=np.count_nonzero(y2.sum(1)),pos3=np.count_nonzero(y3.sum(1)),
         random_images=math.fsum(rand),random_hits=q*np.count_nonzero(y)/256,
         d=n*q-len(base[0]&base[1]))
    records={}
    for tag,v in selections.items():
        s=set(v)
        assert len(s)==len(v)==q*n
        mask=np.zeros_like(y,bool);mask.flat[v]=True
        hits=(mask*y).sum(1)
        missing=[len(bins(b))-len(bins(b&s))for b in base]
        cost=max(len(bins(b-s))for b in base)
        observations=dict(captured=hits.sum(),images=np.count_nonzero(hits),hits=np.count_nonzero(mask*y),
            images10=np.count_nonzero((hits*10>=by)&z),images2=np.count_nonzero((mask*y2).sum(1)),
            images3=np.count_nonzero((mask*y3).sum(1)),budget_area=size[mask].sum(),
            blank=mask[~z].sum(),void=np.count_nonzero(valid[mask]==0),
            lost_a=missing[0],lost_p=missing[1],full_both=int(sum(missing)==0),
            represented=(mask.sum(1)>0).sum(),image_bound=cost,card_bound=max(len(b-s)for b in base),
            selection_sha=hashlib.sha256(struct.pack('<'+'q'*len(v),*v)).hexdigest())
        records[tag]=dict(**together,**observations)
    for v in records.values():
        for a,k,b in [('hits','loss_cards','card_bound'),('images','loss_imgs','image_bound')]:
            v[k]=max(records[m][a] for m in ('anchor','probe'))-v[a]
            assert v[k]<=v[b]
    return records


def verify_aggregate(ledger,seq,directory):
    # Recreate each resample using totals over fitted models and integer batch
    # multiplicities. These groups are release batches, not independent sites.
    n=len(seq);R=10_000
    w=np.random.Generator(np.random.PCG64(9187)).multinomial(n,[1/n]*n,R)
    w=np.concatenate([np.full((1,n),1),w])
    record=lambda name:load(directory/(name+'.csv'))
    macro={(int(v['q']),v['method']):v for v in record('macro')}
    draws={}
    for b,m in sorted(macro):
        sets=[ledger[b,m,r] for r in seq]
        assert all(len(x)==15 for x in sets)
        keys=sorted(set(itertools.chain.from_iterable(FORMULA.values())))
        obs=np.asarray([[math.fsum(d[k] for d in group) for k in keys] for group in sets])
        totals=np.dot(w,obs).T
        for name,(num,den) in FORMULA.items():
            z=totals[keys.index(den)]
            diff=np.divide(totals[keys.index(num)],z,out=np.full(len(w),np.nan),where=z!=0)
            draws[b,m,name]=diff
            eq(float(diff[0]),macro[b,m][name])
        eq(sum(v['full_both']for group in sets for v in group),macro[b,m]['preserved_both'])
    count=checked=passed=0
    for table in ['intervals','differences','decision']:
        for row in record(table):
            b=int(row['q']);metric=row['metric']
            if table=='intervals':v=draws[b,row['method'],metric]
            else:
                assert row['first']=='footprint'
                v=draws[b,'footprint',metric]-draws[b,row['second'],metric]
            a=sorted(t for t in v[1:].tolist() if math.isfinite(t))
            eq(float(v[0]),row['estimate']);eq(len(a),row['usable'])
            # Exact rational indices with linear interpolation of order statistics.
            for p,key in [(40,'lo95'),(1560,'hi95'),(10,'lo9875'),(1590,'hi9875')]:
                i,r=divmod((len(a)-1)*p,1600)
                val=((1600-r)*a[i]+r*a[min(i+1,len(a)-1)])/1600 if a else None
                eq(val,row[key])
                if table=='decision' and key=='lo9875':
                    assert b==5 and row['second'] in PRIMARY and metric=='reach'
                    positive=int(len(a)==R and val>0)
                    eq(positive,row['positive']);passed+=positive;checked+=1
            count+=1
    assert checked==4 and len(macro)==36 and count==(36+34)*len(FORMULA)+4
    eq(passed,record('audit')[0]['positive'])
    return dict(bootstrap_resamples=R,ratio_points=len(draws),
                interval_rows_including_four_rechecks=count,planned_tests=checked,positive_lower_bounds=passed)
def run(base,out):
    f=base/'field'
    complete=read(f/'complete.json')
    assert len(complete['files'])==90 and digest(f/'ready.json')==complete['ready']
    ready=read(f/'ready.json');froms=read(base/'freeze.json')['models']
    assert len(ready['keep'])==1324
    shards=[];at=0
    for v in sorted(ready['shards'],key=lambda g:g['rank']):
        r=v['rank'];file=f/'cache'/('%02d.json'%r)
        assert digest(file)==v['cache']
        items=[e for e in read(file)['entries']if not e['exclude']]
        assert len(items)==v['n']
        if not items:continue
        assert [e['index'] for e in items]==ready['keep'][at:at+len(items)]
        counts={k:np.array([e['counts'][k] for e in items]) for k in ['union','class2','class3','valid','total']}
        shards.append((r,at,at+len(items),counts));at+=len(items)
    assert at==1324 and len(shards)==55
    rows=load(out/'batch.csv')
    by={(d['source'],int(d['seed']),int(d['rank']),int(d['q']),d['method']):d for d in rows}
    assert len(by)==len(rows)==29_700
    actual=collections.defaultdict(list)
    compared=0;selections=0
    for source,seed in sorted(set(k[:2]for k in by)):
        scored={}
        for tag in NAMES:
            path=f/'scores'/f'{source}_{seed}_{tag}.npz'
            assert digest(path)==complete['files'][path.name]
            model=froms[f'A/{source}_to_cif/{tag}/{seed}']
            with np.load(path,allow_pickle=False)as data:
                assert data['model'].item()==model['model'] and data['record'].item()==model['record_hash']
                assert data['session'].item()==complete['ready'] and data['sequence'].tolist()==ready['keep']
                scored[tag]=data['scores']
        for rank,l,r,counts in shards:
            batch={k:x[l:r]for k,x in scored.items()}
            for q in [5,6]:
                choices=select(batch,q);calc=measure(choices,counts,q)
                for m,v in calc.items():
                    targets=by[source,seed,rank,q,m]
                    assert len(targets)==len(v)+5,(set(targets)-set(v))
                    for key,t in v.items():eq(t,targets[key]);compared+=1
                    selections+=1;actual[q,m,rank].append(v)
        print('checked',source,seed,selections,flush=True)
    assert selections==len(by)
    ag=verify_aggregate(actual,[r for r,*_ in shards],out)
    return dict(plan=digest(f/'plan.json'),input_receipt=digest(f/'complete.json'),source_arrays=len(complete['files']),
        ledger=digest(out/'batch.csv'),selections=selections,fields_checked=compared,checked_bounds=2*selections,
        verification=digest(Path(__file__)),**ag)
def test():
    import field_choices as ref
    rng=np.random.default_rng(991)
    runs=0
    for n in [1,2,3,7,13,24,33]:
        for k in range(12):
            x={t:rng.choice([.1,.5,.9],size=(n,256)) if k%2 else rng.random((n,256))for t in NAMES}
            if k==1:x['anchor'][:]=x['probe'][:]=.25
            if k==2:x['anchor']=x['probe'].copy()
            if k==3:x['anchor'][0]=x['probe'][0]=1
            if k==4:x['probe']=1-x['anchor']
            if k==5:x['probe'][1:]=x['anchor'][1:]
            z=rng.integers(0,12,(n,256));z[0]=0
            c=dict(union=z,class2=z//2,class3=z-z//2,total=np.ones_like(z)*23,valid=np.ones_like(z)*19)
            c['valid'][0,::2]=0
            for q in [5,6]:
                a,b=ref.choose(x,q)
                g=select(x,q)
                assert all(sorted(a[tag])==v for tag,v in g.items()) and set(g)==set(a)
                m=measure(g,c,q)
                for row in ref.outcomes(a,b,c,q):
                    for key,v in m[row['method']].items():eq(v,row[key])
                    runs+=1
    print('verified synthetic allocations',runs)
    import tempfile,field_stats as fs
    series=[];ledger=collections.defaultdict(list)
    groups=[4,16,25,33,38,44]
    for i,r in enumerate(groups):
        for j in range(15):
            n=3+i
            z=np.random.default_rng(i).choice([0,1,21],size=(n,256),p=[.94,.04,.02])
            z[0]=0
            c=dict(union=z,class2=z,class3=np.zeros_like(z),total=np.ones_like(z)*30,valid=np.ones_like(z)*25)
            x={t:rng.random((n,256))for t in NAMES}
            for q in [5,6]:
                for name,stats in measure(select(x,q),c,q).items():
                    series.append(dict(rank=r,q=q,method=name,**stats))
                    ledger[q,name,r].append(stats)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        summary=fs.curves(series,groups)
        for k,values in zip(['macro','intervals','differences','decision'],summary):
            fs.ag.write(root/(k+'.csv'),values)
        fs.ag.write(root/'audit.csv',[dict(positive=sum(v['positive']for v in summary[-1]))])
        a=verify_aggregate(ledger,groups,root)
        print('verified 10,000 resample calculation',a['interval_rows_including_four_rechecks'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    if sys.argv[1:] and sys.argv[1]=='test':test()
    else:
        out=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'analysis/E'
        data=run(BASE,out)
        print(json.dumps(data,sort_keys=True,indent=1))
        if len(sys.argv)>2:
            with Path(sys.argv[2]).open('x',encoding='utf8')as fp:json.dump(data,fp,indent=1,sort_keys=True)
