"""Compact diagnostics check. Run without -O. No external dependencies."""
from pathlib import Path
from statistics import fmean
from collections import Counter
import hashlib,math,csv,json,sys
from rep.identity_check import enumeration
from rep.history_check import history
from rep.variation import summarize as seed_means
B=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hashes(p):
    where=p.parent.resolve()
    checked=set()
    for line in p.read_text(encoding='utf8').splitlines():
        h,f=line.split('  ',1)
        dest=(where/f).resolve()
        assert dest.is_relative_to(where)and f not in checked and digest(dest)==h, f
        checked.add(f)
    print('Verified',len(checked),'diagnostic files.')
def load(f):
    with f.open(encoding='utf-8-sig',newline='')as s:return list(csv.DictReader(s))
def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(k):return load(B/'rep/report'/(k+'.csv'))
def close(x,y,t=1e-10):assert math.isclose(float(x),float(y),abs_tol=t,rel_tol=t),(x,y)
def mean(g,k):return fmean(float(v[k])for v in g)
def select(seq,**args):return [v for v in seq if all(v[k]==x for k,x in args.items())]
def item(seq,**args):
    [v]=select(seq,**args);return v
def regional(records):
    """Audit equal integer budgets before forming any directional differences."""
    import statistics
    old=load(records/'analysis/exact/record.csv')
    for cap in '56':
        for kind,arms in [('pair',('H','v6')),('chain',('H','H_edge','v6_unlinked','v6'))]:
            units={}
            for r in select(old,set=kind,branch='A',cap=cap):
                key=r['source'],r['target'],r['seed']
                hits=int(r['tp']);total=int(r['g'])
                cost=int(r['fp']);limit=int(cap)*int(r['n'])
                assert 0<=cost<=limit and 0<=hits<=total
                close(cost/int(r['n']),r['actual'])
                close(hits/total,r['recall'])
                assert int(r['at_cap'])==int(cost==limit)
                u=units.setdefault(key,dict(cost=cost,limit=limit,total=total))
                assert (cost,limit,total)==(u['cost'],u['limit'],u['total'])
                assert r['arm']in arms and r['arm']not in u
                u[r['arm']]=hits
            assert len(units)==60
            raw={}
            for (s,t,i),u in units.items():
                assert s!=t and all(h in u for h in arms)
                d=(u['v6']-u[arms[-2]])/u['total']
                raw.setdefault((s,t),[]).append(d)
            assert len(raw)==20 and all(len(u)==3 for u in raw.values())
            diffs={key:fmean(a)for key,a in raw.items()}
            win=sum(v>0 for v in diffs.values())
            tie=sum(v==0 for v in diffs.values())
            exact=sum(u['cost']==u['limit'] for u in units.values())
            if kind=='pair':
                assert win==14 and exact=={'5':37,'6':34}[cap]
            else:
                assert win==9 and tie==3 and statistics.median(diffs.values())==0
            hold=fmean(v for (s,t),v in diffs.items()if t!='cfd')
            print('Region ceiling',cap,kind,'vs',arms[-2],'%d wins, %d ties, %d exact ceilings, %.5f points, %.5f excluding CFD targets'%(win,tie,exact,100*fmean(diffs.values()),100*hold))
def verify(records=None):
    if not __debug__:raise RuntimeError('Run without -O')
    files=B/'SHA256SUMS'
    if files.exists():hashes(files)
    enumeration()
    history(records)
    if records:regional(records)
    from datetime import datetime
    events=table('test_order')
    dates=[datetime.fromisoformat(v['utc'])for v in events]
    assert len(events)==20 and all(a<b for a,b in zip(dates,dates[1:]))
    assert Counter(x['series']for x in events)==dict(C=5,D=8,E=7)
    for r in table('cif_identity'):
        n=int(r['retained'])
        assert n+int(r['pixel_flags'])+int(r['id_flags'])==int(r['received'])
        assert n==int(r['identified'])+int(r['missing'])
        assert int(r['images_with_training_key'])+int(r['images_with_other_known_key'])==int(r['identified'])
    print('Checked the 20 recorded times and identity accounting. Site overlap remains.')
    src=B/'rep/data'
    banks=load(src/'external_pairs.csv')
    replay=read(src/'external_replay.json')
    assert len(replay)==len(banks)==640
    groups=Counter()
    for j,(x,z)in enumerate(zip(banks,replay,strict=True)):
        assert x['number']==str(j%64+1)and z==dict(bank=x['bank'],number=x['number'],digest=x['fingerprint'])
        groups[x['bank']]+=1
    assert len(groups)==10 and set(groups.values())=={64}
    print('Matched all 640 external pair records with recorded replay digests.')
    fits=table('spatial_fits')
    v=table('spatial_values')
    assert len(fits)==150 and len(v)==900
    for r in fits:
        mix={a['arm']:float(a['r1'])for a in select(v,**{k:r[k]for k in ('series','source','target','seed')})}
        assert len(mix)==6
        for a,b,k in [('v6','H','aligned_vs_hard'),('v6','v6_unlinked','linked_vs_insert'),('v6','within','aligned_vs_within'),
                      ('centered','v6_unlinked','centered_vs_insert'),('v6','local','aligned_vs_local'),('within','v6_unlinked','within_vs_insert')]:
            close(mix[a]-mix[b],r[k])
    for sec in 'ABCD':
        group=select(fits,series=sec)
        assert len(group)==(60 if sec in 'AB'else 15)
        delta=mean(group,'linked_vs_insert')
        p=mean(group,'aligned_vs_within')
        q=mean(group,'within_vs_insert')
        close(delta,p+q)
        close(p,item(table('correspondence'),series=sec)['estimate'])
        if records:
            data=load(records/'analysis'/sec/('decision.csv'if sec=='C'else'planned.csv'if sec=='D'else'paired.csv'))
            x=item([r for r in data if r.get('slice','all')=='all'],first='v6',second='v6_unlinked')
            close(delta,x['estimate'])
        print(sec,'R1 difference in points, Paired vs Insert %+0.5f, Paired vs Within %+0.5f, Within vs Insert %+0.5f'%(delta*100,p*100,q*100))
    for x,y in zip(seed_means(fits),table('by_seed'),strict=True):
        assert x.keys()==y.keys()
        for k in x:
            if k in ('series','first','second'):assert x[k]==y[k]
            else:close(x[k],y[k])
        if x['second']=='Within':close(x['seed_sd'],item(table('correspondence'),series=x['series'])['sd_seed'])
    detail=table('bounds_detail')
    assert len(detail)==4800
    for z in table('bounds'):
        group=select(detail,**{k:z[k]for k in ('series','arm','term')})
        for k in ['low','observed','average','high']:close(z[k],mean(group,k))
        d=float(z['average'])-float(z['observed'])
        close(d/(float(z['average'])-float(z['low'])),z['fraction'])
        assert int(z['groups'])==8*len(group)
    pad=table('padded_pairs')
    assert len(pad)==320 and sum(r['padded']=='True'for r in pad)==49
    for row in pad:
        assert int(row['core_outside'])<=int(row['core']) and int(row['core_outside'])<=int(row['support_outside'])
    rows=table('masked_fits');ex=table('padded_fits')
    assert len(rows)==len(ex)==45
    for code in ['H','v6_unlinked','v6']:
        ref=select(ex,arm=code)
        match=select(rows,arm=code)
        assert len(ref)==len(match)==15
        close(mean(ref,'original'),mean(match,'original'))
        for entry in ref:
            d=item(rows,**{k:entry[k]for k in ('source','seed','arm')})
            close(d['original'],entry['original'])
    checks=table('masked_omissions')
    assert len(checks)==15
    for v in checks:
        subset=[x for x in rows if x['source']!=v['omitted']]
        left,right=[select(subset,arm=v[name])for name in ('first','second')]
        assert len(left)==len(right)==int(v['n'])==12
        for key in ('original','masked','change'):
            name='effect'if key=='change'else key
            close(mean(left,name)-mean(right,name),v[key])
            assert float(v[key+'_lo95'])<float(v[key+'_hi95'])
    assert len(table('grid_fits'))==2700 and len(table('threshold_fits'))==270
    for x in table('threshold_fits')+table('grid_fits'):
        close(float(x['score'])+float(x['cutoff']),x['observed'])
        close((float(x['ax'])-float(x['bx'])+float(x['ay'])-float(x['by']))/2,x['score'])
    for prefix, keys in [('grid',['series','first','second','metric']),('threshold',['first','second','metric'])]:
        raw=table(prefix+'_fits')
        agg=table(prefix)
        assert len(agg)==(60 if prefix=='grid'else 18)
        for a in agg:
            group=select(raw,**{k:a[k]for k in keys})
            assert len(group)==int(a['n'])
            for k in ('observed','score','cutoff','common_half','different','ax','ay','bx','by'):
                close(a[k],mean(group,k))
    dark=table('dark_targets')
    assert len(dark)==7 and sum(int(x['images'])for x in dark)==2074
    for x in dark:
        valid=int(x['negative'])+int(x['positive'])
        close(x['prevalence'],int(x['positive'])/valid)
        hit=float(x['r1'])*int(x['positive'])
        close(x['p1'],hit/(hit+.01*int(x['negative'])))
        close(float(x['r1'])-float(x['image_random']),x['rank_difference'])
    for x in table('dark'):
        grp=select(dark,series=x['series'])
        assert len(grp)==int(x['n'])
        for k in ('r1','p1','ap','image_random','rank_difference','prevalence'):close(x[k],mean(grp,k))
    for x in table('allocation'):
        close(float(x['x'])-float(x['y']),x['estimate'])
        if x['second']=='uniform'and x['metric']=='capture':close(x['y'],5/256)
    test=read(src/'portability.json')
    assert len(test)==12 and sum(k['mask_disagreements'] for k in test)==530
    cpu=load(B/'rep/devices/desktop.csv')
    assert len(cpu)==12 and sum(int(z['mask_disagreements'])for z in cpu)==531
    assert sum(int(z['positions'])for z in cpu)==194088960
    for z in cpu:
        server=item(test,uid=z['uid'],arm=z['arm'])
        assert server['reference_score_sha256']==z['reference_score_sha256']
        assert server['positions']==int(z['positions'])
        case=item(read(src/'cases.json'),uid=z['uid'])
        index=('Hard','Insert','Paired').index(z['arm'])
        delta=0
        for attr in ['tp','fp']:
            ref=case[attr][index]
            assert ref==int(z['reference_'+attr])
            delta+=abs(ref-int(z['cpu_'+attr]))
        assert delta<=int(z['mask_disagreements'])
        for prefix in ['reference','cpu']:
            tp,fp=[int(z[prefix+'_'+name])for name in ('tp','fp')]
            close(2*tp/(int(case['pos'])+tp+fp),z[prefix+'_dice'])
        close(case['dice'][index],z['reference_dice'])
    print('Checked the reported CPU comparisons on both machines.')
    print('Verified loss bounds, padding controls, threshold contrasts, intensity rankings and review allocations.')
if __name__=='__main__':
    root=Path(sys.argv[1])if len(sys.argv)>1 else B.parent/'records'
    verify(root if root.is_dir()else None)
