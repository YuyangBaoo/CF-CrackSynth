"""Independent aggregation of loss controls and matched uncertainty.
Inputs are the numerical record root and the unpacked diagnostic archive.
All proportions and score differences are stored as fractions.
"""
from pathlib import Path
import sys,itertools,collections,hashlib,json,math
import numpy as np
from operating_check import read,rows,sha,table,close,stats
HERE=Path(__file__).resolve().parent
SOURCES=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
H,U,V,W,C,L='H','v6_unlinked','v6','within','centered','local'
def scores(r):
    a=r['score'];x=a['budgets']['0.01']
    return dict(model=r['training']['sha256'],r1=float(x['recall']),p1=float(x['precision']),ap=float(a['ap']),
                r05=float(a['budgets']['0.005']['recall']),r2=float(a['budgets']['0.02']['recall']))
def receipt(folder,name,count,source,tag):
    p=folder/'plan.json';k=sha(p);plan=read(p)
    if source:assert plan[tag]==sha(HERE/source),source
    rec=read(folder/(name+'.json'))
    assert rec['plan']==k and len(rec['files'])==count
    assert all(sha(folder/f)==h for f,h in rec['files'].items()),folder
    first=read(folder/'pilot.json')
    assert first['plan']==k and len(first['files'])==1
    assert all(rec['files'][f]==h for f,h in first['files'].items())
    return rec['files'],k
def base_scores(root,sec):
    src=[r for r in rows(root/'analysis'/sec/'model.csv') if r.get('branch','A')==('B'if sec=='B'else 'C'if sec=='C'else'A')]
    assert src
    return {(r['source'],r['target'],int(r['seed']),r['arm']):dict(model=r['model'],**{k:float(r[k])for k in ['r1','p1','ap','r05','r2']})for r in src}
def comparisons(root,sections,store):
    runs=[];intervals=[];source_diffs=[];all_scores=[]
    for sec in sections:
        hist=sec in 'AB'
        target='deepcrack'if sec=='D'else'cif'if sec=='C'else'historical'
        n=120 if hist else 15
        base=base_scores(root,sec)
        db=HERE/'spatial'if hist else HERE/'external'/target
        files,key=receipt(db,'run',n,'spatial_control.py' if hist else 'spatial_external.py','script'if hist else'code')
        boot=HERE/'uncertainty'/target
        samples,bkey=receipt(boot,'run',n,'correspondence_intervals.py','code')
        if not hist:
            loc=root if sec=='C'else root/'deep'
            assert sha(loc/'freeze.json')==read(db/'plan.json')['lock']
        draws=2000 if hist else 10000
        fit_records=[];xx=[];yy=[]
        for s in SOURCES:
            each=[]
            for t in (SOURCES if hist else [target]):
                if s==t:continue
                for i in range(3):
                    branch=sec if hist else 'A'
                    folder=branch+'/'+s+'_to_'+t+'/'
                    f=(folder if hist else s+'/')+str(i)+'.json'
                    assert f in files,f
                    a=read(db/f)
                    assert [a[k]for k in ('source','target','seed','branch','plan')]==[s,t,i,branch,key]
                    sv={k:base[s,t,i,k]for k in [H,U,V]}
                    if hist:
                        old=root/'links'/f
                        assert a['original']==sha(old)
                        ref=read(old)
                        assert ref['bank']==a['bank'] and ref['anchor']==a['anchor']
                        for k in (U,V):
                            r=scores(ref['records'][k])
                            for tag in r:
                                if tag=='model':assert r[tag]==sv[k][tag]
                                else:close(r[tag],sv[k][tag])
                        sv[W]=scores(ref['records'][W])
                    else:
                        assert a['paired']==sv[V]['model']
                        sv[W]=scores(a['records'][W])
                    for k in (C,L):
                        sv[k]=scores(a['records'][k])
                    for arm,r in a['records'].items():
                        assert r['training']['cap']==64 and r['training']['updates']==100
                        z=scores(r)
                        assert z['model']==sv[arm]['model']
                        for field in ('r1','p1','ap','r05','r2'):close(sv[arm][field],z[field])
                    sample=folder+str(i)+'.npz'
                    assert sample in samples,sample
                    with np.load(boot/sample,allow_pickle=False)as z:
                        assert z['plan'].item()==bkey and z['V'].item()==sv[V]['model'] and z['W'].item()==sv[W]['model']
                        x=z['aligned'];y=z['within']
                        assert x.shape==y.shape==(draws+1,)
                        assert np.isfinite(x).all() and np.isfinite(y).all()
                        close(x[0],sv[V]['r1']);close(y[0],sv[W]['r1'])
                    xx.append(x);yy.append(y);each.append(x[0]-y[0])
                    note=dict(series=sec,source=s,target=t,seed=i)
                    for arm,r in sv.items():all_scores.append(dict(**note,arm=arm,**r))
                    def d(u,v):return sv[u]['r1']-sv[v]['r1']
                    item=dict(**note,aligned_vs_hard=d(V,H),linked_vs_insert=d(V,U),aligned_vs_within=d(V,W),
                        centered_vs_insert=d(C,U),within_vs_insert=d(W,U),aligned_vs_local=d(V,L),
                        local_vs_within=d(L,W),interaction=d(V,W)-d(C,U))
                    close(item['linked_vs_insert'],item['aligned_vs_within']+item['within_vs_insert'])
                    fit_records.append(item)
            source_diffs.append(dict(series=sec,source=s,aligned_vs_within=float(np.mean(each))))
        assert len(fit_records)==(60 if hist else 15)
        runs.extend(fit_records)
        v=np.stack(xx)-np.stack(yy)
        d=v.mean(0)
        q=np.quantile(d[1:],[.005,.025,.975,.995])
        byseed=[np.mean([r['aligned_vs_within']for r in fit_records if r['seed']==i])for i in range(3)]
        close(d[0],np.mean(byseed))
        family=collections.defaultdict(list)
        for r in fit_records:family[r['source'],r['target']].append(r['aligned_vs_within'])
        support=[np.mean(vals)for vals in family.values()]
        intervals.append(dict(series=sec,models=len(v),units=len(support),positive=sum(x>0 for x in support),estimate=d[0],
                              draws=draws,lo95=q[1],hi95=q[2],lo99=q[0],hi99=q[3],sd_seed=np.std(byseed,ddof=1),
                              min_unit=min(support),max_unit=max(support)))
    table(store/'correspondence.csv',intervals)
    table(store/'correspondence_sources.csv',source_diffs)
    table(store/'spatial_fits.csv',runs)
    table(store/'spatial_contrasts.csv',stats(runs,['series'],('source','target','seed')))
    table(store/'spatial_values.csv',all_scores)
    table(store/'spatial_means.csv',stats(all_scores,['series','arm'],('source','target','seed','model')))
    print('checked',len(runs),'matched sets and',sum(x['draws']*x['models'] for x in intervals),'paired bootstrap differences')


def padding(root,store,pilot=False):
    src=HERE/'padding'
    files,key=receipt(src,'pilot'if pilot else'run',1 if pilot else 15,'padding.py','code')
    c=base_scores(root,'C')
    pairs=[];runs=[];comp=[];notice=[]
    for s in (SOURCES[:1] if pilot else SOURCES):
        original=read(root/'models'/'A'/(s+'_to_cif')/'rank.json')
        a=read(src/s/'audit.json')
        alt=read(src/s/'rank.json')
        assert a['original_hash']==original['digest']and a['restricted_hash']==alt['digest']
        for n,group,fn in [('original','detail',original),('restricted','changed',alt)]:
            g=a[group]
            assert len(g)==64==a[n]['pairs']
            assert sum(x['padded']for x in g)==a[n]['padded']
            draws=[r for r in fn['draws']if r['status']=='accepted']
            for ix,(x,k) in enumerate(zip(g,draws,strict=True)):
                assert x['i']==ix and x['bg']==k['bg'] and x['source_mask']==k['source']
                assert x['padded']==bool(min(x['h'],x['w'])<1024)
                assert 0<=x['core_outside']<=x['core']<=x['support']<=x['placement']
                if not x['padded']:assert x['placement_outside']==x['core_outside']==x['edge_outside']==0
                if n=='original':pairs.append(dict(source=s,**x))
            for term in ['core','placement','support','edge']:
                for suffix in ['','_outside']:
                    tag=term+suffix
                    assert sum(x[tag]for x in g)==a[n][tag]
            assert a[n]['affected']==sum(x['core_outside']>0 for x in g)
            assert a[n]['all_outside']==sum(x['core']==x['core_outside'] for x in g)
        assert not a['restricted']['padded']
        notice.append(dict(source=s,**a['original'],same=a['retained_identical']))
        for i in range(1 if pilot else 3):
            f=s+'/'+str(i)+'.json'
            assert f in files
            item=read(src/f);assert item['plan']==key and item['bank']==a['restricted_hash']
            assert c[s,'cif',i,'anchor']['model']==item['anchor']
            altdata={k:scores(v)for k,v in item['records'].items()}
            for arm in (H,U,V):
                before=c[s,'cif',i,arm];after=altdata[arm]
                runs.append(dict(source=s,seed=i,arm=arm,original=before['r1'],restricted=after['r1'],
                                 effect=after['r1']-before['r1'],p1=after['p1'],ap=after['ap'],model=after['model']))
            for a1,a0 in [(V,H),(U,H),(V,U)]:
                old=c[s,'cif',i,a1]['r1']-c[s,'cif',i,a0]['r1']
                new=altdata[a1]['r1']-altdata[a0]['r1']
                comp.append(dict(source=s,seed=i,first=a1,second=a0,original=old,restricted=new,change=new-old))
    table(store/'padded_pairs.csv',pairs)
    table(store/'padded_fits.csv',runs)
    table(store/'padded_sources.csv',notice)
    table(store/'padded_means.csv',stats(runs,['arm'],['source','seed','model']))
    table(store/'padded_comparisons.csv',stats(comp,['first','second'],['source','seed']))
    table(store/'padded_by_source.csv',stats(comp,['source','first','second'],['seed']))
    print('checked',len(pairs),'original records and',len(runs),'refits after excluding all small photographs')
def bounds(root,store,pilot=False):
    files,key=receipt(HERE/'attainable','pilot'if pilot else'run',1 if pilot else 150,'attainable.py','script')
    full=[];bench={s:base_scores(root,s)for s in 'ABCD'}
    for file in sorted(files):
        z=read(HERE/'attainable'/file);assert z['plan']==key
        s,b,t,i=(z[k]for k in ('source','branch','target','seed'))
        sec=b if t in SOURCES else'C'if t=='cif'else'D'
        old=read(root/'links'/file)if sec in 'AB'else None
        for arm,f in z['records'].items():
            assert f['model']==bench[sec][s,t,i,arm]['model']
            for j,r in enumerate(f['diagnostics']):
                assert r['group']==j//2 and r['term']==['outside','lift'][j%2]
                assert r['low']<=r['observed']+1.e-7 and r['observed']<=r['high']+1.e-7
                assert r['low']<=r['average']+1.e-7 and r['average']<=r['high']+1.e-7
                close(r['paired32'],r['observed'],1.e-6);close(r['within32'],r['average'],1.e-6)
                if old:
                    base=old['checks'][arm][j]
                    assert base['n']==r['n'] and base['paired']==r['paired32'] and base['within']==r['within32']
                full.append(dict(series=sec,source=s,target=t,seed=i,arm=arm,**{k:r[k]for k in ['term','group','n','images','observed','average','low','high','flat']},separated=r.get('separated','')))
    assert len(full)==len(files)*32
    table(store/'bounds_detail.csv',full)
    summary=[]
    for (sec,a,t)in sorted(set((r['series'],r['arm'],r['term'])for r in full)):
        grouped=[r for r in full if(r['series'],r['arm'],r['term'])==(sec,a,t)]
        m={k:np.mean([r[k]for r in grouped])for k in ('low','observed','average','high')}
        n=sum(int(r['images'])for r in grouped)
        assert n==len(grouped)*8
        ratio=(m['average']-m['observed'])/(m['average']-m['low']) if m['average']>m['low'] else ''
        summary.append(dict(series=sec,arm=a,term=t,groups=n,**m,span=m['high']-m['low'],
                            available=m['average']-m['low'],observed_gain=m['average']-m['observed'],fraction=ratio,
                            flat=sum(r['flat']for r in grouped)/n,separated=sum(r['separated']for r in grouped)/n if t=='lift'else''))
    table(store/'bounds.csv',summary)
    print('checked',len(full),'batch-level terms with two sorted bounds and an independent permutation mean')
if __name__=='__main__':
    assert __debug__
    root=Path(sys.argv[1]);store=Path(sys.argv[2]);pilot='--pilot'in sys.argv
    padding(root,store,pilot)
    bounds(root,store,pilot)
    if not pilot:comparisons(root,'ABCD',store)
