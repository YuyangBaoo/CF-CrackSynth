"""Recompute the manuscript tables from run-level summaries. NumPy only.
Parent bootstrap arrays always paired first. No threshold selection or data download.
Historical and external cohorts remain separate; missing values are counted.
"""
import argparse, csv, json, itertools, hashlib, math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
K=(0,1,2)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,rows):
    rows=list(rows)
    if not rows:return
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    cols=dict.fromkeys(k for r in rows for k in r)
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cols));w.writeheader();w.writerows(rows)
def cfg():return read(HERE/'core/protocol3.json')
def ave(x,complete=True):
    z=list(x)
    ok=[v for v in z if v is not None and math.isfinite(v)]
    if not ok or (complete and len(ok)<len(z)):return None
    return math.fsum(ok)/len(ok)
def sd(x):
    x=list(x)
    return None if len(x)<2 or any(v is None for v in x) else float(np.std(x,ddof=1))
def ci(a,level=.95):
    a=np.asarray(a,dtype=float)
    if not len(a) or not np.isfinite(a).all():return [None,None]
    b=(1-level)/2
    return np.quantile(a,[b,1-b]).tolist()
def delta(a,b):return a-b if None not in [a,b] else None
def stat(v,draws):
    y=np.asarray(v,dtype='float64')
    assert y.ndim==2 and y.shape[1]>=draws+1
    m=y[:,:draws+1].mean(0)
    n=int(np.isfinite(m[1:]).sum())
    out={'estimate':float(m[0]),'draws':draws,'usable':n}
    for level in (95,99):
        out['lo'+str(level)],out['hi'+str(level)]=ci(m[1:],level/100)
    return out
def flat(a,desc):
    s=a['score'] if desc!='cif' else a['aggregate']['234']
    op=a['operating']
    out=dict(ap=s['ap'],positives=s['npos'],negatives=s['nneg'],
             prevalence=s['npos']/(s['npos']+s['nneg']))
    for name,code in [('.005','05'),('.01','1'),('.02','2')]:
        band=s['budgets']['0'+name]
        out.update({'r'+code:band['recall'],'p'+code:band['precision'],
                  'step_r'+code:band['feasible_recall'],'step_p'+code:band['feasible_precision'],
                  'step_fpr'+code:band.get('feasible_fpr',band.get('achieved_fpr'))})
        if band['precision'] is not None:
            hits=band['recall']*s['npos'];total=hits+float(name)*s['nneg']
            assert abs(band['precision']-hits/total)<1e-10
    out.update(threshold=a.get('threshold',op.get('threshold')),p=op['precision'],r=op['recall'],fpr=op['fpr'],
               dice_micro=op['dice'] if desc=='cif' else op['dice_micro'])
    if desc=='cif':
        out.update(blank=op['blank'],flagged_blank=op['flagged_blank'],
            flag_fraction=op['flagged_blank']/op['blank'] if op['blank'] else None)
        for code in ['23','2']:
            z=a['aggregate'][code]
            if z:out.update({code+'_ap':z['ap'],code+'_r1':z['budgets']['0.01']['recall'],code+'_p1':z['budgets']['0.01']['precision']})
    else:
        st=a['structure']
        assert abs(st['dice']-op['dice_macro'])<1e-10
        out.update(dice=st['dice'],cldice=st['cldice'],bf1=st['bf1'],n_dice=st.get('n_dice'),
               n_cldice=st.get('n_cldice'),n_bf1=st.get('n_bf1'))
        if 'images' in a:
            ar=a['images']
            assert len(ar)==op['n']
            empty=sum(int(v[1]==0) for v in ar)
            fp=sum(int(v[0]>0 and v[1]==0) for v in ar)
            out.update(blank=empty,flagged_blank=fp,flag_fraction=fp/empty if empty else None)
            assert sum(int(v[0]) for v in ar)==op['predicted'] and sum(int(v[2]) for v in ar)==op['tp']
        if 'regions' in st:
            z=st['regions']
            out['legacy_inversions']=z['inversions']
            for x,y in zip(z['legacy_budget'],z['fixed_queue'],strict=True):
                k=str(x['allowance']);assert x['allowance']==y['allowance']
                u=x['point']
                out.update({'queue_r'+k:y['recall'],'queue_fp'+k:y['achieved_fppi'],
                    'queue_full'+k:int(y['covered']),'queue_n'+k:y['proposals_per_image'],
                    'legacy_r'+k:u['recall'] if u else None,'legacy_fp'+k:u['fppi'] if u else None,
                    'legacy_any'+k:int(u is not None),'legacy_full'+k:int(x['covered'])})
                if u:assert u['fppi']<=x['allowance']
                assert y['achieved_fppi']<=x['allowance']
    if 'review' in a:
        for code,v in a['review'].items():
            assert int(code)*v['n_parents']==v['cards']
            out.update({'capture'+code:v['reference_capture'],'reach'+code:v['reach'],
                'empty_cards'+code:v['cards_without_reference']/v['cards'],
                'n_empty_cards'+code:v['cards_without_reference'],'n_cards'+code:v['cards'],
                'empty_parent_cards'+code:v['cards_on_empty_parents']/v['cards'],
                'void_cards'+code:v['fully_void']})
    return out
META={'branch','arm','source','target','seed','failure','model','role','sha','sample'}
def grouping(rows,axes):
    by={}
    for r in rows:by.setdefault(tuple(r[k] for k in axes),[]).append(r)
    return by
def macro(rows,axes):
    metrics=sorted({k for r in rows for k in r if k not in META})
    for key,sub in grouping(rows,axes).items():
        row=dict(zip(axes,key));row.update(n_models=len(sub),n_backbones=len(set(r['model'] for r in sub)),
             n_fallback=sum(bool(r['failure']) for r in sub))
        for name in metrics:row[name]=ave(r.get(name) for r in sub)
        for k in ('p','r','ap','dice','fpr','r1','p1','cldice','bf1','dice_micro','capture5','reach5'):
            if k not in metrics:continue
            means=[ave(r[k] for r in sub if r['seed']==i) for i in K]
            row[k+'_seed_sd']=sd(means)
            if k in ('p','r1'):row[k+'_defined']=sum(r.get(k) is not None for r in sub)
        yield row
def hist(root,b):
    arms=list(cfg()['historical'][b])
    if b=='A':arms+=cfg()['historical']['analytic']
    rows=[];curves={};screen=[]
    for s,t in itertools.permutations(D,2):
        q=root/b/(s+'_to_'+t)
        plan=read(q/'evaluated.json')
        assert plan['methods']==arms and plan['role']=='test' and tuple(plan['seeds'])==K
        for which,entries in read(q/'screening.json').items():
            for i,rec in enumerate(entries):screen.append(dict(branch=b,source=s,target=t,mask=which,entry=i,**rec))
        for a,k in itertools.product(arms,K):
            path=q/(a+'_'+str(k)+'.json');j=read(path)
            assert [j[x] for x in ('branch','source','target','arm','seed','role')]==[b,s,t,a,k,'test']
            assert len(j['images'])==plan['n'] and set(j['review'])=={'5','6'}
            row=dict(branch=b,source=s,target=t,arm=a,seed=k,role='historical',model=j['model'],
                     failure=j['failure'],sha=sha(path),**flat(j,'hist'))
            rows.append(row)
            if 'bootstrap' in j:
                f=path.with_suffix('.boot.npy')
                assert sha(f)==j['bootstrap']['sha256']
                v=np.load(f,allow_pickle=False)
                assert len(v)==2001 and abs(v[0]-row['r1'])<1e-9 and int(np.isfinite(v[1:]).sum())==j['bootstrap']['usable']
                curves[s,t,k,a]={'parent':v}
    assert len(rows)==len(arms)*60
    return rows,curves,screen
def panel(folder,lock):
    p=cfg()['cif'];ready=read(folder/'complete.json')
    assert sha(lock)==ready['lock']
    d=read(lock);runs=d['models'];rows=[];curves={}
    for s,k,a in itertools.product(D,K,p['panel_arms']):
        f=folder/(s+'_'+str(k)+'_'+a+'.json')
        meta=runs[f'A/{s}_to_cif/{a}/{k}']
        assert sha(f)==ready['runs'][f.name]
        data=read(f)
        assert [data[r] for r in ('source','seed','arm','model','threshold')]==[s,k,a,meta['model'],meta['cal']['threshold']]
        r=dict(branch='C',source=s,target='cif',seed=k,arm=a,role='external',
               model=data['model'],failure=meta['failure'],sha=sha(f),**flat(data,'cif'))
        rows.append(r)
        file=f.with_suffix('.stats.npz')
        assert sha(file)==data['sha256']
        with np.load(file,allow_pickle=False) as ar:
            g={}
            for group,key in [('uid','parent'),('site_group','site'),('shard','shard')]:
                if group not in ar:continue
                v=ar[group]
                assert abs(v[0]-r['r1'])<1.e-10 and int(np.isfinite(v[1:]).sum())==data['usable'][group]
                g[key]=v
            assert 'parent' in g
            curves[s,'cif',k,a]=g
    assert len(rows)==195 and len(set((x['positives'],x['negatives']) for x in rows))==1
    return rows,curves,read(folder/'teachers.json')
def summary(rows,curves,folder,b):
    assert len(set((r['source'],r['target'],r['arm'],r['seed']) for r in rows))==len(rows)
    write(folder/'model.csv',rows)
    for keys,tag in [(['arm'],'macro'),(['target','arm'],'target'),(['source','arm'],'source'),(['seed','arm'],'seed'),
                     (['source','target','arm'],'direction')]:
        write(folder/(tag+'.csv'),macro(rows,keys))
    met=set(k for r in rows for k in r)-META
    metrics=sorted(met-{'n_dice','n_cldice','n_bf1','positives','negatives','prevalence','threshold'})
    by={(r['source'],r['target'],r['seed'],r['arm']):r for r in rows}
    labels=list(dict.fromkeys(r['arm'] for r in rows))
    pairs=[tuple(p) for p in cfg()['cif']['contrasts']]
    compare=pairs+[
        ('v6','H_edge'),('v6','anchor'),('v6','st'),('H','anchor'),('native_H','anchor'),('H_edge','H'),
        ('v6_unlinked','H_edge'),('v6','random_v6'),('v6','v6_no_zero'),('st','anchor'),('replay','anchor'),
        ('H','replay'),('H','random_H'),('H','native_H'),('native_H','native_random_H'),
        ('native_random_H','native_random_plain_negative'),('probe_H','anchor'),('probe','H'),('probe','v6'),
        ('probe','photo'),('probe','net_only'),('probe','brightness'),('probe','pyramid'),('probe','equal'),
        ('probe','native_mean'),('probe','angular'),('angular','permuted'),('probe','response_noise'),
        ('probe','fixed_width'),('probe','st'),('photo','ridge'),('photo','anchor'),('ridge','anchor')]
    combo=[c for c in compare if set(c)<=set(labels)]
    assert len(combo)==len(set(combo))
    splits=[('all','all',rows)]
    axes=['source'] if b=='C' else ['target','source']
    for axis in axes:
        for item in D:
            splits.append((axis,item,[r for r in rows if r[axis]==item]))
            splits.append(('without_'+axis,item,[r for r in rows if r[axis]!=item]))
    if b!='C':
        dev=[('cracktree260','crack500'),('cfd','s2ds_crack')]
        splits.append(('without_development','18 directions',[r for r in rows if (r['source'],r['target']) not in dev]))
        for s,t in itertools.permutations(D,2):
            splits.append(('direction',s+'_to_'+t,[r for r in rows if (r['source'],r['target'])==(s,t)]))
    contrasts=[];inference=[];allr=[];seeds=[]
    for axis,cat,part in splits:
        for a in labels:
            cells=sorted((r['source'],r['target'],r['seed']) for r in part if r['arm']==a)
            aa=[curves.get((*i,a),{}) for i in cells]
            if all('parent' in x for x in aa):
                dr=min(len(x['parent'])-1 for x in aa)
                level=stat([x['parent'] for x in aa],dr)
                allr.append(dict(branch=b,slice=axis,name=cat,arm=a,**level))
        for a,c in combo:
            cells=sorted((r['source'],r['target'],r['seed']) for r in part if r['arm']==a)
            paired=[(by[*i,a],by[*i,c]) for i in cells]
            base=dict(branch=b,slice=axis,name=cat,first=a,second=c,nominal_primary=int((a,c) in pairs))
            def change(pair,k):return delta(pair[0].get(k),pair[1].get(k))
            def seed_mean(k,s):return ave(change(z,k) for z in paired if z[0]['seed']==s)
            values={k:ave(change(z,k) for z in paired) for k in metrics}
            seed_r=[seed_mean('r1',i) for i in K]
            perroute=grouping([dict(source=q['source'],target=q['target'],d=delta(q['r1'],w['r1'])) for q,w in paired],['source','target'])
            wins=[ave(v['d'] for v in lists) for lists in perroute.values()]
            row=dict(**base,n_models=len(cells),cells=len(wins),r1_wins=sum(x>0 for x in wins),r1_ties=sum(x==0 for x in wins),
                r1_sd_across_seeds=sd(seed_r),seed0=seed_r[0],seed1=seed_r[1],seed2=seed_r[2],**values)
            for name in ['dice','ap','cldice','bf1','dice_micro','capture5','fpr']:
                if name in metrics:row[name+'_sd']=sd([seed_mean(name,i) for i in K])
            contrasts.append(row)
            if axis in ('all','target','direction'):
                for k in K:seeds.append(dict(**base,seed=k,**{v:seed_mean(v,k) for v in metrics if v in ['r1','p1','ap','dice','dice_micro','fpr','r','p','cldice','bf1','capture5','reach5','queue_r5']}))
            groups=set.intersection(*(set(curves.get((*i,j),{})) for i in cells for j in (a,c)))
            for g in sorted(groups):
                dr=min(len(curves[*i,j][g]) for i in cells for j in (a,c))-1
                if b=='C' and (a,c) in pairs and g=='parent':assert dr==10000
                dv=[curves[*i,a][g][:dr+1]-curves[*i,c][g][:dr+1] for i in cells]
                v=stat(dv,dr)
                assert abs(v['estimate']-row['r1'])<1.e-9
                inference.append(dict(**base,group=g,**v))
    write(folder/'contrasts.csv',contrasts);write(folder/'seed_contrasts.csv',seeds)
    write(folder/'paired.csv',inference);write(folder/'individual_intervals.csv',allr)
    if b=='C':
        eligible=[r for r in inference if r['slice']=='all' and r['group']=='parent' and r['nominal_primary']]
        assert len(eligible)==5
        for r in eligible:r['pass99']=int(r['lo99'] is not None and r['lo99']>0 and r['usable']==10000)
        write(folder/'decision.csv',eligible)
        result={a:all(r['pass99'] for r in eligible if r['first']==a) for a in ('v6','probe')}
        (folder/'decision.json').write_text(json.dumps(result,indent=1),encoding='utf8')
def audit(rows,folder,branch):
    write(folder/'teacher_rows.csv',rows)
    if branch=='C':
        rows=[dict(**r,target='cif',mask='held_out') for r in rows]
    else:rows=[r for r in rows if r['unique']]
    outputs=[]
    for axes in [['mask'],['mask','target'],['mask','source'],['mask','source','target']]:
        for labels,group in grouping(rows,axes).items():
            g=dict(zip(axes,labels));y,v,t=[sum(r[k] for r in group) for k in ('Y','V','YV')]
            g.update(branch=branch,by='_'.join(axes),contexts=len(group),images=len({r['uid'] for r in group}),Y=y,V=v,YV=t,
                missed=t/y if y else None,contamination=t/v if v else None,positive_contexts=sum(r['Y']>0 for r in group),
                any_overlap=sum(r['YV']>0 for r in group),half_overlap=sum(2*r['YV']>=r['Y']>0 for r in group))
            outputs.append(g)
    write(folder/'teacher.csv',outputs)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('kind',choices=('A','B','C'))
    ap.add_argument('path',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--lock',type=Path)
    args=ap.parse_args();b=args.kind
    if b=='C':data=panel(args.path,args.lock)
    else:data=hist(args.path,b)
    out=args.out/b
    summary(data[0],data[1],out,b)
    audit(data[2],out,b)
    print(b,'models',len(data[0]),'resample arrays',len(data[1]),'teacher rows',len(data[2]))
if __name__=='__main__':main()
