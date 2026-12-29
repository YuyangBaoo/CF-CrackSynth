"""Descriptive spatial accounting. Use the historical A scores AFTER estimation.
No fitting, tuning or access to the external panel. We check both the matched-FPR
interpolant and each method's own frozen decision rule against the primary files.
Independent upper/lower limits describe how a shared tie can affect gross turnover.
"""
import argparse,csv,hashlib,json,sys,os,itertools
import numpy as np
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'core'))
COMPARE=[('v6','H'),('v6','v6_unlinked'),('probe','anchor'),('probe','probe_H'),
         ('probe','ridge'),('probe','photo'),('H','anchor'),('v6','anchor')]
LABELS=('rim','interior','near','far','empty')
ARMS=list(dict.fromkeys(k for a in COMPARE for k in a))
def zones(y):
    import cv2 as cv
    cv.setNumThreads(1)
    cross=np.array([[0,1,0],[1,1,1],[0,1,0]],'uint8')
    def dil(a,n=1):return cv.dilate(np.ascontiguousarray(a,'uint8'),cross,iterations=n).astype(bool)
    z=np.full(y.shape,4,'uint8')
    for u,g in zip(z,y.astype(bool,copy=False)):
        if not g.any():continue
        u[...]=3
        u[dil(g,2)]=2
        u[g]=1;u[g&dil(~g)]=0
    assert np.array_equal(z<2,y)
    return z
def codes(p,meta,scenario):
    if scenario=='R1':
        r=meta['score']['budgets']['0.01']
        b=r['boundary_score']
        x=(p>b).astype('uint8')*2;x[p==b]=1
        return x,np.array([0.,r['tie_fraction'],1.],float)
    x=(p>=meta['cal']['threshold']).astype('uint8')*2
    return x,np.array([0.,0.,1.],float)
def matrix(z,new,old):
    x,w=new;y,v=old
    assert x.shape==y.shape==z.shape
    # Tabulate scores below, at, and above each cutoff separately within each reference class.
    totals=np.zeros(45,np.int64)
    for i in range(0,len(z),32):
        a=slice(i,i+32)
        t=9*z[a]+3*x[a]+y[a]
        totals+=np.bincount(t.ravel(),minlength=45)
    t=totals.reshape((5,3,3));assert totals.sum()==z.size
    a=w[None,:,None];b=v[None,None,:]
    f=lambda p:(t*p).sum((1,2))
    # For two events of masses a and b, P(new only) is between
    # max(0,a-b) and min(a,1-b). Both extremes can be attained pointwise.
    r=np.column_stack((f(1),f(a),f(b),f(np.maximum(0.,a-b)),f(np.minimum(a,1.-b)),
                       f(np.maximum(0.,b-a)),f(np.minimum(b,1.-a))))
    assert np.allclose(r[:,1]-r[:,2],r[:,3]-r[:,5],rtol=0,atol=1.e-7)
    assert np.allclose(r[:,1]-r[:,2],r[:,4]-r[:,6],rtol=0,atol=1.e-7)
    assert np.all(r[:,3]<=r[:,4]+1.e-7) and np.all(r[:,5]<=r[:,6]+1.e-7)
    return r,t
def check(r,m,scenario,index):
    n=r[:,0];call=r[:,index]
    tp=call[:2].sum();fp=call[2:].sum();P=n[:2].sum();N=n[2:].sum()
    assert P==m['score']['npos'] and N==m['score']['nneg']
    if scenario=='R1':
        assert abs(fp-.01*N)<1.e-5,(m['tag'],m['arm'],fp,.01*N)
        assert abs(tp/P-m['score']['budgets']['0.01']['recall'])<1.e-10
    else:
        assert tp==m['operating']['tp'] and fp==m['operating']['fp']
def test():
    import itertools
    z=np.zeros((2,4,7),bool);z[0,1:4,2:5]=True
    u=zones(z)
    assert u[0,2,3]==1 and u[0,2,4]==0 and u[0,0,0]==3 and u[0,3,6]==2 and np.all(u[1]==4)
    for p,q in itertools.product([0.,.1,.5,.72,1.],repeat=2):
        x=np.ones_like(u)
        r,_=matrix(u,(x,np.array([0,p,1])),(x,np.array([0,q,1])))
        assert np.allclose(r.sum(0)/u.size,[1,p,q,max(p-q,0),min(p,1-q),max(q-p,0),min(q,1-p)])
    rng=np.random.default_rng(39)
    x=rng.integers(3,size=u.shape,dtype='uint8');y=rng.integers(3,size=u.shape,dtype='uint8')
    t=np.array([0.,.4,1.]);s=np.array([0.,.31,1.])
    r,_=matrix(u,(x,t),(y,s))
    for j,k in enumerate(LABELS):
        a=t[x[u==j]];b=s[y[u==j]]
        assert np.allclose(r[j],[len(a),a.sum(),b.sum(),np.maximum(a-b,0).sum(),np.minimum(a,1-b).sum(),
                                  np.maximum(b-a,0).sum(),np.minimum(b,1-a).sum()])
    print('Passed tie and spatial identities')
def dump(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.saving')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
    tmp.replace(path)
def evaluate(parts,models,results,out):
    import material as m,scorelab as sl,trainlab as tl,anchors,observer
    raw,z=m.open_archive(parts)
    with raw,z:
        for t in m.D:
            sample=sl.items(z,t,'test')
            y=sample['y'];parts_y=zones(y)
            digest=hashlib.sha256(y.tobytes()).hexdigest()
            assert tl.read(results/(t+'_sample.json'))['hash256']==digest
            for s in m.D:
                if s==t:continue
                here=tl.route(models,'A',s,t);reps=tl.route(results,'A',s,t)
                ready=tl.read(here/'complete.json')
                assert tl.read(reps/'evaluated.json')['role']=='test'
                for k in range(3):
                    dest=out/(s+'_to_'+t+'_'+str(k)+'.csv')
                    if dest.exists():continue
                    anchors.setup(k)
                    scores={};desc={}
                    for names in [[x] for x in ARMS if x not in ready['analytic']]+[[x for x in ARMS if x in ready['analytic']]]:
                        model,meta=sl.get_net(models,here,ready,names[0],k)
                        for method in names:
                            rec=tl.read(reps/(method+'_'+str(k)+'.json'))
                            assert (rec['model'],rec['source'],rec['target'],rec['seed'],rec['arm'])==(meta['model'],s,t,k,method)
                            desc[method]=rec
                        obs=meta.get('estimate')
                        if obs is None:scores[names[0]]=m.predict(model,sample['rgb'],batch=8)
                        else:
                            # Keep the entire analytic matrix to preserve rounding at tied scores.
                            all_scores=observer.apply(model,sample['rgb'],obs,ready['analytic'])
                            scores.update({a:all_scores[a] for a in names})
                            del all_scores
                        del model
                    rows=[]
                    for scenario in ('R1','source'):
                        c={a:codes(p,desc[a],scenario) for a,p in scores.items()}
                        for plus,base in COMPARE:
                            r,tbl=matrix(parts_y,c[plus],c[base])
                            check(r,desc[plus],scenario,1);check(r,desc[base],scenario,2)
                            for area,row,joint in zip(LABELS,r,tbl):
                                info=dict(source=s,target=t,seed=k,scenario=scenario,method=plus,comparator=base,
                                    zone=area,count=int(row[0]),new_calls=row[1],old_calls=row[2],found_min=row[3],found_max=row[4],
                                    lost_min=row[5],lost_max=row[6],new_fraction=c[plus][1][1],old_fraction=c[base][1][1])
                                info.update({f'h{i}{j}':int(joint[i,j]) for i,j in itertools.product(range(3),repeat=2)})
                                rows.append(info)
                        del c
                    del scores
                    dump(dest,rows)
                print('validated',s,t,flush=True)
def summary(root,analysis):
    import collections
    pool=collections.defaultdict(list)
    for f in sorted((root/'turnover').glob('*.csv')):
        for r in csv.DictReader(f.open(encoding='utf8')):
            key=tuple(r[k] for k in ('source','target','seed','scenario','method','comparator'))
            M=np.array([int(r[f'h{i}{j}']) for i,j in itertools.product(range(3),repeat=2)]).reshape(3,3)
            u=np.array([0,float(r['new_fraction']),1])[:,None];v=np.array([0,float(r['old_fraction']),1])[None,:]
            tab=np.array([(M*z).sum() for z in (1,u,v,np.maximum(u-v,0),np.minimum(u,1-v),np.maximum(v-u,0),np.minimum(v,1-u))])
            assert np.allclose(tab,[float(r[s]) for s in ('count','new_calls','old_calls','found_min','found_max','lost_min','lost_max')],rtol=0,atol=1.e-6)
            pool[key].append((r['zone'],tab))
    assert len(pool)==60*len(COMPARE)*2
    results=[]
    for (s,t,k,policy,a,b),zones_ in sorted(pool.items()):
        assert tuple(v[0] for v in zones_)==LABELS
        z=np.stack([v[1] for v in zones_])
        positive=z[:2].sum(0)
        negative=z[2:].sum(0)
        for label,one in zip([*LABELS,'positive','negative'],[*z,positive,negative]):
            pos=label in ['positive','rim','interior']
            denom=positive[0] if pos else negative[0]
            row=dict(source=s,target=t,seed=int(k),scenario=policy,method=a,comparator=b,zone=label,
                     reference_count=int(one[0]),denominator=int(denom))
            fields=('new','old','found_min','found_max','lost_min','lost_max')
            row.update({field:value/denom for field,value in zip(fields,one[1:])})
            row['delta']=row['new']-row['old']
            if not pos and policy=='R1' and label=='negative':
                assert abs(row['new']-.01)<1.e-10 and abs(row['old']-.01)<1.e-10
            results.append(row)
    dump(analysis/'spatial_by_run.csv',results)
    out=[]
    for dest in ['all']+sorted(set(k['target']for k in results)):
        for policy,(a,b),label in itertools.product(('R1','source'),COMPARE,(*LABELS,'positive','negative')):
            group=[r for r in results if r['scenario']==policy and r['method']==a and r['comparator']==b and r['zone']==label and dest in ('all',r['target'])]
            assert len(group)==(60 if dest=='all' else 12)
            row=dict(target=dest,scenario=policy,method=a,comparator=b,zone=label,models=len(group))
            row.update({f:float(np.mean([r[f] for r in group])) for f in (*fields,'delta')})
            out.append(row)
    dump(analysis/'spatial_summary.csv',out)
    print('spatial ledger',len(results),'summaries',len(out))
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='run':evaluate(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=='summary':summary(*map(Path,sys.argv[2:]))
    else:raise ValueError('expected test/run/summary')
