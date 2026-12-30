"""Post hoc decisions on frozen CiF scores. No search for new cutoffs.

Run with Python and NumPy. The input root contains analysis/C and analysis/E
from the numerical release. All differences in the output are fractions.
"""
from pathlib import Path
from math import comb
import collections,csv,sys,hashlib,json,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
H,U,V='H','v6_unlinked','v6'
ARMS=H,U,V
PAIRS=((V,H),(U,H),(V,U))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p,seq):
    assert len(seq)>0
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='')as stream:
        wr=csv.DictWriter(stream,fieldnames=list(seq[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(seq)
def close(a,b,tol=1.e-11):
    assert abs(float(a)-float(b))<=tol,(a,b)
def stats(seq,by,skip=()):
    g=collections.defaultdict(list)
    for x in seq:g[tuple(x[k]for k in by)].append(x)
    acc=[]
    for u,group in g.items():
        info=dict(zip(by,u))
        info.update(n=len(group))
        for k in group[0]:
            if k in by or k in skip:continue
            info[k]=float(np.mean([r[k]for r in group]))
        acc.append(info)
    return acc
def policy(a,t,counts,mass,valid):
    z=counts[a][t]
    tp,fp=map(int,z.sum(axis=0));p=int(mass.sum());n=int(valid.sum())-p
    assert p==195487002 and n==8769305638
    neg=mass==0;assert neg.sum()==106
    return dict(r=tp/p,p=tp/(tp+fp),fpr=fp/n,dice_micro=2*tp/(p+tp+fp),
                flag_fraction=float((z[neg,1]>0).mean()),output=(tp+fp)/(p+n))
def selections(scores,k,mode):
    flat=scores.reshape(len(scores),256)
    if mode=='quota':
        return (np.argsort(-flat,axis=1,kind='stable')[:,:k]+256*np.arange(len(flat))[:,None]).ravel()
    assert mode=='pool'
    return np.argsort(-flat.ravel(),kind='stable')[:len(scores)*k]
def counts_for(idx,truth,valid):
    n=len(truth);weights=truth.ravel()[idx]
    y=truth.sum((1,2))
    pos=y>0;got=np.bincount(idx//256,weights=weights,minlength=n).astype('int64')
    assert len(idx)==len(set(idx))and (got<=y).all()
    return dict(reach=float((got[pos]>0).mean()),capture=got.sum()/y.sum(),hit=float((weights>0).mean()),
                reach10=float((got[pos]>=.1*y[pos]).mean()),blank=float((~pos[idx//256]).mean()),
                void=int((valid.ravel()[idx]==0).sum()),coverage=len(np.unique(idx//256))/n),got
def transitions(x,y,truth):
    pos=truth>0
    new,lost,both,miss=map(lambda cond:int((cond&pos).sum()),[(x>0)&(y==0),(y>0)&(x==0),(x>0)&(y>0),(x==0)&(y==0)])
    assert new+lost+both+miss==int(pos.sum())==374
    return dict(new=new,lost=lost,both=both,neither=miss,difference=(new-lost)/374,
                pixel_gain=float(np.maximum(x-y,0).sum()/truth.sum()),pixel_loss=float(np.maximum(y-x,0).sum()/truth.sum()))
def paired_interval(numer,denom,boot,point):
    est=numer.sum()/denom.sum()
    close(est,point)
    vals=(boot@numer)/(boot@denom)
    assert np.isfinite(vals).all() and vals.shape==(10000,)
    lo,hi=np.quantile(vals,[.025,.975])
    return dict(estimate=est,lo95=lo,hi95=hi)
def allocation(root,checks,store):
    # Within each resample, aggregate over all 15 fits before dividing by positives.
    e=[r for r in rows(root/'analysis/E/batch.csv')if r['q']=='5']
    e_ref={r['method']:r for r in rows(root/'analysis/E/macro.csv')if r['q']=='5'}
    out=[]
    for panel,n,rules,unit in [('CiF-480',480,checks,'photograph'),('CiF-1324',55,e,'file')]:
        w=np.random.default_rng(9187).multinomial(n,np.full(n,1./n),size=10000)
        for a in ARMS:
            agg={}
            if n==480:
                g=[r for r in rules if r['arm']==a]
                assert len(g)==15
                mass=g[0]['mass']; positive=mass>0
                chance=g[0]['chance']
                for m in ['quota','pool']:
                    values=np.stack([r[m]for r in g])
                    agg[m]=dict(capture=values.mean(axis=0),reach=(values>0).mean(axis=0))
                agg['uniform']=dict(reach=chance,capture=mass*5./256)
            else:
                ref=None
                for typ,label in [('quota','per_'+a),('pool',a)]:
                    mat=collections.defaultdict(list)
                    for r in rules:
                        if r['method']==label:mat[int(r['rank'])].append(r)
                    assert len(mat)==55 and all(len(v)==15 for v in mat.values())
                    def col(k):return np.array([np.mean([float(row[k])for row in mat[x]])for x in sorted(mat)])
                    mass=col('mass');positive=col('npos')
                    assert (int(mass.sum()),int(positive.sum()))==(404654687,829)
                    if ref is None:ref=mass,positive
                    assert np.array_equal(ref[0],mass)and np.array_equal(ref[1],positive)
                    agg[typ]=dict(reach=col('images'),capture=col('captured'))
                    close(agg[typ]['reach'].sum()/positive.sum(),e_ref[label]['reach'])
                    close(agg[typ]['capture'].sum()/mass.sum(),e_ref[label]['capture'])
                agg['uniform']=dict(reach=col('random_images'),capture=mass*5./256)
            for metric,denom in [('reach',positive),('capture',mass)]:
                for left,right in [('quota','uniform'),('quota','pool')]:
                    x,y=agg[left][metric],agg[right][metric]
                    l=float(x.sum()/denom.sum());r=float(y.sum()/denom.sum())
                    interval=paired_interval(x-y,denom,w,l-r)
                    out.append(dict(panel=panel,unit=unit,arm=a,metric=metric,first=left,second=right,x=l,y=r,**interval))
    table(store/'allocation.csv',out)
def run(root,pilot,store):
    data=HERE/'stream'
    plan=read(data/'plan.json')
    assert sha(HERE/'action_stream.py')==plan['entry']
    record=read(data/('pilot.json'if pilot else'run.json'))
    assert record['plan']==sha(data/'plan.json') and len(record['fits'])==(3 if pilot else 45)
    ref={(r['source'],int(r['seed']),r['arm']):r for r in rows(root/'analysis/C/model.csv')}
    timing=[];decomp=[];review=[];trans=[];checks=[];truth0=None;uid0=None
    for s in (plan['source'][:1]if pilot else plan['source']):
        for i in (range(1)if pilot else range(3)):
            counts={};t={};cells={}
            for a in ARMS:
                f=data/(s+'_'+str(i)+'_'+a+'.npz')
                assert sha(f)==record['fits'][f.name]
                r=ref[(s,i,a)]
                with np.load(f,allow_pickle=False)as z:
                    assert z['model'].item()==r['model']
                    counts[a]=dict(zip(z['thresholds'],z['counts'].transpose(1,0,2),strict=True))
                    t[a]=float(z['primary'].item())
                    close(t[a],r['threshold'])
                    cells[a]=z['cells']
                    valid=z['valid'];truth=z['truth'];uids=z['ids'].tolist()
                    if truth0 is None:truth0,uid0,valid0=truth,uids,valid
                    assert np.array_equal(truth0,truth)and np.array_equal(valid0,valid)and uids==uid0
                    assert len(set(uids))==480 and truth.shape==cells[a].shape==valid.shape==(480,16,16)
            mass=truth.sum((1,2));N=valid.sum((1,2))
            occ=(truth>0).sum((1,2));chance=np.array([1.-comb(256-int(x),5)/comb(256,5)for x in occ])
            for a in ARMS:
                assert set(counts[a])==set(t.values())|{.5}
                r=ref[(s,i,a)]
                values=policy(a,t[a],counts,mass,N)
                for k in ('fpr','p','r','dice_micro','flag_fraction'):close(values[k],r[k])
                timing.append(dict(source=s,seed=i,arm=a,threshold=t[a],**values))
            for a,b in PAIRS:
                x,y=t[a],t[b]
                xs,xy,ys,yx,xx5,yy5=[policy(arm,cut,counts,mass,N)for arm,cut in [(a,x),(a,y),(b,y),(b,x),(a,.5),(b,.5)]]
                for k in xs:
                    score=((xs[k]-yx[k])+(xy[k]-ys[k]))/2
                    cut=((xs[k]-xy[k])+(yx[k]-ys[k]))/2
                    delta=xs[k]-ys[k]
                    close(score+cut,delta)
                    if x==y:assert cut==0.
                    decomp.append(dict(source=s,seed=i,first=a,second=b,metric=k,first_threshold=x,second_threshold=y,different=int(x!=y),
                        ax=xs[k],ay=xy[k],by=ys[k],bx=yx[k],observed=delta,score=score,cutoff=cut,common_half=xx5[k]-yy5[k]))
            for k in [5,6]:
                chosen={}
                for mode in ['pool','quota']:
                    for a in ARMS:
                        values,arr=counts_for(selections(cells[a],k,mode),truth,valid)
                        chosen[a,mode]=arr
                        if mode=='pool':
                            for name in ('reach','capture'):close(values[name],ref[(s,i,a)][name+str(k)])
                        review.append(dict(source=s,seed=i,mode=mode,k=k,arm=a,**values))
                    for a,b in PAIRS:
                        trans.append(dict(source=s,seed=i,first=a,second=b,mode=mode,k=k,
                                    **transitions(chosen[a,mode],chosen[b,mode],mass)))
                for a in ARMS:
                    if k==5:checks.append(dict(arm=a,mass=mass,chance=chance,pool=chosen[a,'pool'],quota=chosen[a,'quota']))
                    trans.append(dict(source=s,seed=i,first=a,second=a,mode='quota_vs_pool',k=k,
                                       **transitions(chosen[a,'quota'],chosen[a,'pool'],mass)))
    for fn,seq,by in [('operating',timing,['arm']),('threshold',decomp,['first','second','metric']),
                      ('workload',review,['arm','k','mode']),('transitions',trans,['first','second','mode','k'])]:
        table(store/(fn+'_fits.csv'),seq)
        table(store/(fn+'.csv'),stats(seq,by,('source','seed')))
    if not pilot:allocation(root,checks,store)
    print('verified',len(timing),'fits,',len(decomp),'paired metric decompositions,',len(trans),'paired reach comparisons')
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]),'--pilot'in sys.argv,Path(sys.argv[2]))
