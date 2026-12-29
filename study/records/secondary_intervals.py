"""Secondary fixed-rule sensitivity only. No selection or new predictions.
Resample the same parent multiplicities for all fitted models and both methods.
Scores are model-specific means before averaging. Arrays start with the point.
"""
from pathlib import Path
import argparse,numpy as np
import aggregate as ag
from aggregate import D,K,read,write,stat
def matrix(groups,seed,n=2000):
    keys=sorted(set(groups));k=len(keys)
    lookup={g:i for i,g in enumerate(keys)}
    v=np.random.default_rng(seed).multinomial(k,[1/k]*k,size=n)
    w=np.vstack([np.ones((1,k),dtype='float64'),v])
    return w[:,[lookup[g] for g in groups]]
def div(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
def arrays(images,area):
    x=np.asarray(images,dtype='float64')
    p,y,o,d,c,f=x.T
    assert (np.minimum(p,y)>=o).all() and (o>=0).all()
    assert np.array_equal(np.isnan(d),p+y==0) and np.array_equal(np.isnan(c),p+y==0)
    tp=o;fp=p-o
    assert np.allclose(np.nan_to_num(d),np.divide(2*o,np.maximum(1,p+y)))
    every=np.ones(len(x));positive=(y>0).astype(float);empty=1.-positive
    out={'dice':(np.nan_to_num(d),np.isfinite(d)),'cldice':(np.nan_to_num(c),np.isfinite(c)),'bf1':(np.nan_to_num(f),np.isfinite(f)),
         'dice_positive':(np.nan_to_num(d)*positive,positive),'cldice_positive':(np.nan_to_num(c)*positive,positive),
         'bf1_positive':(np.nan_to_num(f)*positive,positive*np.isfinite(f)),
         'dice_include_both_empty_as_one':(np.nan_to_num(d,nan=1.),every),
         'flagged_empty_share':(empty*(p>0),empty),
         'dice_micro':(2*o,p+y),'fpr':(fp,area-y),'p':(tp,p),'r':(tp,y)}
    return out
def external_arrays(op):
    t,f,y,n=np.array(op,dtype='float64').T
    assert ((t<=y)&(f<=n)&(y>=0)&(n>=0)).all()
    return {'dice_micro':(2*t,t+f+y),'fpr':(f,n),'p':(t,t+f),'r':(t,y),
            'flagged_empty_share':((y==0)&(f>0),y==0)}
def pool(items,weights):
    keys=list(items[0])
    data=np.asarray([[x[k] for k in keys] for x in items],dtype='float64')
    assert len(weights.shape)==2 and weights.shape[1]==data.shape[3] and data.shape[2]==2
    summed=(data.reshape(-1,data.shape[-1])@weights.T).reshape(len(items),len(keys),2,len(weights))
    metrics=div(summed[:,:,0,:],summed[:,:,1,:])
    return {k:metrics[:,j] for j,k in enumerate(keys)}
def run(root,out,b):
    external=b=='C'
    labels=['anchor','H','H_edge','v6_unlinked','v6','st']
    if b!='B':labels+=['probe','ridge','photo','probe_H','angular','permuted']
    if b=='A':labels+=['net_only','fixed_width','pyramid','native_mean']
    pairs=[tuple(x)for x in ag.cfg()['cif']['contrasts']]
    pairs+=[('v6','anchor'),('v6','st'),('probe','photo'),('probe','st'),('probe','pyramid'),('probe','net_only'),('probe','fixed_width'),('probe','v6'),('probe','native_mean'),('angular','permuted'),('H','anchor'),('H_edge','H'),('v6_unlinked','H_edge')]
    pairs=[p for p in pairs if set(p)<=set(labels)]
    out=out/b;path=root/'retrospective_scores';targets=['cif'] if external else D
    blocks={};observed=[]
    for j,t in enumerate(targets):
        if external:
            cohort=read(root/'panelcache'/'ready.json')['items']
            groups=[x['meta']['uid'] for x in cohort]
        else:
            groups=read(path/(t+'_sample.json'))['parents']
        weights=matrix(groups,9187+j)
        info=[];data=[]
        for s in D:
            if s==t:continue
            for k in K:
                for a in labels:
                    key=dict(source=s,target=t,arm=a,seed=k)
                    if external:
                        p=root/'panelresults'/f'{s}_{k}_{a}.json';d=read(p)
                        assert d['scope']==t=='cif' and d.get('target',t)==t
                        d=dict(d,target=t)
                        with np.load(p.with_suffix('.stats.npz'),allow_pickle=False) as z:
                            data.append(external_arrays(z['operating']))
                    else:
                        p=path/b/f'{s}_to_{t}'/f'{a}_{k}.json';d=read(p)
                        data.append(arrays(d['images'],256*256))
                    assert all(d[h]==key[h] for h in key)
                    info.append((key,ag.flat(d,'cif' if external else 'hist')))
        result=pool(data,weights)
        for i,(key,orig) in enumerate(info):
            row=dict(branch=b,**key,**{m:v[i,0] for m,v in result.items()})
            for col in ['dice_micro','fpr','p','r']+([] if external else ['dice','cldice','bf1']):
                assert np.isclose(row[col],orig[col] if orig[col] is not None else np.nan,equal_nan=True)
            observed.append({k:v if not isinstance(v,float) or np.isfinite(v) else None for k,v in row.items()})
        blocks[t]={}
        for a in labels:
            sel=[i for i,(meta,_) in enumerate(info) if meta['arm']==a]
            blocks[t][a]={m:v[sel].mean(axis=0) for m,v in result.items()}
    write(out/'secondary_threshold_runs.csv',observed)
    records=[]
    for name,these in ([('all',targets)]+([] if external else [(t,[t]) for t in D]+[('without_crack500',[t for t in D if t!='crack500'])])):
        for a,c in [(a,None) for a in labels]+pairs:
            for metric in blocks[these[0]][a]:
                x=[blocks[t][a][metric]-(blocks[t][c][metric] if c else 0) for t in these]
                if not all(np.isfinite(w[0]) for w in x):continue
                z=stat(x,2000)
                records.append(dict(branch=b,scope=name,first=a,second=c,metric=metric,**z))
    write(out/'secondary_threshold_intervals.csv',records)
    print(b,'models',len(observed),'descriptive summaries',len(records))
def test():
    sample=[[10,10,5,.5,.4,.25],[0,0,0,None,None,None],[1,0,0,0.,0.,0.],[4,4,4,1.,1.,1.]]
    x=arrays(sample,100);w=matrix(['a','b','b','c'],9187,20)
    m=pool([x,x],w)
    assert np.allclose(m['dice'][0],m['dice'][1],equal_nan=True) and np.isclose(m['dice'][0,0],.5)
    assert np.allclose(m['dice_positive'][0,0],.75) and np.allclose(m['flagged_empty_share'][1,0],.5)
    assert np.isclose(m['dice_include_both_empty_as_one'][0,0],.625) and np.all(w[:,1]==w[:,2])
    assert np.allclose(m['r'][1,0],9/14)
    e=pool([external_arrays([[5,5,10,90],[0,0,0,100],[0,1,0,100],[4,0,4,96]])],w)
    for k in e:assert np.allclose(e[k][0],m[k][0],equal_nan=True)
    print('secondary paired threshold metrics tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('branch',choices=['A','B','C','test'])
    p.add_argument('root',type=Path,nargs='?',default=Path('.'));p.add_argument('out',type=Path,nargs='?',default=Path('analysis'))
    a=p.parse_args();test() if a.branch=='test' else run(a.root,a.out,a.branch)
