"""Independent CPU aggregation of the fixed image-intensity ranking."""
from pathlib import Path
import sys
from operating_check import read,sha,rows,table,close,stats
from spatial_check import SOURCES
import numpy as np
HERE=Path(__file__).resolve().parent
def calculate(idx,code,v):
    n=int(idx.max())+1
    assert np.array_equal(np.unique(idx),np.arange(n))
    assert len(np.unique(idx.astype(np.int64)*65536+code))==len(code)
    neg,pos=[np.bincount(code,weights=c,minlength=65536)for c in v.T]
    N,P=int(neg.sum()),int(pos.sum())
    assert P>0 and N>0
    occupied=np.flatnonzero(neg+pos)[::-1]
    x,y=neg[occupied],pos[occupied]
    fp,tp=np.cumsum(x),np.cumsum(y)
    j=np.flatnonzero(fp>.01*N)[0]
    last=(fp[j-1]if j else 0.)
    ratio=(.01*N-last)/x[j]
    assert 0<=ratio<1
    total=(tp[j-1]if j else 0.)+ratio*y[j]
    ap=np.sum(y/P*tp/(fp+tp))
    boundary=occupied[j]
    mask=(code>boundary).astype(float)+ratio*(code==boundary)
    per_pos=np.bincount(idx,weights=v[:,1])
    per_all=np.bincount(idx,weights=v.sum(1))
    per_pred=np.bincount(idx,weights=v.sum(1)*mask)
    hits=np.bincount(idx,weights=v[:,1]*mask)
    close(hits.sum()/P,total/P)
    close((per_pred.sum()-hits.sum())/N,.01)
    assert np.all(per_all>0)
    expected=(per_pred*per_pos/per_all).sum()/P
    return dict(images=n,bins=len(occupied),positive=P,negative=N,r1=total/P,p1=total/(total+.01*N),ap=ap,
                image_random=expected,rank_difference=total/P-expected,prevalence=P/(P+N),boundary=boundary,interpolation=ratio)
def dark(base,store):
    folder=HERE/'dark'
    key=sha(folder/'plan.json')
    assert read(folder/'plan.json')['code']==sha(HERE/'dark_control.py')
    run=read(folder/'run.json')
    assert run['plan']==read(folder/'pilot.json')['plan']==key and len(run['files'])==7
    detail=[];full=[]
    for target in SOURCES+['cif','deepcrack']:
        series='C'if target=='cif'else'D'if target=='deepcrack'else'A'
        f=folder/(target+'.npz')
        assert sha(f)==run['files'][f.name]
        with np.load(f,allow_pickle=False)as z:
            assert z['plan'].item()==key
            ids=z['ids'].tolist();assert len(set(ids))==len(ids)
            result=calculate(z['img'],z['bins'],z['counts'])
        assert len(ids)==result['images']
        if series!='C':assert result['bins']<=766
        data=[x for x in rows(base/'analysis'/series/'model.csv')if x['target']==target and x['arm']=='v6' and x['branch']==('C' if series=='C'else 'A')]
        assert len(data)==(12 if series=='A'else 15)
        for r in data:
            assert int(float(r['positives']))==result['positive']
            assert int(float(r['negatives']))==result['negative']
        detail.append(dict(series=series,target=target,**result))
    table(store/'dark_targets.csv',detail)
    table(store/'dark.csv',stats(detail,['series'],['target','images','positive','negative','boundary','interpolation','bins']))
    print('Validated fixed darkness in',sum(v['images']for v in detail),'images from seven targets')
if __name__=='__main__':
    assert __debug__
    dark(Path(sys.argv[1]),Path(sys.argv[2]))
