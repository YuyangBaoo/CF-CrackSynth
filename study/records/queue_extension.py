"""Secondary, rank-only workload guard, defined after validation and before historical test scoring.
No model parameters change. This code only combines the two already declared
readouts, and never queries the external panel. Label-free selection is separate.
"""
import numpy as np,json,sys,hashlib,time
from pathlib import Path
from collections import defaultdict
def sort_cards(x):
    if x.ndim!=3 or x.shape[1:]!=(16,16) or not np.isfinite(x).all():raise ValueError('finite scores')
    return np.argsort(-x.ravel(),kind='stable')
def merge(a,b):
    """Sort by better rank, then worse rank, then the original card order."""
    if len(a)!=len(b) or len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b):raise ValueError('rankings')
    k=np.arange(len(a));x=np.empty_like(k);y=np.empty_like(k)
    x[a]=k;y[b]=k
    return np.lexsort((k,np.maximum(x,y),np.minimum(x,y)))
def report(a,b,gt):
    k=merge(a,b)
    n=len(gt)
    counts=gt.ravel()
    if counts.sum()==0:raise ValueError('no positive labels')
    imgs=(gt.sum((1,2))>0)
    def metrics(ids):
        y=counts[ids]
        yes=ids[y>0]//256
        return dict(cards=len(ids),captured=int(y.sum()),capture=float(y.sum()/counts.sum()),
                   reached=len(set(yes.tolist())),reach=float(np.unique(yes).size/imgs.sum()),
                   zero=int((y==0).sum()),empty=int((~imgs[ids//256]).sum()),
                   sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
    out={}
    for cfg in (5,6):
        size=cfg*n
        q=size//2
        union=np.union1d(a[:q],b[:q])
        assert len(union)<=size and np.isin(union,k[:size]).all()
        row={key:metrics(ids) for key,ids in [('adaptive',a[:size]),('fine',b[:size]),('joint',k[:size]),
               ('adaptive_half',a[:q]),('fine_half',b[:q]),('guaranteed_prefix_union',union)]}
        for key in ('capture','reach'):
            assert row['joint'][key]>=max(row['adaptive_half'][key],row['fine_half'][key])
        out[str(cfg)]=row
    return out
def validate():
    import itertools
    for n in range(1,8):
        a=np.arange(n)
        for x in itertools.permutations(a):
            b=np.array(x)
            k=merge(a,b)
            for budget in range(1,n+1):
                m=budget//2
                assert set(k[:budget])>=set(a[:m])|set(b[:m])
    for n in (1,3,10,100):
        rng=np.random.default_rng(n)
        x=np.ones((n,16,16))
        y=rng.normal(size=x.shape)
        gt=rng.integers(0,5,size=x.shape)
        report(sort_cards(x),sort_cards(y),gt)
        a=sort_cards(y)
        np.testing.assert_array_equal(a,merge(a,a))
    print('all relative orders through 7 cards, every budget and larger tied sets passed')
def run(core,archive,models,out,role='test'):
    sys.path.insert(0,str(core))
    import trainlab as tl,material as m,matrix,observer,ruler,reviewload as rl,anchors
    assert role=='test'
    raw,z=m.open_archive(archive)
    out.mkdir(exist_ok=True,parents=True)
    with raw,z:
        for t in m.D:
            ids,(x,y)=matrix.samples(z,t,role,labeled=True)
            counts=y.reshape(len(x),16,16,16,16).sum((2,4))
            for s in m.D:
                if s==t:continue
                folder=tl.route(models,'A',s,t)
                keys=tl.read(folder/'complete.json')['analytic']
                for seed in tl.SEEDS:
                    fp=out/(s+'_to_'+t+'_'+str(seed)+'.json')
                    if fp.exists():continue
                    r=tl.read(folder/'observer'/(str(seed)+'.json'))
                    anchors.setup(seed)
                    net=ruler.prepnet(tl.get_state(models,r['model']))
                    specs=observer.coeff(r['estimate'],keys)
                    scores=defaultdict(list)
                    for i in range(0,len(x),8):
                        pred=observer.pred_batch(net,m.image_tensor(x[i:i+8],'cuda'),specs)
                        for k in ('probe','fixed_width'):
                            scores[k].extend(rl.scores_batch(pred[k].cpu().numpy()))
                    a,b=[sort_cards(np.stack(scores[k])) for k in ('probe','fixed_width')]
                    tl.dump(fp,dict(source=s,target=t,seed=seed,scope='retrospective',result=report(a,b,counts)))
                print('done',s,t,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:validate()
    else:run(*map(Path,sys.argv[1:5]))
