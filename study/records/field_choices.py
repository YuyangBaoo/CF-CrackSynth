"""All choices are functions of scores alone. Use native cell identities.
For the per-photo comparators, simple highest q per image regardless of batch ranks.
Outcomes count annotated pixels and cells. Fully void cells remain in the budget."""
from field_plan import *
import review_choice as jc,coverage_choice as fc, review_comparators as ctrl
def choose(scores,q):
    assert set(scores)==set(MODES)
    n=len(scores['anchor']);k=q*n
    assert n>0 and q in BUDGET
    picks={}
    for m in MODES:
        v=scores[m]
        assert v.shape==(n,256) and np.isfinite(v).all()
        picks[m]=np.argsort(-v.ravel(),kind='stable')[:k]
        ii=np.argsort(-v,axis=1,kind='stable')[:,:q]
        picks['per_'+m]=(ii+np.arange(n)[:,None]*256).ravel()
    g=np.arange(n*256)//256
    a,b=picks['anchor'],picks['probe']
    picks['merge']=jc.interleave(a,b)
    picks['split']=jc.even_split(a,b)
    picks['protected'],j=jc.choose(a,b,g)
    picks['footprint'],f=fc.retain(a,b,g)
    picks['spread_split'],picks['spread_union']=ctrl.coverage(a,b)
    assert list(sorted(picks))==sorted(NAMES)
    cert={}
    for name,sel in picks.items():
        assert len(set(sel))==len(sel)==k
        u,v=jc.risk(a,b,sel,g)
        if name=='footprint':
            assert (u,v)==(f['worst_cards'],f['worst_images'])
        assert u>=j['worst_cards']==f['worst_cards']
        if u==f['worst_cards']:assert v>=j['worst_images']
        lost=[]
        for ref in (a,b):
            hits=set(ref)&set(sel)
            lost.append(len({g[x] for x in ref}-{g[x] for x in hits}))
        cert[name]=dict(card_bound=int(u),image_bound=int(v),lost_a=lost[0],lost_p=lost[1],
                             represented=len(set(g[sel])),full_both=int(max(lost)==0),d=int(f['disagree']))
    return picks,cert
def random_hits(positive,q):
    """E photo hit count for independent simple random samples of size q."""
    r=np.ones(len(positive))
    for j in range(q):r*=np.maximum(0,256-positive-j)/(256-j)
    return float((1-r).sum())
def outcomes(picks,cert,counts,q):
    def val(k):return counts[k].astype(np.int64).ravel()
    y=val('union');v=val('valid');a=val('total')
    n=len(y)//256;pos=y.reshape(n,256).sum(1);k=q*n
    assert len(y)==256*n and np.all((y>=0)&(y<=v)&(v<=a)) and (a>0).all()
    class2=val('class2');class3=val('class3')
    assert np.all((class2<=y)&(class3<=y))
    n2=(class2.reshape(n,256).sum(1)>0).sum();n3=(class3.reshape(n,256).sum(1)>0).sum()
    def by(ids,values):
        return np.bincount(ids[values[ids]>0]//256,minlength=n)>0
    def area(ids):
        m=np.zeros(n,dtype=np.int64);np.add.at(m,ids//256,y[ids]);return m
    def hits(s):return int((y[s]>0).sum()),int(by(s,y).sum())
    ideal=np.maximum(hits(picks['anchor']),hits(picks['probe']))
    count=int((pos>0).sum());rr=random_hits((y.reshape(n,256)>0).sum(1),q)
    for name in NAMES:
        s=np.asarray(picks[name])
        assert s.min()>=0 and s.max()<len(y)
        chosen=area(s)
        h,i=hits(s)
        assert (chosen>0).sum()==i and chosen.sum()==y[s].sum()
        assert ideal[0]-h<=cert[name]['card_bound'] and ideal[1]-i<=cert[name]['image_bound']
        yield dict(method=name,q=q,n=n,slots=k,npos=count,mass=int(y.sum()),mass2=int(class2.sum()),mass3=int(class3.sum()),
             pos2=int(n2),pos3=int(n3),area=int(a.sum()),hits=h,images=i,images2=int(by(s,class2).sum()),images3=int(by(s,class3).sum()),
             images10=int(((10*chosen>=pos)&(pos>0)).sum()),captured=int(chosen.sum()),budget_area=int(a[s].sum()),
             blank=int((pos[s//256]==0).sum()),void=int((v[s]==0).sum()),loss_cards=int(ideal[0]-h),loss_imgs=int(ideal[1]-i),
             random_images=rr,random_hits=float((y>0).sum()*q/256),**cert[name],
             selection_sha=hashlib.sha256(np.asarray(sorted(s),dtype='<i8').tobytes()).hexdigest())
def test():
    from field_cache import cells
    r=np.random.default_rng(183)
    for n in [1,2,7,29]:
        for _ in range(3):
            masks=[r.choice([0,1,2,3,8],size=(41,53),p=[.86,.04,.02,.02,.06]).astype(np.uint8) for i in range(n)]
            masks[0][:]=0
            c=[cells(z) for z in masks];counts={k:np.stack([a[k] for a in c]).reshape(n,256) for k in c[0]}
            scores={m:r.integers(0,7,size=(n,256)).astype(float) for m in MODES}
            for q in BUDGET:
                p,f=choose(scores,q)
                data={a['method']:a for a in outcomes(p,f,counts,q)}
                assert len(data)==18
                for m in MODES:
                    assert data['per_'+m]['represented']==n
                    assert data['per_'+m]['blank']==(n-data[m]['npos'])*q
                assert (data['footprint']['card_bound']==data['split']['card_bound']==
                      data['protected']['card_bound']==data['spread_split']['card_bound'])
    assert abs(random_hits(np.array([0,1,256]),5)-1-5/256)<1.e-10
    print('tied scores, blank inputs and partial voids: 432 decisions verified')
if __name__=='__main__':test()
