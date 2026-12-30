"""Loss sensitivity at fixed weights. Descriptive, post hoc, no training or scoring on test inputs.
Uses a sorted coupling and antitone coupling to bound admissible within-image assignments.
The extrema only apply to the chosen loss at fixed scores. No claim concerning recall follows.
"""
import numpy as np,sys,hashlib,time,os,itertools,json,gc
from pathlib import Path
from spatial_control import ROOT,HERE,V,U,m,tl,lc,anchors,matrix,scenes,torch
import intervention as it
OUT=HERE/'attainable'
def vector(x,y,hinge):
    if hinge:return torch.relu(x-y)
    return (x-y).abs()
def bounds(x,y,mask,hinge):
    b=len(x)
    tx=x.reshape(b,-1).double()+(.2 if hinge else 0.)
    ty=y.reshape(b,-1).double()
    ok=mask.reshape(b,-1)
    count=ok.sum(1)
    n=count.sum()
    # Each row is one image. Place masked slots at the end. A sum, not a
    # within-image average, preserves the batch weighting used for training.
    sx=torch.sort(tx.masked_fill(~ok,float('inf')),dim=1).values
    sy=torch.sort(ty.masked_fill(~ok,float('inf')),dim=1).values
    order=torch.arange(sy.shape[1],device=x.device)[None,:]
    valid=order<count[:,None]
    rev=torch.gather(sy,1,(count[:,None]-1-order).clamp_min(0))
    aligned=(vector(tx,ty,hinge)*ok).sum(1)
    lo=vector(sx,sy,hinge).masked_fill(~valid,0.).sum(1)
    hi=vector(sx,rev,hinge).masked_fill(~valid,0.).sum(1)
    # Exact product mean, computed independently via prefix sums.
    ind=torch.searchsorted(sy,sx)
    ps=torch.nn.functional.pad(sy.masked_fill(~valid,0.).cumsum(1),(1,0))
    a=sx.masked_fill(~valid,0.)
    total=a*ind-ps.gather(1,ind)
    if not hinge:
        total+=ps[:,-1:]-ps.gather(1,ind)-a*(count[:,None]-ind)
    expected=total.masked_fill(~valid,0.).sum(1)/count.clamp_min(1)
    for z in [aligned,expected]:
        assert bool(((lo<=z+2.e-7)&(z<=hi+2.e-7)).all())
    ar=torch.stack((aligned,expected,lo,hi),1).sum(0)/(n.double()+1.e-6)
    rec=dict(zip(['observed','average','low','high'],ar.cpu().tolist()))
    rec.update(n=int(n),images=int((count>0).sum()),flat=int(((hi-lo<1.e-9)&(count>0)).sum()))
    if hinge:
        # An entire group is affine when its two empirical ranges are separated.
        xlast=torch.gather(sx,1,(count-1).clamp_min(0)[:,None])[:,0]
        ylast=torch.gather(sy,1,(count-1).clamp_min(0)[:,None])[:,0]
        sep=((xlast<=sy[:,0])|(ylast<=sx[:,0]))&(count>0)
        rec.update(separated=int(sep.sum()))
        assert bool((hi[sep]-lo[sep]<1.e-8).all())
    return rec
def micro(device):
    rng=np.random.default_rng(20261229)
    ncheck=0;worst=0.
    for a in range(12):
        n=a%7
        q=rng.integers(0,5,8)/5
        p=rng.integers(0,6,8)/5
        ok=rng.permutation(8)<n
        if a==11:q[:]=.01;p[:]=.95
        for h in [True,False]:
            ans=bounds(*(torch.as_tensor(v,device=device)[None,:]for v in [q,p,ok]),h)
            vals=[]
            for perm in itertools.permutations(p[ok]):
                d=q[ok]+(.2 if h else 0.)-np.asarray(perm)
                vals.append((np.maximum(d,0.) if h else abs(d)).sum()/(n+1.e-6))
            actual=[vals[0],np.mean(vals),min(vals),max(vals)]
            fitted=[ans[k]for k in ['observed','average','low','high']]
            err=float(np.max(np.abs(np.subtract(actual,fitted))))
            assert err<2.e-12,err
            worst=max(worst,err);ncheck+=len(vals)
    return dict(count=ncheck,error=worst)
@torch.no_grad()
def observe(state,bank,old):
    net=m.model();net.load_state_dict(state,strict=True);net.to('cuda').eval()
    assert len(bank)==64
    res=[]
    for j in range(0,64,8):
        im,roi=it.collate(bank[j:j+8],'cuda')
        def native(k):return im[:,k].permute(0,3,1,2).contiguous().float()/255.
        x,y=net(native(0)).sigmoid(),net(native(1)).sigmoid()
        g,c,a=[roi[k]for k in ('placement','core','support')]
        for term,v,hit in [('outside',g&~a,False),('lift',c,True)]:
            obs=bounds(x,y,v,hit)
            spa=float(lc.same(x,y,v,hit));avg=float(lc.independent(x,y,v,hit,True))
            assert abs(spa-obs['observed'])<1.e-6 and abs(avg-obs['average'])<1.e-6
            if old is not None:
                record=old[len(res)]
                assert (j//8,term,obs['n'],spa,avg)==tuple(record[k] for k in ['group','term','n','paired','within'])
            res.append(dict(group=j//8,term=term,paired32=spa,within32=avg,**obs))
    return res
def run(mode,archive):
    assert mode in ('pilot','run')
    pilot=mode=='pilot'
    start=time.monotonic()
    plan=dict(posthoc=True,script=lc.sha(__file__),order='Original 64 accepted inputs, eight consecutive batches of eight. Each domain uses its original batch denominator. No reference masks of target images used.',arms=[U,V],summary='Unweighted means across batches, runs and transfers. Report ratios after averaging. Compare with fixed-score extrema. Do not infer bounds on accuracy.')
    if pilot:tl.dump(OUT/'plan.json',plan)
    assert plan==tl.read(OUT/'plan.json')
    key=lc.sha(OUT/'plan.json')
    if not pilot:
        first=tl.read(OUT/'pilot.json')
        assert key==first['plan'] and len(first['files'])==1
        assert all(lc.sha(OUT/f)==v for f,v in first['files'].items())
    checks={d:micro(d)for d in ('cpu','cuda')}
    print('permutation checks',checks,flush=True)
    done={}
    raw,z=m.open_archive(archive)
    with raw,z:
        for b in (['A'] if pilot else ['A','B']):
            for s in (m.D[:1] if pilot else m.D):
                anchors.setup(0)
                ids,xy=matrix.samples(z,s,labeled=True)
                pre=matrix.anchors_for(z,s,b,ROOT/'A')
                xt=list(m.D)+(['deepcrack','cif']if b=='A' else [])
                for t in (m.D[1:2] if pilot else xt):
                    if s==t:continue
                    hist=t in m.D
                    base=(ROOT/'deep'if t=='deepcrack'else ROOT)/'models'
                    loc=tl.route(base,b,s,t)
                    path=tl.route(OUT,b,s,t)
                    bank=None
                    for i in range(1 if pilot else 3):
                        file=path/(str(i)+'.json')
                        isp=(b=='A'and s==m.D[0]and t==m.D[1]and i==0)
                        ref=tl.read(tl.route(ROOT/'links',b,s,t)/(str(i)+'.json'))if hist else None
                        if not file.exists():
                            assert isp==pilot
                            if bank is None:
                                if t=='cif':tid,tx=matrix.cache_cif(ROOT/'cif_rgb')
                                elif t=='deepcrack':
                                    with np.load(ROOT/'deep/train_rgb.npz')as inp:tid,tx=inp['ids'].tolist(),inp['rgb']
                                else:tid,tx=matrix.samples(z,t)
                                anchors.setup(0)
                                bank,log=scenes.bank(tx,tid,xy[1],ids,pre,K=64,random_order=False)
                                log['summary']=scenes.summary(bank,log,64)
                                assert log==tl.read(loc/'rank.json')
                                del tid,tx
                            rec={}
                            for arm in [U,V]:
                                saved=tl.read(loc/arm/file.name)
                                assert saved['bank']==log['digest']and saved['failure']is None
                                h=saved['model']
                                if ref:assert ref['records'][arm]['training']['sha256']==h
                                anchors.setup(i)
                                state=tl.get_state(base,h)
                                rec[arm]=dict(model=h,diagnostics=observe(state,bank,ref['checks'][arm]if ref else None))
                                del state
                            tl.dump(file,dict(plan=key,source=s,target=t,seed=i,branch=b,bank=log['digest'],records=rec))
                        res=tl.read(file)
                        assert res['plan']==key and len(res['records'])==2
                        for arm in [U,V]:assert res['records'][arm]['model']==tl.read(loc/arm/file.name)['model']
                        done[file.relative_to(OUT).as_posix()]=lc.sha(file)
                        print('verified',len(done),b,s,t,i,round(time.monotonic()-start,2),flush=True)
                    del bank
                    torch.cuda.empty_cache()
                    gc.collect()
                del xy,pre
    assert len(done)==(1 if pilot else 150)
    tl.dump(OUT/(mode+'.json'),dict(plan=key,files=done,checks=checks))
if __name__=='__main__':
    assert __debug__
    run(sys.argv[2],Path(sys.argv[3]))
