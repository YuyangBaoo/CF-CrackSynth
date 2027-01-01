"""Positive deletions for the operating control, same rule without learning, and full update."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
from scipy.ndimage import label
from point_checks.files import read,verify,file_sha,seq
from point_checks import checks
from paired_audit import area
from policy28 import home,file_path,HIST
from review_rule import N8,exposure
from paired_rule import PRICE,at_level

R=4
ARMS=[0,1,7]


def local_decision(a,b,valid,y,x,t):
    # Work on a window around the query. Outside the image is not valid.
    if b[R,R]<int(t):return 0
    if int(b[R,R])-int(t)>=PRICE*2:return 1
    ids,n=label(valid&(b>=int(t)),N8)
    j=ids[R,R]
    assert j>0
    shape=ids==j
    mass=int(b[shape].astype("i8").sum())-int(shape.sum())*int(t)
    if mass>=2*PRICE:return 1
    if ((y>R and shape[0].any()) or (x>R and shape[:,0].any()) or
        (y<255-R and shape[-1].any()) or (x<255-R and shape[:,-1].any())):
        return -1
    if mass<PRICE:return 0
    return int(not exposure(valid&(a>=0),ids,n)[j-1])


def slice_at(y,x):
    rows=np.arange(y-R,y+R+1)
    col=np.arange(x-R,x+R+1)
    return (np.ix_(np.clip(rows,0,255),np.clip(col,0,255)),
            (rows[:,None]>=0)&(rows[:,None]<256)&(col[None,:]>=0)&(col[None,:]<256))


def readings(a,b,v,y,x,c):
    return [int(a[R,R]>=0),local_decision(a,a,v,y,x,c[1]),local_decision(a,b,v,y,x,c[2])]


def check_patches():
    rng=np.random.default_rng(781)
    for j in range(128):
        y,x=rng.integers(0,256,2)
        v=rng.uniform(size=(256,256))>.1
        v[y,x]=True
        a,b=rng.integers(-2200,2201,size=(2,256,256),dtype="i2")
        c=rng.integers(-500,500,size=3)
        sl,ok=slice_at(y,x)
        pred=readings(a[sl],b[sl],v[sl]&ok,y,x,c)
        for s,q in enumerate((a,b),1):
            if pred[s]>=0:
                assert pred[s]==at_level(a>=0,q,v,c[s])[0][y,x]
    print("window check passed")


def run(k,stage):
    path=Path("tracking")/k
    path.mkdir(parents=True,exist_ok=True)
    src=home(k)
    rows=read(src/"index.json")["rows"]
    loc,ans=checks.get(src,"both-128-0",rows)
    n=len(loc)
    with np.load(f"thresholds/{k}/d0.npz") as ar:
        levels=ar["cut"][:,:,ARMS]
        pos=ar["positive"]
        marked=ar["marked"][:,:,ARMS]
    assert np.array_equal([a.sum() for a in ans],pos)
    offsets=np.r_[0,np.cumsum(pos)]
    audit=path/"entries.npz"
    if stage=="prepare":
        reuse=np.zeros((int(pos.sum()),3,3),dtype="i1")
        held=np.zeros_like(reuse)
        p=np.empty(len(held),dtype="f8")
        calls=defaultdict(int)
        for sl in seq(n,32):
            name=Path(f"windows/{k}/b{sl.start:04d}.npz")
            meta=read(name.with_suffix(".json"))
            verify(name,meta["digest"])
            assert meta["fits"]==[0,1,2]
            with np.load(name)as packet:
                assert np.array_equal(packet["count"],pos[sl])
                patch=packet["patch"]
            with np.load(file_path(k,0,sl.start))as raw:
                full=np.stack([np.stack((raw[f"base{s}"],raw[f"map{s}"]),1)for s in range(3)],1)
                if k in HIST or "withdraw0" in raw.files:
                    center=np.stack([raw[f"withdraw{s}"]for s in range(3)],1)
                    alt=patch[...,R,R]
                    delta=np.abs(center.astype("i4")-alt)
                    assert delta.max(initial=0)<=1
                    calls["paired_score_bins"]+=int(delta.size)
                    calls["roundoff"]+=int(np.count_nonzero(delta))
                    calls["zero_flips"]+=int(np.count_nonzero((center>=0)!=(alt>=0)))
                    cut=levels[sl,:,2]
                    tc=np.repeat(cut,pos[sl],axis=0)
                    calls["cut_flips"]+=int(np.count_nonzero((center[:,:,1]>=tc)!=(alt[:,:,1]>=tc)))
            for i in range(sl.start,sl.stop):
                available=area(loc[i])>0
                for r,u in enumerate(np.flatnonzero(ans[i])):
                    m=offsets[i]+r
                    p[m]=loc[i].pi[u]
                    y,x=divmod(int(loc[i].cell[u]),256)
                    coord,inside=slice_at(y,x)
                    v=available[coord]&inside
                    # The deleted native location is back in the target population.
                    v[R,R]=True
                    for s in range(3):
                        a,b=full[i-sl.start,s]
                        c=levels[i,s]
                        got=readings(a[coord],b[coord],v,y,x,c)
                        for arm,img in ((1,a),(2,b)):
                            if got[arm]==-1:
                                mask=available.copy()
                                mask[y,x]=True
                                got[arm]=int(at_level(a>=0,img,mask,c[arm])[0][y,x])
                                calls["reuse_expansions"]+=1
                        reuse[m,s]=got
                        a,b=patch[m-offsets[sl.start],s]
                        held[m,s]=readings(a,b,v,y,x,c)
        np.savez_compressed(audit,positive=pos,prob=p,withheld=held,reuse=reuse,
                            counters=np.array(sorted(calls)),tally=np.array([calls[a]for a in sorted(calls)]))
        print(k,dict(calls),"omitted expansions",int((held<0).sum()),flush=True)
        return
    with np.load(audit)as ar:
        vals={key:ar[key] for key in ar.files}
        p,held,reuse=ar["prob"],ar["withheld"],ar["reuse"]
    choice=np.argwhere(held<0)
    if len(choice):
        with np.load(path/"expanded.npz")as big:
            assert np.array_equal(big["choice"],choice)
            held[tuple(choice.T)]=big["result"]
    assert np.isin(held,(0,1)).all()
    w=(1-p)/p
    m=np.repeat(np.arange(n),pos)
    missed=np.zeros_like(marked,dtype="f8")
    wrong=missed.copy()
    for arr,data in ((missed,held),(wrong,reuse)):
        np.add.at(arr,m,(1-data)*w[:,None,None])
    vals["withheld"]=held
    out=path/"result.npz"
    np.savez_compressed(out,**vals,miss=missed,biased=wrong,extra=choice)
    print(k,file_sha(out),int(len(choice)),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="test":check_patches()
    else:
        for k in sys.argv[2:]:run(k,sys.argv[1])
