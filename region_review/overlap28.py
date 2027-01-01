"""At locked thresholds, compare all methods inside and outside the old teacher screens."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import maximum_filter
import sys,time
import numpy as np
from point_checks import priors
from point_checks.files import file_sha,read,verify
from policy28 import load,references,home
from paired_rule import at_level


def membership(k):
    fname=Path("teacher")/(k+".npz")
    info=read(fname.with_suffix(".json"))
    verify(fname,info["digest"])
    verify(home(k)/"index.json",info["index"])
    with np.load(fname) as f:
        x=f["binary"]
        names=f["names"]
    assert len(names)==5
    labels=np.zeros((len(x),256,256),dtype="u1")
    for s in range(5):labels|=np.unpackbits(x[:,s],axis=2)<<s
    return names,labels


def panel(k):
    inp=load(k,0)
    ref=Path("thresholds")/k/"d0.npz"
    verify(ref,read("thresholds/seal.json")["outputs"][k+"/d0.npz"])
    with np.load(ref) as f:
        cut=f["cut"];area=f["marked"]
    raw=priors.get(home(k))
    names,bits=membership(k)
    truth=references(inp)
    n=len(inp.rows)
    assert len(truth)==len(raw)==len(bits)
    # 32 vote patterns for distance <=4 and 32 for distance >4.
    pool=np.empty((n,3,6,2,64),dtype="i4")
    checks=np.zeros((n,2,32),dtype="i4")
    def one(i):
        b=bits[i]
        w=inp.weight[i]
        p=truth[i]
        q=inp.loc[i]
        a=inp.ans[i]
        marker=np.zeros_like(b)
        marker.ravel()[q.cell]=1
        for j,value in enumerate((1,0)):
            checks[i,j]=np.bincount(b.ravel()[q.cell[a==value]],minlength=32)
        far=maximum_filter(marker,9,mode="constant")==0
        z=(b+32*far.astype("u1")).ravel()
        def totals(sel):
            return np.stack([np.bincount(z,weights=(v*sel).ravel(),minlength=64)
                         for v in (p,w-p)]).astype("i4")
        pool[i,:,0]=totals(True)
        pool[i,:,1]=totals(raw[i].astype("f4").mean(0)>=0)
        for s in range(3):
            d,u=inp.code[i,s]
            dec=d>=0
            ctrl=at_level(dec,d,w>0,cut[i,s,1])[0]
            corr=u>=cut[i,s,4]
            rev=at_level(dec,u,w>0,cut[i,s,7])[0]
            for j,(idx,v) in enumerate(zip((0,1,4,7),(dec,ctrl,corr,rev))):
                pool[i,s,j+2]=totals(v)
                assert pool[i,s,j+2].sum()==area[i,s,idx]
    t=time.monotonic()
    with ThreadPoolExecutor(4)as workers:
        for j,_ in enumerate(workers.map(one,range(n))):
            if j%384==0:print(k,j,n,round(time.monotonic()-t,1),flush=True)
    out=Path("overlap")
    out.mkdir(exist_ok=True)
    path=out/(k+".npz")
    np.savez_compressed(path,pool=pool,checks=checks,teachers=names,lot=inp.lot)
    print(k,file_sha(path))


if __name__=="__main__":
    for k in sys.argv[1:]:panel(k)
