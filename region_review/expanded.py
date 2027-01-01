"""Resolve open connected components by evaluating the full omitted map."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
import torch
from point_checks import prediction
from point_checks import route_maps as rm
from point_checks.files import read,verify
from paired_audit import area
from paired_rule import at_level
from policy28 import home
from windows28 import inputs,load,decode
from withdraw28 import ARMS,slice_at,R


@torch.inference_mode()
def resolve(models,k):
    enc,fitted=models
    path=Path("tracking")/k
    with np.load(path/"entries.npz") as parts:
        choice=np.argwhere(parts["withheld"]<0)
        positive=parts["positive"]
    if not len(choice):
        print(k,"no expansion",flush=True)
        return
    offsets=np.r_[0,np.cumsum(positive)]
    rows,x,prior,loc,t=inputs(home(k))
    with np.load(f"thresholds/{k}/d0.npz")as ar:
        thresholds=ar["cut"][:,:,ARMS]
    decision=np.full(len(choice),-1,dtype="i1")
    delta=np.zeros((len(choice),2),dtype='i4')
    for n,(r,s,j) in enumerate(choice):
        i=int(np.searchsorted(offsets[1:],r,"right"))
        first=(i//4)*4
        idx=slice(first,min(first+4,len(x)))
        rgb,z=np.array(x[idx]),np.array(prior[idx])
        f=prediction.prepare_features(rgb,z,"cuda")
        q=i-first
        context=rm.embed(enc,rgb)
        c=prediction.pack(loc[idx],t[idx],"cuda")
        p=torch.as_tensor(z.astype("f4").mean(1),device="cuda")
        v=int(np.flatnonzero(t[i])[r-offsets[i]])
        args=(enc.model,*fitted[int(s)],[a[q:q+1]for a in context],f[q:q+1],p[q:q+1],c.cell[q,:len(t[i])],
              c.y[q,:len(t[i])])
        group=np.flatnonzero(t[i])
        order=(int(r)-offsets[i])%24
        lo=r-offsets[i]-order
        req=torch.as_tensor(group[lo:lo+24],device="cuda")
        # Keep the decoder batch identical to the neighborhood calculation.
        a,b=decode(*args,req,dense=True)[order]
        window=Path(f"windows/{k}/b{i//32*32:04d}.npz")
        verify(window,read(window.with_suffix(".json"))["digest"])
        with np.load(window) as w:
            saved=w["patch"][r-offsets[i//32*32],s]
        y,x0=divmod(int(loc[i].cell[v]),256)
        coord,valid=slice_at(y,x0)
        ref=np.stack((a[coord],b[coord]))
        delta[n]=np.max(np.abs(ref.astype("i4")-saved),axis=(1,2))
        assert delta[n].max()<=1
        # Use precisely the original window on the queried cells.
        for dest,orig in zip((a,b),saved):dest[coord]=orig
        mask=area(loc[i])>0
        mask[y,x0]=True
        flag=at_level(a>=0,(a if j==1 else b),mask,int(thresholds[i,s,j]))[0]
        decision[n]=flag[y,x0]
    assert np.isin(decision,[0,1]).all()
    np.savez_compressed(path/"expanded.npz",choice=choice,result=decision,delta=delta)
    print(k,len(choice),delta.max(),decision.sum(),flush=True)


if __name__=="__main__":
    models=None
    for panel in sys.argv[1:]:
        with np.load(Path("tracking")/panel/"entries.npz")as z:
            if not (z["withheld"]<0).any():
                print(panel,"complete without expansion")
                continue
        if models is None:models=load(Path("common_mask/../data"),[0,1,2])
        resolve(models,panel)
