"""Instrument the neighborhood of each withdrawn positive check.
Only color data, image priors, pre-selected sites and their replies are read.
"""
from types import SimpleNamespace
from pathlib import Path
import argparse
import time
import numpy as np
import torch
from point_checks import checks,inventory,prediction,sam_train
from point_checks import route_maps as rm
from point_checks.design import SEEDS
from point_checks.files import read,seq,file_sha,save,verify
from point_checks.withdrawal import remove
from coherent import load,update,stored

RADIUS=4


def addresses(centers):
    dr=torch.arange(-RADIUS,RADIUS+1,device=centers.device)
    y=centers[:,None,None]//256 + dr[None,:,None]
    x=centers[:,None,None]%256 + dr[None,None,:]
    return (y.clamp(0,255)*256+x.clamp(0,255)).flatten(1)


def decode(model,dec,head,feats,f,prior,cell,labels,requests,check=False,dense=False):
    n=len(requests)
    centers=cell[requests]
    ci,yi=remove(cell,requests),remove(labels,requests)
    prior=prior.expand(n,-1,-1)
    tokens=sam_train.inputs(model,prior,ci,yi,image_only=ci.shape[1]==0)
    raw=sam_train.decode(dec,[a.expand(n,-1,-1,-1) for a in feats],tokens)
    if not ci.shape[1]:
        ci=torch.full((n,1),-1,device=cell.device)
        yi=torch.zeros((n,1),dtype=labels.dtype,device=cell.device)
    replies=prediction.Readings(ci,yi,torch.zeros_like(yi))
    prof=f.expand(n,-1,-1,-1)
    if dense:
        return stored(torch.stack((raw,update(head,prof,raw,replies)),1))
    index=addresses(centers)
    first=raw.flatten(1).gather(1,index)
    second=update(head,prof,raw,replies,index)
    vals=stored(torch.stack((first,second),1)).reshape(n,2,2*RADIUS+1,2*RADIUS+1)
    if check:
        other=stored(update(head,prof,raw,replies).flatten(1).gather(1,index)).reshape(n,2*RADIUS+1,2*RADIUS+1)
        diff=abs(vals[:,1].astype('i4')-other)
        print("dense-check",len(diff),int(diff.max()),int((diff!=0).sum()),int((diff[:,RADIUS,RADIUS]!=0).sum()),flush=True)
        assert diff.max()<=1
    return vals


@torch.inference_mode()
def patch_batch(models,rgb,prior,sites,answers,test=False):
    enc,fitted=models
    feats=rm.embed(enc,rgb)
    prof=prediction.prepare_features(rgb,prior,"cuda")
    c=prediction.pack(sites,answers,"cuda")
    p=torch.as_tensor(prior.astype("f4").mean(1),device="cuda")
    runs=[]
    for s,(dec,head) in fitted.items():
        out=[]
        for i,ans in enumerate(answers):
            request=np.flatnonzero(ans)
            for q in seq(len(request),24):
                v=decode(enc.model,dec,head,[a[i:i+1] for a in feats],prof[i:i+1],p[i:i+1],
                         c.cell[i,:len(ans)],c.y[i,:len(ans)],
                         torch.as_tensor(request[q],device="cuda"),test and not out)
                out.append(v)
        w=2*RADIUS+1
        runs.append(np.concatenate(out) if out else np.empty((0,2,w,w),"i2"))
    return np.stack(runs,1)


def inputs(home):
    rows,x=inventory.load(home)
    prior=np.load(home/"prior.npy",mmap_mode="r")
    a,b=checks.get(home,"both-128-0",rows)
    return rows,x,prior,a,b


def run(args):
    fits=list(map(int,args.fits))
    models=load(args.data,fits)
    count=total=0
    start=time.monotonic()
    for k in args.panel:
        home=args.surveys/k
        rows,x,prior,loc,t=inputs(home)
        for sl in seq(len(rows),32):
            if sl.start//32 % args.shards!=args.shard:
                continue
            fn=args.output/k/f"b{sl.start:04d}.npz"
            if fn.is_file():
                verify(fn,read(fn.with_suffix(".json"))["digest"])
                continue
            fn.parent.mkdir(exist_ok=True,parents=True)
            parts=[]
            for piece in seq(sl.stop-sl.start,4):
                q=slice(sl.start+piece.start,sl.start+piece.stop)
                parts.append(patch_batch(models,np.array(x[q]),np.array(prior[q]),
                                         loc[q],t[q],count==0 and args.check and not parts))
            values=np.concatenate(parts)
            who=np.array([np.count_nonzero(ans)for ans in t[sl]],dtype="i4")
            assert len(values)==sum(who)
            if args.paired is not None:
                name=(args.paired/k/("draw0" if args.draw else "")/fn.name)
                with np.load(name) as r:
                    v1=np.stack([r[f"withdraw{s}"]for s in fits],1)
                delta=abs(v1.astype("i4")-values[...,RADIUS,RADIUS])
                if delta.any():
                    print("center-roundoff",k,sl.start,int(delta.max()),int((delta!=0).sum()),flush=True)
                assert delta.max(initial=0)<=1
            temp=fn.with_suffix(".tmp.npz")
            np.savez_compressed(temp,count=who,patch=values)
            save(fn.with_suffix(".json"),dict(digest=file_sha(temp),n=len(who),positive=len(values),fits=fits))
            temp.replace(fn)
            count+=sl.stop-sl.start
            total+=len(values)
            print(k,sl.start,count,total,round(time.monotonic()-start,1),flush=True)
            if 0<args.limit<=count:
                return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",nargs="+")
    p.add_argument("--data",type=Path,default=Path("../data"))
    p.add_argument("--surveys",type=Path,default=Path("surveys"))
    p.add_argument("--output",type=Path,default=Path("windows"))
    p.add_argument("--paired",type=Path)
    p.add_argument("--draw",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--fits",default="012")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    run(p.parse_args())
