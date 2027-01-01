"""Apply the refit to first-draw points, keeping every signed prompt in the decoder."""
from pathlib import Path
from types import SimpleNamespace
import argparse,time
import torch
import numpy as np
from point_checks import prediction,decoder_maps,route_maps
from point_checks.files import save,file_sha,read,verify,seq
from final_sources import ORDER
from coherent import load,update,stored
from frequency28 import restore,DEST
from infer_pair import records,path
from policy28 import home
import infer_pair

OUT=Path("frequency_maps")
DATA=Path("common_mask/../data")


@torch.inference_mode()
def batch(models,rgb,prior,loc,t):
    enc,heads=models
    route_maps.embed(enc,rgb)
    prof=prediction.prepare_features(rgb,prior,"cuda")
    c=prediction.pack(loc,t,"cuda")
    prev=prior.astype("float32").mean(1)
    assert all(len(r.cell)>0 for r in loc)
    valid=c.valid.to(c.y.dtype)
    freq=(valid*c.y).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
    fake=prediction.Readings(c.cell,freq.expand_as(c.y),c.part)
    out={}
    for s,(dec,head)in heads.items():
        mask=decoder_maps.Decoders.apply(SimpleNamespace(model=enc),dec,prev,[r.cell for r in loc],t)
        mask=torch.as_tensor(mask,device="cuda")
        out["base"+str(s)]=stored(mask)
        out["count"+str(s)]=stored(update(head,prof,mask,fake))
    return out


def run(a):
    enc,old=load(DATA,range(3))
    models=(enc,{s:(dec,restore(s))for s,(dec,_)in old.items()})
    start=time.monotonic()
    total=0
    for k in a.panels:
        rows,x,z,loc,t=records(k,0)
        for block in seq(len(rows),32):
            if block.start//32%a.shards!=a.shard:continue
            name=OUT/k/f"b{block.start:04d}.npz"
            if name.exists():
                verify(name,read(name.with_suffix(".json"))["sha"])
                continue
            src=path(k,0,block.start)
            verify(src,read(src.with_suffix(".json"))["digest"])
            vals=[]
            for inner in seq(block.stop-block.start,4):
                sl=slice(block.start+inner.start,block.start+inner.stop)
                vals.append(batch(models,np.array(x[sl]),np.array(z[sl]),loc[sl],t[sl]))
            arrays={key:np.concatenate([item[key] for item in vals])for key in vals[0]}
            with np.load(src) as f:
                for j in range(3):np.testing.assert_array_equal(arrays.pop("base"+str(j)),f["base"+str(j)])
            name.parent.mkdir(parents=True,exist_ok=True)
            tmp=name.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**arrays)
            save(name.with_suffix(".json"),dict(sha=file_sha(tmp),direct=file_sha(src),n=block.stop-block.start))
            tmp.replace(name)
            total+=block.stop-block.start
            print(k,block.start,total,round(time.monotonic()-start,1),flush=True)
            if a.test:return


def seal():
    m=read("predictions/seal.json")["maps"]
    table={}
    for k in ORDER:
        count=len(read(home(k)/"index.json")["rows"])
        for b in seq(count,32):
            p=OUT/k/f"b{b.start:04d}.npz"
            info=read(p.with_suffix(".json"))
            assert info["direct"]==m[f"{k}/draw0/b{b.start:04d}"] and info["n"]==b.stop-b.start
            verify(p,info["sha"])
            table[str(p)]=info["sha"]
    fit={p.as_posix():file_sha(p)for p in sorted(DEST.glob("frequency_*.*"))}
    assert len(fit)==6
    save(OUT/"seal.json",dict(inputs=file_sha("predictions/seal.json"),outputs=table,fits=fit))
    print("count-only predictions",len(table),file_sha(OUT/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--panels",nargs="+",default=ORDER)
    p.add_argument("--test",action="store_true")
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    infer_pair.ORDER=ORDER
    infer_pair.MODEL=DATA
    if args.seal:seal()
    else:run(args)
