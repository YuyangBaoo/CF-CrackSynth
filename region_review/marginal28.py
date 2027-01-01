"""After sealing, describe the marginal proposals at the unchanged R threshold."""
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
from policy28 import load,references,HIST,OLD
from point_checks.files import read,verify,file_sha
from paired_rule import at_level


def inspect(inp):
    k,d=inp.panel,inp.d
    ref=Path("thresholds")/k/f"d{d}.npz"
    if k not in HIST:verify(ref,read("thresholds/seal.json")["outputs"][k+f"/d{d}.npz"])
    with np.load(ref) as r:
        cut=r["cut"][:,:,7]
        volume=r["marked"][:,:,7]
        counts=r["exposure"][:,:,2:]
        assert np.array_equal(inp.lot,r["lot"])
    y=references(inp)
    n=len(y)
    record=np.empty((n,3,4),dtype="i8")
    def one(i):
        per=[]
        p=y[i]
        w=inp.weight[i]
        for s in range(3):
            decoder,update=inp.code[i,s]
            m,diag,ok=at_level(decoder>=0,update,w>0,cut[i,s])
            group=diag["groups"].ravel()
            V=diag["volume"]
            extra=diag["risk"]
            def add(a):
                return np.bincount(group,weights=a.ravel(),minlength=len(V)+1)[1:].astype("i8")
            tp=add(p);fp=add(w)-tp
            assert np.all(tp+fp>0)
            assert int(volume[i,s])==sum((tp+fp)[ok])==int((m*w).sum())
            assert np.array_equal(counts[i,s],[ok.sum(),(ok&extra).sum()])
            record[i,s]=ok.sum(),(tp[ok]==0).sum(),tp[ok].sum(),fp[ok].sum()
            j=np.flatnonzero((V>=256)&(V<512))
            assert np.array_equal(ok[j],~extra[j])
            if len(j):
                per.append(np.column_stack((np.full(len(j),i),np.full(len(j),s),
                           j,V[j],ok[j],tp[j],fp[j])))
        return per
    start=time.monotonic()
    allrows=[np.empty((0,7),dtype="i8")]
    with ThreadPoolExecutor(5)as pool:
        for per in pool.map(one,range(n)):allrows.extend(per)
    dst=Path("margins")/k/f"d{d}.npz"
    dst.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst,table=np.concatenate(allrows),tally=record,
             columns=np.array(["photo","fit","id","volume","protected","tp","fp"]))
    print(k,d,n,round(time.monotonic()-start,1),file_sha(dst),flush=True)


if __name__=="__main__":
    for k in sys.argv[1:]:
        for d in range(1 if k in OLD else 3):inspect(load(k,d))
