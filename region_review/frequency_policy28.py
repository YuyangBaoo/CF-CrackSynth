"""Apply the unchanged review rule to the refit. Lock cutoffs before scoring."""
import sys,hashlib
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from point_checks import scores
from point_checks.files import save,read,seq,verify,file_sha
from policy28 import load,references
from paired_audit import calibrate,hist
from paired_rule import adjusted,at_level
from final_sources import ORDER
from reference_scores import regions

ROOT=Path("frequency_maps")
DEST=Path("frequency_review")


def block(k,score):
    x=load(k,0)
    names=read(ROOT/"seal.json")
    verify(Path("predictions/seal.json"),names["inputs"])
    n=len(x.rows);lot=x.lot;L=int(lot.max())+1
    inp=np.empty((n,3,256,256),dtype="i2")
    for sl in seq(n,32):
        p=ROOT/k/f"b{sl.start:04d}.npz"
        verify(p,names["outputs"][str(p)])
        with np.load(p)as f:
            for s in range(3):inp[sl,s]=f["count"+str(s)]
    pre=DEST/f"{k}_pre.npz"
    if score:
        verify(pre,read(DEST/"seal.json")["cutoffs"][k])
        y=references(x)
        sizes=np.zeros((n,3,2,6,4),dtype="i8")
        h=np.zeros((L,3,2,65536),dtype="u4")
    cut=np.empty((n,3),dtype="i4")
    digest=np.zeros((n,3,32),dtype="u1")
    marked=np.empty((n,3),dtype="i8")
    def one(task):
        l,s=task
        ix=np.flatnonzero(lot==l)
        control=x.code[ix,s,0]>=0
        area=x.weight[ix]
        fields=np.stack([adjusted(inp[i,s],x.weight[i]>0,a)[2] for i,a in zip(ix,control)])
        b=np.stack([hist(z,w)for z,w in zip(fields,area)])
        cut[ix,s]=calibrate(b,(control*area).sum((1,2)))
        if score:q=np.zeros((2,65536),dtype="i8")
        for i,z,ref in zip(ix,fields,control):
            digest[i,s]=np.frombuffer(hashlib.sha256(z.tobytes()).digest(),dtype="u1")
            w=x.weight[i];m=(z>=cut[i,s])&(w>0)
            assert np.array_equal(at_level(ref,inp[i,s],w>0,cut[i,s])[0],m)
            marked[i,s]=(m*w).sum()
            if score:
                pos=y[i];neg=w-pos
                sizes[i,s,0]=regions(m,pos,neg)
                sizes[i,s,1]=regions((z>=0)&(w>0),pos,neg)
                q+=scores.histogram(np.stack((pos,neg)),z)
        if score:
            assert q.max()<2**32
            h[l,s]=q
    with ThreadPoolExecutor(5) as workers:
        list(workers.map(one,((i,j)for i in range(L)for j in range(3))))
    values=dict(lot=lot,cut=cut,field_sha=digest,marked=marked)
    DEST.mkdir(exist_ok=True)
    if score:
        with np.load(pre)as f:
            for key,value in values.items():np.testing.assert_array_equal(f[key],value)
        filename=DEST/f"{k}.npz"
        np.savez_compressed(filename,**values,sizes=sizes,hist=h)
    else:
        filename=pre
        np.savez_compressed(filename,**values)
    print(filename,file_sha(filename),flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="seal":
        save(DEST/"seal.json",dict(cutoffs={k:file_sha(DEST/f"{k}_pre.npz")for k in ORDER},
                        predictions=file_sha(ROOT/"seal.json")))
    else:
        assert action in ("pre","score")
        for k in sys.argv[2:]:block(k,action=="score")
