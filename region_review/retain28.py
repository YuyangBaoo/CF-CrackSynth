"""Retain compact operating masks for future visual checks. No reference images."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from point_checks.files import read,verify,file_sha
import numpy as np,hashlib,sys
from policy28 import load,HIST,OLD,levels
from paired_rule import RAW

def run(k,d):
    policy=Path(f"thresholds/{k}/d{d}.npz")
    if k not in HIST:verify(policy,read("thresholds/seal.json")["outputs"][f"{k}/d{d}.npz"])
    with np.load(policy)as train:
        source=train["field_sha"];cut=train["cut"];marked=train["marked"]
    inp=load(k,d)
    n=len(inp.rows)
    packed=np.empty((n,3,8,256,32),dtype="u1")
    def item(i):
        mass=inp.weight[i];valid=mass>0
        for s in range(3):
            z=levels(*inp.code[i,s],valid)
            assert hashlib.sha256(z.tobytes()).digest()==source[i,s].tobytes()
            m=valid&(z>=cut[i,s,:,None,None])
            assert np.array_equal((m*mass).sum((1,2)),marked[i,s])
            code=np.packbits(m,axis=2)
            code[1:4]^=code[0]
            code[5:8]^=code[4]
            code[4]^=code[0]
            packed[i,s]=code
    with ThreadPoolExecutor(5)as p:
        list(p.map(item,range(n)))
    base=Path("operating")/k
    base.mkdir(exist_ok=True,parents=True)
    p=base/f"d{d}.npz"
    np.savez_compressed(p,packed=packed,names=np.array(RAW),cut=cut,source=file_sha(policy))
    with np.load(p)as info:
        assert np.array_equal(info["packed"],packed)
    print(k,d,n,p.stat().st_size,file_sha(p),flush=True)

def unpack(p):
    with np.load(p)as info:
        z=info["packed"]
        assert tuple(info["names"])==RAW
    z[:,:,4]^=z[:,:,0]
    z[:,:,1:4]^=z[:,:,:1]
    z[:,:,5:8]^=z[:,:,4:5]
    return np.unpackbits(z,axis=-1).astype(bool)


if __name__=="__main__":
    for k in sys.argv[1:]:
        for d in range(1 if k in OLD else 3):run(k,d)
