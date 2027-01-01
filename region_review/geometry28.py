"""Dense structural checks for draw 0. Run only after the numerical predictions are locked."""
import hashlib,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import maximum_filter,label
from point_checks import scores
from point_checks.proposal import cell_ids
from point_checks.files import read,verify,file_sha
from contact import ONES,contact
from final_sources import Source
from policy28 import load,levels

ARMS=[0,1,7]


def audit(k):
    inp=load(k,0)
    n=len(inp.rows)
    locked=Path(f"thresholds/{k}/d0.npz")
    verify(locked,read("thresholds/seal.json")["outputs"][k+"/d0.npz"])
    with np.load(locked) as f:
        target,cut,op=f["field_sha"],f["cut"],f["marked"]
        lot=f["lot"]
        assert np.array_equal(lot,inp.lot)
    arr=np.empty((n,3,3,2,8),dtype="i8")
    pairs=np.empty((n,3,3,6),dtype="i8")
    conf=np.empty((n,3,3,2),dtype="i8")
    remote=np.zeros((3,3,2,65536),dtype="i8")
    def one(task):
        i,y=task
        q=inp.loc[i]
        assert np.array_equal(y.ravel()[q.pixel],inp.ans[i])
        count=scores.counts(y,q)
        pos,neg=count
        mass=pos+neg
        np.testing.assert_array_equal(mass,inp.weight[i])
        good=mass>0
        ref,nfound=label(pos>0,ONES)
        cover=np.bincount(ref.ravel(),weights=pos.ravel(),minlength=nfound+1)[1:].astype('i8')
        marker=np.zeros((256,256),bool)
        marker.ravel()[q.cell]=True
        far=~maximum_filter(marker,9,mode="constant")
        sel=far.ravel()[cell_ids(y.shape)]
        out=np.empty_like(remote)
        for s in range(3):
            stack=levels(*inp.code[i,s],good)
            assert hashlib.sha256(stack.tobytes()).digest()==target[i,s].tobytes()
            for j,a in enumerate(ARMS):
                z=stack[a]
                m=(z>=cut[i,s,a])&good
                out[s,j]=scores.histogram(count*far,z)
                conf[i,s,j]=(count*m).sum((1,2))
                assert conf[i,s,j].sum()==op[i,s,a]
                arr[i,s,j]=scores.geometry(y,m.astype("i4")*2-1,q,distant=sel)
                pairs[i,s,j]=contact(m,ref,nfound,cover,pos,mass)
        return out
    start=time.monotonic()
    with Source(Path("sources"),k) as arc,ThreadPoolExecutor(5) as pool:
        for j in range(0,n,24):
            for counts in pool.map(one,((i,arc.reference(inp.rows[i])) for i in range(j,min(j+24,n)))):
                remote+=counts
            if j%240==0:print(k,j,n,round(time.monotonic()-start,1),flush=True)
    assert (remote.sum(-1)==remote.sum(-1)[0,0]).all()
    folder=Path("geometry")
    folder.mkdir(exist_ok=True)
    fname=folder/(k+".npz")
    np.savez_compressed(fname,lot=lot,native=arr,contact=pairs,far=remote,operating=conf)
    print(k,file_sha(fname),flush=True)


if __name__=="__main__":
    for site in sys.argv[1:]:audit(site)
