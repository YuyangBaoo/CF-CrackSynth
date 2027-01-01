"""Export a compact trace of every positive withdrawal and each peer threshold.

Uses only predictions and point replies. Does not open any dense masks.
"""
import sys
from pathlib import Path
import numpy as np
from point_checks.files import read, verify, file_sha
from estimates import maps, samples, area, hist, TARGET, OLD


def record(k,d):
    src = TARGET/k/f"d{d}.npz"
    if k not in OLD:
        verify(src,read(TARGET/"seal.json")["output"][f"{k}/d{d}.npz"])
    with np.load(src) as ar:
        lot = ar["lot"]
        cutoff = ar["cut"]
        positive = ar["positive"]
    rows, sites, replies = samples(k,d)
    n = len(rows)
    val = maps(k,d,n)
    assert len(lot)==len(positive)==n
    out = {}
    if d==0:
        sel = [np.flatnonzero(r) for r in replies]
        assert np.array_equal([len(a) for a in sel],positive)
        prob = np.concatenate([v.pi[a] for v,a in zip(sites,sel)])
        index = np.repeat(np.arange(n),positive)
        cell = np.concatenate([v.cell[a] for v,a in zip(sites,sel)])
        def score(a):
            return a.reshape(n,-1)[index,cell]
        reused = np.stack([np.stack((score(val[f"base{s}"]),score(val[f"map{s}"])),1)
                           for s in range(3)],1)
        removed = np.stack([val[f"withdraw{s}"] for s in range(3)],1)
        assert removed.shape==reused.shape==(int(positive.sum()),3,2)
        out.update(prob=prob,reused=reused,removed=removed)
    # Each event is recorded as target, last area strictly before reaching it,
    # first area reaching it and the signed score code of the crossing block.
    trace = np.full((n,3,4),-1,dtype="i8")
    for group in np.unique(lot):
        ix = np.flatnonzero(lot==group)
        hidden = [area(sites[i]) for i in ix]
        for s in range(3):
            if len(ix)==1:
                assert cutoff[ix[0],s]==0
                continue
            goal = np.array([m[val[f"base{s}"][i]>=0].sum() for i,m in zip(ix,hidden)])
            sums = np.stack([hist(val[f"map{s}"][i],m) for i,m in zip(ix,hidden)])
            full = sums.sum(0)
            for i,h,z in zip(ix,sums,goal.sum()-goal):
                c = (full-h).cumsum()
                if not z:
                    trace[i,s] = 0,0,0,32768
                    assert cutoff[i,s]==32768
                    continue
                j = int(np.argmax(c>=z))
                lower = c[j-1] if j else 0
                upper = c[j]
                assert lower<z<=upper
                v = 32767-j
                trace[i,s] = z,lower,upper,v
                assert cutoff[i,s] == v+int(2*z<=lower+upper)
    root = Path("traces")/k
    root.mkdir(exist_ok=True,parents=True)
    path = root/f"d{d}.npz"
    np.savez_compressed(path,trace=trace,**out)
    print(k,d,trace.shape,path.stat().st_size,file_sha(path),flush=True)


if __name__=="__main__":
    for k in sys.argv[1:]:
        for d in range(1 if k in OLD else 3):
            record(k,d)
