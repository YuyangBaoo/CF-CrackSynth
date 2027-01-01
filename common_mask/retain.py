"""Compress the actual operating masks for the private research archive."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from point_checks.files import verify, read, file_sha
from estimates import OLD, TARGET, maps, samples, area


def keep(k,d):
    a = TARGET/k/f"d{d}.npz"
    if k not in OLD:
        verify(a,read(TARGET/"seal.json")["output"][f"{k}/d{d}.npz"])
    with np.load(a) as ar:
        cut = ar["cut"]
    rows, pts, replies = samples(k,d)
    pred = maps(k,d,len(rows))
    raw = np.zeros((len(rows),3,3,256,32),dtype="u1")
    op_area = np.empty((len(rows),3,3),dtype="i8")
    def one(i):
        h = area(pts[i])
        for s in range(3):
            u,v = pred[f"base{s}"][i],pred[f"map{s}"][i]
            for j,arr in enumerate((u>=0,v>=0,v>=cut[i,s])):
                op_area[i,s,j] = h[arr].sum()
                raw[i,s,j] = np.packbits(arr,axis=1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one,range(len(rows))))
    p = Path("operating")/k/f"d{d}.npz"
    p.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(p,bits=raw,area=op_area)
    with np.load(p) as archive:
        assert np.array_equal(raw,archive["bits"])
    print(p,p.stat().st_size,file_sha(p),flush=True)


def check(k,d):
    with np.load(f"operating/{k}/d{d}.npz") as held, np.load(f"statistics/{k}/d{d}.npz") as done:
        np.testing.assert_array_equal(held["area"],done["sizes"][...,2:].sum((-2,-1)))
    print(k,d,"valid",flush=True)


if __name__=="__main__":
    f = check if sys.argv[1]=="check" else keep
    for k in sys.argv[2:]:
        for d in range(1 if k in OLD else 3):
            f(k,d)
