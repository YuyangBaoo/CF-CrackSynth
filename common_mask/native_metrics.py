"""Additional structure diagnostics for the common first draw, after the primary predictions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import maximum_filter
from point_checks import scores
from point_checks.files import file_sha
from point_checks.panels import Archive
from point_checks.proposal import cell_ids
from collections_data import Source
from estimates import samples, maps, OLD


def run(k):
    root = Path("statistics") / k
    with np.load(root/"d0.npz") as v:
        output = v["sizes"].sum(-2)[...,2:]
        cut,lot = v["cut"],v["lot"]
    rows,loc,t = samples(k,0)
    raw = maps(k,0,len(rows))
    arc = Archive(Path("../data/datasets"),k,verify=True) if k in OLD else Source(Path("sources"),k)
    n = len(rows)
    arr = np.empty((n,3,3,2,8),dtype="i8")
    remote = np.zeros((3,2,2,65536),dtype="i8")
    def process(task):
        i,y = task
        assert np.array_equal(y.ravel()[loc[i].pixel],t[i])
        count = scores.counts(y,loc[i])
        cells = cell_ids(y.shape)
        marker = np.zeros((256,256),bool)
        marker.ravel()[loc[i].cell] = True
        eligible = ~maximum_filter(marker,9,mode="constant")
        selected = eligible.ravel()[cells]
        out = np.empty_like(remote)
        for s in range(3):
            a = raw[f"base{s}"][i]
            b = raw[f"map{s}"][i]
            for j,score in enumerate([a,b]):
                out[s,j] = scores.histogram(count*eligible,score)
            for j,m in enumerate([a>=0,b>=0,b>=cut[i,s]]):
                np.testing.assert_array_equal((count*m).sum((1,2)),output[i,s,j])
                arr[i,s,j] = scores.geometry(y,m*2-1,loc[i],distant=selected)
        return out
    start = time.monotonic()
    with arc,ThreadPoolExecutor(max_workers=8) as pool:
        for j in range(0,n,32):
            for h in pool.map(process,((i,arc.reference(rows[i])) for i in range(j,min(j+32,n)))):
                remote += h
            if j%320==0:
                print(k,j,n,round(time.monotonic()-start,1),flush=True)
    assert (remote.sum(-1)==remote.sum(-1)[0,0]).all()
    file = root/"geometry.npz"
    np.savez_compressed(file,native=arr,far=remote,lot=lot)
    print(k,file_sha(file),flush=True)


if __name__=="__main__":
    for panel in sys.argv[1:]:
        run(panel)
