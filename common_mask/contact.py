"""Additional whole-trace diagnostic. Do not alter the primary analysis."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from reference_scores import prepare_truth
from estimates import OLD, maps, samples, TARGET
from point_checks.files import read, verify, file_sha

ONES = np.ones((3,3),dtype="u1")


def contact(pred, ref, n, cover, pos, mass):
    a,j = label(pred,ONES)
    hits = np.bincount(a.ravel(),weights=pos.ravel(),minlength=j+1)[1:].astype("i8")
    areas = np.bincount(a.ravel(),weights=mass.ravel(),minlength=j+1)[1:].astype("i8")
    assert np.all(hits<=areas) and np.all(areas>0)
    both = (a>0)&(ref>0)
    paired = 0
    if both.any():
        ii = a[both]-1
        kk = ref[both]-1
        z = csr_matrix((pos[both].astype("i8"),(ii,kk)),shape=(j,n)).tocoo()
        eligible = (10*z.data>=areas[z.row]) & (10*z.data>=cover[z.col])
        if eligible.any():
            mat = csr_matrix((np.ones(eligible.sum(),dtype="i4"),(z.row[eligible],z.col[eligible])),shape=(j,n))
            links = maximum_bipartite_matching(mat,perm_type="column")
            paired = (links>=0).sum()
    return [n,j,(hits==0).sum(),(10*hits<areas).sum(),(2*hits<areas).sum(),paired]


def run(k):
    path = Path("statistics")/k
    rows, positions, replies = samples(k,0)
    if k not in OLD:
        verify(TARGET/k/"d0.npz",read(TARGET/"seal.json")["output"][k+"/d0.npz"])
    with np.load(TARGET/k/"d0.npz") as used:
        cut = used["cut"]
    data = maps(k,0,len(rows))
    v = prepare_truth(k,rows,positions,replies)
    results = np.empty((len(rows),3,3,6),dtype="i8")
    def one(i):
        pos = v[i,0]
        mass = pos+v[i,1]
        valid = mass>0
        ref,n = label(pos>0,ONES)
        cover = np.bincount(ref.ravel(),weights=pos.ravel(),minlength=n+1)[1:].astype("i8")
        for s in range(3):
            a,b = data[f"base{s}"][i], data[f"map{s}"][i]
            for j,pred in enumerate((a>=0,b>=0,b>=cut[i,s])):
                results[i,s,j] = contact(pred&valid,ref,n,cover,pos,mass)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(one,range(len(rows))))
    with np.load(path/"d0.npz") as baseline:
        assert np.array_equal(results[...,1:3],baseline["sizes"][...,:2].sum(-2))
    out = path/"contact.npz"
    np.savez_compressed(out,contact=results)
    print(k,len(rows),file_sha(out),flush=True)


if __name__=="__main__":
    for k in sys.argv[1:]:
        run(k)
