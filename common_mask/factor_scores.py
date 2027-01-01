"""Separate decoder routing and point-group exclusion on the historical first draw."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
from point_checks.files import Maps, file_sha, read, seq, verify
from point_checks.scores import histogram
from estimates import samples, lot_index, block
from reference_scores import prepare_truth, regions

ARMS = ["direct", "eight", "eight_exclude", "eight_include", "one_exclude", "one_include"]


def scores(k):
    root = Path("statistics") / k
    rows, loc, t = samples(k,0)
    idx = lot_index(rows)
    truth = prepare_truth(k,rows,loc,t)
    hist = np.zeros((idx.max()+1,3,len(ARMS),2,65536),dtype="i8")
    obs = np.empty((len(rows),3,len(ARMS),6,4),dtype="i8")
    log = Path("../out/independent")
    store = read(log / "seal.json")["ledgers"]
    def apply(i, arms):
        l = idx[i]
        fg,bg = truth[i]
        ok = fg+bg>0
        for s,arrays in enumerate(arms):
            for a,code in enumerate(arrays):
                counts = histogram(truth[i],code)
                hist[l,s,a] += counts
                obs[i,s,a] = regions((code>=0)&ok,fg,bg)
    with ThreadPoolExecutor(5) as executor:
        for b in seq(len(rows),32):
            tag = f"{k}/b{b.start:04d}"
            file = log / (tag+".json")
            verify(file,store[tag])
            old = Maps(Path("../scratch/independent")/tag)
            old.seals = read(file)["seals"]
            with np.load(block(k,0,b.start)) as primary, np.load("factor/"+tag+".npz") as others:
                scans = []
                for s in range(3):
                    base = old.fetch(f"all_{s}")
                    np.testing.assert_array_equal(base,primary[f"base{s}"])
                    scans.append([base,old.fetch(f"eight_{s}"),old.fetch(f"return_{s}"),
                                  others[f"routed_use_group_{s}"],others[f"full_omit_group_{s}"],primary[f"map{s}"]])
            def bylot(l):
                for offset in np.flatnonzero(idx[b]==l):
                    apply(b.start+offset,[[a[offset] for a in group] for group in scans])
            list(executor.map(bylot,np.unique(idx[b])))
    with np.load(root / "d0.npz") as z:
        np.testing.assert_array_equal(hist[:,:,[0,-1]],z["hist"])
        np.testing.assert_array_equal(obs[:,:,[0,-1]],z["sizes"][:,:,:2])
        assert np.array_equal(idx,z["lot"])
    file = root / "factor.npz"
    np.savez_compressed(file,hist=hist,sizes=obs,lot=idx,posneg=truth.sum((2,3)),arms=ARMS)
    print(k,file.stat().st_size,file_sha(file),flush=True)


if __name__=="__main__":
    for k in sys.argv[1:]:
        scores(k)
