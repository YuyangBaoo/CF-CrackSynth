"""Reference scoring. For new data the paired predictions and estimates must both be sealed."""
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as nd
from point_checks import scores
from point_checks.panels import Archive
from point_checks.files import read, verify, file_sha, save
from point_checks.audit import quantize
from collections_data import Source
from estimates import maps, samples, lot_index, TARGET, OLD


def regions(mark, fg, bg):
    lab,n = nd.label(mark,np.ones((3,3),np.uint8))
    def total(values):
        return np.bincount(lab.ravel(), weights=values.ravel(), minlength=n+1)[1:].astype("i8")
    cells = np.bincount(lab.ravel(), minlength=n+1)[1:]
    tp,fp = total(fg),total(bg)
    band = np.searchsorted([1,2,3,15,63],cells,side="left")
    records = np.zeros((6,4),np.int64)
    np.add.at(records,band,np.stack([np.ones(n,np.int64),tp==0,tp,fp],axis=-1))
    return records


def prepare_truth(k,rows,sites,replies):
    if k in OLD:
        source = Archive(Path("../data/datasets"),k,verify=True)
    else:
        source = Source(Path("sources"),k)
    totals = np.empty((len(rows),2,256,256),dtype="i4")
    with source:
        for i,r in enumerate(rows):
            y = source.reference(r)
            assert np.array_equal(y.ravel()[sites[i].pixel], replies[i])
            z = scores.counts(y, sites[i])
            assert z.sum() + len(replies[i]) == y.size
            assert z[0].sum() + int(replies[i].sum()) == y.sum()
            assert z.max() < 2**31
            totals[i] = z
    return totals


def score(k,d):
    dest = Path("statistics") / k
    dest.mkdir(exist_ok=True,parents=True)
    file = TARGET / k / f"d{d}.npz"
    if k not in OLD:
        seal = read(TARGET / "seal.json")
        verify(file, seal["output"][f"{k}/d{d}.npz"])
        verify("predictions/seal.json",seal["maps"])
    with np.load(file) as ar:
        spec = {f:ar[f] for f in ar.files}
    rows,sites,replies = samples(k,d)
    lot = lot_index(rows)
    n = len(rows)
    assert np.array_equal(lot,spec["lot"])
    assert np.array_equal([np.count_nonzero(y) for y in replies],spec["positive"])
    marks = maps(k,d,n)
    tally = prepare_truth(k,rows,sites,replies)
    print(k,d,"references",n,flush=True)
    grid = np.zeros((n,3,3,6,4),dtype="i8")
    rates = np.zeros((lot.max()+1,3,2,2,65536),dtype="i8")
    valid = (k not in OLD and d == 0)
    if valid:
        screen = Path("teachers") / k
        meta = read(screen / "screen.json")
        verify(screen / "screen.npz", meta["sha"])
        verify(Path("surveys") / k / "index.json", meta["index"])
        with np.load(screen / "screen.npz") as f:
            bits = f["bits"]
        teachers = np.zeros((n,6,2),dtype="i8")
        within = np.zeros((n,3,4,2),dtype="i8")
        prior = np.load(Path("surveys") / k / "prior.npy",mmap_mode="r")
    def process(l):
        for i in np.flatnonzero(lot==l):
            fg,bg = tally[i]
            ok = (fg + bg) > 0
            if valid:
                masks = np.unpackbits(bits[i],axis=-1).reshape(5,256,256).astype(bool)
                joint = masks.all(0)
                for j,a in enumerate([*masks,joint]):
                    teachers[i,j] = [fg[a].sum(),bg[a].sum()]
                base = quantize(prior[i].astype("f4").mean(0))
                b = joint & (base>=0)
                within[i,:,0] = (fg[b].sum(),bg[b].sum())
            for s in range(3):
                dec,upd = marks[f"base{s}"][i],marks[f"map{s}"][i]
                for j,arr in enumerate((dec,upd)):
                    rates[l,s,j] += scores.histogram(tally[i],arr)
                for j,v in enumerate((dec>=0,upd>=0,upd>=spec["cut"][i,s])):
                    mask = v & ok
                    grid[i,s,j] = regions(mask,fg,bg)
                    if valid:
                        h = joint & mask
                        within[i,s,j+1] = (fg[h].sum(),bg[h].sum())
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(process,range(lot.max()+1)))
    if valid:
        spec.update(teachers=teachers,within=within)
    if d == 0:
        # Independent calculation of unchecked marked totals.
        area = grid[...,2:].sum((-1,-2))
        np.testing.assert_array_equal(area[:,:,[0,1]],spec["audit"][:,:,0,:2])
        np.testing.assert_array_equal(area[:,:,[0,2]],spec["audit"][:,:,1,:2])
    posneg = tally.sum((2,3))
    assert (rates.sum((0,-1)) == posneg.sum(0)).all()
    name = dest / f"d{d}.npz"
    np.savez_compressed(name,**spec,posneg=posneg,sizes=grid,hist=rates)
    print(k,d,name.stat().st_size,file_sha(name),flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        for d in range(1 if k in OLD else 3):
            score(k,d)
