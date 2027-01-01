"""Calculate operating thresholds and paired estimates without opening any reference masks."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from point_checks import checks, inventory
from point_checks.design import Plan
from point_checks.files import read, save, verify, seq, file_sha
from paired_audit import area, hist, calibrate, audit
from collections_data import ORDER

OLD = ("afri", "dense", "fresh", "pave")
TARGET = Path("assessments")


def block(k,d,i):
    if k in OLD:
        assert not d
        return Path(f"paired/{k}/b{i:04d}.npz")
    return Path(f"predictions/{k}/draw{d}/b{i:04d}.npz")


def samples(k, draw):
    root = (Path("../data/surveys") if k in OLD else Path("surveys")) / k
    rows = read(root / "index.json")["rows"]
    verify(root / "index.json", read(root.parent / "photo_seal.json")[k])
    sites, replies = checks.get(root,Plan(128,draw).tag(),rows)
    return rows, sites, replies


def maps(k, d, n):
    parts = []
    if k not in OLD:
        manifest = read("predictions/seal.json")
        for f,h in manifest["input"].items():
            verify(Path("surveys") / f, h)
    for b in seq(n,32):
        name = block(k,d,b.start)
        if k not in OLD:
            verify(name, manifest["maps"][f"{k}/draw{d}/b{b.start:04d}"])
        with np.load(name) as z:
            parts.append({m:z[m] for m in z.files})
    a = {m:np.concatenate([v[m] for v in parts]) for m in parts[0]}
    for s in range(3):
        assert a[f"map{s}"].shape == a[f"base{s}"].shape == (n,256,256)
    return a


def lot_index(rows):
    lot = np.array([v["lot"] for v in rows])
    assert np.array_equal(np.unique(lot),np.arange(lot.max()+1))
    return lot


def calculate(k, d):
    rows, sites, replies = samples(k,d)
    lot = lot_index(rows)
    n = len(rows)
    marks = maps(k,d,n)
    ends = np.cumsum([0]+[np.count_nonzero(v) for v in replies])
    cuts = np.zeros((n,3), dtype="i4")
    stats = np.empty((n,3,2,8), dtype="f8") if not d else None
    def run(i):
        idx = np.flatnonzero(lot == i)
        hidden = [area(sites[t]) for t in idx]
        for s in range(3):
            base = marks[f"base{s}"]
            upd = marks[f"map{s}"]
            budget = np.array([h[base[t]>=0].sum() for t,h in zip(idx,hidden)])
            tab = np.stack([hist(upd[t],h) for t,h in zip(idx,hidden)])
            cuts[idx,s] = calibrate(tab,budget)
            if d == 0:
                omitted = marks[f"withdraw{s}"]
                assert len(omitted) == ends[-1]
                for t,h in zip(idx,hidden):
                    part = omitted[ends[t]:ends[t+1]]
                    for j,thr in enumerate((0,cuts[t,s])):
                        stats[t,s,j] = audit(sites[t],replies[t],h,base[t],upd[t],part,thr)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(run,range(lot.max()+1)))
    dest = TARGET / k
    dest.mkdir(parents=True, exist_ok=True)
    output = dict(lot=lot,cut=cuts,counts=np.array([len(v) for v in replies]),positive=np.diff(ends))
    if stats is not None:
        output["audit"] = stats
    np.savez_compressed(dest / f"d{d}.npz", **output)
    print(k,d,n,int(output["counts"].sum()),int(ends[-1]),flush=True)


def seal():
    table = {}
    for k in ORDER:
        for d in range(3):
            ref = f"{k}/d{d}.npz"
            table[ref] = file_sha(TARGET / ref)
    save(TARGET / "seal.json", dict(output=table,maps=file_sha("predictions/seal.json")))
    print(file_sha(TARGET / "seal.json"))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panels",nargs="*")
    p.add_argument("--seal",action="store_true")
    a = p.parse_args()
    if a.seal:
        seal()
    else:
        for k in a.panels:
            for d in range(1 if k in OLD else 3):
                calculate(k,d)
