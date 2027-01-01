"""Run the frozen paired predictions. Raw inputs to this process contain no dense labels."""
import argparse
import time
from pathlib import Path

import numpy as np
from point_checks import checks, inventory
from point_checks.design import Plan, SEEDS
from point_checks.files import array_digest, file_sha, read, save, seq, verify
import coherent
from collections_data import ORDER

ROOT = Path("surveys")
MODEL = Path("../data")
OUT = Path("predictions")


def records(k, draw):
    home = ROOT / k
    rows, x = inventory.load(home)
    z = np.load(home / "prior.npy", mmap_mode="r")
    pr = read(home / "prior.json")
    verify(home / "index.json", pr["index"])
    assert array_digest(z) == pr["values"]
    locations, replies = checks.get(home, Plan(128, draw).tag(), rows)
    return rows, x, z, locations, replies


def block_key(k, draw, begin):
    return f"{k}/draw{draw}/b{begin:04d}"


def path(k, draw, begin, out=OUT):
    return out / (block_key(k,draw,begin) + ".npz")


def evaluate(models, x, z, locations, replies, omit):
    results = []
    for b in seq(len(locations), 4):
        vals = coherent.pair(models, np.array(x[b]), np.array(z[b]), locations[b], replies[b],
                             omit=omit)
        results.append(vals)
    values = {k:np.concatenate([a[k] for a in results]) for k in results[0]}
    if omit:
        for s in SEEDS:
            assert values[f"withdraw{s}"].shape == (sum(np.count_nonzero(t) for t in replies), 2)
    assert all(v.dtype == np.int16 for v in values.values())
    return values


def inference(args):
    models = coherent.load(MODEL, SEEDS)
    progress = 0
    start = time.monotonic()
    for draw in args.draws:
        for k in args.panels:
            rows, x, z, loc, t = records(k, draw)
            for b in seq(len(rows), 32):
                if b.start // 32 % args.shards != args.shard:
                    continue
                key = block_key(k, draw, b.start)
                filename = path(k, draw, b.start)
                if filename.exists():
                    verify(filename, read(filename.with_suffix(".json"))["digest"])
                    continue
                filename.parent.mkdir(exist_ok=True, parents=True)
                partial = filename.with_suffix(".tmp.npz")
                v = evaluate(models, x[b], z[b], loc[b], t[b], omit=draw == 0)
                np.savez_compressed(partial, **v)
                info = dict(key=key, n=b.stop-b.start, digest=file_sha(partial),
                            arrays={m:array_digest(a) if a.size else None for m,a in v.items()})
                save(filename.with_suffix(".json"), info)
                partial.replace(filename)
                progress += b.stop-b.start
                print(key, progress, round(time.monotonic()-start,1), flush=True)
                if args.stop and progress >= args.stop:
                    return


def seal():
    records = {}
    for k in ORDER:
        rows, _ = inventory.load(ROOT / k)
        for d in range(3):
            for b in seq(len(rows),32):
                name = path(k,d,b.start)
                report = read(name.with_suffix(".json"))
                assert report["n"] == b.stop-b.start and report["key"] == block_key(k,d,b.start)
                verify(name, report["digest"])
                records[report["key"]] = report["digest"]
    inputs = {f.name:file_sha(f) for f in ROOT.glob("*seal.json")}
    assert len(inputs) == 3
    save(OUT / "seal.json", dict(input=inputs, maps=records))
    print("sealed",len(records), file_sha(OUT / "seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--draws",type=int,nargs="+",default=[0,1,2])
    p.add_argument("--panels",nargs="+",default=ORDER)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--stop",type=int,default=0)
    p.add_argument("--seal",action="store_true")
    args = p.parse_args()
    if args.seal:
        seal()
    else:
        inference(args)
