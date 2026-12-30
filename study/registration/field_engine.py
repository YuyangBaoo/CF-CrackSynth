"""Evaluate registered model families using an immutable manifest and common bootstrap indices.
No optimization. Only the cpu workers see reference arrays. Image membership is pre-checked.
"""

import json, sys, os, argparse, hashlib, time, uuid, shutil, concurrent.futures as cf, multiprocessing as mp
from pathlib import Path
import numpy as np
from field_stats import process, fingerprint, arrayhash


def load(f):
    return json.loads(Path(f).read_bytes())


def checked(f, h):
    assert fingerprint(f) == h, f
    return load(f)


def selected(arms, name):
    return arms is None or name in arms


def inputs(base, collection, meta):
    root = Path(base) / collection
    document = checked(root / "manifest.json", meta["manifest"])
    assert document["collection"] == collection
    for k, h in document["files"].items():
        assert fingerprint(root / (k + ".npy")) == h
    for k, h in meta["reference"].items():
        assert fingerprint(root / k) == h
    xx = np.load(root / "x.npy", allow_pickle=False)
    assert xx.shape == (document["n"], 256, 256, 3)
    assert xx.dtype == np.uint8
    assert len(document["rows"]) == document["n"]
    for row, uid, x in zip(document["rows"], document["ids"], xx):
        assert uid == row["id"] and arrayhash(x) == row["grid"]
    return root, xx


def inventory(scope, record, lock, dataset, arms=None):
    primary = checked("models.json", lock["models_sha256"])
    if scope in ("common", "strong"):
        data = primary[scope]
        base = Path("common" if scope == "common" else "strong")
        folder = Path("frozen") if scope == "common" else base / "weights"
    elif scope == "mechanism":
        data = record["mechanism"]["models"]
        base = Path("mechanism")
        folder = base / "weights"
    elif scope == "adapt":
        data = record["adapt"][dataset]["models"]
        base = Path("adapt_" + dataset)
        folder = base / "weights"
    else:
        raise ValueError(scope)
    for k, v in sorted(data.items()):
        if not selected(arms, v["arm"]):
            continue
        f = base / "fit" / (k + ".json")
        row = checked(f, v["record"])
        assert (row["state"], row["source_val"]["threshold"], row["view"]) == (
            v["tensor"],
            v["cut"],
            v["view"],
        )
        assert (row["arm"], row["source"], row["seed"]) == (v["arm"], v["source"], v["seed"])
        yield k, folder, v
    if scope == "strong" and selected(arms, "original"):
        r = primary["original"]
        yield (
            "original",
            None,
            dict(
                view="rgb",
                tensor=r["tail"],
                cut=r["cut"],
                arm="original",
                source="csf",
                seed=None,
                checkpoint=r["checkpoint"],
            ),
        )


def collect(jobs, finish=False):
    if not jobs:
        return
    cf.wait([f for f, p in jobs], return_when=cf.ALL_COMPLETED if finish else cf.FIRST_COMPLETED)
    for pair in jobs.copy():
        f, p = pair
        if not f.done():
            continue
        tag, r, a, t = f.result()
        print("verified", tag, r, a, t, flush=True)
        p.unlink()
        jobs.remove(pair)


def one(scope, dataset, xx, root, lock, record, args, scratch, pool):
    import contexts as q, paired_changes as c, anchors, material, torch
    import generalize as gen
    from pilot import predict

    anchors.setup(0)
    target = Path(args.output) / scope / dataset
    target.mkdir(parents=True, exist_ok=True)
    jobs = []
    n = len(xx)
    count = 0
    arms = args.arms.split(",") if args.arms else None
    indices = list(inventory(scope, record, lock, dataset, arms))
    if not indices:
        raise ValueError(scope)
    seed = {"bridge": 918721, "uk": 918722, "nccd": 918723, "lsu": 918724}[dataset]
    draws = lock["primary"]["resamples"] if dataset in ("bridge", "uk") else 0
    if scope == "strong":
        import decoder_check as dc, decoder_freeze as df

        net, head, original = df.prepare()
        assert anchors.state_hash(original) == load("models.json")["original"]["tail"]
        features = dc.features(net, xx, head, host=True)
    else:
        grid = np.concatenate(
            [c.from_uint(xx[j : j + 128], "hybrid", True) for j in range(0, n, 128)]
        )
    for key, folder, ref in indices:
        dest = target / (key + ".json")
        meta = dict(**ref, scope=scope, collection=dataset, locked=args.sha)
        if dest.exists():
            old = load(dest)
            assert old["identity"] == record["test"][dataset]["manifest"]
            assert old["rows_sha256"] == fingerprint(dest.with_suffix(".npz"))
            assert all(old["model"][k] == v for k, v in meta.items())
            assert (old["seed_resample"], old["draws"]) == (seed, draws)
            count += 1
            continue
        while len(jobs) >= args.workers + 1:
            collect(jobs)
        t = time.monotonic()
        state = gen.load_state({"state": ref["tensor"]}, folder) if folder is not None else original
        assert anchors.state_hash(state) == ref["tensor"]
        if scope == "strong":
            assert ref["view"] == "rgb"
            head.load_state_dict(state)
            raw = dc.predict(head, features)
        else:
            assert ref["view"] == "hybrid"
            raw = predict(state, grid, False)
        del state
        assert raw.shape == (n, 256, 256) and raw.dtype == np.float32
        meta["logits"] = arrayhash(raw)
        meta["elapsed"] = time.monotonic() - t
        pf = scratch / (key + ".npy")
        with pf.open("xb") as f:
            np.save(f, raw, allow_pickle=False)
        del raw
        future = pool.submit(process, pf, root, dest, meta, draws, seed)
        jobs.append((future, pf))
        count += 1
        print(
            "forward",
            scope,
            dataset,
            count,
            len(indices),
            key,
            round(meta["elapsed"], 3),
            flush=True,
        )
    collect(jobs, True)
    assert not jobs and count == len(indices)
    print("complete", scope, dataset, count, flush=True)


def run(args):
    record = checked(args.record, args.sha)
    lock = checked("lock.json", record["lock"])
    assert lock["primary"]["domains"] == ["bridge", "uk"]
    assert lock["primary"]["streams"] == [918721, 918722] and lock["primary"]["target_fpr"] == 0.01
    assert record["models"] == lock["models_sha256"] == fingerprint("models.json")
    assert Path(args.scratch).is_dir() and 1 <= args.workers <= 10
    name = uuid.uuid4().hex[:16]
    scratch = Path(args.scratch) / ("registered_" + name)
    scratch.mkdir()
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for dataset in args.data.split(","):
            root, xx = inputs(args.inputs, dataset, record["test"][dataset])
            assert shutil.disk_usage(scratch).free > (args.workers + 2) * len(xx) * 256 * 256 * 4
            for scope in args.scopes.split(","):
                one(scope, dataset, xx, root, lock, record, args, scratch, pool)
            del xx
    scratch.rmdir()
    print("finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sha")
    ap.add_argument("--record", default="scoring.json")
    ap.add_argument("--data", required=True)
    ap.add_argument("--scopes", required=True)
    ap.add_argument("--arms")
    ap.add_argument("--inputs", default="panels")
    ap.add_argument("--scratch", default="/dev/shm")
    ap.add_argument("--output", default="trial")
    ap.add_argument("--workers", type=int, default=4)
    run(ap.parse_args())
