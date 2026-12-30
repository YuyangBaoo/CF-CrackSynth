"""Fixed transfer study. Adapt the earlier score loop to two new rosters and the one-view arms.
Scoring code does not fit, select or change any model. All resampling is paired across arms.
"""

import json, sys, os, argparse, hashlib, time, uuid, shutil, concurrent.futures as cf, multiprocessing as mp
from pathlib import Path
import numpy as np
from field_stats import process, fingerprint, arrayhash


from one_identity import CODES, verify
from field_engine import selected, load, checked, inputs, collect
import field_engine as fe


def inventory(scope, record, lock, dataset, arms=None):
    if scope in ("common", "mechanism", "strong"):
        yield from fe.inventory(scope, record, lock, dataset, arms)
    elif scope == "single":
        data = load("one_states.json")
        for k, v in sorted(data.items()):
            if not selected(arms, v["arm"]):
                continue
            row = checked(Path("single/fit") / (k + ".json"), v["record"])
            assert (row["state"], row["source_val"]["threshold"], row["view"]) == (
                v["tensor"],
                v["cut"],
                v["view"],
            )
            assert (row["arm"], row["source"], row["seed"]) == (v["arm"], v["source"], v["seed"])
            yield k, Path("single/weights"), v
    else:
        raise ValueError(scope)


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
    seed = CODES[dataset]
    draws = lock["primary"]["resamples"]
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
    if args.old_scope:
        assert args.scopes == "single" and set(args.data.split(",")) <= set(
            ["bridge", "uk", "nccd", "lsu"]
        )
        record = checked("scoring.json", args.sha)
        lock = checked("lock.json", record["lock"])
        plan = checked("one_lock.json", args.plan)
        assert fingerprint("one_states.json") == plan["files"]["one_states.json"]
        CODES.update(bridge=918721, uk=918722, nccd=918723, lsu=918724)
    else:
        record = checked(Path(args.inputs) / "roster.json", args.sha)
        plan = checked("one_lock.json", record["planned"])
        assert record["planned"] == args.plan
        lock = checked("lock.json", plan["prior"]["registration"])
        # The pre-existing model table is shared. New roster entries replace only input metadata.
        previous = checked("scoring.json", plan["prior"]["evaluation"])
        record.update(mechanism=previous["mechanism"])
        assert set(args.data.split(",")) <= set(["concrete", "distress"])
    assert fingerprint("models.json") == lock["models_sha256"]
    assert fingerprint("scoring.json") == plan["prior"]["evaluation"]
    assert fingerprint("one_states.json") == plan["files"]["one_states.json"]
    assert fingerprint(__file__) == plan["files"]["one_score.py"]
    assert lock["primary"]["resamples"] == plan["rules"]["draws"] == 10000
    assert 1 <= args.workers <= 8
    scratch = Path(args.scratch) / ("reduction_" + uuid.uuid4().hex[:16])
    scratch.mkdir()
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for dataset in args.data.split(","):
            root, xx = inputs(args.inputs, dataset, record["test"][dataset])
            assert shutil.disk_usage(scratch).free > (args.workers + 2) * len(xx) * 256 * 256 * 4
            if args.old_scope:
                lock["primary"]["resamples"] = 0 if dataset in ("lsu", "nccd") else 10000
            for scope in args.scopes.split(","):
                one(scope, dataset, xx, root, lock, record, args, scratch, pool)
            del xx
    scratch.rmdir()
    print("finished", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("plan")
    a.add_argument("sha")
    a.add_argument("--inputs", default="new_panels")
    a.add_argument("--data", default="concrete,distress")
    a.add_argument("--scopes", default="single,common,mechanism,strong")
    a.add_argument("--arms")
    a.add_argument("--output", default="testing_one")
    a.add_argument("--scratch", default="/dev/shm")
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--old-scope", action="store_true")
    run(a.parse_args())
