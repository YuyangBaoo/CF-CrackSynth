"""Additional, descriptive checks on exact prospective predictions after scoring.
Camera-stratified ranking uses new ROC cuts within sensor group. Operating cuts stay fixed.
An exact logit-digest match is required before any secondary output can be written.
"""

from pathlib import Path
import numpy as np
import json, argparse, math, sys, time, os, uuid, concurrent.futures as cf, multiprocessing as mp
import field_engine as fe, field_stats as fs
import omit_photos as op

PRIMARY = ("union", "direct", "union_shuffle")


def write(f, d):
    text = json.dumps(d, sort_keys=True, allow_nan=False, indent=1, default=fs.scalar)
    if f.exists():
        assert fe.load(f) == json.loads(text)
    else:
        with f.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text + "\n")


def dump(f, values):
    if f.exists():
        with np.load(f, allow_pickle=False) as z:
            assert set(z.files) == set(values)
            for k, v in values.items():
                np.testing.assert_array_equal(v, z[k])
    else:
        part = f.with_suffix(".part")
        with part.open("wb") as t:
            np.savez_compressed(t, **values)
        os.replace(part, f)


def per_camera(raw, root, meta, file):
    hw = np.load(root / "hw.npy", allow_pickle=False)
    pos = np.load(root / "pos.npy", mmap_mode="r", allow_pickle=False)
    groups = np.array([r["source"]["camera"] for r in fe.load(root / "manifest.json")["rows"]])
    result = {}
    c = meta["model"]["cut"]
    accum = np.zeros(4, np.int64)
    for k, n in [("gopro_3ft", 22), ("gopro_5ft", 40), ("iphone_3ft", 30), ("iphone_5ft", 20)]:
        keep = groups == k
        assert keep.sum() == n
        sel = raw[keep]
        out, _, _ = fs.audit(sel, pos[keep], fs.totals(hw[keep]), None, 0, 918724, c)
        assert out["operating"]["nonempty_reference"] == n
        result[k] = out
        accum += np.array([out["P"], out["N"], out["operating"]["tp"], out["operating"]["fp"]])
    assert list(accum) == [meta["P"], meta["N"], meta["operating"]["tp"], meta["operating"]["fp"]]
    write(file, dict(id=meta["model"]["logits"], tensor=meta["model"]["tensor"], camera=result))


def sample_ids(inputs, scope, group):
    assert (scope, group) in (("common", "uk"), ("common", "nccd"))
    path = inputs / scope / group
    data = []
    for a in ("union", "direct"):
        f = path / ("0_0_" + a + ".json")
        r = fe.load(f)
        assert fs.fingerprint(f.with_suffix(".npz")) == r["rows_sha256"]
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as d:
            data.append((d["pos"], d["roc_tp"]))
    np.testing.assert_array_equal(data[0][0], data[1][0])
    p = data[0][0]
    ix = np.flatnonzero(p > 0)
    delta = (data[0][1][ix] - data[1][1][ix]) / p[ix]
    chosen = []
    for sign in [1, -1]:
        indices = np.flatnonzero(delta * sign > 0)
        if len(indices):
            mid = np.median(delta[indices])
            target = indices[np.argmin(np.abs(delta[indices] - mid))]
            chosen.append(ix[target])
    return np.asarray(chosen, dtype=np.int32)


def compute(f, root, report, task, out, indices):
    start = time.monotonic()
    raw = np.load(f, mmap_mode="r", allow_pickle=False)
    meta = fe.load(report)
    if meta["model"]["logits"] != fs.arrayhash(raw):
        raise ValueError("inconsistent input")
    if task == "camera":
        per_camera(raw, root, meta, out)
    elif task == "case":
        vals = dict(indices=indices, logits=raw[indices], hash=np.asarray(meta["model"]["logits"]))
        dump(out, vals)
    elif task == "removal":

        def read(name):
            return np.load(root / (name + ".npy"), allow_pickle=False, mmap_mode="r")

        p = read("pos")
        void = read("void") if (root / "void.npy").exists() else None
        t = fs.totals(read("hw"), void)
        n = len(p)
        remove = sorted(set([1, math.ceil(n / 100), math.ceil(n / 20)]))
        v = op.calculate(raw, p, t, remove)
        from sorted_area import check as check_sorted

        v["ap_raw"] = np.array(check_sorted(raw, p, t, meta))
        assert v["loo"][0] == meta["cuts"]["0.01"]["r"]
        v["hash"] = np.asarray(meta["model"]["logits"])
        dump(out, v)
    else:
        raise ValueError(task)
    print("verified", str(out), round(time.monotonic() - start, 2), flush=True)
    return fs.fingerprint(out)


def harvest(todo, last=False):
    if not todo:
        return
    cf.wait(list(todo), return_when=cf.ALL_COMPLETED if last else cf.FIRST_COMPLETED)
    for f in list(todo):
        if not f.done():
            continue
        h = f.result()
        path, dest = todo.pop(f)
        assert fs.fingerprint(dest) == h
        path.unlink()


def run(args):
    import torch, anchors, paired_changes as c, generalize as gen
    from pilot import predict

    anchors.setup(0)
    lock = fe.checked(args.record, args.sha)
    plan = fe.checked("lock.json", lock["lock"])
    root, xx = fe.inputs(args.inputs, args.data, lock["test"][args.data])
    assert args.workers in range(1, 9)
    if args.task == "camera":
        assert args.data == "lsu"
        arms = args.arms.split(",") if args.arms else None
        sel = None
    elif args.task == "case":
        assert args.scope == "common" and args.data in ("uk", "nccd")
        arms = PRIMARY
        sel = sample_ids(Path(args.origin), args.scope, args.data)
    elif args.task == "removal":
        assert args.scope == "common" and args.data in ("bridge", "uk")
        arms = PRIMARY
        sel = None
    tail = args.scope == "strong"
    if tail:
        import decoder_check as dc, decoder_freeze as df

        net, head, initial = df.prepare()
        feat = dc.features(net, xx, head, host=True)
    else:
        grid = np.concatenate(
            [c.from_uint(xx[j : j + 128], "hybrid", True) for j in range(0, len(xx), 128)]
        )
    home = Path(args.out) / args.task / args.scope / args.data
    home.mkdir(parents=True, exist_ok=True)
    temp = Path(args.scratch) / ("check_" + uuid.uuid4().hex[:12])
    temp.mkdir()
    tasks = {}
    num = 0
    with cf.ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for key, folder, ref in fe.inventory(args.scope, lock, plan, args.data, arms):
            if args.task == "case" and not key.startswith("0_0_"):
                continue
            pf = Path(args.origin) / args.scope / args.data / (key + ".json")
            prior = fe.load(pf)
            model = prior["model"]
            assert model["locked"] == args.sha and all(model[k] == v for k, v in ref.items())
            assert prior["identity"] == lock["test"][args.data]["manifest"]
            ext = ".json" if args.task == "camera" else ".npz"
            dest = home / (key + ext)
            num += 1
            if dest.exists():
                if ext == ".json":
                    assert fe.load(dest)["id"] == model["logits"]
                else:
                    with np.load(dest, allow_pickle=False) as z:
                        assert str(z["hash"]) == model["logits"]
                continue
            while len(tasks) >= args.workers + 1:
                harvest(tasks)
            state = (
                gen.load_state({"state": ref["tensor"]}, folder) if folder is not None else initial
            )
            assert anchors.state_hash(state) == ref["tensor"]
            if tail:
                head.load_state_dict(state)
                raw = dc.predict(head, feat)
            else:
                raw = predict(state, grid, False)
            assert fs.arrayhash(raw) == model["logits"], ("different prediction", key)
            f = temp / (key + ".npy")
            with f.open("xb") as stream:
                np.save(stream, raw, allow_pickle=False)
            del state, raw
            tasks[pool.submit(compute, f, root, pf, args.task, dest, sel)] = (f, dest)
        harvest(tasks, True)
    temp.rmdir()
    assert num > 0
    print("done", args.data, args.task, num, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sha")
    ap.add_argument("task", choices=["case", "removal", "camera"])
    ap.add_argument("data", choices=["bridge", "uk", "lsu", "nccd"])
    ap.add_argument("--scope", default="common", choices=["common", "strong", "adapt"])
    ap.add_argument("--record", default="scoring.json")
    ap.add_argument("--inputs", default="panels")
    ap.add_argument("--origin", default="trial")
    ap.add_argument("--out", default="checks")
    ap.add_argument("--arms")
    ap.add_argument("--scratch", default="/dev/shm")
    ap.add_argument("--workers", type=int, default=3)
    run(ap.parse_args())
